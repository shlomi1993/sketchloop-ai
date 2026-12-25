"""
Experimental guide in which a Codex CLI session on the owner's subscription previews a concept and refines it as a pencil
image, registered onto the paper.
"""

import base64
import cv2
import json
import numpy as np
import os
import re
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from sketchloop.experiments.online_guides.loop import (GUIDANCE_EVENT, MIN_SHOWN_SECONDS, RESET_EVENT, SUGGEST_EVENT,
                                                       WAIT_STEP_SECONDS, OnlineGuide, ProcessFactory, split_command)
from sketchloop.experiments.online_guides.svg import (GuideError, GuideReply, GuideReplyError, GuideSketching,
                                                      GuideSuggestion, draw_guide_overlay, parse_guide_reply)
from sketchloop.experiments.online_guides.tracking import (IDENTITY_WARP, MAX_IMAGE_BYTES, MAX_TRACKING_DISTANCE_PIXELS,
                                                           RETAINED_TRACKING_PERCENTILE, InkMasks, choose_completion_box,
                                                           extract_ink_masks, find_drawing_ink, make_image_strokes,
                                                           mask_bounds, measure_tracking_distance, save_guide_bytes,
                                                           track_sketch_ink)
from sketchloop.guide import UNTRIED_NOTE, GuideModel, GuideStatus
from sketchloop.preprocessing import PaperCanvas, decode_grayscale, flatten_shading


__all__ = [
    "CODEX_COMMAND",
    "CODEX_MODEL",
    "CODEX_MODEL_NOTES",
    "CODEX_PROMPT",
    "CODEX_PROMPT_VERSION",
    "CODEX_WARNING",
    "CodexGuide",
    "CodexPhase",
    "CodexProcess",
    "InkMasks",
    "build_codex_environment",
    "choose_completion_box",
    "extract_ink_masks",
    "find_drawing_ink",
    "make_image_strokes",
    "measure_tracking_distance",
    "read_codex_events",
    "track_sketch_ink",
]

CODEX_WARNING: Final = "Caution: Codex guides AI drawings. Each frame is sent to OpenAI."
CODEX_COMMAND: Final = "codex"  # Codex CLI's command on the PATH
CODEX_MODEL: Final = "gpt-6-sol"  # Model checked with Codex CLI's ChatGPT subscription catalog
CODEX_MODEL_NOTES: Final = {CODEX_MODEL: "The one our trial used.", "gpt-6.1-sol": "The subscription refused it in our trial."}
CATALOG_TIMEOUT_SECONDS: Final = 10.0  # Longest wait for Codex CLI to list its models
KILL_ATTEMPTS: Final = 20  # Most times a stopped turn's process group is killed, so a helper just starting ends too
KILL_STEP_SECONDS: Final = 0.005  # Wait between those kills
TASKKILL_TIMEOUT_SECONDS: Final = 10.0  # Longest wait for Windows to stop a turn's process tree
CODEX_PROMPT_VERSION: Final = "codex-completion-v7"
CODEX_PROMPT: Final = """You are a product designer sketching alongside a beginner. Complete their partial sketch into
ONE inspiring, coherent pencil design direction that offers several minutes of useful drawing, not one isolated detail.

Design rules:
- Read visible strokes with the Initial and Guidance prompts. Treat existing lines as fixed anchors and develop
  substantial connected structure (paired edges for thickness, sculpted joints, perspective, and restrained detail).
- Draw an in-place ghost completion on white paper only: no extra objects, scenery, words, arrows, labels, grids,
  paper texture, cast shadows, or photorealistic rendering.

Follow the Guide phase named at the end of each message:
- quick: Return one complete concept preview NOW using roughly 12 to 16 curved SVG paths in FULL PAPER pixel
  coordinates, anchored on the grid and existing strokes. Do not call tools or generate images. A pending person
  request requires a NEW show entry once paused.
- refine: Generate ONE graphite pencil completion on white of the SAME concept using image_gen.imagegen via
  functions.exec. Pass the named plain close-up file in referenced_image_paths with transparent_background=false.
  Keep the exact REFERENCE extent, sketch position, scale, perspective, and anchors; the full paper image is context
  only. Make one generation call per turn and always return "image": "generated" in show afterward (the app aligns it
  and removes repeated source strokes). Never invent a path, reuse an earlier image, or silently fall back to vectors
  on failure; explain a genuine failure in note and leave show empty. Wait with empty show if drawing or obscured.
- observe: Keep a useful concept on unchanged views. Return a new quick SVG concept at a pause only when drawing or
  Guidance has developed substantially. Do not call tools or generate images.

Live collaboration:
- Thin gray lines are pencil strokes; large dark shapes are hands or pens. Wait on blank or obscured paper.
- While the person draws, keep the existing concept and leave BOTH remove and show empty, even after a part is followed.
- At the first pause, offer a concept without waiting to be asked. Suggest requests a fresh concept; Guidance shifts
  direction. Keep ONE coherent concept visible: replace it only alongside a new concept, or remove it when followed,
  ignored, or outdated. Never discard the whole concept just because one part was followed.
- The app tracks paper movement and keeps suggestions for at least 10 s unless followed. Right-click dismissal and
  Reset arrive as page events.
- You run in an isolated subscription session. Do not read or edit files, browse, or delegate.

Reply with one JSON object and nothing else:
{{"sketching": "drawing" | "pausing" | "away",
 "note": "<one short sentence describing the design direction or why you waited>",
 "remove": [{{"id": "<existing id>", "reason": "followed" | "ignored" | "outdated"}}],
 "show": [{{"id": "<new id>", "label": "<short concept name>", "shapes": [{{"path": "<SVG path data>"}}, ...]}}]}}
For refine images, replace shapes with "image": "generated". Vectors also accept {{"polyline": [[x, y], ...]}} and
{{"ellipse": [cx, cy, rx, ry]}} in FULL PAPER pixel coordinates. Leave remove and show empty to wait.
If the app explains a refused image in the next turn, repair it with a complete useful concept."""

DRAWING_PAUSE_SECONDS: Final = 2.0  # Quiet time before the guide reviews new physical strokes
DRAWING_CHANGE_PIXELS: Final = 24  # Changed stroke pixels outside the edge tolerance that mark drawing activity
DRAWING_REACH_PIXELS: Final = 2  # Stroke-edge jitter ignored when finding local drawing activity
DRAWING_REACH_KERNEL: Final = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DRAWING_REACH_PIXELS + 1,) * 2)
DRAWING_DARKNESS_DELTA: Final = 20  # Minimum local darkness change (gray levels) required to ignore camera sensor noise
DRAWING_MIN_DARKNESS: Final = 18  # Minimum local darkness of a real stroke change, above faint paper flicker
MAX_REFINEMENT_ATTEMPTS: Final = 2  # Most REFINE attempts per quick concept before keeping the vector preview
MAX_REQUEST_ATTEMPTS: Final = 2  # Automatic retries for an unfulfilled Suggest/Guidance/Reset quick request
PAUSE_REVIEW_EVENT: Final = "The person paused drawing. Review the latest strokes and keep or update the current concept."
PHASE_LINE: Final = "\nGuide phase: "  # Starts the line of a turn's text that names its phase
REQUEST_EVENTS: Final = (SUGGEST_EVENT, GUIDANCE_EVENT, RESET_EVENT)  # Page events that ask for a fresh quick concept


class CodexPhase(StrEnum):
    """
    What a Codex turn may do, named at the end of its text.
    """
    QUICK = "quick"  # Return a curved-vector concept at once, without tools
    REFINE = "refine"  # Generate one pencil image of the visible concept
    OBSERVE = "observe"  # Keep or replace the concept on an unchanged view, without tools


def build_codex_environment(command: Sequence[str]) -> dict[str, str]:
    """
    Return the environment for Codex CLI, with the subscription login and without API keys or inherited agent overrides.
    """
    # Keep the owner's authentication location while excluding API keys and inherited agent runtime overrides.
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"OPENAI_API_KEY", "CODEX_API_KEY"}
                   and (not key.startswith("CODEX_") or key == "CODEX_HOME")}
    executable = shutil.which(command[0])
    if executable is not None:
        folder = Path(executable).resolve().parent
        host = folder / ("codex-code-mode-host.exe" if os.name == "nt" else "codex-code-mode-host")
        if host.exists():
            environment["PATH"] = str(folder) + os.pathsep + environment.get("PATH", "")
    return environment


def read_codex_events(stdout: str) -> tuple[str | None, str, str | None]:
    """
    Read Codex's JSON event lines into the session ID, the final message, and any failure the CLI reported.
    """
    # Read the session ID and final message, treating CLI failures as failures even if the process returned zero.
    session, reply, failure = None, "", None
    try:
        for line in stdout.splitlines():
            if not line.lstrip().startswith("{"):
                continue

            event = json.loads(line)
            if event.get("type") == "thread.started":
                session = event.get("thread_id")
            elif event.get("type") == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                reply = event["item"].get("text", "")
            elif event.get("type") in {"turn.failed", "error"}:
                error = event.get("error", {})
                failure = str(error.get("message", event.get("message", "Codex turn failed.")))
    except (AttributeError, TypeError, ValueError):
        raise GuideError("Codex returned invalid JSON events. Check the configured command and CLI version.") from None

    if session is not None and (not isinstance(session, str) or re.fullmatch(r"[a-zA-Z0-9-]{1,80}", session) is None):
        raise GuideError("Codex returned an invalid session ID.")

    return session, reply, failure


class CodexProcess:
    """
    One Codex CLI session that runs each turn as a resumed exec, collecting the images it generated.
    """
    def __init__(self, command: Sequence[str], model: str, system_prompt: str, error_log: Path | None,
                 *, images_root: Path | None = None) -> None:
        """
        Prepare the session folder and check the CLI reports its version, without starting a turn.

        Args:
            command (Sequence[str]): The codex command and any arguments before its options.
            model (str): Model name the CLI accepts.
            system_prompt (str): The guide's instructions.
            error_log (Path | None): File that keeps the CLI's error output, or None to drop it.
            images_root (Path | None, optional): Folder where the CLI saves generated images, None for its default.
        """
        self._command, self._model = tuple(command), model
        self._folder = Path(tempfile.mkdtemp(prefix="sketchloop-codex-guide-"))
        self._instructions = self._folder / "instructions.txt"
        self._instructions.write_text(system_prompt, encoding="utf-8")
        self._environment = build_codex_environment(command)
        codex_home = Path(self._environment.get("CODEX_HOME", str(Path.home() / ".codex")))
        self._images_root = images_root or codex_home / "generated_images"
        self._error_log = error_log
        self._session: str | None = None
        self._process: subprocess.Popen[str] | None = None
        self._active_turns = 0
        self._lock = threading.Lock()
        self._closed = False
        self._cancelled = False

        # Probe the actual executable once per guide session, without touching user configuration or login files.
        try:
            result = subprocess.run([*command, "--version"], cwd=self._folder, env=self._environment,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.close()
            raise GuideError("The Codex command could not report its version. Check debug.guide_command.") from None

        self._version = result.stdout.strip()
        if result.returncode or not self._version:
            self.close()
            raise GuideError("The Codex command could not report its version. Check debug.guide_command.")

    def _build_arguments(self, image: Path, prompt: str, *, generate: bool = True) -> list[str]:
        """
        Build one turn's exec arguments, enabling image generation only when the turn may generate.
        """
        # Use only the subscription login and the CLI controls verified during Phase 0.
        arguments = [*self._command, "--no-daemon", "-a", "never", "exec", "--ignore-user-config", "--ignore-rules",
                     "--skip-git-repo-check", "--sandbox", "read-only", "--json", "--model", self._model]
        options = {
            "forced_login_method": '"chatgpt"',
            "project_doc_max_bytes": "0",
            "model_instructions_file": json.dumps(str(self._instructions)),
            "model_reasoning_effort": '"low"',
            "skills.bundled.enabled": "false",
            "skills.include_instructions": "false",
            "plugins._default.enabled": "false",
            "agents.enabled": "false",
            "web_search": '"disabled"',
        }
        for key, value in options.items():
            arguments += ["--config", f"{key}={value}"]
        for feature in ("shell_tool", "shell_snapshot", "view_image", "apps", "plugins", "browser_use", "computer_use",
                        "in_app_browser", "multi_agent", "multi_agent_v2", "hooks", "memories"):
            arguments += ["--disable", feature]
        for feature in ("image_generation", "code_mode_host"):
            arguments += ["--enable" if generate else "--disable", feature]
        if self._session is not None:
            arguments += ["resume", self._session]
        arguments += ["--image", str(image)]
        if generate:
            arguments += ["--image", str(image.with_name("paper.png"))]
        return [*arguments, "--", prompt]

    def _stop_process(self, process: subprocess.Popen[str]) -> None:
        """
        Kill a running turn with its process group, or with its process tree on Windows.
        """
        # Stop owned tool-host children too, so their output pipes cannot keep an obsolete turn blocking.
        if os.name == "nt":
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False,
                               timeout=TASKKILL_TIMEOUT_SECONDS)
            process.kill()
            return

        # A helper that the CLI starts during the kill can survive it on macOS, so repeat until no running member is left.
        with suppress(ProcessLookupError, PermissionError):
            for _ in range(KILL_ATTEMPTS):
                os.killpg(process.pid, signal.SIGKILL)
                time.sleep(KILL_STEP_SECONDS)

    def _run_command(self, arguments: Sequence[str], timeout_seconds: float) -> tuple[int, str]:
        """
        Run one turn's command and return its exit code and output, keeping its error output in the log.
        """
        # Never hold the lifecycle lock while waiting for the CLI, so Finish can stop a running image turn.
        remove_folder = False
        try:
            with self._lock:
                if self._closed or self._cancelled:
                    raise GuideError("The Codex guide is closed.")

                process = subprocess.Popen(arguments, cwd=self._folder, env=self._environment, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                           start_new_session=os.name != "nt")
                self._process = process
                self._active_turns += 1
            try:
                stdout, stderr = process.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                self._stop_process(process)
                process.communicate()
                raise GuideError("The Codex turn timed out. Check the login and network, then restart the drawing.") from None
            finally:
                with self._lock:
                    self._process = None
                    self._active_turns -= 1
                    remove_folder = self._closed and self._active_turns == 0
        except OSError as error:
            raise GuideError(f"The Codex command could not run: {error.strerror or error}.") from None
        finally:
            if remove_folder:
                shutil.rmtree(self._folder, ignore_errors=True)

        # Warn rather than discarding a completed reply when stderr cannot be appended to the error log.
        if self._error_log is not None:
            try:
                self._error_log.parent.mkdir(parents=True, exist_ok=True)
                with self._error_log.open("a", encoding="utf-8") as stream:
                    stream.write(stderr)
            except OSError as error:
                print(f"Codex guide: the error log could not be saved: {error.strerror or error}.", flush=True)
        return process.returncode, stdout

    def _collect_images(self, previous: set[str], started_ns: int) -> dict[str, bytes]:
        """
        Read the images the CLI generated in this session since the turn started, by path.
        """
        # Read only new, regular artifacts in this CLI session, allowing 1 s mtime slack for coarse filesystem timestamps.
        assert self._session is not None, "A turn names its session before its images are read."
        folder = self._images_root / self._session
        cutoff_ns = started_ns - 1_000_000_000
        images = {}
        try:
            for path in sorted(folder.glob("*")):
                if path.name in previous or path.is_symlink() or not path.is_file() or path.stat().st_mtime_ns < cutoff_ns:
                    continue

                if path.stat().st_size > MAX_IMAGE_BYTES:
                    raise GuideError("A generated image exceeded the guide's 32 MB artifact limit.")

                images[str(path)] = path.read_bytes()
        except OSError:
            raise GuideError("Generated Codex images could not be read. Check the CLI artifact folder's permissions.") from None
        return images

    def ask(self, content: list[dict[str, Any]], timeout_seconds: float) -> dict[str, object]:
        """
        Run one turn from the guide's images and text, and return its reply, generated images, and session details.

        Args:
            content (list[dict[str, Any]]): The gridded paper, the plain paper, and the turn's text.
            timeout_seconds (float): Longest wait for the turn.

        Returns:
            dict[str, object]: The reply under "result", plus generated_images, the close-up's reference_box, and failure.
        """
        # The shared guide supplies only its paper canvas and page text, with a second plain image for generation.
        images = [block for block in content if block.get("type") == "image"]
        text = "\n".join(str(block.get("text", "")) for block in content if block.get("type") == "text")
        if not images:
            raise GuideError("Codex needs a paper canvas for this turn.")

        viewed, reference = self._folder / "view.png", self._folder / "paper.png"
        save_guide_bytes(viewed, base64.b64decode(images[0]["source"]["data"], validate=True))
        plain = base64.b64decode(images[-1]["source"]["data"], validate=True)
        gray = cv2.imdecode(np.frombuffer(plain, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert gray is not None, "The shared guide sends its paper canvas as PNG."
        left, top, right, bottom = choose_completion_box(gray)
        save_guide_bytes(reference, cv2.imencode(".png", gray[top:bottom, left:right])[1].tobytes())
        phase = text.rsplit(PHASE_LINE, 1)[-1].split("\n", 1)[0] if PHASE_LINE in text else None
        generate = phase in (None, CodexPhase.REFINE)
        if generate:
            prompt = (f"{text}\nImage 1 is the full paper. Image 2 is the close-up edit target, with room for a completion.\n"
                      f"Plain reference: {reference}\nReference: {right - left} x {bottom - top} pixels, corresponding to "
                      f"full-paper box [{left}, {top}, {right}, {bottom}]. Keep the REFERENCE extent and its existing anchors.")
        else:
            ink_box = mask_bounds(find_drawing_ink(gray))
            bounds = [ink_box[0], ink_box[1], ink_box[2] - 1, ink_box[3] - 1] if ink_box is not None else None
            prompt = (f"{text}\nThe attached image is the FULL PAPER. Use its pixel coordinates for SVG paths.\n"
                      f"Existing drawing bounds [left, top, right, bottom]: {bounds}. Keep those marks fixed.\n"
                      f"Keep the completion inside [{left}, {top}, {right}, {bottom}] in full-paper coordinates. "
                      "Match the visible object's proportions. Avoid long bare lines that only fill blank space.")
        previous = {path.name for path in (self._images_root / self._session).glob("*")} if self._session else set()
        started_ns = time.time_ns()
        exit_code, stdout = self._run_command(self._build_arguments(viewed, prompt, generate=generate), timeout_seconds)
        session, reply, failure = read_codex_events(stdout)
        if session is not None:
            if self._session is not None and session != self._session:
                raise GuideError("Codex resumed a different session. Restart the drawing.")

            self._session = session
        if self._session is None:
            raise GuideError("Codex returned no session ID. Check its login and command version.")

        return {
            "result": reply,
            "generated_images": self._collect_images(previous, started_ns),
            "cli_version": self._version,
            "session_id": self._session,
            "reference_box": [left, top, right, bottom],
            "failure": failure or (f"Codex exited with code {exit_code}. Check its login and error log." if exit_code else None),
        }

    @property
    def is_cancelled(self) -> bool:
        """
        Tell whether the session was cancelled, so it cannot take another turn.
        """
        return self._cancelled

    def kill(self) -> None:
        """
        Cancel the session, ending a running turn at once.
        """
        with self._lock:
            self._cancelled = True
            process = self._process
        if process is not None:
            self._stop_process(process)

    def close(self) -> None:
        """
        End the session and delete its folder once no turn is still running inside it.
        """
        with self._lock:
            self._closed = True
            self._cancelled = True
            process = self._process
            remove_folder = self._active_turns == 0
        if process is not None:
            self._stop_process(process)
        if remove_folder:
            shutil.rmtree(self._folder, ignore_errors=True)


class CodexGuide(OnlineGuide):
    """
    Shared OnlineGuide loop with Codex: a quick vector concept first, then one pencil image of it, registered onto the paper
    and shown only while its placement is verified.
    """
    key = "codex"
    warning = CODEX_WARNING
    name = "Codex"
    default_model = CODEX_MODEL
    prompt_template = CODEX_PROMPT
    prompt_version = CODEX_PROMPT_VERSION
    timeout_seconds = 240.0
    plain_reference = True

    def __init__(self, command: Sequence[str], *, model: str, initial_prompt: str, canvas_size: tuple[int, int],
                 folder: Path | None, idle_seconds: float = 15.0, min_turn_seconds: float = 2.0, max_suggestions: int = 3,
                 grid: bool = True, turns_per_session: int = 80, clock: Callable[[], float] = time.monotonic,
                 start_process: ProcessFactory = CodexProcess) -> None:
        """
        Set up the guide with CodexProcess as its default transport and single-concept tracking state.
        """
        super().__init__(command, model=model, initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,
                         idle_seconds=idle_seconds, min_turn_seconds=min_turn_seconds, max_suggestions=max_suggestions,
                         grid=grid, turns_per_session=turns_per_session, clock=clock, start_process=start_process)
        self._log.update(provider="OpenAI", replayable=False, image_processing_version="codex-image-v3",
                         tracking_version="codex-tracking-v2", tracking=[], drawing_pause_seconds=DRAWING_PAUSE_SECONDS,
                         retained_tracking_percentile=RETAINED_TRACKING_PERCENTILE)
        self._tracking_version = -1  # Frame version the tracking ink was found for
        self._tracking_ink: np.ndarray | None = None  # Drawing ink of the newest frame
        self._paper_ink: np.ndarray | None = None  # Every stroke and hand of the newest frame, kept clear of overlays
        self._placement_visible: dict[int, bool] = {}  # Whether each placement frame's suggestions are verified on screen
        self._reply_phase = CodexPhase.QUICK  # Phase of the running or latest turn
        self._refinement_pending = False  # Whether the quick concept on screen still waits for its pencil image
        self._refinement_attempts_left = 0  # Remaining refinement tries for the current quick concept
        self._request_revision = 0  # Counts page actions, so a turn started before the latest one is cancelled
        self._turn_revision = 0  # Page actions counted when the running turn started
        self._activity_ink: np.ndarray | None = None  # Previous frame's strokes for motion alignment in activity checks
        self._activity_darkness: np.ndarray | None = None  # Previous frame's local darkness map for noise-resistant diffs
        self._last_activity_at: float | None = None  # Last physical stroke change, in clock seconds
        self._review_after_pause = False  # Whether the next local pause should request a guide review
        self._verified_warps: dict[int, np.ndarray] = {}  # Placements whose original anchors were verified
        self._fresh_concept_requested = False  # Explicit request kept until a fresh concept is accepted
        self._fresh_attempts_left = 0  # Remaining automatic retries for an unfulfilled explicit request
        self._turn_requested = False  # Whether the running quick turn serves an explicit request

    @classmethod
    def _find_command(cls, configured: str | None) -> str | None:
        """
        Find the codex command on the PATH or as a file, or None when it is not installed.
        """
        return shutil.which(configured or CODEX_COMMAND)

    @classmethod
    def list_models(cls, configured_command: str | None = None) -> tuple[GuideModel, ...]:
        """
        Return the models Codex CLI lists for this subscription, or the default alone when it cannot say.
        """
        # The catalog changes with Codex CLI, so it is asked each time, and a missing or failing CLI must not stop the page.
        command = split_command(configured_command or "") or [CODEX_COMMAND]
        try:
            reply = subprocess.run([*command, "debug", "models"], capture_output=True, timeout=CATALOG_TIMEOUT_SECONDS,
                                   check=True, stdin=subprocess.DEVNULL, env=build_codex_environment(command))
            listed = [model for model in json.loads(reply.stdout)["models"] if model["visibility"] == "list"]
            names = {model["slug"]: model["display_name"].replace("-", " ").replace("GPT ", "GPT-") for model in listed}
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
            names = {}

        # The default stays offered and comes first, also when the catalog hides it.
        names = {CODEX_MODEL: names.pop(CODEX_MODEL, "GPT-6 Sol")} | names
        return tuple(GuideModel(name=name, label=label, note=CODEX_MODEL_NOTES.get(name, UNTRIED_NOTE))
                     for name, label in names.items())

    def _add_event(self, event: str, *, by_person: bool = False) -> None:
        """
        Queue an event, cancelling a running refinement when the person acts on the page.
        """
        # A fresh human request takes priority over an obsolete background image, stopped under the lock so it is still running.
        with self._condition:
            # Repeated Suggest presses coalesce only while one is already queued or running, never locking out later retries.
            suggest_active = SUGGEST_EVENT in self._events or (self._thinking_since is not None and self._turn_requested)
            if by_person and event == SUGGEST_EVENT and suggest_active:
                return

            if by_person:
                self._request_revision += 1
                self._refinement_pending = False
                self._refinement_attempts_left = 0
                if event in REQUEST_EVENTS:
                    self._fresh_concept_requested = True
                    self._fresh_attempts_left = MAX_REQUEST_ATTEMPTS
                if self._reply_phase == CodexPhase.REFINE and self._thinking_since is not None and self._process is not None:
                    self._process.kill()
            super()._add_event(event, by_person=by_person)

    def _is_drawing_now(self) -> bool:
        """
        Tell whether local stroke changes were observed within DRAWING_PAUSE_SECONDS.
        """
        return self._last_activity_at is not None and self._clock() - self._last_activity_at < DRAWING_PAUSE_SECONDS

    def _observe_canvas(self, canvas: PaperCanvas, *, draw: bool = False) -> np.ndarray | None:
        """
        Prepare a frame without blocking controls, then atomically commit it and optionally capture its overlay.

        Args:
            canvas (PaperCanvas): Exact paper frame supplied by the caller.
            draw (bool, optional): Whether to capture placement before another frame commits. Defaults to False.

        Returns:
            np.ndarray | None: This frame's RGBA overlay when requested and visible, otherwise None.
        """
        # Run shading flattening, mask extraction, and motion alignment outside the lock to avoid stalling callers.
        gray = canvas.pixels if canvas.pixels is not None else decode_grayscale(canvas.payload)
        normalized = flatten_shading(gray)
        masks = extract_ink_masks(normalized)
        ink = find_drawing_ink(normalized, include_small_parts=True, source_ink=masks.source_ink)
        ignored = masks.occluders
        if getattr(canvas, "filled_payload", b""):
            filled = decode_grayscale(canvas.filled_payload) > 0
            ignored = ignored | (cv2.dilate(filled.astype(np.uint8), DRAWING_REACH_KERNEL) > 0)

        with self._condition:
            previous_ink_bool = self._activity_ink
            previous_dark = self._activity_darkness

        activity_detected = False
        if previous_ink_bool is not None and previous_dark is not None:
            previous_ink = previous_ink_bool.astype(np.uint8)
            distance = measure_tracking_distance(previous_ink_bool, ink, IDENTITY_WARP, RETAINED_TRACKING_PERCENTILE)
            if distance > MAX_TRACKING_DISTANCE_PIXELS:
                motion = track_sketch_ink(previous_ink_bool, ink, IDENTITY_WARP)
                if motion is not None:
                    previous_ink = cv2.warpAffine(previous_ink, motion, ink.shape[::-1], flags=cv2.INTER_NEAREST)
                    previous_dark = cv2.warpAffine(previous_dark, motion, ink.shape[::-1], flags=cv2.INTER_LINEAR,
                                                   borderValue=0)
            delta = np.abs(masks.darkness.astype(np.int16) - previous_dark.astype(np.int16)) >= DRAWING_DARKNESS_DELTA
            added = (delta & (masks.darkness >= DRAWING_MIN_DARKNESS)
                     & (cv2.dilate(previous_ink, DRAWING_REACH_KERNEL) == 0) & ~ignored)
            removed = (delta & (previous_dark >= DRAWING_MIN_DARKNESS)
                       & (cv2.dilate(ink.astype(np.uint8), DRAWING_REACH_KERNEL) == 0) & ~ignored)
            activity_detected = np.count_nonzero(added) + np.count_nonzero(removed) >= DRAWING_CHANGE_PIXELS

        with self._condition:
            if activity_detected:
                self._last_activity_at = self._clock()
                self._review_after_pause = True

            # Queue the pause-review event as soon as a quiet frame arrives too; _wait_for_turn covers no-frame pauses.
            if self._review_after_pause and not self._is_drawing_now():
                self._review_after_pause = False
                self._add_event(PAUSE_REVIEW_EVENT)

            self._activity_ink = ink
            self._activity_darkness = masks.darkness
            self._record_canvas(gray, normalized)
            self._tracking_ink = ink
            self._paper_ink = masks.paper_ink
            self._tracking_version = self._newest_version

            # Capture placement before another preview can replace this caller's frame.
            if draw:
                return draw_guide_overlay(self.list_suggestions(), self._width, self._height)

        return None

    def observe(self, canvas: PaperCanvas) -> None:
        """
        Track continuous stroke-darkness changes for drawing-pause detection and update cached tracking masks.
        """
        self._observe_canvas(canvas)

    def draw_overlay(self, canvas: PaperCanvas | None = None) -> np.ndarray | None:
        """
        Render suggestions for the supplied frame, keeping expensive preparation outside the control lock.

        Args:
            canvas (PaperCanvas | None, optional): Frame to pair with the overlay, or the newest frame. Defaults to None.

        Returns:
            np.ndarray | None: RGBA suggestions aligned to the requested frame, or None when none are visible.
        """
        if canvas is None:
            return super().draw_overlay()

        return self._observe_canvas(canvas, draw=True)

    def _is_turn_due(self, now: float) -> bool:
        """
        Tell whether a Codex turn is due, holding explicit requests during drawing and waking once a drawing pause settles.
        """
        if self._paused or self._stopped or self._newest is None:
            return False

        # Keep the request queued while drawing, so an observation cannot consume it before the pause.
        if self._fresh_concept_requested and self._is_drawing_now():
            return False

        # Trigger the post-drawing review once the quiet period elapses even if no new camera frame arrived.
        if self._review_after_pause and not self._is_drawing_now():
            return True

        # Retry an unfulfilled explicit request once min_turn_seconds elapses after drawing pauses.
        if self._fresh_concept_requested and self._fresh_attempts_left > 0 and not self._is_drawing_now():
            if self._last_turn_at is None or now - self._last_turn_at >= self._min_turn_seconds:
                return True

        return super()._is_turn_due(now)

    def _wait_for_turn(self) -> tuple[np.ndarray, list[str], list[GuideSuggestion], str] | None:
        """
        Wait for a turn as OnlineGuide does, flushing any due pause review and noting page actions counted when it starts.
        """
        with self._condition:
            while not self._closed and not self._is_turn_due(self._clock()):
                self._condition.wait(WAIT_STEP_SECONDS)
            if self._closed:
                return None

            if self._review_after_pause and not self._is_drawing_now():
                self._review_after_pause = False
                self._events.append(PAUSE_REVIEW_EVENT)

            turn = super()._wait_for_turn()
            self._turn_revision = self._request_revision

            # A page action that came just as the last reply arrived cancelled its session, so this turn needs a new one.
            if self._process is not None and getattr(self._process, "is_cancelled", False):
                self._process.close()
                self._process = None
            return turn

    def _ask(self, image: np.ndarray, text: str) -> dict[str, object]:
        """
        Send one turn unless a page action made it obsolete, and mark an obsolete turn as cancelled.
        """
        # Intentional cancellation is a page action, not a failed model turn or a reason to display stale output.
        result: dict[str, object] = {"result": "", "generated_images": {}}
        if self._turn_revision == self._request_revision:
            try:
                result = super()._ask(image, text)
            except GuideError:
                # A turn that a page action made obsolete while it ran fails as cancelled, never as a failed turn.
                if self._turn_revision == self._request_revision:
                    raise

        if self._turn_revision != self._request_revision:
            with self._condition:
                if self._process is not None:
                    self._process.close()
                    self._process = None
            result["cancelled"] = True
        return result

    def _describe_suggestion_place(self, suggestion: GuideSuggestion) -> str:
        """
        Describe where one suggestion sits now, naming temporarily hidden tracking instead of outside the canvas.
        """
        if not suggestion.shapes and suggestion.raster is None and self._placement_visible.get(suggestion.turn) is False:
            return "temporarily hidden while tracking"

        return super()._describe_suggestion_place(suggestion)

    def _describe_turn(self, events: Sequence[str], suggestions: Sequence[GuideSuggestion], guidance: str,
                       carried_notes: Sequence[str]) -> str:
        """
        Write the turn's text as OnlineGuide does, choosing and naming its phase.
        """
        text = super()._describe_turn(events, suggestions, guidance, carried_notes)
        requested = self._fresh_concept_requested or any(event in REQUEST_EVENTS for event in events)

        # Give a useful preview first, then refine it once, retaining existing work during the long image turn.
        with self._condition:
            has_preview = any(suggestion.image is None and (suggestion.shapes or suggestion.raster is not None)
                              for suggestion in self._suggestions.values())
            if self._is_drawing_now():
                self._reply_phase = CodexPhase.OBSERVE
            elif requested or not suggestions:
                self._reply_phase = CodexPhase.QUICK
            elif self._refinement_pending and has_preview:
                self._reply_phase = CodexPhase.REFINE
            else:
                self._reply_phase = CodexPhase.OBSERVE
            phase = self._reply_phase
            self._turn_requested = requested and phase == CodexPhase.QUICK

        # Repeat an unfulfilled request after a wait or refusal, even after its original page event was sent.
        request = ("\nPending person request: Show a NEW complete concept for the current sketch and Guidance."
                   if self._turn_requested else "")
        return f"{text}{request}{PHASE_LINE}{phase}\nFollow this phase's tool and reply rules."

    def describe(self) -> GuideStatus:
        """
        Report the guide's state with its single-concept capacity, estimating a running turn from earlier same-phase turns.
        """
        # Estimate each stage from that stage's timings, so quick observations do not promise a short image turn.
        with self._condition:
            status = replace(super().describe(), max_suggestions=1)
            durations = [turn["latency_seconds"] for turn in self._log["turns"] if turn.get("phase") == self._reply_phase
                         and not turn.get("cancelled") and (self._reply_phase != CodexPhase.REFINE or turn.get("images"))][-10:]
            if status.thinking_seconds is not None:
                return replace(status, typical_turn_seconds=statistics.median(durations) if durations else None)

            return status

    def _make_reference_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map a frame's drawing ink, leaving out page edges, for tracking.
        """
        return find_drawing_ink(flatten_shading(gray))

    def _make_tracking_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map the newest frame's drawing ink while keeping small existing parts, matching observe() and _place().
        """
        return find_drawing_ink(flatten_shading(gray), include_small_parts=True)

    def _track_reference(self, reference: np.ndarray, current: np.ndarray,
                         previous: np.ndarray | None) -> np.ndarray | None:
        """
        Find a verified warp between two frames' drawing ink, or None.
        """
        return track_sketch_ink(reference, current, previous)

    def _place(self, suggestion: GuideSuggestion) -> GuideSuggestion:
        """
        Place a suggestion on the newest frame only while its placement is verified, as an alpha mask kept off the strokes.
        """
        # Validate against the exact frame being rendered, including when a long generation finishes after a move.
        reference = self._reference_maps.get(suggestion.turn)
        if reference is None or self._newest is None:
            return super()._place(suggestion)

        if self._tracking_version != self._newest_version or self._tracking_ink is None:
            normalized = (self._newest_flattened[1]
                          if self._newest_flattened is not None and self._newest_flattened[0] == self._newest_version
                          else flatten_shading(self._newest))
            masks = extract_ink_masks(normalized)
            self._tracking_ink = find_drawing_ink(normalized, include_small_parts=True, source_ink=masks.source_ink)
            self._paper_ink = masks.paper_ink
            self._tracking_version = self._newest_version
        warp = self._warps.get(suggestion.turn)
        distance = measure_tracking_distance(reference, self._tracking_ink, warp) if warp is not None else float("inf")
        retained_distance = float("inf")

        # Check a known pose through partial line loss before searching for a different one.
        if distance > MAX_TRACKING_DISTANCE_PIXELS and suggestion.turn in self._verified_warps:
            previous = self._verified_warps[suggestion.turn]
            retained_distance = measure_tracking_distance(reference, self._tracking_ink, previous,
                                                           RETAINED_TRACKING_PERCENTILE)
            if retained_distance <= MAX_TRACKING_DISTANCE_PIXELS:
                warp = previous
                self._warps[suggestion.turn] = warp

        # A new pose must pass the full check on this frame, rather than waiting for the background tracker.
        if distance > MAX_TRACKING_DISTANCE_PIXELS and retained_distance > MAX_TRACKING_DISTANCE_PIXELS:
            warp = track_sketch_ink(reference, self._tracking_ink, warp)
            if warp is not None:
                self._warps[suggestion.turn] = warp
            distance = measure_tracking_distance(reference, self._tracking_ink, warp) if warp is not None else float("inf")
        visible = min(distance, retained_distance) <= MAX_TRACKING_DISTANCE_PIXELS
        if distance <= MAX_TRACKING_DISTANCE_PIXELS:
            assert warp is not None, "A verified placement has a warp."
            self._verified_warps[suggestion.turn] = warp.copy()

        # Record visibility transitions and hide a lost placement until the background tracker recovers it.
        if self._placement_visible.get(suggestion.turn) != visible:
            self._placement_visible[suggestion.turn] = visible
            self._log["tracking"].append({
                "source_turn": suggestion.turn,
                "seconds": round(self._seconds(), 2),
                "frame_version": self._newest_version,
                "visible": visible,
                "distance_p90_pixels": round(distance, 3) if np.isfinite(distance) else None,
                "retained_distance_pixels": round(retained_distance, 3) if np.isfinite(retained_distance) else None,
                "warp": warp.tolist() if warp is not None else None,
            })
        if not visible:
            return replace(suggestion, shapes=(), raster=None)

        placed = super()._place(suggestion)
        if placed.shapes and placed.image is None:
            alpha = np.zeros((self._height, self._width), np.uint8)
            cv2.polylines(alpha, [np.array(shape.polyline, np.int32) for shape in placed.shapes], False, 180, 1, cv2.LINE_AA)
        elif placed.raster is not None:
            alpha = placed.raster.copy()
        else:
            return placed

        # The physical sketch remains visible when the person traces a proposed part during image generation.
        alpha[self._paper_ink] = 0
        return replace(placed, shapes=(), raster=alpha)

    def _end_suggestion(self, suggestion_id: str, reason: str, by: str) -> None:
        """
        Take a suggestion off the screen and drop Codex tracking metadata for turns no visible suggestion still uses.
        """
        super()._end_suggestion(suggestion_id, reason, by)
        used = {suggestion.turn for suggestion in self._suggestions.values()}
        for turn in [turn for turn in self._verified_warps if turn not in used]:
            self._verified_warps.pop(turn, None)
        for turn in [turn for turn in self._placement_visible if turn not in used]:
            self._placement_visible.pop(turn, None)

    def _apply_reply(self, reply: GuideReply, turn: int, reference_map: np.ndarray | None,
                     allow_early_removal: frozenset[str] = frozenset()) -> list[str]:
        """
        Apply a reply as one concept that replaces the previous one, and queue its pencil refinement.
        """
        # A page action can supersede a reply even between transport completion and acquiring this lock.
        if self._turn_revision != self._request_revision:
            self._refinement_pending = False
            self._refinement_attempts_left = 0
            return super()._apply_reply(replace(reply, show=(), remove=()), turn, None)

        # A response to an older snapshot cannot take the guide away while physical drawing is still developing.
        changed_during_turn = (self._thinking_since is not None and self._last_activity_at is not None
                               and self._last_activity_at > self._thinking_since)
        if (reply.show or reply.remove) and (self._is_drawing_now() or changed_during_turn
                                             or reply.sketching == GuideSketching.DRAWING):
            reason = ("The app kept the current concept while drawing changed. Review it after the person pauses."
                      if self._suggestions else
                      "The app waited for the person to pause before showing a concept.")
            reply = replace(reply, show=(), remove=(), refused=(*reply.refused, reason))

        # Replace a coherent concept atomically, letting a valid refinement replace its own young preview directly.
        early_removals = allow_early_removal
        if self._turn_requested and self._reply_phase == CodexPhase.QUICK:
            early_removals = early_removals | frozenset(self._suggestions)
        if reply.show and reply.sketching != GuideSketching.DRAWING:
            removals = dict(reply.remove)
            refining_preview = self._reply_phase == CodexPhase.REFINE and reply.show[0].raster is not None
            refined_previews = {suggestion_id for suggestion_id, suggestion in self._suggestions.items()
                                if refining_preview and suggestion.raster is None}
            protected = any(self._seconds() - suggestion.shown_at < MIN_SHOWN_SECONDS
                            and removals.get(suggestion.id) != "followed"
                            and suggestion.id not in refined_previews
                            and suggestion.id not in early_removals
                            for suggestion in self._suggestions.values())
            if protected:
                reply = replace(reply, show=(), refused=(*reply.refused, "The app kept the young completion. Try it first."))
            else:
                early_removals = early_removals | frozenset(refined_previews)
                for suggestion_id in self._suggestions:
                    removals.setdefault(suggestion_id, "outdated")
                reply = replace(reply, show=reply.show[:1], remove=tuple(removals.items()))
        elif reply.show or reply.refused:
            reply = replace(reply, remove=tuple(removal for removal in reply.remove if removal[1] != "outdated"))
        held = super()._apply_reply(reply, turn, reference_map, allow_early_removal=early_removals)
        accepted = [suggestion for suggestion in self._suggestions.values() if suggestion.turn == turn]

        # A click is fulfilled only when its fresh concept lands; bound automatic retries after empty or refused replies.
        if self._turn_requested:
            if accepted:
                self._fresh_concept_requested = False
                self._fresh_attempts_left = 0
            elif self._fresh_attempts_left > 0:
                self._fresh_attempts_left -= 1

        # Queue bounded pencil refinement after a quick concept lands, stopping after MAX_REFINEMENT_ATTEMPTS refusals.
        if accepted and accepted[0].raster is None:
            self._refinement_pending = True
            self._refinement_attempts_left = MAX_REFINEMENT_ATTEMPTS
            self._events.append("Refine the visible quick concept as a pencil image at a pause.")
        elif any(suggestion.raster is not None for suggestion in accepted):
            self._refinement_pending = False
            self._refinement_attempts_left = 0
        elif self._reply_phase == CodexPhase.REFINE and reply.sketching != GuideSketching.DRAWING:
            if not held:
                self._refinement_pending = False
                self._refinement_attempts_left = 0
            else:
                self._refinement_attempts_left = max(0, self._refinement_attempts_left - 1)
                if self._refinement_attempts_left == 0:
                    self._refinement_pending = False
        return held

    def _extend_turn_log(self, entry: dict[str, object], result: dict[str, object]) -> None:
        """
        Log the turn's phase, its images and CLI session, and whether a page action cancelled it.
        """
        entry["phase"] = str(self._reply_phase)
        entry["requested"] = self._turn_requested
        if "artifacts" in result:
            entry.update(images=result["artifacts"], cli_session=result.get("session_id"))
            self._log["cli_version"] = result.get("cli_version")
        if result.get("cancelled"):
            entry["cancelled"] = True

    def _read_reply(self, result: dict[str, Any], gray: np.ndarray, number: int) -> GuideReply:
        """
        Save the turn's generated images, then read the reply, registering each image it shows onto the paper.
        """
        # Retain every generated image before parsing, including unused or refused images and images from failed turns.
        generated = result.get("generated_images", {})
        left, top, right, bottom = result.get("reference_box", [0, 0, self._width, self._height])
        artifacts, registered = [], {}
        result["artifacts"] = artifacts
        for index, (reference, payload) in enumerate(generated.items(), 1):
            image_name = f"guide/generated-{number:04d}-{index:02d}.png"
            artifact = {"image": image_name, "reference_box": [left, top, right, bottom]}
            artifacts.append(artifact)
            registered[reference] = (payload, artifact)
            if self._folder is not None:
                save_guide_bytes(self._folder / image_name, payload)

        # Keep native evidence, but never display an obsolete refinement after Suggest, Guidance, Reset, or dismissal.
        if result.get("cancelled") or self._turn_revision != self._request_revision:
            result["cancelled"] = True
            return GuideReply(sketching=self._sketching or GuideSketching.PAUSING,
                              note="The app cancelled an obsolete reply for the latest page action.", remove=(), show=())

        if result.get("failure"):
            raise GuideReplyError(str(result["failure"]))

        # Register in the edit target's coordinates, then map only the new strokes back to their full-paper position.
        reference_canvas = gray[top:bottom, left:right]
        used = set()

        def resolve_image(reference: str) -> str:
            """
            Return the generated image a reply's reference names.
            """
            # Bind a single native artifact even when the image tool did not tell the model its saved filename.
            if reference == "generated":
                if len(registered) != 1:
                    raise GuideReplyError("image='generated' needs exactly one image generated in this turn.")

                return next(iter(registered))

            if reference not in registered:
                raise GuideReplyError("image must name an image generated in this turn, using its actual saved path.")

            return reference

        def read_image(reference: str) -> np.ndarray:
            """
            Register a generated image onto the paper and return its new strokes as a canvas-sized alpha mask.
            """
            # Resolve only a new artifact registered by this turn's transport, never a path supplied without evidence.
            reference = resolve_image(reference)
            if reference in used:
                raise GuideReplyError("Each suggestion needs its own generated image.")

            used.add(reference)
            payload, artifact = registered[reference]
            try:
                strokes, details = make_image_strokes(payload, reference_canvas)
            except GuideReplyError as error:
                artifact["refused"] = str(error)
                raise

            full_strokes = np.zeros_like(gray)
            full_strokes[top:bottom, left:right] = strokes
            artifact.update(details, reference_box=[left, top, right, bottom],
                            reference_size=[right - left, bottom - top], canvas_size=[self._width, self._height])
            if self._folder is not None:
                alpha_name = artifact["image"].replace("generated-", "strokes-")
                save_guide_bytes(self._folder / alpha_name, cv2.imencode(".png", full_strokes)[1].tobytes())
                artifact["strokes"] = alpha_name
            return full_strokes

        reply = parse_guide_reply(str(result.get("result", "")), self._width, self._height, read_image)
        shown = tuple(replace(suggestion, image=registered[resolve_image(suggestion.image)][1]["image"])
                      if suggestion.image is not None else suggestion for suggestion in reply.show)
        return replace(reply, show=shown)

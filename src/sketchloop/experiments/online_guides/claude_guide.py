"""
Experimental guide in which a Claude Code session watches the paper and decides alone when and what to suggest.
"""

import json
import shutil
import subprocess
import tempfile
import threading
import time

from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import IO, Final

from sketchloop.experiments.online_guides.loop import (OnlineGuide, ProcessFactory, make_stroke_map, split_command,
                                                       track_drawing)
from sketchloop.experiments.online_guides.svg import (GuideError, GuideReply, GuideReplyError, GuideShape, GuideSketching,
                                                      GuideSuggestion, describe_place, draw_guide_overlay,
                                                      find_suggestion_at, parse_guide_reply, warp_shapes)
from sketchloop.guide import GuideModel


__all__ = [
    "CLAUDE_BUNDLED_COMMANDS",
    "CLAUDE_COMMAND",
    "CLAUDE_MODEL",
    "CLAUDE_MODELS",
    "CLAUDE_WARNING",
    "ClaudeGuide",
    "ClaudeProcess",
    "GUIDE_PROMPT",
    "GUIDE_PROMPT_VERSION",
    "GuideError",
    "GuideReply",
    "GuideReplyError",
    "GuideShape",
    "GuideSketching",
    "GuideSuggestion",
    "ProcessFactory",
    "describe_place",
    "draw_guide_overlay",
    "find_claude_command",
    "find_suggestion_at",
    "make_stroke_map",
    "parse_guide_reply",
    "split_command",
    "track_drawing",
    "warp_shapes",
]

CLAUDE_WARNING: Final = "Caution: Claude guides AI drawings. Each frame is sent to Anthropic."
CLAUDE_COMMAND: Final = "claude"  # Claude Code's command on the PATH
CLAUDE_BUNDLED_COMMANDS: Final = ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"  # Under home
CLAUDE_MODEL: Final = "opus"  # Model alias used unless debug.guide_model names another
CLAUDE_MODELS: Final = (
    GuideModel(name="opus", label="Opus", note="Best suggestions in our trial."),
    GuideModel(name="sonnet", label="Sonnet", note="Faster in our trial, with less precise strokes."),
    GuideModel(name="haiku", label="Haiku", note="Sparser suggestions in our trial."),
    GuideModel(name="fable", label="Fable"),
)
EXIT_WAIT_SECONDS: Final = 5.0  # Longest wait for an ended process to report its exit code
GUIDE_PROMPT_VERSION: Final = "claude-guide-v2"
GUIDE_PROMPT: Final = """You are a product design coach. A person with little drawing experience sketches a product on
paper under a camera, and you guide them, turn by turn, toward a sketch a product designer would be proud of.

Each message brings the current view of the paper, flattened to a rectangle with its lighting evened out, usually with
a faint blue grid labeled in pixels every 50 px, and what happened on the page since your last turn. Thin gray lines
are pencil strokes. A hand or pen may show over the paper as a large dark shape.

What a good suggestion is:
- A next step the person could not easily think of alone, that raises the sketch toward a product-level design: a
  well-proportioned part, a considered form, a real detail, or a drawing technique such as a construction line,
  a perspective guide, a contour or section line, or a line weight that gives the form volume.
- Drawn the way a skilled designer sketches it in pencil, not as a single bare line: give a part its thickness with
  two edges, round its corners and joints, follow the drawing's perspective and scale, and use curves. Most suggestions
  need 3 to 12 strokes.
- Fitting the person's own design and their prompts. Guide their design; never replace it or redraw what exists, and
  never suggest a whole object.
- Strokes only: the person sees no words, so the drawing itself must show the idea. Give each suggestion a short
  label, such as "curved armrest", which only you and the log see.

How to behave:
- Judge from the strokes and any hand whether the person is drawing now, pausing, or away.
- While they draw, show nothing new. When they pause, suggest on your own. When they press Suggest, suggest at once.
- Keep at most {max_suggestions} suggestions on screen, and leave each one up long enough to be tried.
- The app keeps every suggestion attached to the drawing when the paper or camera moves, and tells you where each one
  is now. Never remove or redraw a suggestion because the view moved.
- Remove a suggestion once the person drew it (followed), once they kept drawing elsewhere for a while without it
  (ignored), or once their drawing changed so it no longer fits (outdated). A right click by the person also hides one,
  which a page event tells you.
- Place every stroke exactly in the image's pixel coordinates, attached to the drawing where it belongs. Measure with
  the grid labels.

Reply with one JSON object and nothing else:
{{"sketching": "drawing" | "pausing" | "away",
 "note": "<one short sentence for the log about what you saw>",
 "remove": [{{"id": "<id>", "reason": "followed" | "ignored" | "outdated"}}],
 "show": [{{"id": "<new id such as s1>", "label": "<label>",
           "shapes": [{{"path": "<SVG path data, such as M 10 20 C 30 5 50 5 70 20>"}}
                      | {{"polyline": [[x, y], ...]}} | {{"ellipse": [cx, cy, rx, ry]}}]}}]}}
Paths take the commands M, L, H, V, C, S, Q, T, A, and Z, in absolute or relative form.
Leave "remove" and "show" empty to wait."""


def find_claude_command(configured: str | None) -> str | None:
    """
    Find the configured command, or else claude on the PATH or the newest one bundled with the VS Code extension.
    """
    if configured:
        return shutil.which(configured)

    bundled = list(Path.home().glob(CLAUDE_BUNDLED_COMMANDS))
    return shutil.which(CLAUDE_COMMAND) or (str(max(bundled, key=lambda path: path.stat().st_mtime)) if bundled else None)


class ClaudeProcess:
    """
    One headless Claude Code process that takes turns as streamed JSON, in an empty folder with no tools.
    """
    def __init__(self, command: Sequence[str], model: str, system_prompt: str, error_log: Path | None) -> None:
        """
        Start the process.

        Args:
            command (Sequence[str]): The claude command and any arguments before the session's options.
            model (str): Model name or alias the CLI accepts, such as opus.
            system_prompt (str): The guide's instructions, which replace Claude Code's own.
            error_log (Path | None): File that keeps the process's error output, or None to drop it.
        """
        self._folder = tempfile.mkdtemp(prefix="sketchloop-guide-")
        arguments = [*command, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                     "--model", model, "--tools", "", "--system-prompt", system_prompt, "--setting-sources", "",
                     "--strict-mcp-config"]
        self._error_file: IO[bytes] | None = None
        if error_log is not None:
            error_log.parent.mkdir(parents=True, exist_ok=True)
            self._error_file = error_log.open("ab")
        try:
            self._process = subprocess.Popen(arguments, cwd=self._folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self._error_file or subprocess.DEVNULL, text=True, bufsize=1)
        except OSError as error:
            self.close()
            raise GuideError(f"The claude command could not start: {error.strerror or error}.") from None

    def _wait_for_exit(self) -> bool:
        """
        Give an ending process a moment to report its exit code, and say whether it has ended.
        """
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=EXIT_WAIT_SECONDS)
        return self._process.poll() is not None

    def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
        """
        Send one user message and wait for the turn's result, stopping the process when it takes too long.

        Args:
            content (list[dict[str, object]]): The message's content blocks, images and text.
            timeout_seconds (float): Longest wait for the result.

        Returns:
            dict[str, object]: The CLI's result event, with the reply text, timings, and usage.
        """
        # Send the message, then read events until the turn's result, with a timer that ends a hung process.
        message = {"type": "user", "message": {"role": "user", "content": content}}
        watchdog = threading.Timer(timeout_seconds, self._process.kill)
        watchdog.start()
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None, "The CLI was started with pipes."
        try:
            stdin.write(json.dumps(message) + "\n")
            stdin.flush()
            for line in stdout:
                event = json.loads(line) if line.strip().startswith("{") else {}
                if event.get("type") == "result":
                    if event.get("is_error"):
                        raise GuideError(f"Claude answered with an error: {str(event.get('result', ''))[:200]}")

                    return event
        except (OSError, ValueError) as error:
            # A process that already ended breaks the pipe, as on Windows, and its exit code below says more than the error.
            if not isinstance(error, OSError) or not self._wait_for_exit():
                raise GuideError(f"The claude process failed: {error}.") from None
        finally:
            watchdog.cancel()

        # The output closes as the process exits, so give it a moment to report its exit code.
        self._wait_for_exit()
        raise GuideError(f"The claude process ended with exit code {self._process.poll()}. Check that Claude Code is logged in.")

    def kill(self) -> None:
        """
        End the process at once, which ends a turn waiting for its reply.
        """
        if self._process.poll() is None:
            self._process.kill()

    def close(self) -> None:
        """
        Stop the process and delete its empty folder.
        """
        process = getattr(self, "_process", None)
        if process is not None:
            # Close the input even after the process ended, since its unsent text would otherwise fail when collected.
            with suppress(OSError):
                process.stdin.close()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)
            if process.poll() is None:
                process.kill()
        if self._error_file is not None:
            self._error_file.close()
        shutil.rmtree(self._folder, ignore_errors=True)


class ClaudeGuide(OnlineGuide):
    """
    Runs one drawing's turns with Claude Code using the shared OnlineGuide loop and tracker.
    """
    key = "claude"
    warning = CLAUDE_WARNING
    name = "Claude"
    default_model = CLAUDE_MODEL
    prompt_template = GUIDE_PROMPT
    prompt_version = GUIDE_PROMPT_VERSION

    def __init__(self, command: Sequence[str], *, model: str, initial_prompt: str, canvas_size: tuple[int, int],
                 folder: Path | None, idle_seconds: float = 15.0, min_turn_seconds: float = 2.0, max_suggestions: int = 3,
                 grid: bool = True, turns_per_session: int = 80, clock: Callable[[], float] = time.monotonic,
                 start_process: ProcessFactory = ClaudeProcess) -> None:
        """
        Set up the guide with ClaudeProcess as its default CLI transport.
        """
        super().__init__(command, model=model, initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,
                         idle_seconds=idle_seconds, min_turn_seconds=min_turn_seconds, max_suggestions=max_suggestions,
                         grid=grid, turns_per_session=turns_per_session, clock=clock, start_process=start_process)

    @classmethod
    def _find_command(cls, configured: str | None) -> str | None:
        """
        Find the Claude CLI executable, or None when it is not installed.
        """
        return find_claude_command(configured)

    @classmethod
    def list_models(cls) -> tuple[GuideModel, ...]:
        """
        Return the aliases Claude Code accepts, which always mean the newest model of each kind.
        """
        return CLAUDE_MODELS

    def _extend_turn_log(self, entry: dict[str, object], result: dict[str, object]) -> None:
        """
        Add Claude CLI latency and cost fields to a turn's log entry, with the lock held.
        """
        entry["api_milliseconds"] = result.get("duration_api_ms")
        entry["session_cost_usd"] = result.get("total_cost_usd")

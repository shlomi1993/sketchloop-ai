"""
Shared background turn loop, drawing tracking, and session lifecycle for provider-specific online guides.
"""

import base64
import cv2
import math
import numpy as np
import os
import shlex
import statistics
import threading
import time

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Final, Protocol

from sketchloop.experiments.online_guides.svg import (SUGGESTION_COLORS, GuideError, GuideReply, GuideReplyError,
                                                      GuideSketching, GuideSuggestion, Warp, add_coordinate_grid,
                                                      describe_place, draw_guide_overlay, find_suggestion_at,
                                                      parse_guide_reply, warp_region, warp_shapes)
from sketchloop.experiments.stores import write_json_atomic
from sketchloop.follow import find_occluders, make_darkness_map
from sketchloop.guide import Guide, GuideFactory, GuideStatus
from sketchloop.preprocessing import PaperCanvas, decode_grayscale, flatten_shading
from sketchloop.settings import DebugSettings


COMPARE_SIZE: Final = (128, 90)  # Size frames are shrunk to before telling whether the view changed since the last turn
CHANGE_LEVELS: Final = 12  # Gray levels a shrunk pixel must change by to count as changed
CHANGE_PIXELS: Final = 20  # Changed shrunk pixels that make a frame worth a turn
TURN_TIMEOUT_SECONDS: Final = 120.0  # Longest wait for one reply before the process is stopped
FAILURES_BEFORE_STOP: Final = 3  # Failed turns in a row after which the guide stops
CARRIED_NOTES: Final = 8  # Latest notes a new session is told, so it continues the drawing
PAUSE_CHECK_SECONDS: Final = 3.0  # After a turn that saw drawing, the next one comes this soon even without a change
MIN_SHOWN_SECONDS: Final = 10.0  # A suggestion stays at least this long unless drawn or hidden by the person
WAIT_STEP_SECONDS: Final = 0.25  # How often the guide checks whether a turn is due
TRACK_INTERVAL_SECONDS: Final = 0.4  # How often the drawing is tracked in the newest frame
TRACK_SCALES: Final = tuple(float(scale) for scale in np.geomspace(0.6, 1.7, 31))  # Zooms tried when the drawing is lost
TRACK_BLUR_SIGMA: Final = 3.0  # Blur of the stroke maps, which widens the reach of the alignment
TRACK_DARKNESS_CEILING: Final = 40.0  # Darkness at which a stroke map is full
TRACK_MIN_CORRELATION: Final = 0.6  # Weaker alignments are ignored, keeping the last good one
TRACK_ITERATIONS: Final = 60
REMOVAL_REASONS: Final = ("followed", "ignored", "outdated")
STOPPED_PROBLEM: Final = "{name} stopped after failing {count} turns in a row: {error}"

# Page events the guide is told in its next turn, which a subclass may also react to.
SUGGEST_EVENT: Final = "The person pressed Suggest."
GUIDANCE_EVENT: Final = "The person edited the Guidance prompt."
RESET_EVENT: Final = "The person pressed Reset Suggestions, which cleared every suggestion."


def make_stroke_map(gray: np.ndarray) -> np.ndarray:
    """
    Map a canvas's pencil strokes from 0 to 1, blurred, with hands left out, which tracking aligns.
    """
    darkness = make_darkness_map(gray)
    darkness[find_occluders(gray)] = 0
    strokes = np.clip(darkness, 0, TRACK_DARKNESS_CEILING) / TRACK_DARKNESS_CEILING
    return cv2.GaussianBlur(strokes.astype(np.float32), (0, 0), TRACK_BLUR_SIGMA)


def refine_warp(reference: np.ndarray, current: np.ndarray, start: Warp) -> tuple[Warp | None, float]:
    """
    Refine an affine warp from the reference strokes to the current ones with ECC, or return None and 0 when it fails.
    """
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, TRACK_ITERATIONS, 1e-5)
    try:
        correlation, warp = cv2.findTransformECC(reference, current, start.astype(np.float32).copy(), cv2.MOTION_AFFINE,
                                                 criteria, None, 5)  # pyright: ignore[reportCallIssue, reportArgumentType]
    except cv2.error:
        return None, 0.0

    return (warp, float(correlation)) if math.isfinite(correlation) and np.isfinite(warp).all() else (None, 0.0)


def search_warp(reference: np.ndarray, current: np.ndarray) -> Warp:
    """
    Find the zoom and shift that best match the reference strokes to the current ones, by phase correlation at half size.
    """
    small_reference, small_current = (cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                                      for image in (reference, current))
    height, width = small_reference.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    best = (-1.0, 1.0, 0.0, 0.0)
    for scale in TRACK_SCALES:
        scaled = cv2.warpAffine(small_reference, np.array([[scale, 0, 0], [0, scale, 0]], dtype=np.float32), (width, height))
        (shift_x, shift_y), response = cv2.phaseCorrelate(scaled, small_current, window)
        if response > best[0]:
            best = (response, scale, shift_x, shift_y)
    _, scale, shift_x, shift_y = best
    return np.array([[scale, 0, 2 * shift_x], [0, scale, 2 * shift_y]], dtype=np.float32)


def track_drawing(reference: np.ndarray, current: np.ndarray, previous: Warp | None) -> Warp | None:
    """
    Find the affine warp that maps the reference frame's drawing onto the current frame's, or None when it is lost.

    Args:
        reference (np.ndarray): Stroke map of the frame a suggestion was placed in.
        current (np.ndarray): Stroke map of the newest frame.
        previous (Warp | None): The last good warp, tried first, or None.

    Returns:
        Warp | None: The warp, or None when no alignment reaches TRACK_MIN_CORRELATION.
    """
    # Small moves refine the last warp, and a lost drawing is found again by searching zoom and shift.
    if previous is not None:
        warp, correlation = refine_warp(reference, current, previous)
        if warp is not None and correlation >= TRACK_MIN_CORRELATION:
            return warp

    warp, correlation = refine_warp(reference, current, search_warp(reference, current))
    return warp if warp is not None and correlation >= TRACK_MIN_CORRELATION else None


def shrink_frame(gray: np.ndarray) -> np.ndarray:
    """
    Shrink a flattened canvas for telling whether the view changed, which evens out sensor noise.
    """
    return cv2.resize(gray, COMPARE_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def has_view_changed(before: np.ndarray | None, after: np.ndarray) -> bool:
    """
    Tell whether a shrunk frame differs from the one sent last, by strokes or a hand.
    """
    return before is None or int(np.count_nonzero(np.abs(after - before) > CHANGE_LEVELS)) >= CHANGE_PIXELS


def split_command(text: str) -> list[str]:
    """
    Split a command line into its parts, keeping a Windows path's backslashes and dropping the quotes around a part.
    """
    if os.name != "nt":
        return shlex.split(text)

    return [part.strip('"') for part in shlex.split(text, posix=False)]


class GuideProcess(Protocol):
    """
    One CLI session that takes the guide's turns, as ClaudeProcess and CodexProcess do.
    """
    def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
        """
        Send one turn's images and text, and return the turn's result with the reply text under "result".
        """
        ...

    def kill(self) -> None:
        """
        End a running turn at once.
        """
        ...

    def close(self) -> None:
        """
        End the session and delete what it kept.
        """
        ...


# Starts a session from the command, the model, the system prompt, and the error log file, or None for no log.
ProcessFactory = Callable[[Sequence[str], str, str, Path | None], GuideProcess]


class OnlineGuide(Guide):
    """
    Neutral base loop for online guides: sends the newest canvas on its own thread, tracks the drawing on a second thread,
    applies replies under a condition lock, and flushes guide.json on close.
    """
    prompt_template: ClassVar[str]  # Instructions shared with the turn transport
    prompt_version: ClassVar[str]  # Recorded instruction template identity
    timeout_seconds: ClassVar[float] = TURN_TIMEOUT_SECONDS  # Longest wait for a turn
    plain_reference: ClassVar[bool] = False  # Include an ungridded paper image for image-generation transports

    def __init__(self, command: Sequence[str], *, model: str, initial_prompt: str, canvas_size: tuple[int, int],
                 folder: Path | None, idle_seconds: float = 15.0, min_turn_seconds: float = 2.0, max_suggestions: int = 3,
                 grid: bool = True, turns_per_session: int = 80, clock: Callable[[], float] = time.monotonic,
                 start_process: ProcessFactory) -> None:
        """
        Set up the guide without starting a CLI session, which the first turn does.

        Args:
            command (Sequence[str]): The CLI command and any arguments before the session's options.
            model (str): Model name or alias the CLI accepts.
            initial_prompt (str): The drawing's Initial prompt.
            canvas_size (tuple[int, int]): Canvas width and height in pixels.
            folder (Path | None): Drawing folder the guide's log and sent frames go to, or None to keep none.
            idle_seconds (float, optional): Quiet seconds after which an unchanged view is sent again. Defaults to 15.0.
            min_turn_seconds (float, optional): Fewest seconds between turns, except after a page event. Defaults to 2.0.
            max_suggestions (int, optional): Most suggestions on screen at once. Defaults to 3.
            grid (bool, optional): Draw the labeled coordinate grid on the frames sent. Defaults to True.
            turns_per_session (int, optional): Turns after which a fresh session continues the drawing. Defaults to 80.
            clock (Callable[[], float], optional): Monotonic clock in seconds. Defaults to time.monotonic.
            start_process (ProcessFactory): Starts a provider session process.
        """
        self._command, self._model, self._initial_prompt = tuple(command), model, initial_prompt
        self._width, self._height = canvas_size
        self._folder = folder
        self._idle_seconds, self._min_turn_seconds = idle_seconds, min_turn_seconds
        self._max_suggestions, self._grid, self._turns_per_session = max_suggestions, grid, turns_per_session
        self._clock, self._start_process = clock, start_process
        self._prompt = self.prompt_template.format(max_suggestions=max_suggestions)
        self._condition = threading.Condition()
        self._started_at = clock()
        self._newest: np.ndarray | None = None  # Newest canvas in grayscale
        self._newest_version = 0  # Counts canvases observed, so tracking and turns see when a new one arrived
        self._newest_flattened: tuple[int, np.ndarray] | None = None  # Version and shading-flattened newest canvas
        self._newest_shrunk: tuple[int, np.ndarray] | None = None  # Version and shrunk flattened copy of the newest canvas
        self._sent: np.ndarray | None = None  # Shrunk flattened copy of the canvas sent last
        self._events: list[str] = []  # Wake-triggering page events since the last turn
        self._feedback: list[str] = []  # Non-waking app notes (held/refused reasons) delivered on the next due turn
        self._suggestions: dict[str, GuideSuggestion] = {}  # Suggestions on screen as placed, oldest first
        self._reference_maps: dict[int, np.ndarray] = {}  # Stroke map of each turn's frame that suggestions were placed in
        self._warps: dict[int, Warp] = {}  # Tracked warp from each such turn's frame to the newest frame
        self._guidance = ""  # Latest Guidance prompt
        self._paused = False
        self._closed = False
        self._stopped = False
        self._thinking_since: float | None = None
        self._last_turn_at: float | None = None
        self._turn_seconds: deque[float] = deque(maxlen=10)
        self._sketching: GuideSketching | None = None
        self._problem: str | None = None
        self._failures = 0
        self._notes: deque[str] = deque(maxlen=CARRIED_NOTES)
        self._process: GuideProcess | None = None
        self._session_turns = 0
        self._color_index = 0
        self._log: dict[str, Any] = {"prompt_version": self.prompt_version, "model": model,
                                     "command": Path(self._command[0]).name, "initial_prompt": initial_prompt,
                                     "grid": grid, "turns": [], "suggestions": {}}
        self._thread = threading.Thread(target=self._run, name=f"{self.name.lower()}-guide", daemon=True)
        self._tracker = threading.Thread(target=self._track, name=f"{self.name.lower()}-guide-tracking", daemon=True)

    @classmethod
    def _find_command(cls, configured: str | None) -> str | None:
        """
        Find the CLI executable the guide runs, or None when it is not installed.
        """
        raise NotImplementedError

    @classmethod
    def prepare(cls, settings: DebugSettings) -> GuideFactory:
        """
        Find the guide's command, and return what makes one guide per drawing with the configured model and pacing.

        Args:
            settings (DebugSettings): Debug settings with the guide's command, model, and pacing.

        Returns:
            GuideFactory: Makes a guide from a drawing's Initial prompt, canvas size, and folder.
        """
        # A configured command may carry arguments after the executable, which must be found now, not at the first turn.
        configured = split_command(settings.guide_command or "")
        executable = cls._find_command(configured[0] if configured else None)
        if executable is None:
            raise GuideError(f"The {cls.name} command was not found. Install its CLI or set debug.guide_command.")

        command, model = [executable, *configured[1:]], settings.guide_model or cls.default_model

        def make_guide(initial_prompt: str, canvas_size: tuple[int, int], folder: Path | None) -> Guide:
            """
            Make one drawing's guide with the configured command, model, and pacing.
            """
            return cls(command, model=model, initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,  # type: ignore[call-arg]
                       idle_seconds=settings.guide_idle_seconds, min_turn_seconds=settings.guide_min_turn_seconds,
                       max_suggestions=settings.guide_max_suggestions, grid=settings.guide_grid)

        return make_guide

    def _seconds(self) -> float:
        """
        Return the seconds since the guide started.
        """
        return self._clock() - self._started_at

    def start_thread(self) -> None:
        """
        Start taking turns and tracking the drawing, each on its own thread.
        """
        self._thread.start()
        self._tracker.start()

    def _record_canvas(self, gray: np.ndarray, flattened: np.ndarray | None = None) -> None:
        """
        Store the newest grayscale canvas and optional flattened copy with the lock held, waking waiters.
        """
        self._newest = gray
        self._newest_version += 1
        if flattened is not None:
            self._newest_flattened = (self._newest_version, flattened)
        self._condition.notify_all()

    def observe(self, canvas: PaperCanvas) -> None:
        """
        Keep the newest canvas, which tracking follows and the next turn sends when the view changed.
        """
        gray = canvas.pixels if canvas.pixels is not None else decode_grayscale(canvas.payload)
        with self._condition:
            self._record_canvas(gray)

    def _add_event(self, event: str, *, by_person: bool = False) -> None:
        """
        Queue an event for the next turn and wake the guide, by_person telling a page action from the app's own note.
        """
        with self._condition:
            self._events.append(event)
            self._condition.notify_all()

    def request_suggestion(self) -> None:
        """
        Ask the guide for a suggestion at once, as the person pressed Suggest.
        """
        self._add_event(SUGGEST_EVENT, by_person=True)

    def set_guidance(self, guidance: str) -> None:
        """
        Keep the edited Guidance prompt and tell the guide in the next turn.
        """
        with self._condition:
            self._guidance = guidance
        self._add_event(GUIDANCE_EVENT, by_person=True)

    def _place(self, suggestion: GuideSuggestion) -> GuideSuggestion:
        """
        Return the suggestion with its strokes moved onto the drawing in the newest frame, with the lock held.
        """
        warp = self._warps.get(suggestion.turn)
        raster = suggestion.raster
        if raster is not None and warp is not None:
            raster = cv2.warpAffine(raster, warp, (self._width, self._height), borderValue=0)
        return replace(suggestion, shapes=warp_shapes(suggestion.shapes, warp), raster=raster,
                       region=warp_region(suggestion.region, warp))

    def _end_suggestion(self, suggestion_id: str, reason: str, by: str) -> None:
        """
        Take a suggestion off the screen, log when, why, and by whom, and forget frames no suggestion uses, with the lock held.
        """
        self._suggestions.pop(suggestion_id, None)
        logged = self._log["suggestions"].get(suggestion_id)
        if logged is not None and logged.get("removed_at_seconds") is None:
            logged.update(removed_at_seconds=round(self._seconds(), 2), removed_reason=reason, removed_by=by)
        used = {suggestion.turn for suggestion in self._suggestions.values()}
        for turn in [turn for turn in self._reference_maps if turn not in used]:
            self._reference_maps.pop(turn)
            self._warps.pop(turn, None)

    def dismiss_at(self, x: int, y: int) -> str | None:
        """
        Hide the suggestion under a right click and tell the guide in the next turn.

        Args:
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.

        Returns:
            str | None: The hidden suggestion's ID, or None when the click hit none.
        """
        with self._condition:
            placed = [self._place(suggestion) for suggestion in self._suggestions.values()]
            hit = find_suggestion_at(placed, x, y, self._width, self._height)
            if hit is None:
                return None

            label = self._suggestions[hit].label
            self._end_suggestion(hit, "dismissed", "person")
        self._add_event(f"The person hid {hit} ({label}) with a right click.", by_person=True)
        return hit

    def reset(self) -> None:
        """
        Clear every suggestion, as the person pressed Reset Suggestions, and tell the guide in the next turn.
        """
        with self._condition:
            for suggestion_id in list(self._suggestions):
                self._end_suggestion(suggestion_id, "reset", "person")
        self._add_event(RESET_EVENT, by_person=True)

    def set_paused(self, paused: bool) -> None:
        """
        Stop or resume sending turns, keeping the suggestions on screen.
        """
        with self._condition:
            self._paused = paused
            self._condition.notify_all()

    def list_suggestions(self) -> tuple[GuideSuggestion, ...]:
        """
        Return the suggestions on screen, oldest first, with their strokes on the drawing in the newest frame.
        """
        with self._condition:
            return tuple(self._place(suggestion) for suggestion in self._suggestions.values())

    def draw_overlay(self, canvas: PaperCanvas | None = None) -> np.ndarray | None:
        """
        Return the RGBA overlay of the suggestions on screen, or None without one.
        """
        # Pair each frame with its placement before another caller can update the newest frame.
        with self._condition:
            if canvas is not None:
                self.observe(canvas)
            return draw_guide_overlay(self.list_suggestions(), self._width, self._height)

    def show_latest_turn(self) -> tuple[np.ndarray | None, int]:
        """
        Return the newest canvas as the guide sees it, flattened, in RGB with the suggestions on screen, and the turn count.
        """
        with self._condition:
            gray, turns = self._newest, len(self._log["turns"])
            flattened = (self._newest_flattened[1]
                         if self._newest_flattened is not None and self._newest_flattened[0] == self._newest_version
                         else None)
            overlay = self.draw_overlay() if gray is not None and turns else None
        if gray is None or not turns:
            return None, 0

        image = cv2.cvtColor(flattened if flattened is not None else flatten_shading(gray), cv2.COLOR_GRAY2RGB)
        if overlay is not None:
            alpha = overlay[:, :, 3:4].astype(np.float32) / 255
            image = np.rint(image * (1 - alpha) + overlay[:, :, :3] * alpha).astype(np.uint8)
        return image, turns

    def describe(self) -> GuideStatus:
        """
        Report the guide's state for the page.
        """
        with self._condition:
            thinking = self._clock() - self._thinking_since if self._thinking_since is not None else None
            typical = statistics.median(self._turn_seconds) if self._turn_seconds else None
            return GuideStatus(thinking_seconds=thinking, typical_turn_seconds=typical,
                               sketching=self._sketching == GuideSketching.DRAWING, shown=len(self._suggestions),
                               max_suggestions=self._max_suggestions, turns=len(self._log["turns"]), problem=self._problem,
                               stopped=self._stopped)

    def _shrink_newest(self) -> np.ndarray:
        """
        Return the newest canvas flattened and shrunk, made once per canvas, with the lock held.
        """
        assert self._newest is not None, "A turn is due only after a canvas arrived."
        if self._newest_shrunk is None or self._newest_shrunk[0] != self._newest_version:
            flattened = (self._newest_flattened[1]
                         if self._newest_flattened is not None and self._newest_flattened[0] == self._newest_version
                         else flatten_shading(self._newest))
            self._newest_shrunk = (self._newest_version, shrink_frame(flattened))
        return self._newest_shrunk[1]

    def _is_turn_due(self, now: float) -> bool:
        """
        Tell whether to send a turn now, with the lock held: after a page event, on a changed view, soon after a turn that
        saw drawing, or after a quiet while.
        """
        if self._paused or self._stopped or self._newest is None:
            return False

        if self._events or self._last_turn_at is None:
            return True

        since_last = now - self._last_turn_at
        if since_last < self._min_turn_seconds:
            return False

        # A turn that saw drawing is followed up soon, so a pause is noticed even when nothing changes after it.
        quiet_seconds = PAUSE_CHECK_SECONDS if self._sketching == GuideSketching.DRAWING else self._idle_seconds
        return since_last >= quiet_seconds or has_view_changed(self._sent, self._shrink_newest())

    def _wait_for_turn(self) -> tuple[np.ndarray, list[str], list[GuideSuggestion], str] | None:
        """
        Wait until a turn is due and take what it sends, or return None once the guide closes.
        """
        with self._condition:
            while not self._closed and not self._is_turn_due(self._clock()):
                self._condition.wait(WAIT_STEP_SECONDS)
            if self._closed:
                return None

            events = [*self._feedback, *self._events]
            self._feedback, self._events = [], []
            self._thinking_since = self._clock()
            placed = [self._place(suggestion) for suggestion in self._suggestions.values()]
            assert self._newest is not None, "A turn is due only after a canvas arrived."
            return self._newest, events, placed, self._guidance

    def _describe_suggestion_place(self, suggestion: GuideSuggestion) -> str:
        """
        Describe where one placed suggestion sits on the canvas for the next turn's text.
        """
        return describe_place(suggestion.shapes, suggestion.raster)

    def _describe_turn(self, events: Sequence[str], suggestions: Sequence[GuideSuggestion], guidance: str,
                       carried_notes: Sequence[str]) -> str:
        """
        Write the text of one turn's message, with where each suggestion is now.
        """
        seconds = self._seconds()
        since = "no turn yet" if self._last_turn_at is None else f"{seconds - (self._last_turn_at - self._started_at):.0f} s"
        on_screen = "; ".join(f"{suggestion.id} ({suggestion.label}) at "
                              f"{self._describe_suggestion_place(suggestion)}, shown "
                              f"{seconds - suggestion.shown_at:.0f} s ago" for suggestion in suggestions) or "none"
        lines = [f"Time: {seconds:.0f} s since the drawing started, {since} since your last turn.",
                 f"Canvas: {self._width} x {self._height} pixels.",
                 f"Initial prompt: {self._initial_prompt}", f"Guidance prompt: {guidance or 'none'}",
                 f"Suggestions on screen: {on_screen}", f"Page events: {' '.join(events) or 'none'}"]
        if carried_notes:
            lines.insert(0, "You guided this drawing in an earlier session. Your latest notes, oldest first: "
                         + " | ".join(carried_notes))
        return "\n".join(lines)

    def _is_turn_current(self) -> bool:
        """
        Permit the transport call unless a provider implements superseded-request detection.
        """
        return True

    def _ask(self, image: np.ndarray, text: str) -> dict[str, object]:
        """
        Send one turn, starting a session first, or a fresh one once this one took its share of turns.
        """
        # Check closure before and after constructing a process so close() never misses a session starting in parallel.
        with self._condition:
            if self._closed:
                raise GuideError(f"The {self.name} guide is closed.")

            if self._process is not None and self._session_turns >= self._turns_per_session:
                old_process = self._process
                self._process = None
            else:
                old_process = None
            process = self._process
        if old_process is not None:
            old_process.close()
        if process is None:
            error_log = self._folder / "guide" / f"{self.name.lower()}-errors.log" if self._folder is not None else None
            created = self._start_process(self._command, self._model, self._prompt, error_log)
            with self._condition:
                if self._closed:
                    process = None
                else:
                    self._process = created
                    self._session_turns = 0
                    process = created
            if process is None:
                created.close()
                raise GuideError(f"The {self.name} guide is closed.")

        # Send the flattened canvas as PNG, with the grid when asked, and the turn's text.
        sent = add_coordinate_grid(image) if self._grid else image
        encoded = base64.b64encode(cv2.imencode(".png", sent)[1].tobytes()).decode("ascii")
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}},
                   {"type": "text", "text": text}]
        if self.plain_reference:
            encoded = base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode("ascii")
            content.insert(1, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}})
        with self._condition:
            if self._closed:
                raise GuideError(f"The {self.name} guide is closed.")

            if not self._is_turn_current():
                raise GuideError(f"The {self.name} turn was superseded by a newer request.")

            self._session_turns += 1
        return process.ask(content, self.timeout_seconds)

    def _apply_reply(self, reply: GuideReply, turn: int, reference_map: np.ndarray | None,
                     allow_early_removal: frozenset[str] = frozenset()) -> list[str]:
        """
        Apply a reply's removals and new suggestions with the lock held, keeping young suggestions and holding new ones
        while the person draws, and return what was held back.

        Args:
            reply (GuideReply): The reply.
            turn (int): The turn's number, whose frame new suggestions are placed in.
            reference_map (np.ndarray | None): Stroke map of the turn's frame, None when the reply shows nothing.
            allow_early_removal (frozenset[str], optional): Suggestion IDs permitted to leave before the minimum display time.

        Returns:
            list[str]: One sentence per action held back, for the guide's next turn.
        """
        self._sketching = reply.sketching
        now = self._seconds()
        held = list(reply.refused)

        # A suggestion leaves early only when drawn or explicitly replaced by a refinement, so it never flickers.
        for suggestion_id, reason in reply.remove:
            suggestion = self._suggestions.get(suggestion_id)
            if suggestion is None:
                continue

            reason = reason if reason in REMOVAL_REASONS else "outdated"
            age = now - suggestion.shown_at
            if reason != "followed" and suggestion_id not in allow_early_removal and age < MIN_SHOWN_SECONDS:
                held.append(f"The app kept {suggestion_id}, since a suggestion stays {MIN_SHOWN_SECONDS:.0f} s unless drawn.")
                continue

            self._end_suggestion(suggestion_id, reason, self.name.lower())

        # New suggestions wait while the person draws, and a reused ID gets a suffix to keep its own log entry.
        if reply.show and reply.sketching == GuideSketching.DRAWING:
            held.append("The app held your new suggestions, since you judged the person to be drawing.")
            return held

        for suggestion in reply.show:
            if len(self._suggestions) >= self._max_suggestions:
                held.append(f"The app dropped {suggestion.id}, since {self._max_suggestions} suggestions are on screen.")
                continue

            suggestion_id = suggestion.id
            while suggestion_id in self._log["suggestions"]:
                suggestion_id += "+"
            color = SUGGESTION_COLORS[self._color_index % len(SUGGESTION_COLORS)]
            self._color_index += 1
            self._suggestions[suggestion_id] = replace(suggestion, id=suggestion_id, color=color, turn=turn, shown_at=now)
            if reference_map is not None:
                self._reference_maps[turn] = reference_map
            self._log["suggestions"][suggestion_id] = {
                "label": suggestion.label,
                "turn": turn,
                "shapes": [shape.to_json() for shape in suggestion.shapes],
                "color": list(color),
                "shown_at_seconds": round(now, 2),
                "removed_at_seconds": None,
            }
            if suggestion.image is not None:
                self._log["suggestions"][suggestion_id]["image"] = suggestion.image
            if suggestion.region is not None:
                self._log["suggestions"][suggestion_id]["region"] = [list(point) for point in suggestion.region]
        return held

    def _write_log_file(self) -> None:
        """
        Write guide.json atomically in the drawing folder, warning in the terminal when saving fails.
        """
        if self._folder is None:
            return

        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            with self._condition:
                write_json_atomic(self._folder / "guide.json", self._log)
        except OSError as error:
            print(f"{self.name} guide: the log could not be saved: {error.strerror or error}.", flush=True)

    def _save_log(self, number: int, image: np.ndarray) -> None:
        """
        Save the frame the guide saw and the whole log in the drawing folder, warning in the terminal when that fails.
        """
        if self._folder is None:
            return

        try:
            frames = self._folder / "guide"
            frames.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(frames / f"frame-{number:04d}.png"), image)
        except OSError as error:
            print(f"{self.name} guide: the frame could not be saved: {error.strerror or error}.", flush=True)
        self._write_log_file()

    def _make_reference_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map a frame's drawing for tracking, which a subclass may replace.
        """
        return make_stroke_map(gray)

    def _make_tracking_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map the newest frame's drawing for background tracking, defaulting to the reference map.
        """
        return self._make_reference_map(gray)

    def _track_reference(self, reference: np.ndarray, current: np.ndarray, previous: Warp | None) -> Warp | None:
        """
        Find the warp from a placement frame's map to the newest one, or None when the drawing is lost.
        """
        return track_drawing(reference, current, previous)

    def _read_reply(self, result: dict[str, object], gray: np.ndarray, number: int) -> GuideReply:
        """
        Read a turn's reply from its result, given the flattened frame sent and the turn's number.
        """
        return parse_guide_reply(str(result.get("result", "")), self._width, self._height)

    def _extend_turn_log(self, entry: dict[str, object], result: dict[str, object]) -> None:
        """
        Add provider-specific transport fields to a turn's log entry, with the lock held.
        """

    def _take_turn(self, gray: np.ndarray, events: list[str], suggestions: list[GuideSuggestion], guidance: str) -> None:
        """
        Send one turn, apply its reply, and log it, counting a failure toward stopping.
        """
        number = len(self._log["turns"]) + 1
        rotating = self._process is not None and self._session_turns >= self._turns_per_session
        carried = list(self._notes) if (self._process is None or rotating) and self._notes else []
        text = self._describe_turn(events, suggestions, guidance, carried)
        flattened = flatten_shading(gray)
        started = self._clock()
        result: dict[str, object] = {}
        reply: GuideReply | None = None
        error: str | None = None

        # A failed call counts toward stopping, and a reply that cannot be read is explained in the next turn.
        try:
            result = self._ask(flattened, text)
            reply = self._read_reply(result, flattened, number)
        except GuideReplyError as failure:
            error = str(failure)
            self._add_event(f"Your previous reply was refused: {failure} Reply with the JSON object only.")
        except Exception as failure:
            error = str(failure) if isinstance(failure, GuideError) else f"Unexpected {type(failure).__name__}: {failure}"
            if self._process is not None:
                self._process.close()
                self._process = None

        # Map the turn's strokes for tracking only when it shows something, since that takes a moment.
        reference_map = self._make_reference_map(gray) if reply is not None and reply.show else None

        # Apply the reply and log the turn under the lock, so the page never sees half a turn.
        latency = self._clock() - started
        held: list[str] = []
        with self._condition:
            if reply is not None:
                held = self._apply_reply(reply, number, reference_map)
                self._feedback.extend(held)
                self._notes.append(reply.note)
                self._failures, self._problem = 0, None
            else:
                self._failures += 1
                self._problem = error
                if self._failures >= FAILURES_BEFORE_STOP:
                    self._stopped = True
                    self._problem = STOPPED_PROBLEM.format(name=self.name, count=self._failures, error=error)
            self._turn_seconds.append(latency)
            self._thinking_since, self._last_turn_at = None, self._clock()
            self._sent = shrink_frame(flattened)
            entry = {"turn": number, "seconds": round(started - self._started_at, 2), "text": text,
                     "frame": f"guide/frame-{number:04d}.png", "reply": result.get("result"), "error": error, "held": held,
                     "latency_seconds": round(latency, 2), "on_screen": list(self._suggestions)}
            self._extend_turn_log(entry, result)
            self._log["turns"].append(entry)
        self._save_log(number, flattened)
        self._report(number, latency, reply, error, held)

    def _report(self, number: int, latency: float, reply: GuideReply | None, error: str | None, held: Sequence[str]) -> None:
        """
        Print one terminal line per turn, so the experimenter can follow the guide.
        """
        if reply is None:
            print(f"{self.name} guide turn {number} ({latency:.1f} s) failed: {error}", flush=True)
            return

        shown = ", ".join(f"{suggestion.id} {suggestion.label}" for suggestion in reply.show)
        removed = ", ".join(f"{suggestion_id} {reason}" for suggestion_id, reason in reply.remove)
        changes = "".join(part for part in (f" +[{shown}]" if shown else "", f" -[{removed}]" if removed else ""))
        kept = f" (held: {' '.join(held)})" if held else ""
        print(f"{self.name} guide turn {number} ({latency:.1f} s) {reply.sketching}{changes}: {reply.note}{kept}", flush=True)

    def _run(self) -> None:
        """
        Take turns until the guide closes, then stop the session process.
        """
        try:
            while (turn := self._wait_for_turn()) is not None:
                self._take_turn(*turn)
        finally:
            if self._process is not None:
                self._process.close()
                self._process = None

    def _track(self) -> None:
        """
        Follow the drawing in each new frame while suggestions are on screen, at most every TRACK_INTERVAL_SECONDS, keeping
        the last good warp of each placement frame when the drawing is lost.
        """
        tracked_version = 0
        while True:
            with self._condition:
                self._condition.wait(TRACK_INTERVAL_SECONDS)
                if self._closed:
                    return

                if self._newest_version == tracked_version or not self._reference_maps:
                    continue

                gray, tracked_version = self._newest, self._newest_version
                references, warps = dict(self._reference_maps), dict(self._warps)

            # Align outside the lock, so turns and the page never wait for it.
            assert gray is not None, "A suggestion's reference map exists only after a canvas arrived."
            current = self._make_tracking_map(gray)
            found = {turn: self._track_reference(reference, current,
                                                 warps.get(turn, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)))
                     for turn, reference in references.items()}
            with self._condition:
                if self._newest_version != tracked_version:
                    continue

                kept = {turn: warp for turn, warp in found.items() if warp is not None and turn in self._reference_maps}
                self._warps.update(kept)

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the guide's turn and tracking threads have ended, returning whether both stopped.
        """
        deadline = None if timeout_seconds is None else time.monotonic() + max(0.0, timeout_seconds)
        for thread in (self._thread, self._tracker):
            if thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                thread.join(remaining)
        return not (self._thread.is_alive() or self._tracker.is_alive())

    def close(self, wait_seconds: float = 10.0) -> None:
        """
        Stop taking turns and tracking, wait briefly for a running turn, stop the session, and flush final guide.json updates.
        """
        with self._condition:
            self._closed = True
            process = self._process
            self._condition.notify_all()

        # A turn waiting for its reply ends when its process does, so the thread notices the close at once.
        if process is not None:
            process.kill()
        self.wait_until_stopped(wait_seconds)
        with self._condition:
            has_records = bool(self._log["turns"] or self._log["suggestions"] or self._log.get("tracking"))
        if has_records:
            self._write_log_file()

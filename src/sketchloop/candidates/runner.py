"""
Background runner of one open AI drawing that generates hidden candidates, keeps their pool, and reveals for waiting lassos.
"""

import cv2
import numpy as np
import secrets
import threading
import time
import uuid

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

from sketchloop.candidates import (MAX_SEED, CandidateGenerator, CandidateRequest, GeneratedCandidate,
                                   check_candidate_fits_request)
from sketchloop.candidates.pool import (ACTIVITY_REACH_PIXELS, ACTIVITY_STROKE_PIXELS, CandidateScheduler, DropReason,
                                        Job, JobKind, PoolPolicy, PooledCandidate, add_to_pool, count_stale)
from sketchloop.candidates.reveal import (CandidateFit, RevealParams, decode_candidate, find_sketch_strokes,
                                          fit_to_sketch, keep_thin_strokes, trace_candidate)
from sketchloop.capture import CapturedSketch
from sketchloop.domain import ImageRef, SketchLoopError, SketchSource, first_line
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import CandidateEvent, CandidateEventKind, LassoStatus, RevealRequest, WindowEnd, redact_paths
from sketchloop.follow import FollowDetector, find_occluders, make_ellipse
from sketchloop.pausing import GenerationCancelled, gate_steps
from sketchloop.preprocessing import CANVAS_STROKES_FILE, PaperCanvas, decode_grayscale, encode_grayscale_png, is_same_sheet


STOP_TIMEOUT_SECONDS: Final = 30.0  # Longest wait for a closed runner, longer than one image on the Apple GPU
IDLE_WAIT_SECONDS: Final = 0.5  # The thread looks for work at least this often while idle
RECENT_JOB_COUNT: Final = 5  # Latest candidates whose durations give the typical time of a job
SKETCHING_HOLD_SECONDS: Final = 1.0  # The sketching light stays on this long after the last change, across quiet frames
CHANGE_REACH_PIXELS: Final = 8  # Strokes this close to the other pause's strokes count as unchanged between pauses
MAX_SKETCH_SHIFT_PIXELS: Final = 60  # Largest shift of the sheet between pauses that is undone before comparing them
SHIFT_BLUR_SIGMA: Final = 3.0  # Smoothing of the stroke masks that lets phase correlation find their shift


class RunnerState(StrEnum):
    """
    What the candidate runner is doing.
    """
    STARTING = "starting"  # The generator is starting or loading
    IDLE = "idle"  # Nothing to do
    GENERATING = "generating"  # A candidate is being generated
    UNAVAILABLE = "unavailable"  # Start failed or too many failures in a row


@dataclass(frozen=True, slots=True, kw_only=True)
class RunnerStatus:
    """
    The runner's state, pool, running job, and problem as the controller reports them.
    """
    state: RunnerState  # What the runner is doing
    pool_count: int  # Candidates ready
    waiting_lasso: int | None  # Lasso waiting for a candidate made for it, None when none waits
    job_kind: JobKind | None  # Kind of candidate being generated, None when not generating
    job_seconds: float | None  # Seconds the running job has taken so far, None when not generating
    typical_job_seconds: float | None  # Median seconds of the drawing's recent candidates, None before the first
    pool_size: int  # Most candidates the pool keeps
    problem: str | None  # Latest failure while unavailable, or a fault outside generation until the next candidate, else None
    sketching: bool  # Whether the camera saw strokes change or a palm on the sheet within the last SKETCHING_HOLD_SECONDS
    sketch_change: tuple[int, float] | None = None  # Number and change share of the latest reset for a changed sketch


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Observation:
    """
    One observed paper canvas with its strokes and when it was seen.
    """
    canvas: PaperCanvas  # Paper canvas of the observed frame
    strokes: np.ndarray  # Its strokes, 255 where drawn, with hands and filled areas removed
    seconds: float  # Seconds from the drawing's start to the observation
    after_capture: int | None  # Latest capture saved by then, None before the first


@dataclass(frozen=True, slots=True, kw_only=True)
class LiveFrame:
    """
    The newest raw frame with its source and rotation, used as a deferred piece's baseline.
    """
    captured: CapturedSketch  # Newest raw frame, encoded as a lasso's frame is
    source: SketchSource  # Where the frame came from
    rotation: int  # Degrees to turn it clockwise before making the canvas
    frame_age_seconds: float | None  # Age of a streamed webcam frame now, None for other sources


def take_no_frame() -> LiveFrame | None:
    """
    Return no newest frame, the default when the runner has no frame source.
    """
    return None


def draw_random_seed() -> int:
    """
    Draw a random seed from the full seed range.
    """
    return secrets.randbelow(MAX_SEED + 1)


def describe_error(error: Exception) -> str:
    """
    Describe an error in one line by its class and first line, with paths redacted.
    """
    return f"{type(error).__name__}: {redact_paths(first_line(error))}"


def make_blank_canvas(width: int, height: int) -> PaperCanvas:
    """
    Make a white paper canvas that stands in for the paper before any frame was observed.

    Args:
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.

    Returns:
        PaperCanvas: A blank canvas with an empty filled mask.
    """
    # A white canvas stands in for the paper before any frame was observed, since the Start batch runs at once.
    message = "A blank canvas cannot be encoded as PNG."
    image, payload = encode_grayscale_png(np.full((height, width), 255, dtype=np.uint8), "canvas.png", message)
    filled, filled_payload = encode_grayscale_png(np.zeros((height, width), dtype=np.uint8), "filled.png", message)
    return PaperCanvas(image=image, payload=payload, steps=(), filled=filled, filled_payload=filled_payload)


def draw_model_strokes(canvas: PaperCanvas, params: RevealParams) -> tuple[ImageRef, bytes]:
    """
    Encode only the canvas's thin pencil lines, black on white, as the model's stroke image.

    Args:
        canvas (PaperCanvas): Paper canvas to take the strokes from.
        params (RevealParams): Stroke thickness limits.

    Returns:
        tuple[ImageRef, bytes]: The stroke image reference and its PNG bytes.
    """
    # Give the model only the pencil lines: no thick marks such as a clip, and nothing where the camera cannot see.
    lines = keep_thin_strokes(find_canvas_strokes(canvas), params)
    message = "The sketch's strokes cannot be encoded as PNG. Capture again."
    return encode_grayscale_png(np.where(lines > 0, 0, 255).astype(np.uint8), CANVAS_STROKES_FILE, message)


def count_moved_stroke_pixels(previous: np.ndarray, current: np.ndarray, hidden: np.ndarray | None = None,
                              reach_pixels: int = ACTIVITY_REACH_PIXELS) -> int:
    """
    Count stroke pixels of either frame that lie away from the other frame's strokes, outside the hidden area.

    Args:
        previous (np.ndarray): Earlier stroke mask, nonzero where drawn.
        current (np.ndarray): Later stroke mask, nonzero where drawn.
        hidden (np.ndarray | None, optional): Mask of hands and shadows in either frame, ignored. Defaults to None.
        reach_pixels (int, optional): Distance within which a stroke pixel counts as the other frame's. Defaults to
            ACTIVITY_REACH_PIXELS.

    Returns:
        int: Added plus removed stroke pixels, ignoring flicker at line edges and the hidden area.
    """
    # Count stroke pixels of either frame away from the other's strokes, so lines flickering at their edges do not count, and
    # none under a hand or shadow, where strokes appear and vanish as it moves.
    reach = make_ellipse(reach_pixels)
    visible = np.ones(current.shape, dtype=bool) if hidden is None else ~hidden
    added = (current > 0) & (cv2.dilate(previous, reach) == 0) & visible
    removed = (previous > 0) & (cv2.dilate(current, reach) == 0) & visible
    return int(np.count_nonzero(added) + np.count_nonzero(removed))


def is_cut_alike(previous: PaperCanvas, current: PaperCanvas) -> bool:
    """
    Tell whether two canvases were cut by about the same sheet, or both without one, within the stabilizer's tolerances.
    """
    if previous.geometry is None or current.geometry is None:
        return previous.geometry is current.geometry

    return is_same_sheet(previous.geometry, current.geometry)


def find_canvas_strokes(canvas: PaperCanvas) -> np.ndarray:
    """
    Return the canvas's strokes with filled areas removed.
    """
    return find_sketch_strokes(decode_grayscale(canvas.payload), decode_grayscale(canvas.filled_payload))


def shift_mask(mask: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """
    Move a mask by a shift in pixels, x then y, filling uncovered pixels with zero.
    """
    transform = np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]], dtype=np.float32)
    return cv2.warpAffine(mask.astype(np.uint8), transform, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)


def find_stroke_shift(before: np.ndarray, after: np.ndarray) -> tuple[float, float] | None:
    """
    Find how far the strokes moved between two stroke masks by phase correlation, or None for an implausible shift.
    """
    smoothed = [cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), SHIFT_BLUR_SIGMA) for mask in (before, after)]
    (shift_x, shift_y), _ = cv2.phaseCorrelate(*smoothed)
    return None if max(abs(shift_x), abs(shift_y)) > MAX_SKETCH_SHIFT_PIXELS else (shift_x, shift_y)


def count_changed_stroke_pixels(before: np.ndarray, before_hidden: np.ndarray, after: np.ndarray,
                                after_hidden: np.ndarray) -> tuple[int, int]:
    """
    Count the stroke pixels added or removed between two stroke masks, and the visible strokes of the larger one.

    Args:
        before (np.ndarray): Earlier stroke mask.
        before_hidden (np.ndarray): Hands and shadows covering the earlier mask.
        after (np.ndarray): Later stroke mask.
        after_hidden (np.ndarray): Hands and shadows covering the later mask.

    Returns:
        tuple[int, int]: Stroke pixels farther than CHANGE_REACH_PIXELS from the other mask's strokes, counted both ways,
            and the visible stroke pixels of the mask with more.
    """
    hidden = before_hidden | after_hidden
    changed = count_moved_stroke_pixels(before, after, hidden, CHANGE_REACH_PIXELS)
    visible = ~hidden
    largest = max(int(np.count_nonzero((before > 0) & visible)), int(np.count_nonzero((after > 0) & visible)))
    return changed, largest


def measure_sketch_change(before: np.ndarray, before_hidden: np.ndarray, after: np.ndarray,
                          after_hidden: np.ndarray) -> tuple[float, int]:
    """
    Measure how much of the sketch changed between two settled frames, allowing for the sheet having moved a little.

    Args:
        before (np.ndarray): Stroke mask of the earlier settled frame.
        before_hidden (np.ndarray): Hands and shadows covering the earlier frame.
        after (np.ndarray): Stroke mask of the later settled frame.
        after_hidden (np.ndarray): Hands and shadows covering the later frame.

    Returns:
        tuple[float, int]: Added and removed stroke pixels over the visible strokes of the larger frame, from 0 to 1, and
            the changed pixels, both at the shift that changes the least.
    """
    # Compare the frames as they are, and again with the earlier one moved by the strokes' shift, keeping the smaller change,
    # since the held sheet can move between pauses.
    counts = [count_changed_stroke_pixels(before, before_hidden, after, after_hidden)]
    shift = find_stroke_shift(before, after)
    if shift is not None:
        counts.append(count_changed_stroke_pixels(shift_mask(before, shift), shift_mask(before_hidden, shift) > 0, after,
                                                  after_hidden))
    changed, largest = min(counts, key=lambda count: count[0] / max(1, count[1]))
    return min(1.0, changed / max(1, largest)), changed


class CandidateRunner:
    """
    Background worker of one open AI drawing that generates hidden candidates and keeps their pool.
    """

    def __init__(self, generator: CandidateGenerator, drawing: GuidedDrawing, policy: PoolPolicy, params: RevealParams,
                 follow_detector: FollowDetector, *, clock: Callable[[], float] = time.monotonic,
                 draw_seed: Callable[[], int] = draw_random_seed,
                 take_frame: Callable[[], LiveFrame | None] = take_no_frame) -> None:
        """
        Connect the generator and drawing, and start the scheduler at the drawing's latest Prompt version.

        Args:
            generator (CandidateGenerator): Model that makes candidates.
            drawing (GuidedDrawing): Open drawing the candidates belong to.
            policy (PoolPolicy): Pool size, batch size, and timing rules.
            params (RevealParams): Stroke, fit, and reveal settings.
            follow_detector (FollowDetector): Aligner that measures new strokes between frames.
            clock (Callable[[], float], optional): Clock in seconds. Defaults to time.monotonic.
            draw_seed (Callable[[], int], optional): Seed source for each request. Defaults to draw_random_seed.
            take_frame (Callable[[], LiveFrame | None], optional): Source of the newest raw frame for a deferred piece's
                baseline. Defaults to take_no_frame.

        Returns:
            None: No return value.
        """
        self._generator = generator
        self._drawing = drawing
        self._policy = policy
        self._params = params
        self._follow_detector = follow_detector
        self._clock = clock
        self._draw_seed = draw_seed
        self._take_frame = take_frame  # Newest frame for a deferred piece's baseline, None when there is none
        self._seconds_offset = drawing.seconds_since_start - clock()  # Turns clock readings into seconds since the start
        versions = drawing.record.prompt_versions
        assert versions is not None and len(versions) > 0, "Candidate runner requires an open drawing with prompt versions."
        latest = versions[-1]
        self._initial_prompt = drawing.record.initial_prompt or ""  # Subject of every candidate, fixed for the drawing
        self._prompts = {latest.number: latest.text}  # Guidance prompt text by version
        self._scheduler = CandidateScheduler(policy, prompt_version=latest.number)
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._observing = threading.Lock()
        self._thread: threading.Thread | None = None  # Background thread once started
        self._pool: tuple[PooledCandidate, ...] = ()
        self._latest: Observation | None = None  # Newest observed frame
        self._latest_occluders: np.ndarray | None = None  # Hands and shadows covering the newest frame's paper
        self._settled_occluders: np.ndarray | None = None  # Hands and shadows covering the latest settled frame's paper
        self._last_active_at: float | None = None  # Clock time strokes changed or a hand was on the sheet, None before either
        self._settled: Observation | None = None  # Frame at the latest settle, which jobs and pool upkeep use
        self._fitted_to: Observation | None = None  # Settled frame the pool's fits belong to
        self._fits: dict[str, CandidateFit | None] | None = None  # Fits to that frame by candidate ID, None without strokes
        self._batch_source: Observation | None = None  # Frame the latest batch was generated from
        self._lasso: tuple[int, int, Observation] | None = None  # Waiting lasso, its baseline capture, and its canvas
        self._running: Job | None = None
        self._job_started: float | None = None  # Clock time the running job started
        self._job_held_seconds = 0.0  # Seconds the running job has been held by a pause, finished holds only
        self._held_since: float | None = None  # Clock time the running job's current hold began, None when not held
        self._job_durations: deque[float] = deque(maxlen=RECENT_JOB_COUNT)  # Seconds of the latest generated candidates
        self._generator_started = False
        self._problem: str | None = None
        self._fault: str | None = None  # Latest fault outside generation, reported until the next candidate
        self._closed = False
        self._paused = False  # Whether the person paused generating new candidates
        self._sketch_epoch = 0  # Counts resets for a changed sketch, so a candidate made from the old sketch is dropped
        self._sketch_change: tuple[int, float] | None = None  # Number and change share of the latest reset, None before one

    def _seconds(self, at: float) -> float:
        """
        Turn a clock reading into seconds since the drawing's start, never below 0.
        """
        return max(0.0, at + self._seconds_offset)

    def _observe_canvas(self, canvas: PaperCanvas, at: float) -> Observation:
        """
        Make an observation of the canvas at the given clock time, after the latest saved capture.
        """
        captures = self._drawing.record.captures
        return Observation(canvas=canvas, strokes=find_canvas_strokes(canvas), seconds=self._seconds(at),
                           after_capture=captures[-1].number if captures else None)

    def start_thread(self) -> None:
        """
        Start the background thread that runs jobs until the runner closes.
        """
        self._thread = threading.Thread(target=self._run, name="candidate-runner", daemon=True)
        self._thread.start()

    def wait_until_stopped(self, timeout_seconds: float = STOP_TIMEOUT_SECONDS) -> bool:
        """
        Wait for a closed runner's thread to let go of the generator, returning whether it stopped before the timeout.
        """
        if self._thread is None:
            return True

        self._thread.join(timeout_seconds)
        return not self._thread.is_alive()

    def _run(self) -> None:
        """
        Step until closed, resting between steps that found nothing to do and keeping unexpected errors as the problem.

        Returns:
            None: No return value.
        """
        # Step until closed, resting between steps that found nothing to do.
        while not self._closed:
            try:
                worked = self.step()
            except Exception as error:
                # Keep the thread alive after an unexpected error, which the experimenter then sees as the runner's problem.
                worked = False
                with self._lock:
                    self._problem = self._fault = describe_error(error)
            if not worked:
                with self._wake:
                    if not self._closed:
                        self._wake.wait(IDLE_WAIT_SECONDS)

    def observe(self, canvas: PaperCanvas, hand_on_sheet: bool = False) -> float:
        """
        Observe a new canvas, skipping it while another canvas is still being observed.

        Args:
            canvas (PaperCanvas): Paper canvas of the newest frame.
            hand_on_sheet (bool, optional): Whether a hand was found on the sheet in the frame. Defaults to False.

        Returns:
            float: Seconds the sketch's strokes have stayed still, 0 without strokes or for a skipped frame.
        """
        # Skip a frame while another is being observed, since the next one arrives within half a second.
        if not self._observing.acquire(blocking=False):
            return 0.0

        try:
            return self._observe(canvas, hand_on_sheet)
        finally:
            self._observing.release()

    def _observe(self, canvas: PaperCanvas, hand_on_sheet: bool) -> float:
        """
        Note whether the frame is active, and on a settle queue a batch when enough was drawn since the latest batch.

        Args:
            canvas (PaperCanvas): Paper canvas of the newest frame.
            hand_on_sheet (bool): Whether a hand was found on the sheet in the frame.

        Returns:
            float: Seconds the sketch's strokes have stayed still, 0 without strokes.
        """
        # A frame is active when its strokes changed from the previous frame's away from any hand or shadow in either frame,
        # since a resting hand or an arm's shadow is not drawing, and only when both were cut by the same sheet, since a sheet
        # found anew, as when paper beside it joins its outline, moves every stroke on the canvas at once.
        at = self._clock()
        observation = self._observe_canvas(canvas, at)
        occluders = find_occluders(decode_grayscale(canvas.payload))
        previous, previous_occluders = self._latest, self._latest_occluders
        moved = 0
        if previous is not None and previous_occluders is not None and is_cut_alike(previous.canvas, canvas):
            moved = count_moved_stroke_pixels(previous.strokes, observation.strokes, occluders | previous_occluders)
        active = moved > ACTIVITY_STROKE_PIXELS

        # The sketching light also follows a hand on the sheet, since fresh strokes stay hidden under the hand that draws
        # them, while a shadow, which only darkens the paper, lights it only by changing strokes.
        sketching = active or hand_on_sheet
        with self._lock:
            if self._closed:
                return 0.0

            self._latest, self._latest_occluders = observation, occluders
            settled = self._scheduler.observe(at, active=active, has_strokes=bool(observation.strokes.any()))
            still_seconds = self._scheduler.measure_quiet_seconds(at) if observation.strokes.any() else 0.0
            if sketching:
                self._last_active_at = at
            before, before_occluders = self._settled, self._settled_occluders
            if settled:
                self._settled, self._settled_occluders = observation, occluders
            source = self._batch_source
            has_candidates = bool(self._pool) or self._running is not None

        if not settled:
            return still_seconds

        # On a settle, replace every candidate when much of the sketch, and enough of it, changed since the previous pause.
        if has_candidates and before is not None and before_occluders is not None and before.strokes.any():
            change_share, changed = measure_sketch_change(before.strokes, before_occluders, observation.strokes, occluders)
            if change_share >= self._policy.reset_change_share and changed >= self._policy.change_threshold_pixels:
                self._reset_for_changed_sketch(observation, change_share)
                return still_seconds

        # Otherwise measure what was drawn since the latest batch's source, and queue a batch when it is enough.
        new_stroke_pixels = self._measure_change(source, observation)
        with self._lock:
            if not self._closed and self._scheduler.record_change(new_stroke_pixels):
                self._batch_source = observation
            self._wake.notify()
        return still_seconds

    def _reset_for_changed_sketch(self, observation: Observation, change_share: float) -> None:
        """
        Drop every pooled candidate and any still being generated, and queue a fresh batch from the changed sketch.

        Args:
            observation (Observation): Newly settled frame of the changed sketch.
            change_share (float): Share of the strokes changed since the previous pause.

        Returns:
            None: No return value.
        """
        # Record the change and each dropped candidate, empty the pool, and make a running job's candidate count as old.
        with self._lock:
            if self._closed:
                return

            seconds = self._seconds(self._clock())
            events = [CandidateEvent(kind=CandidateEventKind.SKETCH_CHANGED, seconds_since_start=seconds,
                                     change_share=round(change_share, 3))]
            events += [self._make_drop_event(candidate, DropReason.SKETCH_CHANGED, seconds) for candidate in self._pool]
            self._pool, self._fits, self._fitted_to = (), None, None
            self._sketch_epoch += 1
            self._sketch_change = (self._sketch_epoch, change_share)
            self._batch_source = observation
            self._scheduler.restart_batch()
            self._wake.notify()
        self._log(events)

        # Take every piece of the old sketch off the screen too, ending their windows, unless the drawing just ended.
        if self._drawing.is_open:
            self._drawing.clear_reveals(WindowEnd.SKETCH_CHANGED)

    def _measure_change(self, source: Observation | None, observation: Observation) -> int:
        """
        Measure the stroke pixels drawn since the latest batch's source frame.

        Args:
            source (Observation | None): Frame the latest batch came from, or None.
            observation (Observation): Newly settled frame.

        Returns:
            int: New stroke pixels, counted without alignment when alignment fails.
        """
        # Everything drawn is new when the latest batch came from a page without strokes.
        if source is None or not source.strokes.any():
            return int(np.count_nonzero(observation.strokes))

        _, new_stroke_pixels = self._follow_detector.align(source.canvas.payload, observation.canvas.payload,
                                                           baseline_filled=source.canvas.filled_payload,
                                                           capture_filled=observation.canvas.filled_payload)
        if new_stroke_pixels is not None:
            return new_stroke_pixels

        # Alignment failed, so count strokes where the source had none, without aligning.
        return int(np.count_nonzero((observation.strokes > 0) & (source.strokes == 0)))

    def adopt_prompt(self, version: int, text: str) -> None:
        """
        Remember a new Guidance prompt version and tell the scheduler it was edited now.

        Args:
            version (int): Prompt version number.
            text (str): Guidance prompt text of that version.

        Returns:
            None: No return value.
        """
        with self._lock:
            self._prompts[version] = text
            self._scheduler.edit_prompt(self._clock(), version)
            self._wake.notify()

    def set_paused(self, paused: bool) -> None:
        """
        Pause or resume generating, keeping the pool for lassos and holding an image being made at its next step.
        """
        # A paused runner takes no new jobs, keeps its pool for lassos, and holds a candidate being generated at its next
        # step, which goes on from there on resume.
        with self._lock:
            self._paused = paused
            self._wake.notify_all()

    def snapshot(self) -> tuple[PooledCandidate, ...]:
        """
        Return the pooled candidates as they are now.
        """
        with self._lock:
            return self._pool

    def wait_for_lasso(self, lasso: int, baseline_capture: int, canvas: PaperCanvas) -> None:
        """
        Make the lasso wait for candidates generated from its own canvas.

        Args:
            lasso (int): Lasso number.
            baseline_capture (int): Capture number the lasso was drawn on.
            canvas (PaperCanvas): Paper canvas of that capture.

        Returns:
            None: No return value.
        """
        # The lasso's own canvas is the source of the candidates made for it, and only the newest lasso waits.
        at = self._clock()
        observation = self._observe_canvas(canvas, at)
        with self._lock:
            self._lasso = (lasso, baseline_capture, observation)
            self._scheduler.wait_for_lasso(lasso)
            self._wake.notify()

    def describe(self) -> RunnerStatus:
        """
        Report the runner's state, pool, running job, typical job time, and problem.

        Returns:
            RunnerStatus: The current status.
        """
        with self._lock:
            if self._scheduler.is_unavailable:
                state = RunnerState.UNAVAILABLE
            elif not self._generator_started:
                state = RunnerState.STARTING
            else:
                state = RunnerState.GENERATING if self._running is not None else RunnerState.IDLE
            problem = self._problem if state == RunnerState.UNAVAILABLE else self._fault
            job_kind = self._running.kind if self._running is not None else None
            job_seconds = self._measure_job_seconds(self._clock()) if self._running is not None else None
            typical = float(np.median(self._job_durations)) if self._job_durations else None
            return RunnerStatus(state=state, pool_count=len(self._pool), waiting_lasso=self._scheduler.waiting_lasso,
                                job_kind=job_kind, job_seconds=job_seconds, typical_job_seconds=typical,
                                pool_size=self._policy.pool_size, problem=problem, sketch_change=self._sketch_change,
                                sketching=self._last_active_at is not None
                                and self._clock() - self._last_active_at < SKETCHING_HOLD_SECONDS)

    def _list_finish_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Make a finished drop event for every pooled candidate, with the lock held by the caller.
        """
        seconds = self._seconds(self._clock())
        return tuple(self._make_drop_event(candidate, DropReason.FINISHED, seconds) for candidate in self._pool)

    def list_finish_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Return the drop events closing would give now, so a finish can save them first.
        """
        # The events closing would give now, so a finish can save them before the runner stops.
        with self._lock:
            return self._list_finish_drops()

    def close(self, reason: DropReason = DropReason.FINISHED) -> tuple[CandidateEvent, ...]:
        """
        Stop taking jobs, stop waiting for a lasso, and drop every pooled candidate.

        Args:
            reason (DropReason, optional): Why the candidates are dropped. Defaults to DropReason.FINISHED.

        Returns:
            tuple[CandidateEvent, ...]: One drop event per pooled candidate, empty when already closed.
        """
        # Stop taking jobs, stop waiting for a lasso, and drop every pooled candidate, discarding any result still to come.
        with self._lock:
            if self._closed:
                return ()

            self._closed = True
            self._scheduler.cancel_lasso()
            seconds = self._seconds(self._clock())
            dropped = tuple(self._make_drop_event(candidate, reason, seconds) for candidate in self._pool)
            self._pool = ()
            self._wake.notify_all()
            return dropped

    def _make_drop_event(self, candidate: PooledCandidate, reason: DropReason, seconds: float) -> CandidateEvent:
        """
        Make the event recording that a pooled candidate was dropped for a reason.
        """
        return CandidateEvent(kind=CandidateEventKind.DROPPED, seconds_since_start=seconds, candidate=candidate.id,
                              job=candidate.job, prompt_version=candidate.prompt_version, reason=reason,
                              cost_pixels=candidate.fit.cost_pixels if candidate.fit else None)

    def _log(self, events: Sequence[CandidateEvent]) -> None:
        """
        Give candidate events to the drawing for its next save.
        """
        # The drawing keeps events for its next save and ignores them once it has ended.
        if events:
            self._drawing.log_candidate_events(events)

    def _fit_pool(self, pool: Sequence[PooledCandidate], settled: Observation | None,
                  reuse: bool) -> dict[str, CandidateFit | None] | None:
        """
        Fit each pooled candidate to the settled frame's thin strokes, reusing fits to the same frame when asked.

        Args:
            pool (Sequence[PooledCandidate]): Candidates to fit.
            settled (Observation | None): Settled frame to fit to, or None.
            reuse (bool): Whether the candidates' existing fits belong to this frame.

        Returns:
            dict[str, CandidateFit | None] | None: Fits by candidate ID, or None when there are no strokes to fit to.
        """
        # Without settled thin strokes there is nothing to fit to, so nothing can be misaligned yet.
        strokes = keep_thin_strokes(settled.strokes, self._params) if settled is not None else None
        if strokes is None or not strokes.any():
            return None

        # Fit with no lock held, reusing fits made to the same frame.
        fits: dict[str, CandidateFit | None] = {}
        for candidate in pool:
            reused = candidate.fit if reuse else None
            fits[candidate.id] = reused or fit_to_sketch(candidate.candidate_gray, strokes, self._params,
                                                         preserves_layout=candidate.result.preserves_layout)
        return fits

    def _keep_fits(self, pool: Sequence[PooledCandidate], settled: Observation | None,
                   fits: dict[str, CandidateFit | None] | None) -> None:
        """
        Remember the frame the fits belong to and store each candidate's fit in the pool.

        Args:
            pool (Sequence[PooledCandidate]): Candidates the fits were made for.
            settled (Observation | None): Frame the fits belong to.
            fits (dict[str, CandidateFit | None] | None): Fits by candidate ID, or None without strokes.

        Returns:
            None: No return value.
        """
        # Remember the frame even without strokes, so upkeep does not refit the same frame again, and keep every candidate.
        self._fitted_to, self._fits = settled, fits
        if fits is not None:
            pool = [replace(candidate, fit=fits.get(candidate.id)) for candidate in pool]
        self._pool = tuple(pool)

    def _count_stale(self) -> int:
        """
        Count pooled candidates that are misaligned or from an older Prompt version.
        """
        return count_stale(self._pool, prompt_version=self._scheduler.prompt_version, fits=self._fits,
                           max_cost=self._params.max_alignment_cost_pixels)

    def _refit(self, pool: Sequence[PooledCandidate], settled: Observation | None) -> None:
        """
        Refit the pool to a settled frame and keep the fits only when no newer frame settled meanwhile.
        """
        # Keep the fits only when no newer frame settled meanwhile, since the next step then refits to that one.
        fits = self._fit_pool(pool, settled, reuse=False)
        with self._lock:
            if not self._closed and self._settled is settled:
                self._keep_fits(pool, settled, fits)

    def _settle_lasso(self, job: Job | None, resolved: bool) -> tuple[int, LassoStatus] | None:
        """
        Decide whether the waiting lasso has failed or has no candidate after this job.

        Args:
            job (Job | None): Job that just ended, or None outside a job.
            resolved (bool): Whether the job's candidate revealed in the lasso.

        Returns:
            tuple[int, LassoStatus] | None: Lasso number and its new status, or None when it stays as it is.
        """
        # An unavailable runner fails the waiting lasso, and a lasso whose own jobs ran out has no candidate.
        if self._scheduler.is_unavailable and self._scheduler.waiting_lasso is not None:
            cancelled = self._scheduler.cancel_lasso()
            if cancelled is not None:
                return cancelled, LassoStatus.FAILED

        if job is not None and job.kind == JobKind.LASSO and job.lasso is not None and not resolved:
            if self._scheduler.waiting_lasso != job.lasso:
                return job.lasso, LassoStatus.NO_CANDIDATE

        return None

    def _set_lasso_status(self, change: tuple[int, LassoStatus] | None) -> None:
        """
        Apply a lasso status change to the drawing, keeping a refusal as the runner's problem.

        Args:
            change (tuple[int, LassoStatus] | None): Lasso number and new status, or None for no change.

        Returns:
            None: No return value.
        """
        # The drawing changes only a lasso still waiting, and refuses once it has ended, which a closing runner may meet.
        if change is None:
            return

        try:
            self._drawing.set_lasso_status(*change)
        except SketchLoopError as error:
            with self._lock:
                self._problem = describe_error(error)

    def _measure_job_seconds(self, at: float) -> float:
        """
        Return the seconds the running job has worked, without the time a pause held it.
        """
        started = self._job_started
        assert started is not None, "Job start time must be recorded before measuring duration."
        holding = at - self._held_since if self._held_since is not None else 0.0
        return at - started - self._job_held_seconds - holding

    def _hold_while_paused(self) -> None:
        """
        Hold the image being made between its steps while generation is paused, and stop it once the runner closed.

        Returns:
            None: No return value.
        """
        # Wait for Resume without losing the steps already made, and give up the image once nobody can use it.
        with self._wake:
            if self._paused and not self._closed:
                self._held_since = self._clock()
                while self._paused and not self._closed:
                    self._wake.wait()

                self._job_held_seconds += self._clock() - self._held_since
                self._held_since = None
            if self._closed:
                raise GenerationCancelled("The suggestions were reset or the drawing ended, so this image is not needed.")

    def step(self) -> bool:
        """
        Run the next job, or refit the pool to the latest settled frame, and say whether any work was done.

        Returns:
            bool: Whether the step ran a job, refitted, or changed a lasso.
        """
        # Take the next job under the lock, or note whether the pool needs fitting to the latest settled frame.
        with self._lock:
            if self._closed:
                return False

            at = self._clock()
            # Generate only once strokes exist in the live preview or in a waiting lasso's own canvas.
            latest_has_strokes = self._latest is not None and bool(self._latest.strokes.any())
            waiting_lasso = self._lasso if self._lasso is not None and self._scheduler.waiting_lasso == self._lasso[0] else None
            lasso_has_strokes = waiting_lasso is not None and bool(waiting_lasso[2].strokes.any())
            has_strokes = latest_has_strokes or lasso_has_strokes
            waiting = self._paused or not has_strokes
            refit = False
            pool: tuple[PooledCandidate, ...] = ()
            settled: Observation | None = None
            change: tuple[int, LassoStatus] | None = None
            job = None if waiting else self._scheduler.take_job(at, pool_count=len(self._pool), stale_count=self._count_stale())
            if job is None:
                refit = self._settled is not None and self._fitted_to is not self._settled and bool(self._pool)
                pool, settled = self._pool, self._settled
                change = self._settle_lasso(None, False)
            else:
                self._running, self._job_started, self._job_held_seconds = job, at, 0.0

        # Run the job, or refit the pool, with no lock held.
        if job is not None:
            return self._run_job(job)

        if refit and settled is not None:
            self._refit(pool, settled)
        self._set_lasso_status(change)
        return refit or change is not None

    def _choose_source(self, job: Job) -> Observation:
        """
        Choose the frame a job generates from: the lasso's canvas, the settled or newest frame, or a blank page.

        Args:
            job (Job): Job about to run.

        Returns:
            Observation: Frame the job generates from.
        """
        # A lasso job uses the lasso's canvas, and others the settled frame, the newest frame, or a blank page before any.
        if job.kind == JobKind.LASSO and self._lasso is not None and self._lasso[0] == job.lasso:
            return self._lasso[2]

        record = self._drawing.record
        source = self._settled or self._latest
        if source is None:
            blank = make_blank_canvas(record.canvas_width, record.canvas_height)
            source = Observation(canvas=blank, strokes=np.zeros((record.canvas_height, record.canvas_width), dtype=np.uint8),
                                 seconds=self._seconds(self._clock()), after_capture=None)

        # A batch's frame is what later changes are measured against.
        if job.kind == JobKind.BATCH:
            self._batch_source = source
        return source

    def _abandon_job(self, job: Job, error: Exception) -> None:
        """
        Report an unexpected fault and fail the job unless it already ended.

        Args:
            job (Job): Job that stopped.
            error (Exception): Fault that stopped it.

        Returns:
            None: No return value.
        """
        # Report the fault, and fail the job unless it already ended, which also settles a lasso whose own jobs ran out.
        with self._lock:
            self._problem = self._fault = describe_error(error)
            unfinished = self._running is job and not self._closed
            self._running = None
            change = None
            if unfinished:
                self._scheduler.finish_job(job, self._clock(), succeeded=False)
                change = self._settle_lasso(job, False)
        self._set_lasso_status(change)

    def _run_job(self, job: Job) -> bool:
        """
        Run a job, ending it as failed on any fault so the runner never stays busy.
        """
        # A fault anywhere after the job was taken still ends it, so the runner never stays busy with a job that stopped.
        try:
            return self._generate(job)
        except Exception as error:
            self._abandon_job(job, error)
            return True

    def _generate(self, job: Job) -> bool:
        """
        Generate one candidate for the job from its source frame and Guidance prompt.

        Args:
            job (Job): Job to run.

        Returns:
            bool: Always True, since the job did work whether it succeeded or failed.
        """
        # Choose the job's canvas and Guidance prompt under the lock.
        with self._lock:
            source = self._choose_source(job)
            guidance = self._prompts[job.prompt_version]
            epoch = self._sketch_epoch
            started = self._generator_started

        # Start the generator once if needed and generate one candidate, recording any failure as the job's failure.
        try:
            strokes_image, strokes_payload = draw_model_strokes(source.canvas, self._params)
            seed = self._draw_seed()
            request = CandidateRequest(strokes=strokes_image, prompt=self._initial_prompt, guidance=guidance, seed=seed)
            if not started:
                self._generator.start()
                with self._lock:
                    self._generator_started = True
            with gate_steps(self._hold_while_paused):
                result = self._generator.generate(request, strokes_payload)
            check_candidate_fits_request(result, request)
            candidate_gray = decode_candidate(result)
            traces = self._params.show_outlines or self._params.propose_areas
            outlines = trace_candidate(result) if traces and result.preserves_layout else ()
        except Exception as error:
            # Any error, typed or not, fails only this job, so the runner keeps going and reports it.
            return self._finish_failed(job, error)

        return self._finish_generated(job, source, guidance, result, candidate_gray, outlines, epoch)

    def _finish_failed(self, job: Job, error: Exception) -> bool:
        """
        Record a failed job, which pauses the runner and after enough failures in a row makes it unavailable.

        Args:
            job (Job): Job that failed.
            error (Exception): Why it failed.

        Returns:
            bool: Always True, since the job did work.
        """
        with self._lock:
            self._running = None
            if self._closed:
                return True

            # Record the failure, which pauses the runner and after three in a row makes it unavailable.
            at = self._clock()
            self._scheduler.finish_job(job, at, succeeded=False)
            self._problem = describe_error(error)
            event = CandidateEvent(kind=CandidateEventKind.FAILED, seconds_since_start=self._seconds(at), job=job.kind,
                                   prompt_version=job.prompt_version, message=self._problem)
            change = self._settle_lasso(job, False)
        self._log((event,))
        self._set_lasso_status(change)
        return True

    def _finish_generated(self, job: Job, source: Observation, guidance: str, result: GeneratedCandidate,
                          candidate_gray: np.ndarray, outlines: tuple[np.ndarray, ...], epoch: int) -> bool:
        """
        Add a generated candidate to the pool, refit the pool, and try a waiting lasso again.

        Args:
            job (Job): Job that generated the candidate.
            source (Observation): Frame the candidate was generated from.
            guidance (str): Guidance prompt text used.
            result (GeneratedCandidate): Generator result with its bytes.
            candidate_gray (np.ndarray): Output in grayscale, cropped to the canvas.
            outlines (tuple[np.ndarray, ...]): Lines traced from the output, empty when neither outlines nor proposals are on.
            epoch (int): Sketch resets counted when the job started.

        Returns:
            bool: Always True, since the job did work.
        """
        # Make the pooled candidate and note the frame to fit the pool to, unless the runner closed while it was generated.
        with self._lock:
            if self._closed:
                self._running = None
                return True

            at = self._clock()
            seconds = self._seconds(at)
            self._job_durations.append(self._measure_job_seconds(at))
            pooled = PooledCandidate(id=uuid.uuid4().hex, job=job.kind, prompt_version=job.prompt_version, prompt=guidance,
                                     seed=result.seed, source_seconds=source.seconds, after_capture=source.after_capture,
                                     generated_seconds=seconds, result=result, candidate_gray=candidate_gray, fit=None,
                                     outlines=outlines)
            events = [CandidateEvent(kind=CandidateEventKind.GENERATED, seconds_since_start=seconds, candidate=pooled.id,
                                     job=job.kind, prompt_version=job.prompt_version,
                                     generation_seconds=result.timings_seconds["generation"])]

            # A candidate made from a sketch that has since changed too much is dropped as soon as it is generated.
            outdated = epoch != self._sketch_epoch
            change: tuple[int, LassoStatus] | None = None
            if outdated:
                events.append(self._make_drop_event(pooled, DropReason.SKETCH_CHANGED, seconds))
                self._running = None
                self._scheduler.finish_job(job, at, succeeded=True)
                change = self._settle_lasso(job, False)
            settled, reuse, pool = self._settled, self._fitted_to is self._settled, (*self._pool, pooled)

        # Log the dropped candidate and end its job.
        if outdated:
            self._log(events)
            self._set_lasso_status(change)
            return True

        # Fit the pool with the new candidate with no lock held, keeping the fits unless a newer frame settled meanwhile.
        fits = self._fit_pool(pool, settled, reuse)
        lasso: tuple[int, int, Observation] | None = None
        waiting: int | None = None
        with self._lock:
            if self._closed:
                self._running = None
                return True

            # Drop the candidate if a sketch-change reset happened while fitting without the lock.
            outdated = epoch != self._sketch_epoch
            if outdated:
                events.append(self._make_drop_event(pooled, DropReason.SKETCH_CHANGED, seconds))
                self._running = None
                self._scheduler.finish_job(job, self._clock(), succeeded=True)
                change = self._settle_lasso(job, False)
            else:
                if self._settled is settled:
                    self._keep_fits(pool[:-1], settled, fits)
                    pooled = replace(pooled, fit=fits.get(pooled.id)) if fits is not None else pooled

                # The candidate joins the pool, and a full pool replaces its most stale candidate, recorded as dropped.
                kept, dropped = add_to_pool(self._pool, pooled, prompt_version=self._scheduler.prompt_version, fits=self._fits,
                                            max_cost=self._params.max_alignment_cost_pixels, pool_size=self._policy.pool_size)
                self._pool = kept
                events += [self._make_drop_event(candidate, reason, seconds) for candidate, reason in dropped]
                self._fault = None
                lasso, pool, waiting = self._lasso, self._pool, self._scheduler.waiting_lasso
        if outdated:
            self._log(events)
            self._set_lasso_status(change)
            return True

        self._log(events)

        # A waiting lasso tries the pool again now, with no runner lock held, since the drawing takes its own lock.
        resolved = waiting is not None and lasso is not None and lasso[0] == waiting and self._reveal_deferred(lasso, pool)
        with self._lock:
            self._running = None
            if self._closed:
                return True

            self._scheduler.finish_job(job, self._clock(), succeeded=True, resolved_lasso=waiting if resolved else None)
            change = self._settle_lasso(job, resolved)
        self._set_lasso_status(change)
        return True

    def _capture_newest_frame(self, observation: Observation, baseline_capture: int) -> tuple[int, PaperCanvas]:
        """
        Save a capture of the newest frame as a deferred piece's baseline, falling back to the lasso's own capture.

        Args:
            observation (Observation): The lasso's own frame.
            baseline_capture (int): The lasso's own capture number.

        Returns:
            tuple[int, PaperCanvas]: Baseline capture number and its paper canvas.
        """
        # Without a newest frame, the lasso's own capture stays the baseline.
        frame = self._take_frame()
        if frame is None:
            return baseline_capture, observation.canvas

        # A frame whose canvas fails is kept as a failed capture, and the lasso's own capture stays the baseline.
        try:
            capture, canvas = self._drawing.take_reveal_capture(frame.captured, source=frame.source, rotation=frame.rotation,
                                                                frame_age_seconds=frame.frame_age_seconds)
        except SketchLoopError:
            return baseline_capture, observation.canvas

        return capture.number, canvas

    def _reveal_deferred(self, lasso: tuple[int, int, Observation], pool: Sequence[PooledCandidate]) -> bool:
        """
        Reveal a piece for a lasso still waiting, ranked on a fresh capture of the newest frame.

        Args:
            lasso (tuple[int, int, Observation]): Lasso number, its baseline capture, and its frame.
            pool (Sequence[PooledCandidate]): Candidates to rank.

        Returns:
            bool: Whether a piece was revealed.
        """
        # Only a lasso still waiting gets a piece, since Another suggestion or a newer lasso may have settled it meanwhile.
        number, baseline_capture, observation = lasso
        lassos = self._drawing.record.lassos or ()
        if number > len(lassos) or lassos[number - 1].status != LassoStatus.PENDING:
            return False

        # Rank on a new capture of the newest frame, the piece's baseline, so strokes drawn during the wait do not count.
        try:
            baseline_capture, canvas = self._capture_newest_frame(observation, baseline_capture)
            reveal = self._drawing.reveal(number, request=RevealRequest.LASSO, baseline_capture=baseline_capture, canvas=canvas,
                                          candidates=pool)
        except SketchLoopError as error:
            with self._lock:
                self._problem = describe_error(error)
            return False

        return reveal is not None

"""
Framework-free controller and view records that the browser page calls to run and select rounds.
"""

import cv2
import numpy as np
import threading
import time
import uuid

from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Final

from sketchloop.candidate_generators.fake import FakeCandidateGenerator
from sketchloop.candidate_pool import DropReason, JobKind, PoolPolicy
from sketchloop.candidate_runner import CandidateRunner, LiveFrame, RunnerState, describe_error
from sketchloop.candidates import CandidateGenerator
from sketchloop.capture import CapturedSketch, InvalidSketchError, encode_frame, encode_frame_jpeg, load_sketch_file
from sketchloop.domain import (
    ControlValue, Guidance, ImageRef, InvalidSelectionError, Iteration, Rotation, SelectionEvent, SketchLoopError, SketchSource,
    Unavailable, first_line, record_no_selection, select_candidates)
from sketchloop.drawing import INTERVAL_JPEG_QUALITY, GuidedDrawing
from sketchloop.evaluation import Evaluator
from sketchloop.experiments import (SETUP_NOT_MEASURED_REASON, SETUP_REUSED_REASON, CandidateEvent, CaptureRecord, DrawingEnd,
                                    DrawingStudy, ExperimentStore, LassoStatus, PromptSuggestionFailure, PromptSuggestionRecord,
                                    PromptSuggestionStatus, RevealRequest, RoundRecord, RoundStage, RoundStatus, StudyCondition,
                                    SuggestionRecord, check_experiment_name, redact_paths)
from sketchloop.follow import AlignedStrokeFollowDetector, CaptureScores, FollowDetector
from sketchloop.generation import Generator
from sketchloop.preprocessing import (FocusArea, PaperCanvas, Preprocessor, SheetStabilizer, encode_grayscale_png,
                                      find_focus_area_problem, flatten_shading, make_paper_canvas)
from sketchloop.reveal import RevealParams, check_lasso
from sketchloop.session import RoundOutcome, SketchSession
from sketchloop.suggestion import (PromptSuggester, SuggestionError, TemplateSuggester, compute_sketch_signature,
                                   has_sketch_changed)


NO_SKETCH_MESSAGE: Final = "No sketch yet. Take a webcam picture or upload a PNG or JPEG, then generate."
NO_FILES_MESSAGE: Final = "The browser interface shows saved image files, so it needs a store that keeps files in a folder."
NO_DRAWING_MESSAGE: Final = "No drawing is open. Enter an experiment name and start a drawing first."
NO_FRAME_MESSAGE: Final = "No sketch yet. Start the webcam or upload a PNG or JPEG, then try again."
SUGGESTIONS_OFF_MESSAGE: Final = "Suggestions are off in this drawing."
FAKE_CANDIDATES_WARNING: Final = "Suggestions come from the fake candidate generator, which draws test shapes. Use it only for dry runs."  # noqa: E501
TEMPLATE_PROMPTS_WARNING: Final = 'Prompt suggestions come from the fixed style templates, which do not look at the drawing. Set [prompt_suggester] name = "florence" for a study.'  # noqa: E501
DEFAULT_CANVAS_SIZE: Final = (512, 360)  # Paper frame width and height, A4 or Letter in landscape on the latent grid
DEFAULT_SAVE_INTERVAL_SECONDS: Final = 2.0
CAPTURE_DUE_SHARE: Final = 0.8  # An interval capture is due once this share of the interval passed, so timer jitter skips none
STALE_DRAWING_MESSAGE: Final = "This drawing is no longer open. Reload the page."
NO_INITIAL_PROMPT_MESSAGE: Final = "Enter an Initial prompt that names what you will draw, then start the drawing."
RESTART_STEP: Final = "Finish this drawing and restart SketchLoop."  # Ends every candidate generation problem


class GeneratorReadiness(StrEnum):
    """
    Whether the candidate generator is starting, ready, or failed to start.
    """
    STARTING = "starting"  # Not started yet, or loading its model
    READY = "ready"  # Started and able to generate
    FAILED = "failed"  # Could not start


class RevealOutcome(StrEnum):
    """
    What a lasso or Another suggestion gave the page.
    """
    REVEALED = "revealed"  # A piece is shown
    PREPARING = "preparing"  # No usable candidate yet, one is being generated for this lasso
    NONE = "none"  # Nothing usable here after waiting, or no other candidate for Another suggestion
    UNAVAILABLE = "unavailable"  # The generator cannot run in this drawing


# Outcome of a lasso by its recorded status, which changes when a waiting lasso resolves.
LASSO_OUTCOMES: Final = {
    LassoStatus.PENDING: RevealOutcome.PREPARING,
    LassoStatus.REVEALED: RevealOutcome.REVEALED,
    LassoStatus.NO_CANDIDATE: RevealOutcome.NONE,
    LassoStatus.CANCELLED: RevealOutcome.NONE,
    LassoStatus.FAILED: RevealOutcome.UNAVAILABLE,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class RevealView:
    """
    A lasso's or Another suggestion's outcome as the page shows it.
    """
    drawing: int  # Drawing number
    lasso: int  # Lasso number
    outcome: RevealOutcome  # What the lasso or Another suggestion gave
    reveal: int | None  # Reveal number when revealed
    color: str | None  # Overlay color when revealed
    is_fake: bool  # Whether the fake generator made the candidates


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateStatusView:
    """
    The hidden candidates' state, pool, running job, latest lasso, and problem for the page's status line.
    """
    state: RunnerState | None  # None without AI or outside a drawing
    job_kind: JobKind | None  # Kind of candidate being generated, None when not generating
    pool_count: int  # Candidates ready
    pool_size: int = 0  # Most candidates the pool keeps, 0 without a runner
    job_seconds: float | None = None  # Seconds the running job has taken so far, None when not generating
    typical_job_seconds: float | None = None  # Median seconds of recent candidates, None before the first
    latest_lasso: int | None  # The lasso Another suggestion applies to
    latest_outcome: RevealOutcome | None  # Outcome of the latest lasso, which changes when a waiting lasso resolves
    visible_reveals: int  # Pieces on the overlay
    problem: str | None  # One line for the experimenter's alert, None when nothing is wrong


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateView:
    """
    One candidate as the page shows it: its ID, caption, and stored image.
    """
    candidate_id: str  # Candidate ID sent back when the person selects it
    label: str  # Caption such as "2", "2 (fake backend)", or "2, score 0.812"
    image_path: Path  # Stored candidate image under the round folder


@dataclass(frozen=True, slots=True, kw_only=True)
class RoundView:
    """
    A completed round as the page shows it, including the iteration ID a selection must name.
    """
    number: int  # Round number in the current session
    iteration_id: str  # Iteration ID a selection must name, so a stale page cannot record a choice for another round
    sketch_path: Path  # Sketch the generator received, processed or raw
    candidates: tuple[CandidateView, ...]  # Candidates in display order
    is_fake: bool  # Whether the fake backend produced the images
    generation_seconds: float  # Generation time, without a first model load, which is recorded separately
    total_seconds: float  # Capture plus the round's wall time until its files were saved
    selection: str | None  # "1, 3" or "none" once recorded, None while not recorded


@dataclass(frozen=True, slots=True, kw_only=True)
class HistoryRow:
    """
    One row of the session history: round, status, prompt, and outcome.
    """
    number: int  # Round number
    status: RoundStatus  # complete or failed
    prompt: str | None  # Requested prompt, None when preprocessing failed before a request existed
    outcome: str  # "selected 1, 3", "selected none", "not selected", or "failed during <stage>: <message>"


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureView:
    """
    A saved interval capture as the page may report it.
    """
    drawing: int  # Drawing number in the current session
    number: int  # Capture number in the drawing
    canvas_failed: bool  # Whether the paper canvas could not be made, so the capture holds only the raw frame
    follow: CaptureScores | None  # Alignment to the open suggestion's baseline, None without an open suggestion


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawingView:
    """
    A drawing as the page reports it: its experiment, state, counts, and one line per suggestion.
    """
    number: int  # Drawing number in the current session
    experiment: str | None  # Experiment name of the session, None for a time-named session
    is_open: bool  # Whether the drawing still takes captures and suggestions
    capture_count: int  # Captures saved so far
    suggestion_count: int  # Suggestions so far, shown or failed
    suggestion_lines: tuple[str, ...]  # One line per suggestion, such as "Suggestion 1: 2 parts"
    condition: StudyCondition | None = None  # Study condition, None outside study mode
    suggestions_enabled: bool = True  # Whether the page offers AI help, revealed and prompt suggestions, in this drawing
    started_at: datetime | None = None  # Local start time for the experimenter's status line, None only in page tests
    initial_prompt: str = ""  # Initial prompt fixed at Start
    guidance_prompt: str = ""  # Latest saved Guidance prompt, empty until edited
    latest_suggestion_failed: bool = False  # Whether the latest suggestion failed, so the page can word it for the participant


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReceivedFrame:
    """
    The newest frame the controller received, kept as a deferred piece's baseline.
    """
    sketch: Path | np.ndarray  # Webcam frame or uploaded file as the page sent it
    source: SketchSource  # Where it came from
    rotation: int  # Degrees to turn it clockwise
    frame_age_seconds: float | None  # Age of a webcam frame when it arrived, None for other sources
    arrived_seconds: float  # time.monotonic() when the controller received it


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptSuggestionView:
    """
    A recorded prompt suggestion as the page writes it into its prompt box.
    """
    suggestion_id: str  # ID the page keeps with its prompt box and sends back with each use
    text: str  # Suggested prompt to write into the box


def add_next_step(problem: str) -> str:
    """
    End a candidate generation problem as a sentence and add the experimenter's next step.
    """
    # End the problem as a sentence, then tell the experimenter what to do.
    sentence = problem if problem.endswith((".", "!", "?")) else f"{problem}."
    return f"{sentence} {RESTART_STEP}"


def count_parts(count: int) -> str:
    """
    Say a count of colored parts in words, such as "1 colored part" or "3 colored parts".
    """
    return f"{count} colored part" if count == 1 else f"{count} colored parts"


def describe_suggestion(suggestion: SuggestionRecord) -> str:
    """
    Summarize a suggestion in one line: its part count, no new strokes, or its failure.
    """
    if suggestion.failure is not None:
        return f"Suggestion {suggestion.number}: failed during {suggestion.failure.stage}: {suggestion.failure.message}"

    parts = len(suggestion.result.parts)
    return f"Suggestion {suggestion.number}: {count_parts(parts) if parts else 'no new strokes'}"


def build_drawing_view(drawing: GuidedDrawing, experiment: str | None) -> DrawingView:
    """
    Turn a drawing into the view the page reports.

    Args:
        drawing (GuidedDrawing): The drawing.
        experiment (str | None): Experiment name of its session, or None.

    Returns:
        DrawingView: The drawing as the page reports it.
    """
    record = drawing.record
    return DrawingView(number=record.number, experiment=experiment, is_open=drawing.is_open, capture_count=len(record.captures),
                       suggestion_count=len(record.suggestions),
                       suggestion_lines=tuple(describe_suggestion(suggestion) for suggestion in record.suggestions),
                       condition=record.study.condition if record.study else None,
                       suggestions_enabled=record.suggestions_enabled, started_at=record.started_at.astimezone(),
                       initial_prompt=record.initial_prompt or "", guidance_prompt=record.guidance_prompt,
                       latest_suggestion_failed=bool(record.suggestions) and record.suggestions[-1].failure is not None)


def describe_selection(iteration: Iteration, selection: SelectionEvent) -> str:
    """
    Turn a selection into the candidate numbers shown in the table, such as "1, 3", or "none" when nothing was picked.
    """
    selected_ids = selection.selected_candidate_ids
    chosen = [str(candidate.index + 1) for candidate in iteration.result.candidates if candidate.id in selected_ids]
    return ", ".join(chosen) or "none"


def label_candidate(number: int, is_fake: bool, score: float | None) -> str:
    """
    Caption a candidate with its 1-based number, a fake-backend note, and its score when there is one.
    """
    fake_note = " (fake backend)" if is_fake else ""
    score_note = "" if score is None else f", score {score:.3f}"
    return f"{number}{fake_note}{score_note}"


def build_round_view(outcome: RoundOutcome, selections: Mapping[str, SelectionEvent]) -> RoundView:
    """
    Turn a completed round into the view the page shows, with captions and the recorded selection.

    Args:
        outcome (RoundOutcome): The completed round.
        selections (Mapping[str, SelectionEvent]): Recorded selections by iteration ID.

    Returns:
        RoundView: The round as the page shows it.
    """
    iteration = outcome.iteration
    is_fake = iteration.result.backend.is_fake
    candidates = tuple(CandidateView(candidate_id=candidate.id, image_path=outcome.folder / candidate.image.path,
                                     label=label_candidate(candidate.index + 1, is_fake, outcome.scores.get(candidate.id)))
                       for candidate in iteration.result.candidates)
    selection = selections.get(iteration.id)
    return RoundView(number=outcome.number, iteration_id=iteration.id, sketch_path=outcome.folder / iteration.request.sketch.path,
                     candidates=candidates, is_fake=is_fake, generation_seconds=outcome.timings_seconds[RoundStage.GENERATION],
                     total_seconds=outcome.total_seconds,
                     selection=None if selection is None else describe_selection(iteration, selection))


def build_history_row(record: RoundRecord) -> HistoryRow:
    """
    Summarize a saved round for the history table, as its selection or its failure.

    Args:
        record (RoundRecord): Saved round, complete or failed.

    Returns:
        HistoryRow: The round's history row.
    """
    # Describe a failure by its stage and message, and a completed round by its selection.
    if record.failure is not None:
        outcome = f"failed during {record.failure.stage}: {record.failure.message}"
    elif record.selection is not None:
        outcome = f"selected {describe_selection(record.iteration, record.selection)}"
    else:
        outcome = "not selected"

    prompt = record.request.guidance.prompt if record.request is not None else None
    return HistoryRow(number=record.number, status=record.status, prompt=prompt, outcome=outcome)


def build_capture_view(drawing_number: int, capture: CaptureRecord) -> CaptureView:
    """
    Turn a saved interval capture into the view the page may report.
    """
    return CaptureView(drawing=drawing_number, number=capture.number, canvas_failed=capture.failure is not None,
                       follow=capture.follow)


def encode_browser_frame(frame: np.ndarray, jpeg_quality: int | None) -> tuple[ImageRef, bytes]:
    """
    Encode a camera frame as PNG, or as JPEG at the given quality.
    """
    return encode_frame(frame) if jpeg_quality is None else encode_frame_jpeg(frame, jpeg_quality)


def capture_browser_sketch(sketch: Path | np.ndarray, jpeg_quality: int | None = None) -> CapturedSketch:
    """
    Load an uploaded file, or encode a camera frame in OpenCV channel order, and time it as the capture stage.

    Args:
        sketch (Path | np.ndarray): Uploaded sketch file, or a webcam frame from the browser.
        jpeg_quality (int | None, optional): JPEG quality for a camera frame, or None for PNG. Defaults to None.

    Returns:
        CapturedSketch: The raw sketch, its bytes, and how long loading or encoding took.
    """
    started = time.perf_counter()
    is_frame = isinstance(sketch, np.ndarray)
    image, payload = encode_browser_frame(sketch, jpeg_quality) if is_frame else load_sketch_file(sketch)
    return CapturedSketch(image=image, payload=payload, capture_seconds=time.perf_counter() - started)


def name_sheet_source(sketch: Path | np.ndarray) -> str:
    """
    Name the sheet's source: the webcam for frames, or the file path for an upload.
    """
    # Webcam frames share one camera view, while each uploaded file is its own photo.
    return SketchSource.WEBCAM if isinstance(sketch, np.ndarray) else str(sketch)


class AppController:
    """
    Framework-free service the browser UI calls: one loaded generator and the current session, shared by all tabs.
    """
    def __init__(self, generator: Generator, store: ExperimentStore, evaluator: Evaluator | None = None, *,
                 preprocessor: Preprocessor | None = None, suggester: PromptSuggester | None = None,
                 generator_setup_seconds: float | Unavailable = Unavailable(SETUP_NOT_MEASURED_REASON),
                 canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE,
                 save_interval_seconds: float = DEFAULT_SAVE_INTERVAL_SECONDS,
                 follow_detector: FollowDetector | None = None, candidate_generator: CandidateGenerator | None = None,
                 pool_policy: PoolPolicy = PoolPolicy(), reveal_params: RevealParams = RevealParams()) -> None:
        """
        Connect the shared generators, storage, drawing settings, and session state.

        Args:
            generator (Generator): Image generator reused by the session.
            store (ExperimentStore): Record and artifact storage.
            evaluator (Evaluator | None): Candidate evaluator or None for the default.
            preprocessor (Preprocessor | None): Sketch preprocessor or None for the default.
            suggester (PromptSuggester | None): Prompt suggester or None for the default.
            generator_setup_seconds (float | Unavailable): Generator construction time in seconds or an unavailable
                reason.
            canvas_size (tuple[int, int]): Canvas width and height in pixels.
            save_interval_seconds (float): Seconds between saved drawing captures.
            follow_detector (FollowDetector | None): Follow detector or None for the default.
            candidate_generator (CandidateGenerator | None): Hidden-candidate generator or None for the fake.
            pool_policy (PoolPolicy): Candidate pool policy of AI drawings.
            reveal_params (RevealParams): Reveal settings of AI drawings.

        Returns:
            None: No return value.
        """
        # The page shows candidates from their saved files, so refuse a store that keeps none.
        if store.root is None:
            raise SketchLoopError(NO_FILES_MESSAGE)

        self.generator = generator
        self.store = store
        self.evaluator = evaluator
        self.preprocessor = preprocessor
        self.suggester = suggester or TemplateSuggester()
        self.canvas_size = canvas_size
        self.save_interval_seconds = save_interval_seconds
        self.follow_detector = follow_detector or AlignedStrokeFollowDetector()
        self.candidate_generator = candidate_generator or FakeCandidateGenerator()
        self.pool_policy = pool_policy
        self.reveal_params = reveal_params
        self._runner: CandidateRunner | None = None  # Runner of the open AI drawing with hidden candidates
        self._newest_frame: ReceivedFrame | None = None  # Newest frame of the open drawing, a deferred piece's baseline
        self._latest_reveal: tuple[int, RevealOutcome] | None = None  # Latest lasso and what the page was told about it
        self._readiness_lock = threading.Lock()
        self._generator_starter: threading.Thread | None = None  # Thread that starts the candidate generator, once
        self._generator_readiness = GeneratorReadiness.STARTING
        self._generator_problem: str | None = None  # Why the candidate generator could not start
        self._capture_lock = threading.Lock()
        self._canvas_lock = threading.Lock()  # One canvas is made at a time, so a frame's second reader waits and reuses it
        self._latest_canvas: tuple[Path | np.ndarray, tuple[object, ...], PaperCanvas] | None = None  # Frame, settings, canvas
        self._observer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observe")  # Runs the runner's watch off the page
        self._observing: Future[None] | None = None  # The runner's watch of the newest preview, while it runs
        self.sheet_stabilizer = SheetStabilizer()  # Holds the sheet every canvas is cut by while the setup stays still
        self.focus_area: FocusArea | None = None  # Area of the turned frame the next drawing looks for the sheet in, None for all
        self.generation_paused = False  # Whether the person paused generating suggestion images
        self._sheet_setup: tuple[str, int, tuple[int, int]] | None = None  # Source, rotation, and canvas size of the held sheet
        self._suggestions: tuple[str, ...] = ()
        self._suggestion_index = 0
        self._suggested_signature: np.ndarray | None = None
        self.session = SketchSession(generator, store, evaluator, preprocessor=preprocessor,
                                     generator_setup_seconds=generator_setup_seconds)

    @property
    def max_candidates(self) -> int:
        """
        Return the most candidates the backend can make in one round.
        """
        return self.generator.capabilities.max_candidates

    def describe_backend(self) -> str:
        """
        Return the backend's one-sentence description for the page header.
        """
        return self.generator.describe()

    def _check_round_inputs(self, sketch: Path | np.ndarray | None, source: SketchSource, prompt: str, rotation: int,
                            use_raw: bool, frame_age_seconds: float | None) -> None:
        """
        Validate generation inputs before capturing or loading a sketch.

        Args:
            sketch (Path | np.ndarray | None): Sketch path or captured frame.
            source (SketchSource): Sketch input source.
            prompt (str): Prompt text as supplied by the caller.
            rotation (int): Clockwise rotation in degrees.
            use_raw (bool): Whether to keep the sketch without preprocessing.
            frame_age_seconds (float | None): Age of the captured frame in seconds or None.

        Returns:
            None: No return value.
        """
        # Refuse a missing sketch, a blank prompt, rotation settings that preprocessing cannot apply, and a misplaced age.
        if sketch is None:
            raise InvalidSketchError(NO_SKETCH_MESSAGE)

        if not prompt.strip():
            raise SketchLoopError("Enter a prompt, then generate.")

        if rotation not in list(Rotation):
            raise SketchLoopError(f"Rotation must be one of 0, 90, 180, or 270, got {rotation}.")

        if rotation and use_raw:
            raise SketchLoopError("Rotation cannot be combined with the raw sketch option, which skips preprocessing.")

        if frame_age_seconds is not None and source != SketchSource.WEBCAM:
            raise SketchLoopError(f"Only a streamed webcam frame has a frame age, got source {source}. Pass no frame age.")

    def preview_sketch(self, sketch: Path | np.ndarray | None, rotation: int, use_raw: bool) -> bytes | None:
        """
        Return the encoded sketch a round would give the generator now, preprocessed unless raw, without saving anything.

        Args:
            sketch (Path | np.ndarray | None): Sketch file, camera frame in OpenCV channel order, or None when missing.
            rotation (int): Degrees to turn the sketch clockwise before processing.
            use_raw (bool): Show the raw sketch, which skips preprocessing.

        Returns:
            bytes | None: The sketch's encoded bytes, or None when there is no sketch or preprocessing finds no drawing.
        """
        if sketch is None:
            return None

        # Encode or load the sketch as a round would, and preprocess it with the session's preprocessor.
        try:
            _, payload = encode_frame(sketch) if isinstance(sketch, np.ndarray) else load_sketch_file(sketch)
            return payload if use_raw else self.session.preprocessor.preprocess(payload, rotation).payload
        except (SketchLoopError, OSError):
            return None

    def _find_open_drawing(self) -> GuidedDrawing | None:
        """
        Return the latest drawing only while it is open.
        """
        # Only the session's latest drawing can be open.
        drawings = self.session.drawings
        return drawings[-1] if drawings and drawings[-1].is_open else None

    def _check_prompt_suggestions_allowed(self) -> None:
        """
        Refuse prompt suggestions when AI help is disabled for the open drawing.

        Returns:
            None: No return value.
        """
        # The open drawing decides whether AI help is offered, and outside a drawing it always is.
        drawing = self._find_open_drawing()
        if drawing is not None and not drawing.record.suggestions_enabled:
            raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

    def _record_failed_prompt_suggestion(self, requested_at: datetime, seconds: float,
                                         error: Exception) -> PromptSuggestionFailure:
        """
        Record a failed prompt request with a redacted error and elapsed seconds.

        Args:
            requested_at (datetime): Timezone-aware request time.
            seconds (float): Elapsed time in seconds.
            error (Exception): Failure to describe or record.

        Returns:
            PromptSuggestionFailure: Redacted failure saved with the prompt request.
        """
        # Record the failed press with the error's class and first line, paths redacted, in the drawing or for the next round.
        failure = PromptSuggestionFailure(error=type(error).__name__, message=redact_paths(first_line(error)))
        record = PromptSuggestionRecord(number=1, id=uuid.uuid4().hex, status=PromptSuggestionStatus.FAILED,
                                        requested_at=requested_at, shown_at=None, suggester=self.suggester.identity, text=None,
                                        list_position=None, ran_suggester=True, suggester_seconds=seconds, after_capture=None,
                                        failure=failure)
        self.session.record_prompt_suggestion(record)
        return failure

    def _run_prompt_suggester(self, payload: bytes, requested_at: datetime) -> tuple[tuple[str, ...], float]:
        """
        Run and time prompt suggestions, recording failures before reporting them.

        Args:
            payload (bytes): Encoded image bytes.
            requested_at (datetime): Timezone-aware request time.

        Returns:
            tuple[tuple[str, ...], float]: Suggested prompts and elapsed inference seconds.
        """
        # Run and time the suggester, recording a failure before passing it on as one line.
        started = time.perf_counter()
        try:
            suggestions = tuple(self.suggester.suggest(payload))
            if not suggestions:
                raise SuggestionError("The prompt suggester returned no prompts. Retry, or type a prompt.")
        except SketchLoopError as error:
            self._record_failed_prompt_suggestion(requested_at, time.perf_counter() - started, error)
            raise
        except Exception as error:
            failure = self._record_failed_prompt_suggestion(requested_at, time.perf_counter() - started, error)
            raise SuggestionError(f"Prompt suggestion failed: {failure.message.rstrip('.')}. Retry, or type a prompt.") from error

        return suggestions, time.perf_counter() - started

    def request_prompt_suggestion(self, sketch: Path | np.ndarray | None, rotation: int, use_raw: bool) -> PromptSuggestionView:
        """
        Suggest one style prompt for the current sketch, the next style each time for the same drawing, and record it.

        Args:
            sketch (Path | np.ndarray | None): Sketch file, camera frame in OpenCV channel order, or None when missing.
            rotation (int): Degrees to turn the sketch clockwise before processing.
            use_raw (bool): Suggest from the raw sketch, which skips preprocessing.

        Returns:
            PromptSuggestionView: The suggested prompt and the ID the page sends back with the prompt it is written into.
        """
        # Refuse in a drawing without AI help, then compare raw frames, since preprocessing makes camera noise look like a change.
        self._check_prompt_suggestions_allowed()
        requested_at = datetime.now(timezone.utc)
        raw_payload = self.preview_sketch(sketch, rotation, True)
        if raw_payload is None:
            raise InvalidSketchError(NO_SKETCH_MESSAGE)

        # Caption a changed drawing as the generator would see it, falling back to the raw sketch when preprocessing finds none.
        signature = compute_sketch_signature(raw_payload)
        ran_suggester = has_sketch_changed(self._suggested_signature, signature) or not self._suggestions
        if ran_suggester:
            payload = raw_payload if use_raw else self.preview_sketch(sketch, rotation, False) or raw_payload
            suggestions, seconds = self._run_prompt_suggester(payload, requested_at)
            position = 0
        else:
            suggestions, seconds = self._suggestions, None
            position = (self._suggestion_index + 1) % len(suggestions)

        # Record the press, then keep the list, so a failed save leaves the next press where this one started.
        shown = PromptSuggestionRecord(number=1, id=uuid.uuid4().hex, status=PromptSuggestionStatus.SHOWN,
                                       requested_at=requested_at, shown_at=datetime.now(timezone.utc),
                                       suggester=self.suggester.identity, text=suggestions[position], list_position=position,
                                       ran_suggester=ran_suggester, suggester_seconds=seconds, after_capture=None, failure=None)
        recorded = self.session.record_prompt_suggestion(shown)
        self._suggestions, self._suggestion_index, self._suggested_signature = suggestions, position, signature
        return PromptSuggestionView(suggestion_id=recorded.id, text=suggestions[position])

    def describe_prompt_suggester(self) -> str:
        """
        Name the prompt suggester in one sentence for the experimenter, by its model or why it has none.
        """
        model = self.suggester.identity.model_id
        return f"Prompt suggestions: {model.reason if isinstance(model, Unavailable) else model}."

    def list_stand_in_warnings(self, *, include_prompt_suggester: bool = True) -> tuple[str, ...]:
        """
        Warn about each suggester that stands in for a real one, so a study does not run with them by mistake.

        Args:
            include_prompt_suggester (bool, optional): Also warn about template prompt suggestions. Defaults to True.

        Returns:
            tuple[str, ...]: One warning per stand-in, empty when none is used.
        """
        show_templates = include_prompt_suggester and isinstance(self.suggester, TemplateSuggester)
        warnings = (FAKE_CANDIDATES_WARNING if self.candidate_generator.identity.is_fake else None,
                    TEMPLATE_PROMPTS_WARNING if show_templates else None)
        return tuple(warning for warning in warnings if warning is not None)

    def run_round(self, sketch: Path | np.ndarray | None, source: SketchSource, prompt: str, *, n_candidates: int,
                  seed: int | None = None, rotation: int = Rotation.DEG_000, use_raw: bool = False,
                  frame_age_seconds: float | None = None, controls: Mapping[str, ControlValue] | None = None,
                  prompt_suggestion_id: str | None = None) -> RoundView:
        """
        Check the inputs, then run a round from a sketch file or a camera frame and return its view.

        Args:
            sketch (Path | np.ndarray | None): Sketch file, camera frame in OpenCV channel order, or None when missing.
            source (SketchSource): Where the sketch came from, recorded with the round.
            prompt (str): Style prompt, recorded as typed.
            n_candidates (int): Number of candidates to generate.
            seed (int | None, optional): Base seed, or None for the backend default. Defaults to None.
            rotation (int, optional): Degrees to turn the sketch clockwise before processing. Defaults to 0.
            use_raw (bool, optional): Generate from the raw sketch and skip preprocessing. Defaults to False.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame when the round was taken, only for
                the webcam source. Defaults to None.
            controls (Mapping[str, ControlValue] | None, optional): Requested backend controls, such as steps, or None
                for the backend defaults. Defaults to None.
            prompt_suggestion_id (str | None, optional): ID of the prompt suggestion the page wrote into its prompt box, or
                None. Defaults to None.

        Returns:
            RoundView: The completed round.
        """
        # Check the inputs before reading any file, so a bad request writes nothing.
        self._check_round_inputs(sketch, source, prompt, rotation, use_raw, frame_age_seconds)

        # Load and time a sketch file or a camera frame, keeping the prompt as typed and recording the requested controls.
        captured = capture_browser_sketch(sketch)
        guidance = Guidance(prompt=prompt, controls=controls or {})
        outcome = self.session.run_round(captured.image, captured.payload, guidance, source=source,
                                         rotation=rotation, use_raw=use_raw, n_candidates=n_candidates, seed=seed,
                                         capture_seconds=captured.capture_seconds, frame_age_seconds=frame_age_seconds,
                                         prompt_suggestion_id=prompt_suggestion_id)
        return build_round_view(outcome, self.session.selections)

    def record_selection(self, iteration_id: str | None, candidate_ids: Sequence[str]) -> RoundView:
        """
        Record the person's choice for the round the page showed, refusing a stale page or a second choice.

        Args:
            iteration_id (str | None): Iteration ID of the round the page showed, or None when it showed none.
            candidate_ids (Sequence[str]): Chosen candidate IDs, empty for an explicit choice of none.

        Returns:
            RoundView: The round with its recorded selection.
        """
        if not self.session.rounds:
            raise InvalidSelectionError("No round to select from yet. Generate first.")

        # Accept a selection only for the exact round the page showed, even across sessions, and only once.
        latest = self.session.rounds[-1]
        if iteration_id != latest.iteration.id:
            raise InvalidSelectionError(f"This page shows an older round. Reload the page to see round {latest.number}.")

        if latest.iteration.id in self.session.selections:
            raise InvalidSelectionError(f"Round {latest.number} already has a recorded selection. Generate the next round.")

        # Nothing ticked is an explicit choice of none.
        chosen_ids = list(candidate_ids)
        selection = select_candidates(latest.iteration, chosen_ids) if chosen_ids else record_no_selection(latest.iteration)
        self.session.record_selection(selection)
        return build_round_view(latest, self.session.selections)

    def latest_round(self) -> RoundView | None:
        """
        Return the latest completed round's view, or None before the first, so a reload shows it again.
        """
        return build_round_view(self.session.rounds[-1], self.session.selections) if self.session.rounds else None

    def list_history(self) -> tuple[HistoryRow, ...]:
        """
        List the current session's rounds, including failed ones, in order.
        """
        return tuple(build_history_row(record) for record in self.session.records)

    def _end_open_drawing(self) -> None:
        """
        End the current drawing without a final capture when replacing its session.

        Returns:
            None: No return value.
        """
        # End an open drawing without a final capture, since the session it belongs to is being replaced.
        drawing = self._find_open_drawing()
        if drawing is not None:
            drawing.finish(None, end=DrawingEnd.NEW_SESSION, candidate_events=self._list_runner_drops())
            self._close_runner(None)

    def _list_runner_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Return the drop events the open runner's close would give now, or none without a runner.
        """
        return self._runner.list_finish_drops() if self._runner is not None else ()

    def _close_runner(self, drawing: GuidedDrawing | None) -> None:
        """
        Stop the runner and log its dropped candidates with the given drawing, when one is given.
        """
        # Stop the runner and keep its dropped candidates as events for the drawing's next save, when one is given.
        runner, self._runner = self._runner, None
        if runner is not None:
            events = runner.close()
            if drawing is not None:
                drawing.log_candidate_events(events)

    def _follow_sheet_setup(self, sketch: Path | np.ndarray, rotation: int, canvas_size: tuple[int, int]) -> None:
        """
        Forget the held sheet when the source, rotation, or canvas size changes, since the sheet then moves.
        """
        # Forget the held sheet when the source, rotation, or canvas size changes, since the sheet then moves in the frame.
        setup = (name_sheet_source(sketch), rotation, canvas_size)
        if setup != self._sheet_setup:
            self._sheet_setup = setup
            self.sheet_stabilizer.reset()

    def _check_drawing_inputs(self, sketch: Path | np.ndarray | None, source: SketchSource, rotation: int,
                              frame_age_seconds: float | None) -> GuidedDrawing:
        """
        Require an open drawing and valid capture inputs before reading the sketch.

        Args:
            sketch (Path | np.ndarray | None): Sketch path or captured frame.
            source (SketchSource): Sketch input source.
            rotation (int): Clockwise rotation in degrees.
            frame_age_seconds (float | None): Age of the captured frame in seconds or None.

        Returns:
            GuidedDrawing: The current open drawing after input validation.
        """
        # Refuse a missing drawing or frame, a rotation preprocessing cannot apply, and a misplaced age, before reading anything.
        drawing = self._find_open_drawing()
        if drawing is None:
            raise SketchLoopError(NO_DRAWING_MESSAGE)

        if sketch is None:
            raise InvalidSketchError(NO_FRAME_MESSAGE)

        if rotation not in list(Rotation):
            raise SketchLoopError(f"Rotation must be one of 0, 90, 180, or 270, got {rotation}.")

        if frame_age_seconds is not None and source != SketchSource.WEBCAM:
            raise SketchLoopError(f"Only a streamed webcam frame has a frame age, got source {source}. Pass no frame age.")

        self._follow_sheet_setup(sketch, rotation, (drawing.record.canvas_width, drawing.record.canvas_height))
        return drawing

    def set_canvas_orientation(self, orientation: str, guidance_prompt: str | None = None) -> DrawingView | None:
        """
        Reorder the canvas sides, and restart an open drawing in the new orientation, since a drawing keeps one canvas size.

        Args:
            orientation (str): Landscape for a wide canvas or Portrait for a tall canvas.
            guidance_prompt (str | None, optional): Not used, since the drawing keeps its saved Guidance versions.
                Defaults to None.

        Returns:
            DrawingView | None: The new drawing when an open drawing was restarted, else None.
        """
        if orientation not in ("Landscape", "Portrait"):
            raise SketchLoopError("Choose Landscape or Portrait.")

        # Preserve the configured side lengths, including square canvases, and change only their order.
        short_side, long_side = sorted(self.canvas_size)
        wanted = (short_side, long_side) if orientation == "Portrait" else (long_side, short_side)
        drawing = self._find_open_drawing()
        if drawing is None or wanted == self.canvas_size:
            self.canvas_size = wanted
            return None

        return self._restart_drawing(drawing, canvas_size=wanted, focus_area=self.focus_area)

    def set_focus_area(self, focus_area: FocusArea | None) -> DrawingView | None:
        """
        Look for the sheet only in an area of the turned camera frame, and restart an open drawing, which keeps one area.

        Args:
            focus_area (FocusArea | None): Left, top, width, and height as fractions of the turned frame, or None for the
                whole frame.

        Returns:
            DrawingView | None: The new drawing when an open drawing was restarted, else None.
        """
        # Refuse an area that does not fit in the frame, such as one sent by an old page.
        problem = find_focus_area_problem(focus_area) if focus_area is not None else None
        if problem is not None:
            raise SketchLoopError(f"The focus area {problem}. Draw it again on the camera view.")

        # Find the sheet anew in the new area, and restart an open drawing, since its captures must share one area.
        focus_area = tuple(float(value) for value in focus_area) if focus_area is not None else None
        drawing = self._find_open_drawing()
        if drawing is None or focus_area == self.focus_area:
            self.focus_area = focus_area
            self.sheet_stabilizer.reset()
            return None

        return self._restart_drawing(drawing, canvas_size=self.canvas_size, focus_area=focus_area)

    def _restart_drawing(self, drawing: GuidedDrawing, *, canvas_size: tuple[int, int],
                         focus_area: FocusArea | None) -> DrawingView:
        """
        Finish the open drawing as restarted, then open the next drawing of the same experiment with the same condition and
        Initial prompt at the given canvas size and focus area.

        Args:
            drawing (GuidedDrawing): The open drawing.
            canvas_size (tuple[int, int]): Canvas width and height of the next drawing.
            focus_area (FocusArea | None): Focus area of the next drawing, or None for the whole frame.

        Returns:
            DrawingView: The new drawing.
        """
        # Finish the open drawing as it is, so a failed save changes nothing, then apply the change and open the next drawing.
        record, session = drawing.record, self.session
        drawing.finish(None, end=DrawingEnd.RESTARTED, candidate_events=self._list_runner_drops())
        self._close_runner(None)
        self.sheet_stabilizer.reset()
        self.canvas_size, self.focus_area = canvas_size, focus_area
        restarted = self._start_candidate_drawing(session, record.suggestions_enabled, record.study, record.initial_prompt)
        return build_drawing_view(restarted, session.name)

    def start_drawing(self, name: str, condition: StudyCondition | None = None, *, initial_prompt: str) -> DrawingView:
        """
        Start a named experiment as a new session folder and open its first drawing, as a study drawing when given a condition.

        Args:
            name (str): Experiment name, such as participant1_car, which also names the session folder.
            condition (StudyCondition | None, optional): Study condition, where without AI the drawing offers no suggestions, or
                None outside study mode. Defaults to None.
            initial_prompt (str): Initial prompt naming what will be drawn, required and fixed for the drawing.

        Returns:
            DrawingView: The open drawing as the page shows it.
        """
        # Check the name, condition, and Initial prompt, then claim the name, so a refusal leaves the current drawing open.
        name = check_experiment_name(name)
        study = DrawingStudy(condition=condition) if condition is not None else None
        if not initial_prompt.strip():
            raise SketchLoopError(NO_INITIAL_PROMPT_MESSAGE)

        # A session that saved nothing has not recorded the generator's setup yet, so the named session records it instead.
        unsaved = self.session.session_record is None
        setup_seconds = self.session.generator_setup_seconds if unsaved else Unavailable(SETUP_REUSED_REASON)
        session = SketchSession(self.generator, self.store, self.evaluator, preprocessor=self.preprocessor,
                                generator_setup_seconds=setup_seconds, name=name)

        # End the open drawing, then start drawing 1 of the named session, with no AI help without AI.
        self._end_open_drawing()
        self.session = session
        offers_ai = study is None or study.condition == StudyCondition.AI
        drawing = self._start_candidate_drawing(session, offers_ai, study, initial_prompt)

        # Forget the cached prompt list, so the first prompt suggestion of the experiment runs the suggester.
        self._suggestions, self._suggestion_index, self._suggested_signature = (), 0, None
        return build_drawing_view(drawing, session.name)

    def _start_candidate_drawing(self, session: SketchSession, offers_ai: bool, study: DrawingStudy | None,
                                 initial_prompt: str) -> GuidedDrawing:
        """
        Start the session's next drawing at the current canvas size, with its own candidate runner when it offers AI.

        Args:
            session (SketchSession): Session the drawing belongs to.
            offers_ai (bool): Whether the drawing gets hidden candidates.
            study (DrawingStudy | None): Study condition or None.
            initial_prompt (str): Initial prompt fixed for the drawing.

        Returns:
            GuidedDrawing: The open drawing.
        """
        # A drawing gets hidden candidates only with AI, generated by its own runner thread from Start.
        width, height = self.canvas_size
        generator = self.candidate_generator if offers_ai else None
        drawing = session.start_drawing(generator, canvas_width=width, canvas_height=height,
                                        save_interval_seconds=self.save_interval_seconds, follow_detector=self.follow_detector,
                                        study=study, initial_prompt=initial_prompt, pool_policy=self.pool_policy,
                                        reveal_params=self.reveal_params, sheet_stabilizer=self.sheet_stabilizer,
                                        focus_area=self.focus_area)
        self._latest_reveal, self._newest_frame = None, None
        if generator is not None:
            self._runner = CandidateRunner(generator, drawing, self.pool_policy, self.reveal_params, self.follow_detector,
                                           take_frame=self._take_newest_frame)
            self._runner.set_paused(self.generation_paused)
            self._runner.start_thread()
        return drawing

    def _remember_frame(self, sketch: Path | np.ndarray, source: SketchSource, rotation: int,
                        frame_age_seconds: float | None) -> None:
        """
        Keep the frame as the newest one, with the time it arrived.
        """
        self._newest_frame = ReceivedFrame(sketch=sketch, source=source, rotation=rotation, frame_age_seconds=frame_age_seconds,
                                           arrived_seconds=time.monotonic())

    def _take_newest_frame(self) -> LiveFrame | None:
        """
        Encode the newest frame as PNG, as a lasso's frame is, aging a webcam frame by the time since it arrived.

        Returns:
            LiveFrame | None: The newest frame, or None before any arrived in this drawing.
        """
        # Encode the newest frame as PNG, as a lasso's frame is, aging a webcam frame by the time since it arrived.
        newest = self._newest_frame
        if newest is None:
            return None

        age = newest.frame_age_seconds
        age = age + time.monotonic() - newest.arrived_seconds if age is not None else None
        return LiveFrame(captured=capture_browser_sketch(newest.sketch), source=newest.source, rotation=newest.rotation,
                         frame_age_seconds=age)

    def _find_shown_drawing(self, experiment: str | None, drawing_number: int) -> GuidedDrawing:
        """
        Return the open drawing, refusing a tab that shows another experiment or drawing.

        Args:
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            GuidedDrawing: The open drawing the tab shows.
        """
        # Refuse a call from a tab that shows another experiment or drawing than the open one.
        drawing = self._find_open_drawing()
        if drawing is None or self.session.name != experiment or drawing.record.number != drawing_number:
            raise SketchLoopError(STALE_DRAWING_MESSAGE)

        return drawing

    def _find_runner(self, experiment: str | None, drawing_number: int) -> tuple[GuidedDrawing, CandidateRunner]:
        """
        Return the tab's open drawing and its candidate runner, refusing a drawing without hidden candidates.

        Args:
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            tuple[GuidedDrawing, CandidateRunner]: The open drawing and its runner.
        """
        # Reveals need the tab's open drawing and its runner, which only an AI drawing with hidden candidates has.
        drawing = self._find_shown_drawing(experiment, drawing_number)
        if self._runner is None:
            raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

        return drawing, self._runner

    def reset_suggestions(self, experiment: str | None, drawing_number: int) -> None:
        """
        Clear the shown pieces and every hidden candidate of the open AI drawing, and start generating from the beginning.

        Args:
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            None: No return value.
        """
        # End the visible pieces, then replace the runner with a new one, which starts with a fresh batch.
        drawing, runner = self._find_runner(experiment, drawing_number)
        drawing.clear_reveals()
        drawing.log_candidate_events(runner.close(DropReason.RESET))
        self._latest_reveal = None
        self._runner = CandidateRunner(self.candidate_generator, drawing, self.pool_policy, self.reveal_params,
                                       self.follow_detector, take_frame=self._take_newest_frame)
        self._runner.set_paused(self.generation_paused)
        self._runner.start_thread()

    def set_generation_paused(self, paused: bool) -> None:
        """
        Pause or resume generating suggestion images, keeping the ready ones, for this drawing and the ones after it.
        """
        self.generation_paused = paused
        if self._runner is not None:
            self._runner.set_paused(paused)

    def save_guidance_prompt(self, guidance_prompt: str, experiment: str | None, drawing_number: int) -> None:
        """
        Save the Guidance prompt as a version of the tab's drawing, which the runner uses once it has settled.

        Args:
            guidance_prompt (str): Guidance prompt text as typed.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            None: No return value.
        """
        # Save the edit as a Guidance prompt version, which the runner uses once it has settled.
        drawing = self._find_shown_drawing(experiment, drawing_number)
        version = drawing.save_guidance_prompt(guidance_prompt)
        if self._runner is not None:
            self._runner.adopt_prompt(version, guidance_prompt)

    def _build_reveal_view(self, drawing: GuidedDrawing, lasso: int, outcome: RevealOutcome, reveal: int | None) -> RevealView:
        """
        Remember the outcome for the status line and describe it for the page.

        Args:
            drawing (GuidedDrawing): Open drawing.
            lasso (int): Lasso number.
            outcome (RevealOutcome): What the lasso or Another suggestion gave.
            reveal (int | None): Reveal number when revealed, else None.

        Returns:
            RevealView: The outcome as the page shows it.
        """
        # Remember the outcome for the status line, which follows a waiting lasso until it resolves.
        self._latest_reveal = (lasso, outcome)
        color = drawing.record.reveals[reveal - 1].color if reveal is not None else None
        return RevealView(drawing=drawing.record.number, lasso=lasso, outcome=outcome, reveal=reveal, color=color,
                          is_fake=self.candidate_generator.identity.is_fake)

    def reveal_in_lasso(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int,
                        points: Sequence[Sequence[int]], experiment: str | None, drawing_number: int,
                        frame_age_seconds: float | None = None) -> RevealView:
        """
        Capture the frame, record the lasso, and reveal a piece from the pool, or make the lasso wait for a candidate.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            points (Sequence[Sequence[int]]): Lasso points as x and y canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.

        Returns:
            RevealView: Revealed, preparing while the lasso waits, or unavailable when the generator stopped.
        """
        # Check the tab, the frame, and the loop before capturing anything.
        drawing, runner = self._find_runner(experiment, drawing_number)
        self._check_drawing_inputs(sketch, source, rotation, frame_age_seconds)
        record = drawing.record
        checked = check_lasso(points, record.canvas_width, record.canvas_height, self.reveal_params)
        self._remember_frame(sketch, source, rotation, frame_age_seconds)

        # Capture the frame, record the lasso, and reveal from the pool, which an unavailable generator still offers.
        capture, canvas = drawing.take_reveal_capture(capture_browser_sketch(sketch), source=source, rotation=rotation,
                                                      frame_age_seconds=frame_age_seconds,
                                                      canvas=self._reuse_live_canvas(drawing, sketch, rotation))
        lasso = drawing.record_lasso(checked, capture.number).number
        reveal = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                                candidates=runner.snapshot())
        if reveal is not None:
            return self._build_reveal_view(drawing, lasso, RevealOutcome.REVEALED, reveal.number)

        # With nothing usable, an unavailable generator fails the lasso, and otherwise it waits for its own candidate.
        if runner.describe().state == RunnerState.UNAVAILABLE:
            drawing.set_lasso_status(lasso, LassoStatus.FAILED)
            return self._build_reveal_view(drawing, lasso, RevealOutcome.UNAVAILABLE, None)

        runner.wait_for_lasso(lasso, capture.number, canvas)
        return self._build_reveal_view(drawing, lasso, RevealOutcome.PREPARING, None)

    def reveal_another(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int, lasso: int,
                       experiment: str | None, drawing_number: int, frame_age_seconds: float | None = None) -> RevealView:
        """
        Replace the lasso's piece with the best candidate not yet shown in it, on a fresh capture.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            lasso (int): Lasso number.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.

        Returns:
            RevealView: Revealed, or none when no other candidate is usable.
        """
        # Check the tab, the frame, and the lasso before capturing anything.
        drawing, runner = self._find_runner(experiment, drawing_number)
        self._check_drawing_inputs(sketch, source, rotation, frame_age_seconds)
        if not 1 <= lasso <= len(drawing.record.lassos):
            raise SketchLoopError(f"Lasso {lasso} is not part of this drawing. Draw a new loop.")

        # The fresh capture is the new piece's baseline, and only candidates not yet shown in the lasso compete.
        capture, canvas = drawing.take_reveal_capture(capture_browser_sketch(sketch), source=source, rotation=rotation,
                                                      frame_age_seconds=frame_age_seconds,
                                                      canvas=self._reuse_live_canvas(drawing, sketch, rotation))
        reveal = drawing.reveal(lasso, request=RevealRequest.ANOTHER, baseline_capture=capture.number, canvas=canvas,
                                candidates=runner.snapshot())
        if reveal is None:
            return self._build_reveal_view(drawing, lasso, RevealOutcome.NONE, None)

        return self._build_reveal_view(drawing, lasso, RevealOutcome.REVEALED, reveal.number)

    def dismiss_at(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int, x: int, y: int,
                   experiment: str | None, drawing_number: int, frame_age_seconds: float | None = None) -> int | None:
        """
        Hide the visible piece under a click and end its window, taking a capture only on a hit.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.

        Returns:
            int | None: Number of the dismissed reveal, or None when the click hit no piece.
        """
        # A click on a visible piece hides it and ends its window, with a capture taken only on a hit.
        drawing, _ = self._find_runner(experiment, drawing_number)
        self._check_drawing_inputs(sketch, source, rotation, frame_age_seconds)
        dismissed = drawing.dismiss(capture_browser_sketch(sketch), source=source, rotation=rotation, x=x, y=y,
                                    frame_age_seconds=frame_age_seconds)
        return dismissed.number if dismissed is not None else None

    def show_next_at(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int, x: int, y: int,
                     experiment: str | None, drawing_number: int, frame_age_seconds: float | None = None) -> RevealView | None:
        """
        Replace the visible piece under a click with the next suggestion for its lasso, or do nothing off every piece.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.

        Returns:
            RevealView | None: The next piece's outcome, or None when the click hit no piece.
        """
        drawing, _ = self._find_runner(experiment, drawing_number)
        hit = drawing.find_piece_at(x, y)
        if hit is None:
            return None

        lasso = drawing.record.reveals[hit - 1].lasso
        return self.reveal_another(sketch, source, rotation=rotation, lasso=lasso, experiment=experiment,
                                   drawing_number=drawing_number, frame_age_seconds=frame_age_seconds)

    def find_newest_hidden_id(self) -> str | None:
        """
        Return the ID of the newest hidden candidate, or None without one, so the hidden images view sees a new one arrive.
        """
        runner = self._runner
        pool = runner.snapshot() if runner is not None else ()
        return pool[-1].id if pool else None

    def show_hidden_image(self, index: int) -> tuple[np.ndarray | None, int, str]:
        """
        Return the open drawing's hidden image at the index, newest first and wrapping around, for the hidden images view.

        Args:
            index (int): Position from the newest image, wrapped around the pool.

        Returns:
            tuple[np.ndarray | None, int, str]: The RGB image cropped to the canvas, its 1-based position, and a
                caption, or None, 0, and a caption without hidden images.
        """
        # Read the pool's images as generated, cropped to the canvas, newest first.
        runner = self._runner
        pool = list(reversed(runner.snapshot())) if runner is not None else []
        if not pool:
            return None, 0, "No hidden images yet."

        position = index % len(pool)
        result = pool[position].result
        left, top, width, height = result.canvas_box
        bgr = cv2.imdecode(np.frombuffer(result.payloads[result.output.path], np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr[top:top + height, left:left + width], cv2.COLOR_BGR2RGB)
        return rgb, position + 1, f"Hidden image {position + 1} of {len(pool)}, newest first. Click it for the next one."

    def describe_candidates(self) -> CandidateStatusView:
        """
        Report the open drawing's hidden candidates for the status line, with any problem worded for the experimenter.

        Returns:
            CandidateStatusView: The runner's state, pool, latest lasso outcome, visible pieces, and problem.
        """
        # Without an open drawing's runner there is nothing to report.
        drawing = self._find_open_drawing()
        runner = self._runner
        if drawing is None or runner is None:
            return CandidateStatusView(state=None, job_kind=None, pool_count=0, latest_lasso=None, latest_outcome=None,
                                       visible_reveals=0, problem=None)

        # A lasso that was preparing reports what its recorded status became.
        status = runner.describe()
        lasso, outcome = self._latest_reveal or (None, None)
        if lasso is not None and outcome == RevealOutcome.PREPARING:
            outcome = LASSO_OUTCOMES[drawing.record.lassos[lasso - 1].status]
        problem = None

        # Only a stopped runner needs a restart, while a fault it recovers from clears with the next candidate.
        if status.problem and status.state == RunnerState.UNAVAILABLE:
            problem = add_next_step(f"Candidate generation stopped: {status.problem}")
        elif status.problem:
            problem = f"Candidate generation hit a problem and keeps trying: {status.problem}"
        return CandidateStatusView(state=status.state, job_kind=status.job_kind, pool_count=status.pool_count,
                                   pool_size=status.pool_size, job_seconds=status.job_seconds,
                                   typical_job_seconds=status.typical_job_seconds, latest_lasso=lasso, latest_outcome=outcome,
                                   visible_reveals=drawing.visible_reveal_count, problem=problem)

    def _start_generator(self) -> None:
        """
        Start the candidate generator and record whether it is ready or why it failed.

        Returns:
            None: No return value.
        """
        # Any error, typed or not, means the generator could not start, which the experimenter then sees.
        try:
            self.candidate_generator.start()
            readiness, problem = GeneratorReadiness.READY, None
        except Exception as error:
            readiness = GeneratorReadiness.FAILED
            problem = add_next_step(f"The candidate generator could not start: {describe_error(error)}")
        with self._readiness_lock:
            self._generator_readiness, self._generator_problem = readiness, problem

    def start_candidate_generator(self) -> None:
        """
        Start the candidate generator once, in the background, so the page opens while its model loads.

        Returns:
            None: No return value.
        """
        # Start the generator once, in the background, so the page opens while its model loads.
        with self._readiness_lock:
            if self._generator_starter is not None:
                return

            self._generator_starter = threading.Thread(target=self._start_generator, name="generator-start", daemon=True)
        self._generator_starter.start()

    @property
    def generator_readiness(self) -> GeneratorReadiness:
        """
        Return whether the candidate generator is starting, ready, or failed.
        """
        with self._readiness_lock:
            return self._generator_readiness

    @property
    def generator_problem(self) -> str | None:
        """
        Return why the candidate generator could not start, or None.
        """
        with self._readiness_lock:
            return self._generator_problem

    def close(self) -> None:
        """
        Stop the open drawing's runner and save its drops, leaving the drawing open on disk, then stop the generator.

        Returns:
            None: No return value.
        """
        # Stop the open drawing's runner and save its drops, leaving the drawing open on disk, then stop the generator.
        drawing = self._find_open_drawing()
        self._observer.shutdown(wait=True)
        self._close_runner(drawing)
        try:
            if drawing is not None:
                drawing.save()
        finally:
            self.candidate_generator.close()

    def record_drawing_capture(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int,
                               frame_age_seconds: float | None = None) -> CaptureView | None:
        """
        Save an interval capture of the open drawing when one is due, returning at once when none is.

        Args:
            sketch (Path | np.ndarray | None): Newest fresh webcam frame or uploaded file, or None when there is none.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.

        Returns:
            CaptureView | None: The saved capture, or None when no drawing is open, there is no frame, the last capture is
                less than 0.8 of the save interval old, another call is saving one, or a reveal is running.
        """
        # Let one call save at a time, and turn away calls from other tabs or a fast timer instead of making them wait.
        if not self._capture_lock.acquire(blocking=False):
            return None

        try:
            # Save nothing without an open drawing or a frame, or while the latest capture is recent.
            drawing = self._find_open_drawing()
            if drawing is None or sketch is None:
                return None

            # Keep every frame as the newest one, which a piece revealed after a wait takes as its baseline.
            self._remember_frame(sketch, source, rotation, frame_age_seconds)
            since_last = drawing.seconds_since_last_capture
            if since_last is not None and since_last < CAPTURE_DUE_SHARE * drawing.record.save_interval_seconds:
                return None

            # Check the inputs, then save the frame as JPEG with its canvas and alignment.
            self._check_drawing_inputs(sketch, source, rotation, frame_age_seconds)
            captured = capture_browser_sketch(sketch, INTERVAL_JPEG_QUALITY)
            capture = drawing.record_capture(captured, source=source, rotation=rotation, frame_age_seconds=frame_age_seconds)
            return build_capture_view(drawing.record.number, capture) if capture is not None else None
        finally:
            self._capture_lock.release()

    def _make_live_canvas(self, sketch: Path | np.ndarray, rotation: int, canvas_size: tuple[int, int],
                          focus_area: FocusArea | None) -> PaperCanvas:
        """
        Make the frame's paper canvas once, so the preview and a lasso on the same frame share it and hold the sheet once.

        Args:
            sketch (Path | np.ndarray): Webcam frame or uploaded file.
            rotation (int): Degrees to turn the sketch clockwise.
            canvas_size (tuple[int, int]): Canvas width and height.
            focus_area (FocusArea | None): Area of the turned frame to look for the sheet in, or None for all of it.

        Returns:
            PaperCanvas: The frame's canvas, made now or earlier for the same frame and settings.
        """
        # A webcam frame is a new array each time, so the same array is the same frame, while an upload is named by its path.
        settings = (rotation, canvas_size, focus_area, self.sheet_stabilizer.resets)
        with self._canvas_lock:
            latest = self._latest_canvas
            same_frame = latest is not None and (latest[0] is sketch or isinstance(sketch, Path) and latest[0] == sketch)
            if same_frame and latest[1] == settings:
                return latest[2]

            # A BGR frame is read in memory, which gives the canvas its PNG would, and anything else goes through its bytes.
            is_frame = isinstance(sketch, np.ndarray)
            is_bgr_frame = is_frame and sketch.dtype == np.uint8 and sketch.ndim == 3 and sketch.shape[2] == 3
            source = sketch if is_bgr_frame else (encode_frame(sketch) if is_frame else load_sketch_file(sketch))[1]
            canvas = make_paper_canvas(source, rotation, *canvas_size, stabilizer=self.sheet_stabilizer, focus_area=focus_area)
            self._latest_canvas = (sketch, settings, canvas)
            return canvas

    def _reuse_live_canvas(self, drawing: GuidedDrawing, sketch: Path | np.ndarray, rotation: int) -> PaperCanvas | None:
        """
        Return the drawing's canvas of this frame, made by the preview or now, or None to let the drawing record a failure.
        """
        # Any failure is left to the drawing, which keeps it in the capture's record.
        try:
            canvas_size = (drawing.record.canvas_width, drawing.record.canvas_height)
            return self._make_live_canvas(sketch, rotation, canvas_size, drawing.focus_area)
        except Exception:
            return None

    def _watch_in_background(self, runner: CandidateRunner, canvas: PaperCanvas) -> None:
        """
        Let the runner watch the canvas on its own thread, skipping it while the previous watch still runs.
        """
        if self._observing is None or self._observing.done():
            self._observing = self._observer.submit(runner.observe, canvas)

    def preview_guided_sketch(self, sketch: Path | np.ndarray | None, rotation: int) -> bytes | None:
        """
        Compose the live sketch in the paper frame with the visible reveals' overlay.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file.
            rotation (int): Degrees to turn the sketch clockwise.

        Returns:
            bytes | None: PNG of the preview, or None when there is no frame or no paper found.
        """
        if sketch is None:
            return None

        # Warp the frame to the paper canvas by the held sheet, without alignment, since this runs every capture interval.
        # Outside a drawing, show the plain paper canvas, so the sketch is visible before Start.
        drawing = self._find_open_drawing()
        canvas_size = self.canvas_size if drawing is None else (drawing.record.canvas_width, drawing.record.canvas_height)
        focus_area = self.focus_area if drawing is None else drawing.focus_area
        self._follow_sheet_setup(sketch, rotation, canvas_size)
        try:
            canvas = self._make_live_canvas(sketch, rotation, canvas_size, focus_area)
            if drawing is None:
                flattened = flatten_shading(canvas.pixels)
                return encode_grayscale_png(flattened, "preview.png", "The sketch preview cannot be encoded as PNG.")[1]

            preview = drawing.compose_preview(canvas)

            # The open drawing's runner watches the same frames to tell drawing from settling, on its own thread, so the
            # preview reaches the page without waiting for it.
            runner = self._runner
            if runner is not None:
                self._watch_in_background(runner, canvas)
            return preview
        except (SketchLoopError, OSError, ValueError):
            return None

    def finish_drawing(self, sketch: Path | np.ndarray | None, source: SketchSource, *, rotation: int,
                       frame_age_seconds: float | None = None, guidance_prompt: str | None = None,
                       prompt_suggestion_id: str | None = None) -> DrawingView:
        """
        Finish the open drawing, keeping the current sketch as its final capture when there is one, and the final guidance.

        Args:
            sketch (Path | np.ndarray | None): Webcam frame or uploaded file, or None to finish without a capture.
            source (SketchSource): Where the sketch came from.
            rotation (int): Degrees to turn the sketch clockwise.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame. Defaults to None.
            guidance_prompt (str | None, optional): Guidance prompt text at finish, empty included, or None when the page
                sent none. Defaults to None.
            prompt_suggestion_id (str | None, optional): ID of the prompt suggestion the page wrote into its prompt box, or
                None. Defaults to None.

        Returns:
            DrawingView: The finished drawing as the page shows it.
        """
        # Check any frame before anything changes.
        drawing = self._find_open_drawing()
        if drawing is None:
            raise SketchLoopError(NO_DRAWING_MESSAGE)

        if sketch is not None:
            self._check_drawing_inputs(sketch, source, rotation, frame_age_seconds)

        # Finish with a final capture when a frame exists, saving the runner's drops with it, and stop the runner only once
        # saved, so a failed save leaves the drawing open with suggestions working.
        dropped = self._list_runner_drops()
        if sketch is not None:
            drawing.finish(capture_browser_sketch(sketch), source=source, rotation=rotation, frame_age_seconds=frame_age_seconds,
                           prompt=guidance_prompt, prompt_suggestion_id=prompt_suggestion_id, candidate_events=dropped)
        else:
            drawing.finish(None, prompt=guidance_prompt, prompt_suggestion_id=prompt_suggestion_id, candidate_events=dropped)
        self._close_runner(None)

        # The next drawing gets a fresh sheet, so find it anew instead of holding this one's position.
        self.sheet_stabilizer.reset()
        return build_drawing_view(drawing, self.session.name)

    def latest_drawing(self) -> DrawingView | None:
        """
        Return the current session's latest drawing, open or finished, or None when it has none.
        """
        # Return the session's latest drawing, open or finished, so a reload shows it again.
        drawings = self.session.drawings
        return build_drawing_view(drawings[-1], self.session.name) if drawings else None

    def start_new_session(self) -> None:
        """
        Start a fresh session folder with the same loaded generator, store, evaluator, and preprocessor.
        """
        # End an open drawing first, since the session it belongs to is being replaced.
        self._end_open_drawing()

        # The generator is reused, so this session paid no setup, and repeating the first value would count it twice.
        self.session = SketchSession(self.generator, self.store, self.evaluator, preprocessor=self.preprocessor,
                                     generator_setup_seconds=Unavailable(SETUP_REUSED_REASON))

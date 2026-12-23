"""
Drawing records of guided sketching, with the checks that keep them valid and their JSON form in drawing.json.
"""

import math

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, TypeVar, cast

from sketchloop.candidates.pool import DropReason, JobKind
from sketchloop.candidates.reveal import CandidateFit
from sketchloop.domain import (BackendIdentity, ColorMode, ControlValue, EffectiveSettings, ImageRef, Rotation, SketchSource,
                               Unavailable, first_line, freeze_controls, is_aware, is_count, require, require_duration)
from sketchloop.experiments.prompts import (ORIGIN_NOT_RECORDED, PromptOrigin, PromptSuggestionRecord, check_prompt_origin,
                                            check_prompt_suggestions)
from sketchloop.experiments.provenance import redact_paths
from sketchloop.experiments.serialization import (backend_from_dict, backend_to_dict, check_schema_version, decode_value,
                                                  effective_from_dict, effective_to_dict, encode_value, image_from_dict,
                                                  parse_time, prompt_origin_from_dict, prompt_origin_to_dict,
                                                  prompt_suggestion_to_dict, prompt_suggestions_or_none)
from sketchloop.follow import (ALIGNED_ON_NOT_RECORDED, FILLED_SHARE_NOT_RECORDED, Alignment, CaptureScores, FollowDecision,
                               FollowMethod, FollowResult, FollowRule, NO_TARGET_REASON, PartDecision, PartScores,
                               decide_follow)
from sketchloop.preprocessing import PreprocessingStep


DRAWING_FILE: Final = "drawing.json"
JPEG_QUALITY_NOT_RECORDED: Final = "not recorded in drawings saved before the JPEG quality was"
FINAL_PROMPT_NOT_RECORDED: Final = "not recorded in drawings saved before final prompts were"
RecordT = TypeVar("RecordT")
CANVAS_GRID_PIXELS: Final = 8  # Canvas sides are multiples of this, the latent grid of Stable Diffusion 1.5
MAX_PARTS: Final = 4  # Most parts of a next-stroke suggestion in older drawings

# Overlay colors by part index, from the Okabe-Ito palette, which stays readable with color blindness.
PART_COLORS: Final = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


class CaptureTrigger(StrEnum):
    """
    Why a capture was taken: the save interval, a suggestion press, a lasso, a dismissal, or the end of the drawing.
    """
    INTERVAL = "interval"
    SUGGESTION = "suggestion"
    REVEAL = "reveal"
    DISMISS = "dismiss"
    FINISH = "finish"


class DrawingEnd(StrEnum):
    """
    How a drawing ended: the person finished it, a new session replaced it, or the experiment restarted it.
    """
    FINISHED = "finished"
    NEW_SESSION = "new_session"
    RESTARTED = "restarted"


class WindowEnd(StrEnum):
    """
    What ended a suggestion's or reveal's window: the next suggestion, a dismissal, a replacement, the finish, or a new session.
    """
    NEXT_SUGGESTION = "next_suggestion"
    DISMISSED = "dismissed"
    REPLACED = "replaced"
    FINISHED = "finished"
    NEW_SESSION = "new_session"
    RESET = "reset"
    SKETCH_CHANGED = "sketch_changed"  # The sketch changed too much between two pauses, so its pieces left the screen
    RESTARTED = "restarted"  # A new orientation or focus area restarted the drawing


class SuggestionStatus(StrEnum):
    """
    Whether a suggestion was shown or failed.
    """
    SHOWN = "shown"
    FAILED = "failed"


class SuggestionStage(StrEnum):
    """
    A timed stage of a capture or suggestion, recorded as a stage timing and as the stage a failure happened in.
    """
    CANVAS = "canvas"
    MODEL_LOAD = "model_load"
    GENERATION = "generation"
    EXTRACTION = "extraction"
    OVERLAY = "overlay"
    SCORING = "scoring"
    SAVING = "saving"


class StudyCondition(StrEnum):
    """
    Whether a study drawing offers AI help.
    """
    AI = "ai"  # Lasso suggestions from hidden candidates are offered
    NO_AI = "no_ai"  # The same page and capture without any AI help


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawingStudy:
    """
    The study condition assigned to one drawing.
    """
    condition: StudyCondition  # Condition the experimenter chose when starting the drawing

    def __post_init__(self) -> None:
        """
        Validate and normalize the drawing study fields.
        """
        # Hold a known condition as the enum, so one loaded from JSON text matches a recorded one.
        conditions = ", ".join(StudyCondition)
        require(self.condition in list(StudyCondition), f"Study condition must be one of {conditions}, got {self.condition!r}.")
        object.__setattr__(self, "condition", StudyCondition(self.condition))


def freeze_timings(timings_seconds: Mapping[str, float], label: str) -> Mapping[str, float]:
    """
    Check that every stage time is finite seconds of at least 0, and return a read-only copy.
    """
    for stage, seconds in timings_seconds.items():
        require_duration(seconds, f"{label} {stage} time")

    return MappingProxyType(dict(timings_seconds))


@dataclass(frozen=True, slots=True, kw_only=True)
class StageFailure:
    """
    Where and how a capture or suggestion failed.
    """
    stage: SuggestionStage  # Stage that raised the error
    error: str  # Error class name
    message: str  # First line of the error message, with paths redacted

    def __post_init__(self) -> None:
        """
        Validate and normalize the stage failure fields.
        """
        # Hold a known stage as the enum, so a stage loaded from JSON text matches a recorded one.
        stages = ", ".join(SuggestionStage)
        require(self.stage in list(SuggestionStage), f"Failure stage must be one of {stages}, got {self.stage!r}.")
        object.__setattr__(self, "stage", SuggestionStage(self.stage))


def describe_stage_failure(stage: SuggestionStage, error: BaseException) -> StageFailure:
    """
    Summarize an exception as a stage failure with its class name and the first line of its message, paths redacted.
    """
    return StageFailure(stage=stage, error=type(error).__name__, message=redact_paths(first_line(error)))


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureRecord:
    """
    One saved frame of a drawing: when and why it was taken, its raw image, and its paper-frame canvas.
    """
    number: int  # Capture number in the drawing, starting at 1
    trigger: CaptureTrigger  # interval, suggestion, reveal, dismiss, or finish
    at: datetime  # Timezone-aware wall-clock time of the capture
    seconds_since_start: float  # Seconds from the drawing's start on a monotonic clock
    source: SketchSource  # Where the frame came from, such as webcam or upload
    frame_age_seconds: float | Unavailable  # Seconds from the webcam frame's arrival to the capture
    rotation: int  # Clockwise rotation in degrees applied before making the canvas
    raw: ImageRef  # Raw frame as received, under captures/
    canvas: ImageRef | None  # Paper-frame canvas at the drawing's canvas size, None when making it failed
    steps: tuple[PreprocessingStep, ...]  # Steps that made the canvas, empty when it failed
    timings_seconds: Mapping[str, float]  # Duration by stage, holding only stages that ran and were timed
    failure: StageFailure | None  # Why the canvas could not be made, None when it was
    follow: CaptureScores | None = None  # Alignment to the open suggestion's baseline, None outside a window or without a canvas
    filled: ImageRef | None = None  # Mask of canvas pixels filled in rather than seen, None without a canvas or in older drawings
    reveal_scores: tuple[CaptureScores, ...] | None = None  # One per open reveal, whose suggestion field holds the reveal number

    def __post_init__(self) -> None:
        """
        Validate and normalize the capture record fields.
        """
        # Number, time, and trigger place the capture in the drawing.
        require(is_count(self.number, 1), f"Capture number must be an int >= 1, got {self.number!r}.")
        trigger = self.trigger
        require(trigger in list(CaptureTrigger), f"Capture trigger must be one of {', '.join(CaptureTrigger)}, got {trigger!r}.")
        object.__setattr__(self, "trigger", CaptureTrigger(self.trigger))
        require(is_aware(self.at), f"Capture {self.number} time must be timezone-aware.")
        require_duration(self.seconds_since_start, f"Capture {self.number} seconds_since_start")

        # Only a streamed webcam frame has an age, and the rotation is one preprocessing can apply.
        source = self.source
        require(source in list(SketchSource), f"Capture source must be file, camera, webcam, or upload, got {source!r}.")
        object.__setattr__(self, "source", SketchSource(self.source))
        if not isinstance(self.frame_age_seconds, Unavailable):
            require_duration(self.frame_age_seconds, "Frame age")
            require(self.source == SketchSource.WEBCAM, f"Only a webcam capture has a frame age, got source {self.source!r}.")
        require(self.rotation in list(Rotation), f"Capture rotation must be 0, 90, 180, or 270, got {self.rotation!r}.")

        # A capture has a grayscale canvas exactly when making it did not fail.
        has_one = (self.canvas is None) == (self.failure is not None)
        require(has_one, f"Capture {self.number} needs a canvas or a failure, not both.")
        require(self.canvas is None or self.canvas.mode == ColorMode.L, f"Capture {self.number} canvas must be mode L.")
        require(self.follow is None or self.canvas is not None, f"Capture {self.number} has follow scores without a canvas.")
        if self.reveal_scores is not None:
            object.__setattr__(self, "reveal_scores", tuple(self.reveal_scores))
            has_canvas = self.canvas is not None or not self.reveal_scores
            require(has_canvas, f"Capture {self.number} has reveal scores without a canvas.")

        # A filled mask belongs to a canvas and has its size.
        if self.filled is not None:
            require(self.canvas is not None, f"Capture {self.number} has a filled mask without a canvas.")
            assert self.canvas is not None, "A filled mask's canvas was checked above."
            same_size = (self.filled.width, self.filled.height) == (self.canvas.width, self.canvas.height)
            require(same_size and self.filled.mode == ColorMode.L, f"Capture {self.number} filled mask must be L, canvas-sized.")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "timings_seconds", freeze_timings(self.timings_seconds, f"Capture {self.number}"))


@dataclass(frozen=True, slots=True, kw_only=True)
class SuggestionWindow:
    """
    How a shown suggestion's window ended: when, why, and the last capture it held.
    """
    ended_at: datetime  # Timezone-aware time the window ended
    end: WindowEnd  # next_suggestion, finished, or new_session
    last_capture: int | None  # Last capture taken in the window, which a next suggestion's press ends, None when it held none

    def __post_init__(self) -> None:
        """
        Validate and normalize the suggestion window fields.
        """
        # The end is a known reason, at a known time, after a capture of the drawing when there was one.
        require(is_aware(self.ended_at), "Suggestion window ended_at must be timezone-aware.")
        require(self.end in list(WindowEnd), f"Suggestion window end must be one of {', '.join(WindowEnd)}, got {self.end!r}.")
        object.__setattr__(self, "end", WindowEnd(self.end))
        last = self.last_capture
        require(last is None or is_count(last, 1), f"Suggestion window last_capture must be an int >= 1 or null, got {last!r}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class StrokeSuggestionRequest:
    """
    Everything a stroke suggester needs to suggest new parts for a drawing in progress.
    """
    canvas: ImageRef  # Paper-frame strokes the suggester receives, black on white, mode L, sides divisible by 8
    prompt: str  # Prompt box text exactly as the participant typed it, possibly empty
    seed: int | None = None  # Seed, or None for a random one that the result records
    controls: Mapping[str, ControlValue] = field(default_factory=dict)  # Requested controls, empty for the defaults
    max_parts: int = MAX_PARTS  # Most parts to return, from 1 to MAX_PARTS

    def __post_init__(self) -> None:
        """
        Validate and normalize the stroke suggestion request fields.
        """
        # The suggester draws on a grayscale canvas whose sides fit the model's latent grid.
        width, height = self.canvas.width, self.canvas.height
        require(self.canvas.mode == ColorMode.L, f"Suggestion canvas must be mode L, got {self.canvas.mode}.")
        fits_grid = width % CANVAS_GRID_PIXELS == 0 and height % CANVAS_GRID_PIXELS == 0
        require(fits_grid, f"Suggestion canvas sides must be multiples of {CANVAS_GRID_PIXELS}, got {width}x{height}.")

        # Keep the prompt exactly as typed, empty included, since the participant alone states what they draw.
        require(isinstance(self.prompt, str), "Suggestion prompt must be text, possibly empty.")
        require(self.seed is None or is_count(self.seed, 0), "seed must be None or an int >= 0.")
        valid_limit = is_count(self.max_parts, 1) and self.max_parts <= MAX_PARTS
        require(valid_limit, f"max_parts must be an int from 1 to {MAX_PARTS}, got {self.max_parts!r}.")
        object.__setattr__(self, "controls", freeze_controls(self.controls))


@dataclass(frozen=True, slots=True, kw_only=True)
class SuggestedPart:
    """
    One group of suggested strokes, with its mask, bounding box, and size.
    """
    index: int  # 0-based position, largest part first
    mask: ImageRef  # Mode L PNG at the canvas size, 255 on the part's strokes
    box: tuple[int, int, int, int]  # Left, top, width, and height in canvas pixels
    pixel_count: int  # Pixels in the mask, at least 1
    skeleton_pixels: int  # Pixels in the mask's one-pixel skeleton, so a size-scaled tolerance can be computed later
    label: str | None = None  # Part name from a labeler, always None in T09

    def __post_init__(self) -> None:
        """
        Validate and normalize the suggested part fields.
        """
        require(is_count(self.index, 0), f"Part index must be an int >= 0, got {self.index!r}.")
        require(self.mask.mode == ColorMode.L, f"Part {self.index} mask must be mode L, got {self.mask.mode}.")

        # Hold the box as a tuple, since JSON loads it as a list, and keep it inside the mask.
        is_box = isinstance(self.box, tuple | list) and len(self.box) == 4 and all(is_count(value, 0) for value in self.box)
        require(is_box, f"Part {self.index} box must be four ints >= 0, got {self.box!r}.")
        object.__setattr__(self, "box", tuple(self.box))
        left, top, width, height = self.box
        inside = width >= 1 and height >= 1 and left + width <= self.mask.width and top + height <= self.mask.height
        require(inside, f"Part {self.index} box {self.box} must lie inside its {self.mask.width}x{self.mask.height} mask.")

        # A part has strokes, and its skeleton is a subset of them.
        area = self.mask.width * self.mask.height
        valid_pixels = is_count(self.pixel_count, 1) and self.pixel_count <= area
        require(valid_pixels, f"Part {self.index} pixel_count must be an int from 1 to {area}, got {self.pixel_count!r}.")
        skeleton = self.skeleton_pixels
        valid_skeleton = is_count(skeleton, 1) and skeleton <= self.pixel_count
        require(valid_skeleton, f"Part {self.index} skeleton_pixels must be an int from 1 to the pixel count, got {skeleton!r}.")
        has_label = self.label is None or (isinstance(self.label, str) and bool(self.label.strip()))
        require(has_label, f"Part {self.index} label must be None or non-empty text.")


@dataclass(frozen=True, slots=True, kw_only=True)
class StrokeSuggestion:
    """
    One suggestion's parts, the suggester that made them, and the settings, seed, and time it used.
    """
    suggester: BackendIdentity  # Adapter, version, execution kind, and model IDs with revisions
    effective: EffectiveSettings  # Full prompt, negative prompt, and every setting and extraction parameter used
    seed: int | Unavailable  # Seed actually used
    line_drawing: ImageRef | Unavailable  # The model's whole output, kept because it cannot be regenerated exactly elsewhere
    parts: tuple[SuggestedPart, ...]  # 0 to max_parts new parts, largest first
    timings_seconds: Mapping[str, float]  # generation and extraction, without any model load

    def __post_init__(self) -> None:
        """
        Validate and normalize the stroke suggestion fields.
        """
        # Parts are numbered in display order without gaps, and no suggestion has more than the overlay has colors.
        object.__setattr__(self, "parts", tuple(self.parts))
        indexes = [part.index for part in self.parts]
        require(len(self.parts) <= MAX_PARTS, f"A suggestion has at most {MAX_PARTS} parts, got {len(self.parts)}.")
        in_order = indexes == list(range(len(self.parts)))
        require(in_order, f"Part indexes must be 0..{len(self.parts) - 1} in order, got {indexes}.")

        # Every image has the canvas size, so masks and the line drawing overlay the canvas exactly.
        sizes = {(image.width, image.height) for image in self.images}
        require(len(sizes) <= 1, f"The line drawing and masks must share one size, got {sorted(sizes)}.")
        paths = [image.path for image in self.images]
        require(len(set(paths)) == len(paths), f"Suggestion image paths must be unique, got {paths}.")

        # Check the seed and timings, then freeze the timings so the record cannot change after the fact.
        valid_seed = isinstance(self.seed, Unavailable) or is_count(self.seed, 0)
        require(valid_seed, f"Suggestion seed must be an int >= 0 or Unavailable, got {self.seed!r}.")
        for stage, seconds in self.timings_seconds.items():
            require_duration(seconds, f"timings_seconds.{stage}")
        object.__setattr__(self, "timings_seconds", MappingProxyType(dict(self.timings_seconds)))

    @property
    def images(self) -> tuple[ImageRef, ...]:
        """
        Return the stored images, the line drawing when kept and then each part's mask.
        """
        line_drawing = () if isinstance(self.line_drawing, Unavailable) else (self.line_drawing,)
        return (*line_drawing, *(part.mask for part in self.parts))


@dataclass(frozen=True, slots=True, kw_only=True)
class SuggestionRecord:
    """
    One press of the suggest button: its baseline capture, request, result, overlay, timings, and any failure.
    """
    number: int  # Suggestion number in the drawing, starting at 1
    id: str  # Unique suggestion ID
    status: SuggestionStatus  # shown, or failed with a failure record
    requested_at: datetime  # Timezone-aware time of the press
    shown_at: datetime | None  # Timezone-aware time the overlay was ready, None when the suggestion failed
    baseline_capture: int  # Number of the capture taken at the press
    request: StrokeSuggestionRequest | None  # What was asked, None when the canvas failed
    result: StrokeSuggestion | None  # What the suggester returned, None when the suggestion failed
    part_colors: tuple[str, ...]  # Overlay color of each part, which is what the person saw
    overlay: ImageRef | None  # RGBA overlay at the canvas size, None when the suggestion failed
    timings_seconds: Mapping[str, float]  # Duration by stage, holding only stages that ran and were timed
    failure: StageFailure | None  # Why the suggestion failed, None when it was shown
    window: SuggestionWindow | None = None  # How its window ended, None while open, when failed, or in older drawings
    decision: FollowDecision | None = None  # Whether it was followed, decided when its window ended, None until then
    prompt_origin: PromptOrigin | Unavailable = Unavailable(ORIGIN_NOT_RECORDED)  # How the prompt sent with the press came about

    def __post_init__(self) -> None:
        """
        Validate and normalize the suggestion record fields.
        """
        # Number, ID, times, and the baseline capture identify the press.
        require(is_count(self.number, 1), f"Suggestion number must be an int >= 1, got {self.number!r}.")
        require(isinstance(self.id, str) and bool(self.id.strip()), f"Suggestion {self.number} needs a non-empty ID.")
        require(self.status in list(SuggestionStatus), f"Suggestion status must be shown or failed, got {self.status!r}.")
        object.__setattr__(self, "status", SuggestionStatus(self.status))
        require(is_aware(self.requested_at), f"Suggestion {self.number} requested_at must be timezone-aware.")
        require(is_count(self.baseline_capture, 1), f"Suggestion {self.number} baseline_capture must be an int >= 1.")
        origin = self.prompt_origin
        require(isinstance(origin, PromptOrigin | Unavailable), f"Suggestion {self.number} prompt_origin must be an origin or unavailable.")  # noqa: E501

        # A shown suggestion has a request, result, overlay, and time shown, and a failed one has only its failure.
        shown = self.status == SuggestionStatus.SHOWN
        shown_fields = (self.request, self.result, self.overlay, self.shown_at)
        require(shown == (self.failure is None), f"Suggestion {self.number} must be shown exactly when it has no failure.")
        require(not shown or None not in shown_fields, f"Shown suggestion {self.number} needs a request, result, and overlay.")
        failed_fields = (self.result, self.overlay, self.shown_at)
        require(shown or failed_fields == (None, None, None), f"Failed suggestion {self.number} cannot have a result or overlay.")
        canvas_failed = self.failure is not None and self.failure.stage == SuggestionStage.CANVAS
        require(self.request is not None or canvas_failed, f"Suggestion {self.number} lacks a request without a canvas failure.")
        require(self.shown_at is None or (is_aware(self.shown_at) and self.shown_at >= self.requested_at),
                f"Suggestion {self.number} shown_at must be timezone-aware and not before requested_at.")

        # The result fits the request: no more parts than asked for, every image on the canvas, and one color per part.
        object.__setattr__(self, "part_colors", tuple(self.part_colors))
        expected_colors = PART_COLORS[:len(self.result.parts)] if self.result else ()
        colors = self.part_colors
        require(colors == expected_colors, f"Suggestion {self.number} part colors must be {expected_colors}, got {colors}.")
        if self.result is not None:
            assert self.request is not None and self.overlay is not None, "Checked above for a shown suggestion."
            check_result_fits_request(self.number, self.request, self.result, self.overlay)
        object.__setattr__(self, "timings_seconds", freeze_timings(self.timings_seconds, f"Suggestion {self.number}"))
        self._check_decision()

    def _check_decision(self) -> None:
        """
        Validate a suggestion's decision against its window, parts, and status.

        Returns:
            None: No return value.
        """
        # Only a shown suggestion has a window, a decision exists exactly when its window ended, and it decides every part.
        number = self.number
        require(self.window is None or self.status == SuggestionStatus.SHOWN, f"Failed suggestion {number} has no window.")
        require((self.window is None) == (self.decision is None), f"Suggestion {number} has a decision exactly when its window ended.")  # noqa: E501
        if self.window is not None:
            assert self.shown_at is not None and self.decision is not None, "Checked above for a shown suggestion."
            assert self.result is not None, "Checked above for a shown suggestion."
            require(self.window.ended_at >= self.shown_at, f"Suggestion {number} window cannot end before it was shown.")
            decided, parts = len(self.decision.parts), len(self.result.parts)
            require(decided == parts, f"Suggestion {number} decision covers {decided} parts, not its {parts}.")


def check_result_fits_request(number: int, request: StrokeSuggestionRequest, result: StrokeSuggestion, overlay: ImageRef) -> None:
    """
    Refuse a result with more parts than requested, or a mask, line drawing, or overlay that is not the canvas size.

    Args:
        number (int): Suggestion number, for messages.
        request (StrokeSuggestionRequest): Request the result answers.
        result (StrokeSuggestion): Suggester's result.
        overlay (ImageRef): Overlay drawn from the result.
    """
    parts, limit = len(result.parts), request.max_parts
    require(parts <= limit, f"Suggestion {number} has {parts} parts, more than the {limit} requested.")
    canvas_size = (request.canvas.width, request.canvas.height)
    for image in (*result.images, overlay):
        size = (image.width, image.height)
        require(size == canvas_size, f"Suggestion {number} image {image.path} is {size[0]}x{size[1]}, not the {canvas_size[0]}x{canvas_size[1]} canvas.")  # noqa: E501
    require(overlay.mode == ColorMode.RGBA, f"Suggestion {number} overlay must be mode RGBA, got {overlay.mode}.")


class LassoStatus(StrEnum):
    """
    Where a lasso stands: waiting, revealed, or ended without a piece.
    """
    PENDING = "pending"  # Waiting for a candidate generated for it
    REVEALED = "revealed"  # A reveal names it
    NO_CANDIDATE = "no_candidate"  # The wait ended without a usable candidate
    CANCELLED = "cancelled"  # A newer lasso replaced it, or the drawing ended while it waited
    FAILED = "failed"  # The generator was unavailable


class RevealRequest(StrEnum):
    """
    What asked for a reveal: a drawn lasso or Another suggestion.
    """
    LASSO = "lasso"  # Drawn lasso
    ANOTHER = "another"  # Another suggestion for an existing lasso


class CandidateEventKind(StrEnum):
    """
    Kind of event in a hidden candidate's life.
    """
    GENERATED = "generated"
    FAILED = "failed"
    DROPPED = "dropped"
    WORKER_RESTARTED = "worker_restarted"  # Written only by the removed Klein worker, kept so its drawings load
    SKETCH_CHANGED = "sketch_changed"  # The sketch changed enough between two pauses to replace the whole pool


def is_share(value: object) -> bool:
    """
    Return whether the value is a number from 0 to 1 and not a bool.
    """
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


def is_finite_distance(value: object) -> bool:
    """
    Return whether the value is a finite number of at least 0 and not a bool.
    """
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptVersion:
    """
    One version of the Guidance prompt, with the times of its first and last edit.
    """
    number: int  # Version number, 1 being the empty Guidance at Start, or the Prompt at Start in single-Prompt drawings
    text: str  # Prompt text exactly as typed, possibly empty
    first_edit_seconds: float  # Seconds from the drawing's start to the version's first edit
    last_edit_seconds: float  # Seconds from the drawing's start to its last edit, which coalesced into it

    def __post_init__(self) -> None:
        """
        Validate the version number, the text, and the edit times.
        """
        require(is_count(self.number, 1), f"Prompt version number must be an int >= 1, got {self.number!r}.")
        require(isinstance(self.text, str), f"Prompt version {self.number} text must be text.")
        require_duration(self.first_edit_seconds, f"Prompt version {self.number} first_edit_seconds")
        require_duration(self.last_edit_seconds, f"Prompt version {self.number} last_edit_seconds")
        ordered = self.last_edit_seconds >= self.first_edit_seconds
        require(ordered, f"Prompt version {self.number} last edit cannot come before its first.")


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateRecord:
    """
    A hidden candidate the person saw, with its source, prompt, seed, files, and provenance.
    """
    number: int  # Candidate number in order of first reveal, starting at 1
    id: str  # Unique candidate ID, shared with its events
    job: JobKind  # batch, top_up, or lasso
    prompt_version: int  # Prompt version it was generated from
    prompt: str  # Text of that Prompt version
    seed: int  # Seed it was generated with
    source_seconds: float  # Seconds from the drawing's start to the canvas it was generated from
    after_capture: int | None  # Last capture saved before that canvas, None before the first capture
    generated_seconds: float  # Seconds from the drawing's start to when it was ready
    generator: BackendIdentity  # Adapter, version, execution kind, and model ID with revision
    effective: EffectiveSettings  # Exact instruction and every setting used
    canvas_box: tuple[int, int, int, int]  # Left, top, width, and height of the canvas inside output
    model_input: ImageRef  # Image the model received, under candidates/candidate-<n>/
    output: ImageRef  # Model output as returned, under candidates/candidate-<n>/
    timings_seconds: Mapping[str, float]  # Duration by stage: generation, worker_roundtrip, and worker_restart
    peak_memory_bytes: int | Unavailable  # Peak model memory of the call

    def __post_init__(self) -> None:
        """
        Validate the candidate's identity, source, generator, canvas box, input mode, memory, and timings.
        """
        # Number, ID, job, and the Prompt and seed it came from.
        require(is_count(self.number, 1), f"Candidate number must be an int >= 1, got {self.number!r}.")
        number = self.number
        require(isinstance(self.id, str) and bool(self.id.strip()), f"Candidate {number} needs a non-empty ID.")
        require(self.job in list(JobKind), f"Candidate {number} job must be one of {', '.join(JobKind)}, got {self.job!r}.")
        object.__setattr__(self, "job", JobKind(self.job))
        require(is_count(self.prompt_version, 1) and isinstance(self.prompt, str), f"Candidate {number} needs a Prompt version and text.")  # noqa: E501
        require(is_count(self.seed, 0), f"Candidate {number} seed must be an int >= 0, got {self.seed!r}.")

        # Times, the capture before its source, and its generator.
        require_duration(self.source_seconds, f"Candidate {number} source_seconds")
        require_duration(self.generated_seconds, f"Candidate {number} generated_seconds")
        require(self.after_capture is None or is_count(self.after_capture, 1), f"Candidate {number} after_capture must be an int >= 1 or null.")  # noqa: E501
        require(isinstance(self.generator, BackendIdentity), f"Candidate {number} needs its generator's identity.")

        # The canvas box lies inside the output, the input is grayscale, and memory is bytes or unavailable.
        object.__setattr__(self, "canvas_box", tuple(self.canvas_box))
        is_box = len(self.canvas_box) == 4 and all(is_count(value, 0) for value in self.canvas_box)
        left, top, width, height = self.canvas_box if is_box else (0, 0, 0, 0)
        inside = width >= 1 and height >= 1 and left + width <= self.output.width and top + height <= self.output.height
        require(is_box and inside, f"Candidate {number} canvas box {self.canvas_box} must lie inside its output.")
        require(self.model_input.mode == ColorMode.L, f"Candidate {number} input must be mode L.")
        memory = self.peak_memory_bytes
        require(isinstance(memory, Unavailable) or is_count(memory, 0), f"Candidate {number} peak_memory_bytes must be an int >= 0 or unavailable.")  # noqa: E501
        object.__setattr__(self, "timings_seconds", freeze_timings(self.timings_seconds, f"Candidate {number}"))


@dataclass(frozen=True, slots=True, kw_only=True)
class LassoRecord:
    """
    A loop around the area to reveal, drawn by the person or proposed by the system, with its capture and status.
    """
    number: int  # Lasso number in the drawing, starting at 1
    at: datetime  # Timezone-aware time the lasso was drawn
    seconds_since_start: float  # Seconds from the drawing's start
    capture: int  # Number of the reveal capture taken with it
    points: tuple[tuple[int, int], ...]  # Checked loop in canvas pixels
    status: LassoStatus  # pending, revealed, no_candidate, cancelled, or failed
    proposed: bool = False  # Whether the system drew the loop at a pause in drawing, not the person

    def __post_init__(self) -> None:
        """
        Validate the lasso's number, time, capture, points, status, and who drew it.
        """
        require(is_count(self.number, 1), f"Lasso number must be an int >= 1, got {self.number!r}.")
        require(is_aware(self.at), f"Lasso {self.number} time must be timezone-aware.")
        require_duration(self.seconds_since_start, f"Lasso {self.number} seconds_since_start")
        require(is_count(self.capture, 1), f"Lasso {self.number} capture must be an int >= 1.")

        # Points are pairs of ints, at least three, held as tuples since JSON loads them as lists.
        points = tuple(tuple(point) for point in self.points)
        is_pair = [len(point) == 2 and all(is_count(value, 0) for value in point) for point in points]
        valid_points = len(points) >= 3 and all(is_pair)
        require(valid_points, f"Lasso {self.number} needs at least three points of two ints >= 0.")
        object.__setattr__(self, "points", points)
        require(self.status in list(LassoStatus), f"Lasso {self.number} status must be one of {', '.join(LassoStatus)}.")
        object.__setattr__(self, "status", LassoStatus(self.status))
        require(isinstance(self.proposed, bool), f"Lasso {self.number} proposed must be true or false.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RevealRecord:
    """
    A piece of a hidden candidate shown in a lasso, with its fit, measures, ranking, window, and decision.
    """
    number: int  # Reveal number in the drawing, starting at 1
    id: str  # Unique reveal ID
    lasso: int  # Lasso it was revealed in
    request: RevealRequest  # lasso, or another for Another suggestion
    requested_at: datetime  # Timezone-aware time of the lasso or Another suggestion press
    shown_at: datetime  # Timezone-aware time the piece appeared, later for a deferred reveal
    baseline_capture: int  # Reveal capture its follow window is measured against
    candidate: int  # Number of the revealed candidate
    fit: CandidateFit  # Placement of the candidate on the baseline canvas
    mask: ImageRef  # Mode L mask of the revealed lines at the canvas size
    pixel_count: int  # Revealed pixels
    skeleton_pixels: int  # Pixels of the mask's skeleton
    attached_share: float  # Share of revealed component pixels attached to the sketch
    score: float  # pixel_count times attached_share
    rank: int  # Winner's position among usable reveals, 1 for the best
    usable_candidates: int  # Candidates that gave a usable reveal
    aligned_candidates: int  # Candidates that aligned to the baseline
    pool_candidates: int  # Candidates the pool held
    color: str  # Overlay color the person saw
    timings_seconds: Mapping[str, float]  # Duration by stage, such as alignment and saving
    window: SuggestionWindow | None = None  # How its window ended, None while open
    decision: FollowDecision | None = None  # Whether it was followed, decided when its window ended
    hidden_at: datetime | None = None  # Timezone-aware time a right click hid it while its window went on, None if never
    target: ImageRef | None = None  # Mode L mask of the new lines scored for following, None when the mask itself is scored
    target_pixels: int | None = None  # Pixels of the target, 0 when the image added no lines to follow, None without a target

    def __post_init__(self) -> None:
        """
        Validate the reveal's identity, times, fit, mask, target, measures, nested counts, color, window, decision, and hiding.
        """
        # Number, ID, lasso, request, and times identify the reveal.
        require(is_count(self.number, 1), f"Reveal number must be an int >= 1, got {self.number!r}.")
        number = self.number
        require(isinstance(self.id, str) and bool(self.id.strip()), f"Reveal {number} needs a non-empty ID.")
        require(is_count(self.lasso, 1) and is_count(self.candidate, 1), f"Reveal {number} must name a lasso and a candidate.")
        require(self.request in list(RevealRequest), f"Reveal {number} request must be lasso or another, got {self.request!r}.")
        object.__setattr__(self, "request", RevealRequest(self.request))
        require(is_aware(self.requested_at) and is_aware(self.shown_at), f"Reveal {number} times must be timezone-aware.")
        require(self.shown_at >= self.requested_at, f"Reveal {number} cannot be shown before it was requested.")
        require(is_count(self.baseline_capture, 1), f"Reveal {number} baseline_capture must be an int >= 1.")

        # The fit, mask, and measures describe a usable piece, and the counts nest.
        require(isinstance(self.fit, CandidateFit), f"Reveal {number} needs the candidate's fit.")
        require(self.mask.mode == ColorMode.L, f"Reveal {number} mask must be mode L.")
        require((self.target is None) == (self.target_pixels is None), f"Reveal {number} has target pixels only with a target.")
        if self.target is not None:
            require(self.target.mode == ColorMode.L, f"Reveal {number} target must be mode L.")
            require(is_count(self.target_pixels, 0), f"Reveal {number} target_pixels must be an int >= 0.")
        skeleton = self.skeleton_pixels
        valid_pixels = is_count(self.pixel_count, 1) and is_count(skeleton, 1) and skeleton <= self.pixel_count
        require(valid_pixels, f"Reveal {number} needs revealed pixels and a skeleton no larger than them.")
        valid_measures = is_share(self.attached_share) and is_finite_distance(self.score)
        require(valid_measures, f"Reveal {number} needs an attached share from 0 to 1 and a score >= 0.")
        counts = (self.rank, self.usable_candidates, self.aligned_candidates, self.pool_candidates)
        nested = all(is_count(value, 1) for value in counts) and counts == tuple(sorted(counts))
        require(nested, f"Reveal {number} needs rank <= usable <= aligned <= pool candidates, got {counts}.")
        expected_color = PART_COLORS[(number - 1) % len(PART_COLORS)]
        require(self.color == expected_color, f"Reveal {number} color must be {expected_color}, got {self.color!r}.")
        object.__setattr__(self, "timings_seconds", freeze_timings(self.timings_seconds, f"Reveal {number}"))

        # A decision of its one piece exists exactly when its window ended, which no next suggestion ends.
        decided = (self.window is None) == (self.decision is None)
        require(decided, f"Reveal {number} has a decision exactly when its window ended.")
        if self.window is not None:
            require(self.window.end != WindowEnd.NEXT_SUGGESTION, f"Reveal {number} window cannot end by next_suggestion.")
            require(self.window.ended_at >= self.shown_at, f"Reveal {number} window cannot end before it was shown.")
            assert self.decision is not None, "A reveal with a window has a decision, checked above."
            require(len(self.decision.parts) == 1, f"Reveal {number} decision must cover its one piece.")

        # A right click hides a piece after it was shown, and its window may end later.
        if self.hidden_at is not None:
            require(is_aware(self.hidden_at), f"Reveal {number} hidden_at must be timezone-aware.")
            require(self.hidden_at >= self.shown_at, f"Reveal {number} cannot be hidden before it was shown.")


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateEvent:
    """
    A hidden candidate being generated, failing, or dropped from the pool, kept even when never revealed.
    """
    kind: CandidateEventKind  # generated, failed, dropped, or worker_restarted
    seconds_since_start: float  # Seconds from the drawing's start
    candidate: str | None = None  # Candidate ID, None for a failure or a restart
    job: JobKind | None = None  # Job that generated it or failed, None for a restart
    prompt_version: int | None = None  # Prompt version of that job
    reason: DropReason | None = None  # Why a dropped candidate was dropped, None for other kinds
    generation_seconds: float | None = None  # Generation time of a generated candidate
    cost_pixels: float | None = None  # Alignment cost when dropped, None when it had no fit
    message: str | None = None  # Error class and first line of a failure, paths redacted
    load_seconds: float | None = None  # Load time of a restarted Klein worker, kept so its drawings load
    change_share: float | None = None  # Share of the strokes changed between two pauses, only for a sketch change

    def __post_init__(self) -> None:
        """
        Validate the event's kind, time, drop reason, failure message, job, Prompt version, and measures.
        """
        # The kind is known, and only a drop has a reason and only a failure needs a message.
        require(self.kind in list(CandidateEventKind), f"Candidate event kind must be one of {', '.join(CandidateEventKind)}.")
        object.__setattr__(self, "kind", CandidateEventKind(self.kind))
        require_duration(self.seconds_since_start, "Candidate event seconds_since_start")
        dropped = self.kind == CandidateEventKind.DROPPED
        require(dropped == (self.reason is not None), "A candidate event has a reason exactly when it is a drop.")
        if self.reason is not None:
            object.__setattr__(self, "reason", DropReason(self.reason))
        has_message = isinstance(self.message, str) and bool(self.message.strip())
        require(has_message or self.kind != CandidateEventKind.FAILED, "A failed candidate event needs its message.")

        # The job, version, and measures are known values when given.
        if self.job is not None:
            require(self.job in list(JobKind), f"Candidate event job must be one of {', '.join(JobKind)}, got {self.job!r}.")
            object.__setattr__(self, "job", JobKind(self.job))
        require(self.prompt_version is None or is_count(self.prompt_version, 1), "Candidate event prompt_version must be >= 1.")
        if self.generation_seconds is not None:
            require_duration(self.generation_seconds, "Candidate event generation_seconds")
        if self.load_seconds is not None:
            require_duration(self.load_seconds, "Candidate event load_seconds")
        require(self.cost_pixels is None or is_finite_distance(self.cost_pixels), "Candidate event cost_pixels must be >= 0.")

        # Only a sketch change has a change share, and it is a share from 0 to 1.
        changed = self.kind == CandidateEventKind.SKETCH_CHANGED
        require(changed == (self.change_share is not None), "A candidate event has a change share only when the sketch changed.")
        require(self.change_share is None or is_share(self.change_share), "Candidate event change_share must be from 0 to 1.")


def check_numbered(records: tuple[Any, ...], label: str) -> None:
    """
    Require the records to be numbered from 1 without gaps.
    """
    numbers = [record.number for record in records]
    require(numbers == list(range(1, len(numbers) + 1)), f"{label} numbers must run from 1 without gaps, got {numbers}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawingRecord:
    """
    Contents of drawing.json: one drawing from its start to its end, with its captures and suggestions.
    """
    schema_version: int  # Record format version
    number: int  # Drawing number in the session, starting at 1
    drawing_id: str  # Unique drawing ID
    started_at: datetime  # Timezone-aware start time
    ended_at: datetime | None  # Timezone-aware end time, None while the drawing is open
    end: DrawingEnd | None  # finished or new_session, None while the drawing is open
    canvas_width: int  # Paper-frame canvas width in pixels, a multiple of 8
    canvas_height: int  # Paper-frame canvas height in pixels, a multiple of 8
    save_interval_seconds: float  # Seconds between interval captures while the drawing is open
    suggestions_enabled: bool  # Whether the drawing offers suggestions, false for a no-AI condition
    suggester: str | None  # Suggester class name, None when suggestions are off
    captures: tuple[CaptureRecord, ...]  # Captures in order
    suggestions: tuple[SuggestionRecord, ...]  # Suggestions in order, shown or failed
    final_capture: int | None  # Number of the capture taken at finish, None while open or when finished without a frame
    follow_detector: FollowMethod | None = None  # Follow method and parameters, None with suggestions off or in older drawings
    interval_jpeg_quality: int | Unavailable = Unavailable(JPEG_QUALITY_NOT_RECORDED)  # Quality interval frames are encoded at
    rule: FollowRule | None = None  # Rule deciding suggestions, None with suggestions off or in drawings saved before decisions
    study: DrawingStudy | None = None  # Condition of a study drawing, None outside study mode and in older drawings
    prompt_suggestions: tuple[PromptSuggestionRecord, ...] | None = None  # Shown during the drawing, None in older drawings
    final_prompt: str | Unavailable | None = Unavailable(FINAL_PROMPT_NOT_RECORDED)  # Prompt box text at finish, None if none
    final_prompt_origin: PromptOrigin | Unavailable | None = Unavailable(ORIGIN_NOT_RECORDED)  # None exactly when final_prompt is
    initial_prompt: str | None = None  # Frozen prompt at Start, None in older drawings
    guidance_prompt: str = ""  # Latest saved guidance text during drawing
    prompt_versions: tuple[PromptVersion, ...] | None = None  # Prompt versions in order, None in older drawings
    candidate_method: FollowMethod | None = None  # Hidden-candidate method and parameters, None without AI or in older drawings
    candidate_generator: BackendIdentity | None = None  # Candidate generator, None without AI or in older drawings
    candidates: tuple[CandidateRecord, ...] | None = None  # Revealed candidates in order of first reveal, None in older drawings
    lassos: tuple[LassoRecord, ...] | None = None  # Every lasso, None in older drawings
    reveals: tuple[RevealRecord, ...] | None = None  # Every reveal with its window and decision, None in older drawings
    candidate_events: tuple[CandidateEvent, ...] | None = None  # One per generated, failed, or dropped candidate and restart

    def __post_init__(self) -> None:
        """
        Validate and normalize the drawing record fields.
        """
        # Identity, times, and the end are consistent.
        require(is_count(self.number, 1), f"Drawing number must be an int >= 1, got {self.number!r}.")
        require(isinstance(self.drawing_id, str) and bool(self.drawing_id.strip()), "Drawing ID must be non-empty.")
        require(is_aware(self.started_at), "Drawing started_at must be timezone-aware.")
        require((self.ended_at is None) == (self.end is None), "A drawing has an end time exactly when it has an end.")
        require(self.ended_at is None or is_aware(self.ended_at), "Drawing ended_at must be timezone-aware.")
        if self.end is not None:
            require(self.end in list(DrawingEnd), f"Drawing end must be one of {', '.join(DrawingEnd)}, got {self.end!r}.")
            object.__setattr__(self, "end", DrawingEnd(self.end))

        # The canvas fits the latent grid, and the interval is a positive number of seconds.
        sides = (self.canvas_width, self.canvas_height)
        on_grid = all(is_count(side, CANVAS_GRID_PIXELS) and side % CANVAS_GRID_PIXELS == 0 for side in sides)
        require(on_grid, f"Drawing canvas sides must be multiples of {CANVAS_GRID_PIXELS}, got {sides}.")
        interval = self.save_interval_seconds
        is_number = isinstance(interval, int | float) and not isinstance(interval, bool)
        valid_interval = is_number and math.isfinite(interval) and interval > 0
        require(valid_interval, f"Drawing save_interval_seconds must be finite seconds > 0, got {interval!r}.")
        quality = self.interval_jpeg_quality
        valid_quality = isinstance(quality, Unavailable) or (is_count(quality, 1) and quality <= 100)
        require(valid_quality, f"Drawing interval_jpeg_quality must be an int from 1 to 100 or unavailable, got {quality!r}.")

        # A drawing with suggestions off names no suggester and has no suggestions.
        require(isinstance(self.suggestions_enabled, bool), "Drawing suggestions_enabled must be true or false.")
        names_suggester = isinstance(self.suggester, str) and bool(self.suggester.strip())
        require(names_suggester == self.suggestions_enabled, "A drawing names a suggester exactly when suggestions are on.")
        object.__setattr__(self, "captures", tuple(self.captures))
        object.__setattr__(self, "suggestions", tuple(self.suggestions))
        require(self.suggestions_enabled or not self.suggestions, "A drawing with suggestions off cannot have suggestions.")
        self._check_captures()
        self._check_suggestions()
        self._check_follow()
        self._check_windows()
        self._check_study()
        require(self.initial_prompt is None or isinstance(self.initial_prompt, str), "Initial prompt must be text or null.")
        require(isinstance(self.guidance_prompt, str), "Guidance prompt must be text.")
        self._check_prompts()
        self._check_hidden_candidates()
        self._check_reveal_scores()

    def _require_reveal_capture(self, number: int, label: str) -> None:
        """
        Require the numbered capture to be a reveal capture with a canvas.

        Args:
            number (int): Capture number.
            label (str): What names the capture, used in the message.

        Returns:
            None: No return value.
        """
        exists = number <= len(self.captures)
        valid = exists and self.captures[number - 1].trigger == CaptureTrigger.REVEAL and self.captures[number - 1].canvas
        require(valid, f"{label} must be a reveal capture with a canvas, got capture {number}.")

    def _check_hidden_candidates(self) -> None:
        """
        Check that Prompt versions, candidates, lassos, and reveals are numbered and name existing captures and records.

        Returns:
            None: No return value.
        """
        # Hold the lists as tuples, since JSON loads them as lists.
        for name in ("prompt_versions", "candidates", "lassos", "reveals", "candidate_events"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, tuple(getattr(self, name)))
        candidates, lassos, reveals = self.candidates or (), self.lassos or (), self.reveals or ()

        # A drawing with suggestions off has no candidate records of any kind.
        scored = any(capture.reveal_scores for capture in self.captures)
        records = (self.candidate_method, self.candidate_generator, candidates, lassos, reveals, self.candidate_events)
        require(self.suggestions_enabled or not (scored or any(records)), "A drawing with suggestions off cannot have candidates, lassos, reveals, or reveal scores.")  # noqa: E501

        # Every list is numbered from 1, and each lasso was drawn on a reveal capture inside the canvas.
        for records_list, label in ((self.prompt_versions or (), "Prompt version"), (candidates, "Candidate"), (lassos, "Lasso"),
                                    (reveals, "Reveal")):
            check_numbered(records_list, label)
        for lasso in lassos:
            self._require_reveal_capture(lasso.capture, f"Lasso {lasso.number} capture")
            inside = all(x < self.canvas_width and y < self.canvas_height for x, y in lasso.points)
            require(inside, f"Lasso {lasso.number} points must lie inside the canvas.")

        # Each reveal names a lasso and a candidate, its baseline is a reveal capture, and its mask covers the canvas.
        canvas_size = (self.canvas_width, self.canvas_height)
        for reveal in reveals:
            number = reveal.number
            require(reveal.lasso <= len(lassos), f"Reveal {number} names a missing lasso {reveal.lasso}.")
            require(reveal.candidate <= len(candidates), f"Reveal {number} names a missing candidate {reveal.candidate}.")
            self._require_reveal_capture(reveal.baseline_capture, f"Reveal {number} baseline")
            size = (reveal.mask.width, reveal.mask.height)
            require(size == canvas_size, f"Reveal {number} mask is {size}, not the {canvas_size} canvas.")
            target_size = (reveal.target.width, reveal.target.height) if reveal.target else canvas_size
            require(target_size == canvas_size, f"Reveal {number} target is {target_size}, not the {canvas_size} canvas.")

    def _check_reveal_scores(self) -> None:
        """
        Check that each reveal score names an open reveal and that each decision uses only scores from its window.

        Returns:
            None: No return value.
        """
        # Each score names a reveal shown before its capture whose window had not ended, and scores its one piece.
        reveals = {reveal.number: reveal for reveal in self.reveals or ()}
        scored: dict[int, set[int]] = {}
        for capture in self.captures:
            for scores in capture.reveal_scores or ():
                number, reveal = scores.suggestion, reveals.get(scores.suggestion)
                require(self.follow_detector is not None, f"Capture {capture.number} has reveal scores but no follow method.")
                in_window = reveal is not None and (reveal.window is None or capture.number <= (reveal.window.last_capture or 0))
                require(in_window and reveal is not None and reveal.shown_at <= capture.at, f"Capture {capture.number} is scored against reveal {number}, which was not open.")  # noqa: E501
                parts = scores.parts
                require(parts is None or not scores.alignment.converged or len(parts) == 1, f"Capture {capture.number} must score reveal {number}'s one piece.")  # noqa: E501
                scored.setdefault(number, set()).add(capture.number)

        # A decision comes only from captures scored in its window.
        for reveal in reveals.values():
            parts = reveal.decision.parts if reveal.decision else ()
            deciding = {part.deciding_capture for part in parts if part.deciding_capture is not None}
            require(deciding <= scored.get(reveal.number, set()), f"Reveal {reveal.number} is decided by captures {sorted(deciding)} outside its window.")  # noqa: E501

    def _check_study(self) -> None:
        """
        Check that the study condition agrees with the enabled AI help.

        Returns:
            None: No return value.
        """
        # A study drawing's condition agrees with whether its AI help is on.
        if self.study is None:
            return

        require(isinstance(self.study, DrawingStudy), f"Drawing study must hold a condition, got {self.study!r}.")
        condition = self.study.condition
        state = "on" if condition == StudyCondition.AI else "off"
        require((condition == StudyCondition.AI) == self.suggestions_enabled, f"A study drawing in condition {condition} has suggestions {state}.")  # noqa: E501

    def _check_prompts(self) -> None:
        """
        Validate prompt suggestions and origins against their recorded texts and times.

        Returns:
            None: No return value.
        """
        # Prompt suggestions are AI help too, numbered in order, each after a capture of this drawing.
        if self.prompt_suggestions is not None:
            object.__setattr__(self, "prompt_suggestions", tuple(self.prompt_suggestions))
        prompt_suggestions = self.prompt_suggestions or ()
        has_none = not prompt_suggestions
        require(self.suggestions_enabled or has_none, "A drawing with suggestions off cannot have prompt suggestions.")
        check_prompt_suggestions(prompt_suggestions, "Drawing")
        for prompt_suggestion in prompt_suggestions:
            number, capture = prompt_suggestion.number, prompt_suggestion.after_capture
            require(capture is None or capture <= len(self.captures), f"Prompt suggestion {number} after_capture {capture} is not a capture of this drawing.")  # noqa: E501

        # Each stroke suggestion's prompt origin agrees with its prompt and the prompt suggestion it names.
        for suggestion in self.suggestions:
            prompt = suggestion.request.prompt if suggestion.request else None
            label = f"Suggestion {suggestion.number} prompt origin"
            check_prompt_origin(suggestion.prompt_origin, prompt, suggestion.requested_at, prompt_suggestions, label)

        # The final prompt is recorded when the drawing ends, with an origin exactly when there is a prompt.
        final_prompt, origin = self.final_prompt, self.final_prompt_origin
        require(final_prompt is None or isinstance(final_prompt, str | Unavailable), "Drawing final_prompt must be text, unavailable, or null.")  # noqa: E501
        require(origin is None or isinstance(origin, PromptOrigin | Unavailable), "Drawing final_prompt_origin must be an origin, unavailable, or null.")  # noqa: E501
        require(self.end is not None or not isinstance(final_prompt, str), "An open drawing has no final prompt.")
        require((final_prompt is None) == (origin is None), "A drawing has a final prompt origin exactly when it has one.")
        if isinstance(origin, PromptOrigin):
            require(isinstance(final_prompt, str), "A final prompt origin needs its final prompt.")
            assert isinstance(final_prompt, str) and self.ended_at is not None, "Checked above for an ended drawing."
            check_prompt_origin(origin, final_prompt, self.ended_at, prompt_suggestions, "Final prompt origin")

    def _check_captures(self) -> None:
        """
        Validate capture numbering, times, and the final capture reference.

        Returns:
            None: No return value.
        """
        # Captures are numbered without gaps, and every canvas has the drawing's canvas size.
        numbers = [capture.number for capture in self.captures]
        require(numbers == list(range(1, len(numbers) + 1)), f"Capture numbers must run from 1 without gaps, got {numbers}.")
        canvas_size = (self.canvas_width, self.canvas_height)
        for capture in self.captures:
            size = None if capture.canvas is None else (capture.canvas.width, capture.canvas.height)
            require(size in (None, canvas_size), f"Capture {capture.number} canvas is {size}, not the drawing's {canvas_size}.")

        # The final capture, when there is one, was taken at finish.
        if self.final_capture is not None:
            exists = is_count(self.final_capture, 1) and self.final_capture <= len(self.captures)
            final = self.final_capture
            require(exists and self.end is not None, f"Final capture {final!r} must be a capture of an ended drawing.")
            trigger = self.captures[final - 1].trigger
            require(trigger == CaptureTrigger.FINISH, f"Final capture {final} must have trigger finish, got {trigger}.")

    def _check_suggestions(self) -> None:
        """
        Validate suggestion numbering, times, and referenced baseline captures.

        Returns:
            None: No return value.
        """
        # Suggestions are numbered without gaps, and each names a capture of this drawing.
        numbers = [suggestion.number for suggestion in self.suggestions]
        require(numbers == list(range(1, len(numbers) + 1)), f"Suggestion numbers must run from 1 without gaps, got {numbers}.")
        canvas_size = (self.canvas_width, self.canvas_height)
        for suggestion in self.suggestions:
            number = suggestion.number
            require(suggestion.baseline_capture <= len(self.captures), f"Suggestion {number} names a missing baseline capture.")
            if suggestion.request is not None:
                request_size = (suggestion.request.canvas.width, suggestion.request.canvas.height)
                require(request_size == canvas_size, f"Suggestion {number} canvas is {request_size}, not {canvas_size}.")

            # A shown suggestion's baseline was taken at the press, has a canvas, and came before it was shown.
            if suggestion.status == SuggestionStatus.SHOWN:
                baseline = self.captures[suggestion.baseline_capture - 1]
                valid_baseline = baseline.trigger == CaptureTrigger.SUGGESTION and baseline.canvas is not None
                assert suggestion.shown_at is not None, "A shown suggestion's time shown was checked when it was built."
                require(valid_baseline and baseline.at <= suggestion.shown_at,
                        f"Suggestion {number} baseline must be a suggestion capture with a canvas, taken before it was shown.")

    def _check_follow(self) -> None:
        """
        Validate capture follow scores against their suggestion and part indexes.

        Returns:
            None: No return value.
        """
        # Scores need the method that made them, and each names the latest suggestion shown before its capture.
        shown = [suggestion for suggestion in self.suggestions if suggestion.status == SuggestionStatus.SHOWN]
        part_counts = {suggestion.number: len(suggestion.result.parts) for suggestion in shown if suggestion.result}
        for capture in self.captures:
            if capture.follow is None:
                continue

            number, scored = capture.number, capture.follow.suggestion
            require(self.follow_detector is not None, f"Capture {number} has follow scores but no follow method.")
            earlier = [suggestion.number for suggestion in shown if suggestion.baseline_capture < number]
            require(earlier and earlier[-1] == scored, f"Capture {number} is scored against suggestion {scored}, not the one open when it was taken.")  # noqa: E501

            # An aligned capture scores every part of that suggestion, unless it was saved before parts were scored.
            parts, aligned = capture.follow.parts, capture.follow.alignment.converged
            expected = part_counts[scored]
            require(parts is None or not aligned or len(parts) == expected, f"Capture {number} scores {len(parts or ())} parts, not suggestion {scored}'s {expected}.")  # noqa: E501


    def _check_windows(self) -> None:
        """
        Validate suggestion windows and their related capture scores.

        Returns:
            None: No return value.
        """
        # Drawings saved before decisions have no rule and no windows, and a rule needs the method whose scores it decides.
        shown = [suggestion for suggestion in self.suggestions if suggestion.status == SuggestionStatus.SHOWN]
        if self.rule is None:
            require(all(suggestion.window is None for suggestion in shown), "A drawing without a rule has no suggestion windows.")
            return

        require(isinstance(self.rule, FollowRule), f"Drawing rule must be a FollowRule, got {self.rule!r}.")
        require(self.follow_detector is not None, "A drawing with a follow rule needs its follow method.")

        # Only the latest shown suggestion of an open drawing has an open window, so at most one is open.
        for position, suggestion in enumerate(shown):
            open_expected = self.end is None and position == len(shown) - 1
            state = "open" if open_expected else "ended"
            require((suggestion.window is None) == open_expected, f"Suggestion {suggestion.number}'s window must be {state}.")
            if suggestion.window is not None:
                next_baseline = shown[position + 1].baseline_capture if position + 1 < len(shown) else None
                self._check_window(suggestion, next_baseline)

    def _check_window(self, suggestion: SuggestionRecord, next_baseline: int | None) -> None:
        """
        Validate one suggestion window and the capture references it contains.

        Args:
            suggestion (SuggestionRecord): Suggestion whose origin, window, or outcome is being checked.
            next_baseline (int | None): Baseline capture number of the next suggestion or None.

        Returns:
            None: No return value.
        """
        # The window holds the captures after the suggestion's press, up to the next shown suggestion's press when there is one.
        number, window, decision = suggestion.number, suggestion.window, suggestion.decision
        assert window is not None and decision is not None, "Only an ended window with its decision is checked."
        last = window.last_capture
        first_possible = suggestion.baseline_capture + 1
        valid_last = last is None or first_possible <= last <= len(self.captures)
        require(valid_last, f"Suggestion {number} window's last capture {last} is not a capture after its press.")
        by_next = window.end == WindowEnd.NEXT_SUGGESTION
        require(by_next == (next_baseline is not None), f"Suggestion {number} window ends by next_suggestion exactly when one followed.")  # noqa: E501
        require(last == next_baseline or next_baseline is None, f"Suggestion {number} window ends at capture {next_baseline}.")

        # Every capture scored against the suggestion lies inside the window, and so does each deciding capture.
        scored = [capture.number for capture in self.captures if capture.follow and capture.follow.suggestion == number]
        inside = set(range(first_possible, (last or 0) + 1))
        require(set(scored) <= inside, f"Suggestion {number} has scored captures {scored} outside its window.")
        deciding = [part.deciding_capture for part in decision.parts if part.deciding_capture is not None]
        require(set(deciding) <= set(scored), f"Suggestion {number} is decided by captures {deciding} outside its window.")


def list_window_scores(record: DrawingRecord, number: int) -> list[tuple[int, CaptureScores]]:
    """
    List the number and scores of each capture scored against a suggestion, which are exactly the scored captures of its window.
    """
    captures = record.captures
    return [(capture.number, capture.follow) for capture in captures if capture.follow and capture.follow.suggestion == number]


def decide_suggestion(record: DrawingRecord, suggestion: SuggestionRecord, rule: FollowRule) -> FollowDecision:
    """
    Decide a shown suggestion from the scores its drawing recorded, with any rule, without reading an image.

    Args:
        record (DrawingRecord): Drawing that holds the suggestion and its scored captures.
        suggestion (SuggestionRecord): Shown suggestion to decide.
        rule (FollowRule): Rule to apply, the drawing's own or another one for a reanalysis.

    Returns:
        FollowDecision: The suggestion's decision.
    """
    method = record.follow_detector
    if method is None or suggestion.result is None:
        raise ValueError(f"Suggestion {suggestion.number} cannot be decided without a follow method and a shown result.")

    window = list_window_scores(record, suggestion.number)
    return decide_follow(window, len(suggestion.result.parts), rule, (method.name, method.version))


def list_reveal_scores(record: DrawingRecord, number: int) -> list[tuple[int, CaptureScores]]:
    """
    List the capture numbers and scores recorded against one reveal, in capture order.
    """
    scored = [(capture.number, scores) for capture in record.captures for scores in capture.reveal_scores or ()]
    return [(capture, scores) for capture, scores in scored if scores.suggestion == number]


def decide_reveal(record: DrawingRecord, reveal: RevealRecord, rule: FollowRule) -> FollowDecision:
    """
    Decide whether a reveal was followed, as a suggestion with one part, from the scores of its window.

    Args:
        record (DrawingRecord): Drawing holding the reveal and its scored captures.
        reveal (RevealRecord): Reveal to decide.
        rule (FollowRule): Thresholds of the follow decision.

    Returns:
        FollowDecision: Followed, not followed, or undetermined, with its reason.
    """
    # A reveal is decided like a suggestion with one part, from the scores of its window.
    method = record.follow_detector
    if method is None:
        raise ValueError(f"Reveal {reveal.number} cannot be decided without a follow method.")

    # A piece whose image added no lines to follow says nothing about following, whatever was drawn.
    if reveal.target_pixels == 0:
        part = PartDecision(part=0, result=FollowResult.UNDETERMINED, deciding_capture=None, reason=NO_TARGET_REASON)
        return FollowDecision(method=method.name, method_version=method.version, rule=rule, result=FollowResult.UNDETERMINED,
                              parts=(part,))

    return decide_follow(list_reveal_scores(record, reveal.number), 1, rule, (method.name, method.version))


def plain_value(value: ControlValue) -> ControlValue:
    """
    Turn a number subclass, such as a NumPy float, into the plain Python type, so records hold plain JSON numbers.
    """
    if isinstance(value, bool | str):
        return value

    if isinstance(value, int):
        return int(value)

    return float(value) if isinstance(value, float) else value


def steps_to_list(steps: tuple[PreprocessingStep, ...]) -> list[dict[str, object]]:
    """
    Serialize preprocessing steps, with every parameter as a plain JSON value.
    """
    return [{"name": step.name, "params": {name: plain_value(value) for name, value in step.params.items()}} for step in steps]


def steps_from_list(data: list[Mapping[str, Any]]) -> tuple[PreprocessingStep, ...]:
    """
    Rebuild preprocessing steps.
    """
    return tuple(PreprocessingStep(name=step["name"], params=step["params"]) for step in data)


def image_or_none(data: Mapping[str, Any] | None) -> ImageRef | None:
    """
    Rebuild an image reference, or None when the record holds none.
    """
    return None if data is None else image_from_dict(data)


def alignment_to_dict(alignment: Alignment) -> dict[str, object]:
    """
    Serialize an alignment, with the warp as a list of rows and an unavailable correlation as its reason.
    """
    return {
        "converged": alignment.converged,
        "correlation": encode_value(alignment.correlation),
        "warp": [list(row) for row in alignment.warp] if alignment.warp is not None else None,
        "occluded_share": alignment.occluded_share,
        "filled_share": encode_value(alignment.filled_share),
        "aligned_on": encode_value(alignment.aligned_on),
    }


def encode_tolerance_scores(scores: Mapping[int, float | Unavailable]) -> dict[str, object]:
    """
    Encode tolerance keys as strings and preserve unavailable score values.
    """
    # JSON keys are text, so each tolerance becomes its digits.
    return {str(tolerance): encode_value(value) for tolerance, value in scores.items()}


def decode_tolerance_scores(data: Mapping[str, Any]) -> dict[Any, Any]:
    """
    Decode tolerance keys to integers and restore unavailable score values.
    """
    # Turn the tolerance digits back into ints, leaving anything else for the record to refuse.
    return {int(tolerance) if tolerance.isdigit() else tolerance: decode_value(value) for tolerance, value in data.items()}


def part_scores_to_dict(scores: PartScores) -> dict[str, object]:
    """
    Serialize one part's scores in the fixed key order of drawing.json, with unavailable values as their reasons.
    """
    return {
        "part": scores.part,
        "occluded_share": scores.occluded_share,
        "new_pixels_near": scores.new_pixels_near,
        "coverage": encode_tolerance_scores(scores.coverage),
        "precision": encode_tolerance_scores(scores.precision),
        "chamfer_part_to_new": encode_value(scores.chamfer_part_to_new),
        "chamfer_new_to_part": encode_value(scores.chamfer_new_to_part),
    }


def part_scores_from_dict(data: Mapping[str, Any]) -> PartScores:
    """
    Rebuild one part's scores through their validating constructor.
    """
    return PartScores(part=data["part"], occluded_share=data["occluded_share"], new_pixels_near=data["new_pixels_near"],
                      coverage=decode_tolerance_scores(data["coverage"]), precision=decode_tolerance_scores(data["precision"]),
                      chamfer_part_to_new=decode_value(data["chamfer_part_to_new"]),
                      chamfer_new_to_part=decode_value(data["chamfer_new_to_part"]))


def capture_scores_to_dict(scores: CaptureScores) -> dict[str, object]:
    """
    Serialize a capture's scores against the open suggestion, in the fixed key order of drawing.json.
    """
    return {
        "suggestion": scores.suggestion,
        "seconds_since_shown": scores.seconds_since_shown,
        "alignment": alignment_to_dict(scores.alignment),
        "new_stroke_pixels": scores.new_stroke_pixels,
        "parts": [part_scores_to_dict(part) for part in scores.parts] if scores.parts is not None else None,
    }


def capture_scores_from_dict(data: Mapping[str, Any]) -> CaptureScores:
    """
    Rebuild a capture's scores through their validating constructors.
    """
    # Alignments saved before the filled share or the aligned region have no filled_share or aligned_on key.
    alignment_data = data["alignment"]
    filled_share = decode_value(alignment_data.get("filled_share", {"unavailable": FILLED_SHARE_NOT_RECORDED}))
    aligned_on = decode_value(alignment_data.get("aligned_on", {"unavailable": ALIGNED_ON_NOT_RECORDED}))
    alignment = Alignment(converged=alignment_data["converged"], correlation=decode_value(alignment_data["correlation"]),
                          warp=alignment_data["warp"], occluded_share=alignment_data["occluded_share"],
                          filled_share=filled_share, aligned_on=aligned_on)

    # Scores saved before per-part scoring have no parts key.
    parts = data.get("parts")
    return CaptureScores(suggestion=data["suggestion"], seconds_since_shown=data["seconds_since_shown"], alignment=alignment,
                         new_stroke_pixels=data["new_stroke_pixels"],
                         parts=tuple(part_scores_from_dict(part) for part in parts) if parts is not None else None)


def follow_method_to_dict(method: FollowMethod) -> dict[str, object]:
    """
    Serialize the drawing's follow method with plain parameter values.
    """
    return {"method": method.name, "version": method.version, "params": {name: plain_value(value) for name, value in method.params.items()}}  # noqa: E501


def follow_method_from_dict(data: Mapping[str, Any] | None) -> FollowMethod | None:
    """
    Rebuild the drawing's follow method, or None when the record holds none.
    """
    return None if data is None else FollowMethod(name=data["method"], version=data["version"], params=data["params"])


def rule_to_dict(rule: FollowRule) -> dict[str, object]:
    """
    Serialize a follow rule with every threshold by name.
    """
    return asdict(rule)


def rule_from_dict(data: Mapping[str, Any] | None) -> FollowRule | None:
    """
    Rebuild a follow rule, or None when the record holds none.
    """
    return None if data is None else FollowRule(**data)


def window_to_dict(window: SuggestionWindow) -> dict[str, object]:
    """
    Serialize how a suggestion's window ended.
    """
    return {"ended_at": window.ended_at.isoformat(), "end": window.end, "last_capture": window.last_capture}


def window_from_dict(data: Mapping[str, Any] | None) -> SuggestionWindow | None:
    """
    Rebuild how a suggestion's window ended, or None while it is open or in older drawings.
    """
    if data is None:
        return None

    return SuggestionWindow(ended_at=parse_time(data["ended_at"]), end=data["end"], last_capture=data["last_capture"])


def decision_to_dict(decision: FollowDecision) -> dict[str, object]:
    """
    Serialize a follow decision with its method, rule, combined result, and part decisions.
    """
    return {
        "method": decision.method,
        "method_version": decision.method_version,
        "rule": rule_to_dict(decision.rule),
        "result": decision.result,
        "reason": decision.reason,
        "parts": [asdict(part) for part in decision.parts],
    }


def decision_from_dict(data: Mapping[str, Any] | None) -> FollowDecision | None:
    """
    Rebuild a follow decision through its validating constructors, or None while undecided.
    """
    if data is None:
        return None

    parts = tuple(PartDecision(**part) for part in data["parts"])
    rule = cast(FollowRule, rule_from_dict(data["rule"]))
    return FollowDecision(method=data["method"], method_version=data["method_version"], rule=rule,
                          result=data["result"], parts=parts, reason=data["reason"])


def reveal_scores_to_dict(scores: CaptureScores) -> dict[str, object]:
    """
    Serialize reveal scores with the reveal number written as reveal.
    """
    # The scores' suggestion field holds the reveal number, written as reveal.
    data = capture_scores_to_dict(scores)
    return {"reveal": data.pop("suggestion")} | data


def reveal_scores_from_dict(data: Mapping[str, Any]) -> CaptureScores:
    """
    Restore reveal scores, reading the reveal number from reveal.
    """
    return capture_scores_from_dict({"suggestion": data["reveal"]} | dict(data))


def records_or_none(data: list[Mapping[str, Any]] | None, convert: Callable[[Mapping[str, Any]], RecordT]) -> tuple[RecordT, ...] | None:  # noqa: E501
    """
    Convert a list of records, or return None for a drawing saved before the list existed.
    """
    # Drawings saved before a list existed have no key, which loads as null.
    return None if data is None else tuple(convert(item) for item in data)


def capture_to_dict(capture: CaptureRecord) -> dict[str, object]:
    """
    Serialize a capture in the fixed key order of drawing.json.

    Args:
        capture (CaptureRecord): Capture to serialize.

    Returns:
        dict[str, object]: JSON-ready capture.
    """
    reveal_scores = capture.reveal_scores
    return {
        "number": capture.number,
        "trigger": capture.trigger,
        "at": capture.at.isoformat(),
        "seconds_since_start": capture.seconds_since_start,
        "source": capture.source,
        "frame_age_seconds": encode_value(capture.frame_age_seconds),
        "rotation": capture.rotation,
        "raw": asdict(capture.raw),
        "canvas": asdict(capture.canvas) if capture.canvas else None,
        "filled": asdict(capture.filled) if capture.filled else None,
        "preprocessing": steps_to_list(capture.steps),
        "timings_seconds": dict(capture.timings_seconds),
        "follow": capture_scores_to_dict(capture.follow) if capture.follow else None,
        "reveal_scores": None if reveal_scores is None else [reveal_scores_to_dict(scores) for scores in reveal_scores],
        "failure": asdict(capture.failure) if capture.failure else None,
    }


def capture_from_dict(data: Mapping[str, Any]) -> CaptureRecord:
    """
    Rebuild a capture through its validating constructor.

    Args:
        data (Mapping[str, Any]): Serialized capture.

    Returns:
        CaptureRecord: The validated capture.
    """
    failure = StageFailure(**data["failure"]) if data["failure"] is not None else None

    # Captures saved before follow detection have no follow key, and those saved before filled masks no filled key.
    follow = capture_scores_from_dict(data["follow"]) if data.get("follow") is not None else None
    filled = image_or_none(data.get("filled"))
    reveal_scores = records_or_none(data.get("reveal_scores"), reveal_scores_from_dict)
    return CaptureRecord(number=data["number"], trigger=data["trigger"], at=parse_time(data["at"]),
                         seconds_since_start=data["seconds_since_start"], source=data["source"],
                         frame_age_seconds=decode_value(data["frame_age_seconds"]), rotation=data["rotation"],
                         raw=image_from_dict(data["raw"]), canvas=image_or_none(data["canvas"]),
                         steps=steps_from_list(data["preprocessing"]), timings_seconds=data["timings_seconds"], failure=failure,
                         follow=follow, filled=filled, reveal_scores=reveal_scores)


def stroke_request_to_dict(request: StrokeSuggestionRequest) -> dict[str, object]:
    """
    Serialize a stroke suggestion request, with the prompt exactly as typed.
    """
    return {
        "canvas": asdict(request.canvas),
        "prompt": request.prompt,
        "seed": request.seed,
        "controls": dict(request.controls),
        "max_parts": request.max_parts,
    }


def stroke_request_from_dict(data: Mapping[str, Any]) -> StrokeSuggestionRequest:
    """
    Rebuild a stroke suggestion request through its validating constructor.
    """
    return StrokeSuggestionRequest(canvas=image_from_dict(data["canvas"]), prompt=data["prompt"], seed=data["seed"],
                                   controls=data["controls"], max_parts=data["max_parts"])


def stroke_suggestion_to_dict(result: StrokeSuggestion, part_colors: tuple[str, ...]) -> dict[str, object]:
    """
    Serialize a suggester's result, writing each part's overlay color into the part.

    Args:
        result (StrokeSuggestion): Result to serialize.
        part_colors (tuple[str, ...]): Overlay color of each part, by index.

    Returns:
        dict[str, object]: JSON-ready result.
    """
    parts = [
        {
            "index": part.index,
            "mask": asdict(part.mask),
            "box": list(part.box),
            "pixel_count": part.pixel_count,
            "skeleton_pixels": part.skeleton_pixels,
            "color": color,
            "label": part.label,
        }
        for part, color in zip(result.parts, part_colors, strict=True)
    ]
    line_drawing = result.line_drawing
    return {
        "suggester": backend_to_dict(result.suggester),
        "effective": effective_to_dict(result.effective),
        "seed": encode_value(result.seed),
        "line_drawing": encode_value(line_drawing) if isinstance(line_drawing, Unavailable) else asdict(line_drawing),
        "parts": parts,
        "timings_seconds": dict(result.timings_seconds),
    }


def stroke_suggestion_from_dict(data: Mapping[str, Any]) -> tuple[StrokeSuggestion, tuple[str, ...]]:
    """
    Rebuild a suggester's result and the overlay color of each part.

    Args:
        data (Mapping[str, Any]): Serialized result.

    Returns:
        tuple[StrokeSuggestion, tuple[str, ...]]: The validated result and the part colors.
    """
    parts = tuple(SuggestedPart(index=item["index"], mask=image_from_dict(item["mask"]), box=item["box"],
                                pixel_count=item["pixel_count"], skeleton_pixels=item["skeleton_pixels"], label=item["label"])
                  for item in data["parts"])

    # Check for an unavailable line drawing first, since decode_value treats any dict as one.
    line_data = data["line_drawing"]
    line_drawing = decode_value(line_data) if "unavailable" in line_data else image_from_dict(line_data)
    result = StrokeSuggestion(suggester=backend_from_dict(data["suggester"]), effective=effective_from_dict(data["effective"]),
                              seed=decode_value(data["seed"]), line_drawing=line_drawing, parts=parts,
                              timings_seconds=data["timings_seconds"])
    return result, tuple(item["color"] for item in data["parts"])


def suggestion_to_dict(suggestion: SuggestionRecord) -> dict[str, object]:
    """
    Serialize a suggestion in the fixed key order of drawing.json.

    Args:
        suggestion (SuggestionRecord): Suggestion to serialize.

    Returns:
        dict[str, object]: JSON-ready suggestion.
    """
    request, result, overlay, failure = suggestion.request, suggestion.result, suggestion.overlay, suggestion.failure
    return {
        "number": suggestion.number,
        "id": suggestion.id,
        "status": suggestion.status,
        "requested_at": suggestion.requested_at.isoformat(),
        "shown_at": suggestion.shown_at.isoformat() if suggestion.shown_at else None,
        "baseline_capture": suggestion.baseline_capture,
        "request": stroke_request_to_dict(request) if request else None,
        "prompt_origin": prompt_origin_to_dict(suggestion.prompt_origin),
        "result": stroke_suggestion_to_dict(result, suggestion.part_colors) if result else None,
        "overlay": asdict(overlay) if overlay else None,
        "timings_seconds": dict(suggestion.timings_seconds),
        "window": window_to_dict(suggestion.window) if suggestion.window else None,
        "decision": decision_to_dict(suggestion.decision) if suggestion.decision else None,
        "failure": asdict(failure) if failure else None,
    }


def suggestion_from_dict(data: Mapping[str, Any]) -> SuggestionRecord:
    """
    Rebuild a suggestion through its validating constructor.

    Args:
        data (Mapping[str, Any]): Serialized suggestion.

    Returns:
        SuggestionRecord: The validated suggestion.
    """
    request = stroke_request_from_dict(data["request"]) if data["request"] is not None else None
    result, part_colors = stroke_suggestion_from_dict(data["result"]) if data["result"] is not None else (None, ())
    failure = StageFailure(**data["failure"]) if data["failure"] is not None else None
    shown_at = parse_time(data["shown_at"]) if data["shown_at"] is not None else None

    # Suggestions saved before decisions have no window or decision keys, and those before prompt origins no origin.
    return SuggestionRecord(number=data["number"], id=data["id"], status=data["status"],
                            requested_at=parse_time(data["requested_at"]), shown_at=shown_at,
                            baseline_capture=data["baseline_capture"], request=request, result=result,
                            part_colors=part_colors, overlay=image_or_none(data["overlay"]),
                            timings_seconds=data["timings_seconds"], failure=failure, window=window_from_dict(data.get("window")),
                            decision=decision_from_dict(data.get("decision")),
                            prompt_origin=prompt_origin_from_dict(data.get("prompt_origin")))


def candidate_to_dict(candidate: CandidateRecord) -> dict[str, object]:
    """
    Serialize a candidate record in the fixed key order of drawing.json.
    """
    return {
        "number": candidate.number,
        "id": candidate.id,
        "job": candidate.job,
        "prompt_version": candidate.prompt_version,
        "prompt": candidate.prompt,
        "seed": candidate.seed,
        "source_seconds": candidate.source_seconds,
        "after_capture": candidate.after_capture,
        "generated_seconds": candidate.generated_seconds,
        "generator": backend_to_dict(candidate.generator),
        "effective": effective_to_dict(candidate.effective),
        "canvas_box": list(candidate.canvas_box),
        "input": asdict(candidate.model_input),
        "output": asdict(candidate.output),
        "timings_seconds": dict(candidate.timings_seconds),
        "peak_memory_bytes": encode_value(candidate.peak_memory_bytes),
    }


def candidate_from_dict(data: Mapping[str, Any]) -> CandidateRecord:
    """
    Restore a candidate record from JSON data.
    """
    return CandidateRecord(number=data["number"], id=data["id"], job=data["job"], prompt_version=data["prompt_version"],
                           prompt=data["prompt"], seed=data["seed"], source_seconds=data["source_seconds"],
                           after_capture=data["after_capture"], generated_seconds=data["generated_seconds"],
                           generator=backend_from_dict(data["generator"]), effective=effective_from_dict(data["effective"]),
                           canvas_box=data["canvas_box"], model_input=image_from_dict(data["input"]),
                           output=image_from_dict(data["output"]), timings_seconds=data["timings_seconds"],
                           peak_memory_bytes=decode_value(data["peak_memory_bytes"]))


def lasso_to_dict(lasso: LassoRecord) -> dict[str, object]:
    """
    Serialize a lasso record in the fixed key order of drawing.json.
    """
    return {
        "number": lasso.number,
        "at": lasso.at.isoformat(),
        "seconds_since_start": lasso.seconds_since_start,
        "capture": lasso.capture,
        "points": [list(point) for point in lasso.points],
        "status": lasso.status,
        "proposed": lasso.proposed,
    }


def lasso_from_dict(data: Mapping[str, Any]) -> LassoRecord:
    """
    Restore a lasso record from JSON data.
    """
    return LassoRecord(number=data["number"], at=parse_time(data["at"]), seconds_since_start=data["seconds_since_start"],
                       capture=data["capture"], points=data["points"], status=data["status"],
                       proposed=data.get("proposed", False))


def reveal_to_dict(reveal: RevealRecord) -> dict[str, object]:
    """
    Serialize a reveal record in the fixed key order of drawing.json.
    """
    return {
        "number": reveal.number,
        "id": reveal.id,
        "lasso": reveal.lasso,
        "request": reveal.request,
        "requested_at": reveal.requested_at.isoformat(),
        "shown_at": reveal.shown_at.isoformat(),
        "baseline_capture": reveal.baseline_capture,
        "candidate": reveal.candidate,
        "fit": asdict(reveal.fit),
        "mask": asdict(reveal.mask),
        "pixel_count": reveal.pixel_count,
        "skeleton_pixels": reveal.skeleton_pixels,
        "attached_share": reveal.attached_share,
        "score": reveal.score,
        "rank": reveal.rank,
        "usable_candidates": reveal.usable_candidates,
        "aligned_candidates": reveal.aligned_candidates,
        "pool_candidates": reveal.pool_candidates,
        "color": reveal.color,
        "timings_seconds": dict(reveal.timings_seconds),
        "window": window_to_dict(reveal.window) if reveal.window else None,
        "decision": decision_to_dict(reveal.decision) if reveal.decision else None,
        "hidden_at": reveal.hidden_at.isoformat() if reveal.hidden_at else None,
        "target": asdict(reveal.target) if reveal.target else None,
        "target_pixels": reveal.target_pixels,
    }


def reveal_from_dict(data: Mapping[str, Any]) -> RevealRecord:
    """
    Restore a reveal record from JSON data.
    """
    return RevealRecord(number=data["number"], id=data["id"], lasso=data["lasso"], request=data["request"],
                        requested_at=parse_time(data["requested_at"]), shown_at=parse_time(data["shown_at"]),
                        baseline_capture=data["baseline_capture"], candidate=data["candidate"], fit=CandidateFit(**data["fit"]),
                        mask=image_from_dict(data["mask"]), pixel_count=data["pixel_count"],
                        skeleton_pixels=data["skeleton_pixels"], attached_share=data["attached_share"], score=data["score"],
                        rank=data["rank"], usable_candidates=data["usable_candidates"],
                        aligned_candidates=data["aligned_candidates"], pool_candidates=data["pool_candidates"],
                        color=data["color"], timings_seconds=data["timings_seconds"], window=window_from_dict(data["window"]),
                        decision=decision_from_dict(data["decision"]),
                        hidden_at=parse_time(data["hidden_at"]) if data.get("hidden_at") else None,
                        target=image_from_dict(data["target"]) if data.get("target") else None,
                        target_pixels=data.get("target_pixels"))


def backend_or_none(data: Mapping[str, Any] | None) -> BackendIdentity | None:
    """
    Restore an optional backend identity, None when the drawing has none.
    """
    return None if data is None else backend_from_dict(data)


def study_from_dict(data: Mapping[str, Any] | None) -> DrawingStudy | None:
    """
    Restore an optional drawing study condition from JSON data.
    """
    # Drawings outside study mode write null, and drawings saved before study mode have no key.
    return None if data is None else DrawingStudy(condition=data["condition"])


def final_prompt_origin_from_dict(data: Mapping[str, Any]) -> PromptOrigin | Unavailable | None:
    """
    Restore the final prompt origin while distinguishing null from an older missing field.

    Args:
        data (Mapping[str, Any]): Serialized data to decode or encode.

    Returns:
        PromptOrigin | Unavailable | None: Final origin, null when absent, or unavailable for older records.
    """
    # An open drawing writes null, while a drawing saved before final prompts has no key, which is not recorded.
    if "final_prompt_origin" in data and data["final_prompt_origin"] is None:
        return None

    return prompt_origin_from_dict(data.get("final_prompt_origin"))


def drawing_to_dict(record: DrawingRecord) -> dict[str, object]:
    """
    Serialize a drawing record in the fixed key order of drawing.json.

    Args:
        record (DrawingRecord): Drawing to serialize.

    Returns:
        dict[str, object]: JSON-ready drawing record.
    """
    prompt_suggestions, origin = record.prompt_suggestions, record.final_prompt_origin
    prompt_list = None if prompt_suggestions is None else [prompt_suggestion_to_dict(item) for item in prompt_suggestions]
    return {
        "schema_version": record.schema_version,
        "drawing": record.number,
        "drawing_id": record.drawing_id,
        "started_at": record.started_at.isoformat(),
        "ended_at": record.ended_at.isoformat() if record.ended_at else None,
        "end": record.end,
        "canvas": {"width": record.canvas_width, "height": record.canvas_height},
        "save_interval_seconds": record.save_interval_seconds,
        "interval_jpeg_quality": encode_value(record.interval_jpeg_quality),
        "suggestions_enabled": record.suggestions_enabled,
        "suggester": record.suggester,
        "study": asdict(record.study) if record.study else None,
        "follow_detector": follow_method_to_dict(record.follow_detector) if record.follow_detector else None,
        "rule": rule_to_dict(record.rule) if record.rule else None,
        "captures": [capture_to_dict(capture) for capture in record.captures],
        "suggestions": [suggestion_to_dict(suggestion) for suggestion in record.suggestions],
        "prompt_versions": None if record.prompt_versions is None else [asdict(version) for version in record.prompt_versions],
        "candidate_method": follow_method_to_dict(record.candidate_method) if record.candidate_method else None,
        "candidate_generator": backend_to_dict(record.candidate_generator) if record.candidate_generator else None,
        "candidates": None if record.candidates is None else [candidate_to_dict(item) for item in record.candidates],
        "lassos": None if record.lassos is None else [lasso_to_dict(lasso) for lasso in record.lassos],
        "reveals": None if record.reveals is None else [reveal_to_dict(reveal) for reveal in record.reveals],
        "candidate_events": None if record.candidate_events is None else [asdict(event) for event in record.candidate_events],
        "prompt_suggestions": prompt_list,
        "initial_prompt": record.initial_prompt,
        "guidance_prompt": record.guidance_prompt,
        "final_capture": record.final_capture,
        "final_prompt": encode_value(record.final_prompt),
        "final_prompt_origin": prompt_origin_to_dict(origin) if origin is not None else None,
    }


def drawing_from_dict(data: Mapping[str, Any]) -> DrawingRecord:
    """
    Rebuild a drawing record through the validating constructors.

    Args:
        data (Mapping[str, Any]): Contents of drawing.json.

    Returns:
        DrawingRecord: The validated drawing record.
    """
    check_schema_version(data)
    quality = decode_value(data.get("interval_jpeg_quality", {"unavailable": JPEG_QUALITY_NOT_RECORDED}))
    final_prompt = decode_value(data.get("final_prompt", {"unavailable": FINAL_PROMPT_NOT_RECORDED}))
    ended_at = parse_time(data["ended_at"]) if data["ended_at"] is not None else None
    canvas = data["canvas"]
    return DrawingRecord(schema_version=data["schema_version"], number=data["drawing"], drawing_id=data["drawing_id"],
                         started_at=parse_time(data["started_at"]), ended_at=ended_at, end=data["end"],
                         canvas_width=canvas["width"], canvas_height=canvas["height"],
                         save_interval_seconds=data["save_interval_seconds"], suggestions_enabled=data["suggestions_enabled"],
                         suggester=data["suggester"], captures=tuple(capture_from_dict(item) for item in data["captures"]),
                         suggestions=tuple(suggestion_from_dict(item) for item in data["suggestions"]),
                         final_capture=data["final_capture"],
                         follow_detector=follow_method_from_dict(data.get("follow_detector")),
                         interval_jpeg_quality=quality, rule=rule_from_dict(data.get("rule")),
                         study=study_from_dict(data.get("study")),
                         prompt_suggestions=prompt_suggestions_or_none(data.get("prompt_suggestions")),
                         final_prompt=final_prompt, final_prompt_origin=final_prompt_origin_from_dict(data),
                         initial_prompt=data.get("initial_prompt"), guidance_prompt=data.get("guidance_prompt", ""),
                         prompt_versions=records_or_none(data.get("prompt_versions"), lambda item: PromptVersion(**item)),
                         candidate_method=follow_method_from_dict(data.get("candidate_method")),
                         candidate_generator=backend_or_none(data.get("candidate_generator")),
                         candidates=records_or_none(data.get("candidates"), candidate_from_dict),
                         lassos=records_or_none(data.get("lassos"), lasso_from_dict),
                         reveals=records_or_none(data.get("reveals"), reveal_from_dict),
                         candidate_events=records_or_none(data.get("candidate_events"), lambda item: CandidateEvent(**item)))


def list_drawing_images(record: DrawingRecord) -> list[ImageRef]:
    """
    List every image a drawing recorded, relative to its folder, without duplicates.

    Args:
        record (DrawingRecord): Drawing to list.

    Returns:
        list[ImageRef]: Capture, suggestion, candidate, and reveal mask and target images in record order.
    """
    captured = [(capture.raw, capture.canvas, capture.filled) for capture in record.captures]
    images = [image for files in captured for image in files if image is not None]
    for suggestion in record.suggestions:
        images += [suggestion.request.canvas] if suggestion.request else []
        images += list(suggestion.result.images) if suggestion.result else []
        images += [suggestion.overlay] if suggestion.overlay else []
    for candidate in record.candidates or ():
        images += [candidate.model_input, candidate.output]
    images += [image for reveal in record.reveals or () for image in (reveal.mask, reveal.target) if image is not None]

    return list({image.path: image for image in images}.values())

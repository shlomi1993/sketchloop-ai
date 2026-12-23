"""
A guided drawing that records its captures, Prompt versions, and reveals from its start to its end, and draws their overlay.
"""

import cv2
import numpy as np
import threading
import time
import uuid

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Final, TypeVar

from sketchloop.candidates import CandidateGenerator
from sketchloop.candidates.pool import ACTIVITY_REACH_PIXELS, ACTIVITY_STROKE_PIXELS, PoolPolicy, PooledCandidate
from sketchloop.candidates.reveal import (CandidateFit, RevealParams, RevealedLines, describe_reveal_params, fill_lasso,
                                          find_dismissed, find_hidden_area, find_sketch_strokes, fit_to_sketch,
                                          keep_thin_strokes, place_candidate, propose_area, rank_reveals, reveal_lines,
                                          score_revealed_mask)
from sketchloop.capture import CapturedSketch, encode_frame_jpeg
from sketchloop.domain import SCHEMA_VERSION, Rotation, SketchLoopError, SketchSource, Unavailable
from sketchloop.experiments import (OUTSIDE_DRAWING_REASON, CandidateEvent, CandidateRecord, CaptureRecord, CaptureTrigger,
                                    DrawingEnd, DrawingRecord, DrawingStudy, ExperimentStore, LassoRecord, LassoStatus,
                                    PromptOrigin, PromptSuggestionRecord, PromptVersion, RevealRecord, RevealRequest, StoreError,
                                    SuggestionStage, SuggestionWindow, WindowEnd, decide_reveal, describe_stage_failure,
                                    resolve_frame_age, resolve_prompt_origin)
from sketchloop.experiments.drawings import PART_COLORS
from sketchloop.follow import (MIN_OCCLUDER_SHARE, PROVISIONAL_RULE, AlignedStrokeFollowDetector, CaptureScores,
                               FollowDetector, FollowMethod, describe_follow_method, make_ellipse)
from sketchloop.line_parts import count_skeleton_pixels
from sketchloop.outlines import draw_new_outlines
from sketchloop.preprocessing import (FocusArea, PaperCanvas, SheetStabilizer, decode_grayscale, encode_grayscale_png,
                                      flatten_shading, make_paper_canvas)


CAPTURE_TIMING: Final = "capture"  # Timing key of the time taken to receive and encode the frame
OVERLAY_OPACITY: Final = 0.8  # Share of the overlay color in the preview where a piece is drawn
REVEAL_PAPER_LEVEL: Final = 235  # Hidden-image pixels at least this light are paper and stay transparent
REVEAL_INK_LEVEL: Final = 60  # Hidden-image pixels this dark or darker show at full strength
INTERVAL_JPEG_QUALITY: Final = 90  # JPEG quality of interval captures' raw frames, while reveal and finish frames stay PNG
JPEG_MEDIA_TYPE: Final = "image/jpeg"
CANDIDATE_METHOD: Final = ("hidden-candidates", "2")  # Name and version of the hidden-candidate method, bumped when it changes
LASSO_OUTLINE: Final = (128, 128, 128, 255)  # RGBA of the thin outline around a lasso still waiting for a candidate
PROPOSED_LOOP_WIDTH_PIXELS: Final = 2  # Width of the loop drawn around a piece the system proposed, in the piece's color
NumberedT = TypeVar("NumberedT", LassoRecord, RevealRecord)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class VisibleReveal:
    """
    A revealed piece still on the overlay, with what scoring and the page need until it is dismissed.
    """
    number: int  # Reveal number in the drawing
    color: str  # Overlay color the person sees
    mask: np.ndarray  # Revealed lines at the canvas size, 255 on the piece
    patch: np.ndarray  # RGBA pixels of the hidden image the page shows inside the lasso, transparent elsewhere
    click_area: np.ndarray  # Pixels a click on the piece may hit, 255 inside, the whole lasso for outlines
    scored_payload: bytes | None  # PNG bytes of the part scored for following, its target or its mask, None with no lines
    baseline: PaperCanvas  # Canvas of the reveal's baseline capture
    shown_seconds: float  # Seconds from the drawing's start to when it was shown
    loop: tuple[tuple[int, int], ...] | None = None  # Loop drawn around a piece the system proposed, None for a person's lasso


def name_capture_files(number: int, raw_path: str) -> tuple[str, str, str]:
    """
    Name a capture's raw file, keeping its extension, its canvas file, and its filled mask, under captures/ in the drawing folder.
    """
    suffix = PurePosixPath(raw_path).suffix.lower() or ".png"
    stem = f"captures/capture-{number:04d}"
    return f"{stem}-raw{suffix}", f"{stem}.png", f"{stem}-filled.png"


def compress_interval_frame(captured: CapturedSketch) -> CapturedSketch:
    """
    Re-encode a raw frame as JPEG for an interval capture, keeping a JPEG as received and adding the time to the capture.

    Args:
        captured (CapturedSketch): Raw frame as received, PNG or JPEG.

    Returns:
        CapturedSketch: The frame as JPEG at INTERVAL_JPEG_QUALITY, or unchanged when it already was JPEG or cannot be decoded.
    """
    if captured.image.media_type == JPEG_MEDIA_TYPE:
        return captured

    # Keep every channel, so the JPEG has the frame's colors, and leave an undecodable frame for the canvas step to record.
    started = time.perf_counter()
    pixels = cv2.imdecode(np.frombuffer(captured.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint8:
        return captured

    image, payload = encode_frame_jpeg(pixels, INTERVAL_JPEG_QUALITY)
    return CapturedSketch(image=image, payload=payload, capture_seconds=captured.capture_seconds + time.perf_counter() - started)


def parse_hex_color(color: str) -> tuple[int, int, int]:
    """
    Turn a "#RRGGBB" color into its red, green, and blue levels.
    """
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def build_reveal_patch(candidate: PooledCandidate, placed_gray: np.ndarray, area: np.ndarray, color: str,
                       outline_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Make the RGBA piece the page shows inside the lasso: a layout-preserving candidate's own pixels or outlines, or tinted lines.

    Args:
        candidate (PooledCandidate): Revealed candidate.
        placed_gray (np.ndarray): Candidate placed on the canvas in grayscale.
        area (np.ndarray): Visible lasso area, 255 inside.
        color (str): Overlay color as "#RRGGBB".
        outline_mask (np.ndarray | None, optional): Outlines shown instead of the candidate's pixels, 255 on them, or None.
            Defaults to None.

    Returns:
        np.ndarray: RGBA pixels at the canvas size, transparent outside the area.
    """
    # A candidate drawn over the sketch shows its own color pixels inside the lasso, and other candidates their lines tinted.
    height, width = area.shape
    patch = np.zeros((height, width, 4), dtype=np.uint8)
    if outline_mask is not None:
        patch[..., :3] = parse_hex_color(color)
        patch[..., 3] = outline_mask
        return patch

    if candidate.result.preserves_layout:
        left, top, canvas_width, canvas_height = candidate.result.canvas_box
        bgr = cv2.imdecode(np.frombuffer(candidate.result.payloads[candidate.result.output.path], np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None, "A candidate's image was decoded when it was made."
        patch[..., :3] = cv2.cvtColor(bgr[top:top + canvas_height, left:left + canvas_width], cv2.COLOR_BGR2RGB)
        patch[..., 3] = np.where(area > 0, 255, 0)
        return patch

    strength = np.clip((REVEAL_PAPER_LEVEL - placed_gray.astype(np.float32)) / (REVEAL_PAPER_LEVEL - REVEAL_INK_LEVEL), 0, 1)
    patch[..., :3] = parse_hex_color(color)
    patch[..., 3] = np.where(area > 0, strength * 255, 0).astype(np.uint8)
    return patch


def paint_patches(patches: Sequence[np.ndarray], width: int, height: int) -> np.ndarray:
    """
    Lay the visible pieces over a transparent image, later ones on top wherever they are opaque.

    Args:
        patches (Sequence[np.ndarray]): RGBA pieces, oldest first.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.

    Returns:
        np.ndarray: The RGBA overlay.
    """
    # Lay the visible pieces over a transparent image, later ones on top wherever they are opaque.
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    for patch in patches:
        shown = patch[..., 3] > 0
        overlay[shown] = patch[shown]

    return overlay


def blend_overlay(canvas: np.ndarray, overlay: np.ndarray | None) -> np.ndarray:
    """
    Return the grayscale canvas as RGB, with the overlay's colors blended at OVERLAY_OPACITY where it is opaque.
    """
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB).astype(np.float32)
    if overlay is not None:
        alpha = overlay[..., 3:].astype(np.float32) / 255 * OVERLAY_OPACITY
        rgb = rgb * (1 - alpha) + overlay[..., :3].astype(np.float32) * alpha

    return np.clip(rgb.round(), 0, 255).astype(np.uint8)


def describe_candidate_method(policy: PoolPolicy, params: RevealParams) -> FollowMethod:
    """
    Describe how a drawing's candidates were made and shown, with every pool, activity, and reveal setting.

    Args:
        policy (PoolPolicy): Candidate pool policy.
        params (RevealParams): Reveal settings.

    Returns:
        FollowMethod: The hidden-candidate method name, version, and settings.
    """
    # Every pool and reveal setting and the activity thresholds, so a drawing says how its candidates were made and shown.
    name, version = CANDIDATE_METHOD
    activity = {"activity_stroke_pixels": ACTIVITY_STROKE_PIXELS, "activity_reach_pixels": ACTIVITY_REACH_PIXELS,
                "activity_hand_share": MIN_OCCLUDER_SHARE}
    return FollowMethod(name=name, version=version, params=asdict(policy) | activity | describe_reveal_params(params))


def merge_numbered(records: Sequence[NumberedT], *updates: NumberedT) -> tuple[NumberedT, ...]:
    """
    Return the records in number order, with the updates replacing earlier records with the same numbers.
    """
    # Return the records in number order, with the updates replacing earlier versions with the same numbers.
    merged = {record.number: record for record in records} | {record.number: record for record in updates}
    return tuple(merged[number] for number in sorted(merged))


def build_candidate_record(number: int, candidate: PooledCandidate) -> tuple[CandidateRecord, dict[str, bytes]]:
    """
    Record a pooled candidate under its own folder in the drawing, with its file bytes for the next save.

    Args:
        number (int): Candidate number in the drawing.
        candidate (PooledCandidate): Candidate to record.

    Returns:
        tuple[CandidateRecord, dict[str, bytes]]: The candidate record and its files by relative path.
    """
    # Place the candidate's input and output under its own folder, with their bytes for the next save.
    folder = f"candidates/candidate-{number}/"
    result = candidate.result
    record = CandidateRecord(number=number, id=candidate.id, job=candidate.job, prompt_version=candidate.prompt_version,
                             prompt=candidate.prompt, seed=candidate.seed, source_seconds=candidate.source_seconds,
                             after_capture=candidate.after_capture, generated_seconds=candidate.generated_seconds,
                             generator=result.generator, effective=result.effective, canvas_box=result.canvas_box,
                             model_input=replace(result.model_input, path=folder + result.model_input.path),
                             output=replace(result.output, path=folder + result.output.path),
                             timings_seconds=result.timings_seconds, peak_memory_bytes=result.peak_memory_bytes)
    return record, {folder + path: payload for path, payload in result.payloads.items()}


def choose_traced_candidate(candidates: Sequence[PooledCandidate]) -> PooledCandidate | None:
    """
    Return the image a lasso would show among those traced into lines, the newest of the newest Guidance version, or None.
    """
    traced = [(candidate.prompt_version, index) for index, candidate in enumerate(candidates)
              if candidate.result.preserves_layout and candidate.outlines]
    return candidates[max(traced)[1]] if traced else None


class GuidedDrawing:
    """
    One drawing from its start to its end: captures, Guidance versions, revealed suggestions with their overlay, and drawing.json.
    """

    def __init__(self, store: ExperimentStore, session_id: str, number: int, candidate_generator: CandidateGenerator | None, *,
                 canvas_width: int, canvas_height: int, save_interval_seconds: float,
                 follow_detector: FollowDetector | None = None, study: DrawingStudy | None = None, initial_prompt: str = "",
                 pool_policy: PoolPolicy | None = None, reveal_params: RevealParams | None = None,
                 sheet_stabilizer: SheetStabilizer | None = None, focus_area: FocusArea | None = None) -> None:
        """
        Create and save an open drawing with its Initial prompt and an empty Guidance prompt as version 1.

        Args:
            store (ExperimentStore): Artifact and record store.
            session_id (str): Owning session identifier.
            number (int): Drawing number in the session.
            candidate_generator (CandidateGenerator | None): Candidate generator or None without AI.
            canvas_width (int): Canvas width in pixels.
            canvas_height (int): Canvas height in pixels.
            save_interval_seconds (float): Seconds between saved captures.
            follow_detector (FollowDetector | None): Follow detector or None for the default.
            study (DrawingStudy | None): Study condition or None.
            initial_prompt (str): Initial prompt at Start, fixed for the drawing, possibly empty.
            pool_policy (PoolPolicy | None): Candidate pool policy or None for the default.
            reveal_params (RevealParams | None): Reveal settings or None for the default.
            sheet_stabilizer (SheetStabilizer | None): Holder of the sheet every canvas is cut by, or None to cut each
                canvas by its own frame's sheet.
            focus_area (FocusArea | None): Area of the turned frame every canvas looks for the sheet in, or None for the
                whole frame.

        Returns:
            None: None.
        """
        self.store = store
        self.session_id = session_id
        self.follow_detector = follow_detector or AlignedStrokeFollowDetector()
        self.pool_policy = pool_policy or PoolPolicy()
        self.reveal_params = reveal_params or RevealParams()
        self.sheet_stabilizer = sheet_stabilizer
        self.focus_area = focus_area
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._pending_files: dict[str, bytes] = {}
        self._overlay: np.ndarray | None = None
        self._visible: dict[int, VisibleReveal] = {}
        self._hiding: set[int] = set()  # Pieces already off the overlay whose dismissal is still being recorded
        self._dismissed: set[int] = set()  # Pieces a right click hid, whose windows go on until they are replaced

        # The drawing starts with its Initial prompt, an empty Guidance prompt as version 1, and empty candidate lists.
        generator = candidate_generator
        candidate_fields = {
            "initial_prompt": initial_prompt,
            "prompt_versions": (PromptVersion(number=1, text="", first_edit_seconds=0.0, last_edit_seconds=0.0),),
            "candidate_method": describe_candidate_method(self.pool_policy, self.reveal_params) if generator else None,
            "candidate_generator": generator.identity if generator else None,
            "candidates": (),
            "lassos": (),
            "reveals": (),
            "candidate_events": (),
        }
        self._record = DrawingRecord(schema_version=SCHEMA_VERSION, number=number, drawing_id=uuid.uuid4().hex,
                                     started_at=datetime.now(timezone.utc), ended_at=None, end=None, canvas_width=canvas_width,
                                     canvas_height=canvas_height, save_interval_seconds=save_interval_seconds,
                                     suggestions_enabled=generator is not None,
                                     suggester=type(generator).__name__ if generator is not None else None, captures=(),
                                     suggestions=(), final_capture=None,
                                     follow_detector=describe_follow_method(self.follow_detector) if generator else None,
                                     interval_jpeg_quality=INTERVAL_JPEG_QUALITY, rule=PROVISIONAL_RULE if generator else None,
                                     study=study, prompt_suggestions=(), final_prompt=None, final_prompt_origin=None,
                                     **candidate_fields)

        # Save the empty record now, so the drawing folder exists and loads as not finished if the server stops.
        self._save({})

    @property
    def record(self) -> DrawingRecord:
        """
        Return the drawing's current record, which may hold timings not yet written to drawing.json.
        """
        return self._record

    @property
    def lassos(self) -> tuple[LassoRecord, ...]:
        """
        Return the lassos, which every drawing started here holds, empty without hidden candidates.
        """
        return self._record.lassos or ()

    @property
    def reveals(self) -> tuple[RevealRecord, ...]:
        """
        Return the reveals, which every drawing started here holds, empty without hidden candidates.
        """
        return self._record.reveals or ()

    @property
    def is_open(self) -> bool:
        """
        Tell whether the drawing has not ended yet.
        """
        return self._record.end is None

    @property
    def seconds_since_start(self) -> float:
        """
        Return the seconds since the drawing started on its monotonic clock.
        """
        return time.monotonic() - self._started

    def _now(self) -> datetime:
        """
        Return the wall-clock time as the start time plus the monotonic seconds since, so a clock step never reorders events.
        """
        return self._record.started_at + timedelta(seconds=self.seconds_since_start)

    @property
    def visible_reveal_count(self) -> int:
        """
        Return the number of pieces on the overlay, waiting for a reveal in progress.
        """
        # Wait for a reveal in progress, which saves the lasso's status before it adds the piece.
        with self._lock:
            return len(self._list_shown())

    @property
    def seconds_since_last_capture(self) -> float | None:
        """
        Return the seconds since the latest capture on the drawing's monotonic clock, or None before the first.
        """
        captures = self._record.captures
        if not captures:
            return None

        return time.monotonic() - self._started - captures[-1].seconds_since_start

    def _save(self, files: Mapping[str, bytes]) -> None:
        """
        Save pending artifacts and the drawing record, retaining files for a failed-save retry.

        Args:
            files (Mapping[str, bytes]): Artifact paths mapped to their encoded bytes.

        Returns:
            None: No return value.
        """
        # Write the new files with any left from a failed save, then drawing.json, and forget them only once both are saved.
        self._pending_files |= files
        self.store.save_drawing(self.session_id, self._record, self._pending_files)
        self._pending_files = {}

    def _require_open(self) -> None:
        """
        Refuse changes after the drawing has ended.
        """
        # A finished drawing is a closed record, so refuse anything that would change it.
        if not self.is_open:
            raise SketchLoopError(f"Drawing {self._record.number} is finished. Start a new drawing.")

    def _require_candidates(self) -> None:
        """
        Refuse lassos and reveals unless the drawing is open and has hidden candidates.
        """
        # Lassos and reveals belong to an open drawing with hidden candidates, which no-AI and older drawings lack.
        self._require_open()
        if self._record.candidate_method is None:
            raise SketchLoopError(f"Suggestions are off for drawing {self._record.number}.")

    def _save_change(self, changed: DrawingRecord, files: Mapping[str, bytes]) -> None:
        """
        Save a changed record with its files, restoring the record and dropping the files when the save fails.

        Args:
            changed (DrawingRecord): Record to save.
            files (Mapping[str, bytes]): Artifact paths mapped to their encoded bytes.

        Returns:
            None: No return value.
        """
        # Save the changed record with its files, restoring the record and dropping the files on a failed save.
        previous = self._record
        self._record = changed
        try:
            self._save(files)
        except StoreError:
            self._record = previous
            for path in files:
                self._pending_files.pop(path, None)
            raise

    def save_guidance_prompt(self, guidance_prompt: str) -> int:
        """
        Save the Guidance prompt, folding an edit within the settle time into the latest version after Start.

        Args:
            guidance_prompt (str): Guidance prompt text as typed.

        Returns:
            int: Number of the Prompt version that holds the text.
        """
        with self._lock:
            self._require_open()
            versions = self._record.prompt_versions
            assert versions, "An open drawing holds the Prompt versions from its Start."

            # Keep an unchanged text, and fold an edit within the settle time into the latest version after Start.
            latest = versions[-1]
            if guidance_prompt == latest.text:
                return latest.number

            seconds = self.seconds_since_start
            if latest.number > 1 and seconds - latest.last_edit_seconds <= self.pool_policy.prompt_settle_seconds:
                edited = replace(latest, text=guidance_prompt, last_edit_seconds=seconds)
                versions = (*versions[:-1], edited)
            else:
                edited = PromptVersion(number=len(versions) + 1, text=guidance_prompt, first_edit_seconds=seconds,
                                       last_edit_seconds=seconds)
                versions = (*versions, edited)
            self._save_change(replace(self._record, prompt_versions=versions, guidance_prompt=guidance_prompt), {})
            return edited.number

    def _resolve_prompt_origin(self, prompt: str, suggestion_id: str | None, used_at: datetime) -> PromptOrigin | Unavailable:
        """
        Resolve a prompt origin against this drawing's own suggestions.
        """
        # Look the ID up in this drawing only, so an ID from another drawing or a stale tab is recorded as unavailable.
        suggestions = self._record.prompt_suggestions or ()
        return resolve_prompt_origin(prompt, suggestion_id, suggestions, used_at, OUTSIDE_DRAWING_REASON)

    def record_prompt_suggestion(self, record: PromptSuggestionRecord) -> PromptSuggestionRecord:
        """
        Number and save a prompt suggestion in the open drawing.

        Args:
            record (PromptSuggestionRecord): Record to validate, save, or summarize.

        Returns:
            PromptSuggestionRecord: Numbered suggestion stored with its owning drawing or pending round.
        """
        with self._lock:
            self._require_open()
            if not self._record.suggestions_enabled:
                raise SketchLoopError("Suggestions are off in this drawing.")

            # Number it after the earlier ones, note the latest capture, and save it.
            previous = self._record.prompt_suggestions or ()
            captures = self._record.captures
            numbered = replace(record, number=len(previous) + 1, after_capture=captures[-1].number if captures else None)
            self._record = replace(self._record, prompt_suggestions=(*previous, numbered))

            # Remove it again on a failed save, so the record never says shown for text the page did not show.
            try:
                self._save({})
            except StoreError:
                self._record = replace(self._record, prompt_suggestions=previous)
                raise

            return numbered

    def _score_reveals(self, canvas: PaperCanvas | None, seconds_since_start: float,
                       timings: dict[str, float]) -> tuple[CaptureScores, ...]:
        """
        Score the canvas against each visible piece's own baseline, with both canvases' filled areas hidden.

        Args:
            canvas (PaperCanvas | None): New capture's canvas, or None when it could not be made.
            seconds_since_start (float): Seconds from the drawing's start to the capture.
            timings (dict[str, float]): Stage timings, which gain the scoring time.

        Returns:
            tuple[CaptureScores, ...]: One score per visible piece, empty without a canvas or pieces.
        """
        # Score the canvas against each open reveal's own baseline and piece, with both canvases' filled areas hidden.
        if canvas is None or not self._visible:
            return ()

        started = time.perf_counter()
        scores = []
        for visible in self._visible.values():
            # A piece whose image added no lines to follow is undetermined without scores.
            if visible.scored_payload is None:
                continue

            baseline = visible.baseline
            alignment, new_stroke_pixels, parts = self.follow_detector.score(
                baseline.payload, canvas.payload, (visible.scored_payload,), baseline_filled=baseline.filled_payload,
                capture_filled=canvas.filled_payload)
            seconds_since_shown = seconds_since_start - visible.shown_seconds
            scores.append(CaptureScores(suggestion=visible.number, seconds_since_shown=seconds_since_shown, alignment=alignment,
                                        new_stroke_pixels=new_stroke_pixels, parts=parts))
        timings[SuggestionStage.SCORING] = timings.get(SuggestionStage.SCORING, 0.0) + time.perf_counter() - started
        return tuple(scores)

    def _take_capture(self, captured: CapturedSketch, source: SketchSource, rotation: int, frame_age_seconds: float | None,
                      trigger: CaptureTrigger,
                      canvas: PaperCanvas | None = None) -> tuple[CaptureRecord, PaperCanvas | None, Exception | None]:
        """
        Record a frame and its paper canvas, retaining canvas-processing failures.

        Args:
            captured (CapturedSketch): Captured sketch and its encoded bytes.
            source (SketchSource): Sketch input source.
            rotation (int): Clockwise rotation in degrees.
            frame_age_seconds (float | None): Age of the captured frame in seconds or None.
            trigger (CaptureTrigger): Reason for taking the drawing capture.
            canvas (PaperCanvas | None, optional): The frame's canvas when already made, or None to make it. Defaults to None.

        Returns:
            tuple[CaptureRecord, PaperCanvas | None, Exception | None]: Capture record, optional paper canvas, and
                optional canvas-processing error.
        """
        # Fix the time and number, and refuse values the record could not hold before doing any work.
        seconds_since_start = self.seconds_since_start
        at = self._record.started_at + timedelta(seconds=seconds_since_start)
        frame_age = resolve_frame_age(source, frame_age_seconds)
        if rotation not in list(Rotation):
            raise SketchLoopError(f"Rotation must be one of 0, 90, 180, or 270, got {rotation}.")

        # Make the paper-frame canvas, keeping a failure in the record rather than losing the frame.
        number = len(self._record.captures) + 1
        raw_path, canvas_path, filled_path = name_capture_files(number, captured.image.path)
        started = time.perf_counter()
        error = None
        if canvas is None:
            try:
                canvas = make_paper_canvas(captured.payload, rotation, self._record.canvas_width, self._record.canvas_height,
                                           stabilizer=self.sheet_stabilizer, focus_area=self.focus_area)
            except Exception as caught:
                error = caught
        timings = {CAPTURE_TIMING: captured.capture_seconds, SuggestionStage.CANVAS: time.perf_counter() - started}
        reveal_scores = self._score_reveals(canvas, seconds_since_start, timings)

        # Add the capture to the record, and its files to the next save.
        canvas_files = {canvas_path: canvas.payload, filled_path: canvas.filled_payload} if canvas else {}
        files = {raw_path: captured.payload} | canvas_files
        capture = CaptureRecord(number=number, trigger=trigger, at=at, seconds_since_start=seconds_since_start, source=source,
                                frame_age_seconds=frame_age, rotation=rotation, raw=replace(captured.image, path=raw_path),
                                canvas=replace(canvas.image, path=canvas_path) if canvas else None,
                                steps=canvas.steps if canvas else (), timings_seconds=timings,
                                failure=describe_stage_failure(SuggestionStage.CANVAS, error) if error else None,
                                follow=None, filled=replace(canvas.filled, path=filled_path) if canvas else None,
                                reveal_scores=reveal_scores)
        self._record = replace(self._record, captures=(*self._record.captures, capture))
        self._pending_files |= files
        return capture, canvas, error

    def record_capture(self, captured: CapturedSketch, *, source: SketchSource, rotation: int,
                       frame_age_seconds: float | None = None) -> CaptureRecord | None:
        """
        Save an interval capture as a JPEG raw frame and its canvas, scored against every open reveal.

        Args:
            captured (CapturedSketch): Frame to keep, re-encoded as JPEG unless it already is.
            source (SketchSource): Where the frame came from.
            rotation (int): Degrees to turn the frame clockwise before making the canvas.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame, or None. Defaults to None.

        Returns:
            CaptureRecord | None: The saved capture, with any canvas failure kept in its record rather than raised, or None
                when a reveal or another change is running.
        """
        # Skip rather than wait while a reveal runs, since a frame saved after the wait would be stale.
        if not self._lock.acquire(blocking=False):
            return None

        try:
            self._require_open()

            # Compress the frame, since interval captures are most of a drawing's disk use, then capture and save it.
            capture = self._take_capture(compress_interval_frame(captured), source, rotation, frame_age_seconds,
                                         CaptureTrigger.INTERVAL)[0]
            started = time.perf_counter()
            self._save({})

            # The saving time is known only after saving, so it reaches drawing.json with the drawing's next save.
            timings = dict(capture.timings_seconds) | {SuggestionStage.SAVING: time.perf_counter() - started}
            capture = replace(capture, timings_seconds=timings)
            self._record = replace(self._record, captures=(*self._record.captures[:-1], capture))
            return capture
        finally:
            self._lock.release()

    def take_reveal_capture(self, captured: CapturedSketch, *, source: SketchSource, rotation: int,
                            frame_age_seconds: float | None = None,
                            canvas: PaperCanvas | None = None) -> tuple[CaptureRecord, PaperCanvas]:
        """
        Save a PNG capture as a reveal's baseline, refusing a frame whose paper canvas could not be made.

        Args:
            captured (CapturedSketch): Frame to keep as received.
            source (SketchSource): Where the frame came from.
            rotation (int): Degrees to turn the frame clockwise before making the canvas.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame, or None. Defaults to None.
            canvas (PaperCanvas | None, optional): The frame's canvas when the preview already made it, or None. Defaults to None.

        Returns:
            tuple[CaptureRecord, PaperCanvas]: The saved capture and its canvas.
        """
        with self._lock:
            self._require_candidates()

            # Keep the frame as PNG and save it, then refuse a frame whose paper canvas could not be made.
            trigger = CaptureTrigger.REVEAL
            capture, canvas, error = self._take_capture(captured, source, rotation, frame_age_seconds, trigger, canvas)
            self._save({})
            if error is not None:
                raise error

            assert canvas is not None, "A capture without an error has its canvas."
            return capture, canvas

    def record_lasso(self, points: Sequence[tuple[int, int]], capture: int, proposed: bool = False) -> LassoRecord:
        """
        Save a new waiting lasso, cancelling any lasso still waiting, since the newest one replaces it.

        Args:
            points (Sequence[tuple[int, int]]): Checked lasso points as x and y canvas pixels.
            capture (int): Number of the capture the lasso was drawn on.
            proposed (bool, optional): Whether the system drew the loop at a pause, not the person. Defaults to False.

        Returns:
            LassoRecord: The saved lasso.
        """
        with self._lock:
            self._require_candidates()

            # Number the lasso after the earlier ones, cancelling any lasso still waiting, since the newest one replaces it.
            lassos = self.lassos
            lasso = LassoRecord(number=len(lassos) + 1, at=self._now(),
                                seconds_since_start=self.seconds_since_start, capture=capture, points=tuple(points),
                                status=LassoStatus.PENDING, proposed=proposed)
            cancelled = [replace(item, status=LassoStatus.CANCELLED) for item in lassos if item.status == LassoStatus.PENDING]
            self._save_change(replace(self._record, lassos=merge_numbered(lassos, *cancelled, lasso)), {})
            self._refresh_reveal_overlay()
            return lasso

    def set_lasso_status(self, lasso: int, status: LassoStatus) -> None:
        """
        Change the status of a lasso that is still waiting, leaving any other lasso as it is.

        Args:
            lasso (int): Lasso number.
            status (LassoStatus): New status.

        Returns:
            None: No return value.
        """
        with self._lock:
            self._require_candidates()

            # Only a lasso still waiting changes, so a late runner cannot overwrite a reveal or a cancellation.
            record = self.lassos[lasso - 1]
            if record.status != LassoStatus.PENDING:
                return

            changed = merge_numbered(self.lassos, replace(record, status=status))
            self._save_change(replace(self._record, lassos=changed), {})
            self._refresh_reveal_overlay()

    def _end_reveal(self, reveal: RevealRecord, end: WindowEnd, ended_at: datetime) -> RevealRecord:
        """
        Close a reveal's window after the latest capture and decide it from its recorded scores.

        Args:
            reveal (RevealRecord): Reveal to end.
            end (WindowEnd): Why the window ends.
            ended_at (datetime): Timezone-aware end time.

        Returns:
            RevealRecord: The reveal with its window and decision.
        """
        # Close the window after the latest capture, which was scored against it, and decide it from its recorded scores.
        captures = self._record.captures
        last_capture = captures[-1].number if captures and captures[-1].number > reveal.baseline_capture else None
        window, rule = SuggestionWindow(ended_at=ended_at, end=end, last_capture=last_capture), self._record.rule
        assert rule is not None, "A drawing with hidden candidates has its follow rule."
        return replace(reveal, window=window, decision=decide_reveal(self._record, reveal, rule))

    def _list_shown(self) -> list[int]:
        """
        Return the numbers of the pieces on the overlay, leaving out those hidden by a right click.
        """
        return [number for number in self._visible if number not in self._hiding and number not in self._dismissed]

    def _refresh_reveal_overlay(self) -> None:
        """
        Redraw the overlay from the visible pieces, newer on top, with a thin gray outline around a waiting lasso.

        Returns:
            None: No return value.
        """
        # Show every visible piece of the hidden image in its color, newer on top, and a thin gray outline around a waiting lasso.
        shown = self._list_shown()
        patches = [self._visible[number].patch for number in shown]
        overlay = paint_patches(patches, self._record.canvas_width, self._record.canvas_height)
        for lasso in self._record.lassos or ():
            if lasso.status == LassoStatus.PENDING:
                cv2.polylines(overlay, [np.array(lasso.points, dtype=np.int32)], True, LASSO_OUTLINE, 1)

        # Circle each piece the system proposed in its color, so the person sees where it chose to reveal.
        for number in shown:
            visible = self._visible[number]
            if visible.loop is not None:
                color = (*parse_hex_color(visible.color), 255)
                cv2.polylines(overlay, [np.array(visible.loop, dtype=np.int32)], True, color, PROPOSED_LOOP_WIDTH_PIXELS)
        self._overlay = overlay if overlay[..., 3].any() else None

    def _rank_candidates(self, lasso: LassoRecord, canvas: PaperCanvas, candidates: Sequence[PooledCandidate],
                         timings: dict[str, float]) -> tuple[list[CandidateFit | None], list[RevealedLines | None], list[int],
                                                             list[np.ndarray | None], np.ndarray]:
        """
        Fit, reveal, and rank every candidate inside the lasso on the baseline canvas.

        Args:
            lasso (LassoRecord): Lasso to reveal in.
            canvas (PaperCanvas): Baseline capture's canvas.
            candidates (Sequence[PooledCandidate]): Pooled candidates, oldest first.
            timings (dict[str, float]): Stage timings, which gain alignment and reveal times.

        Returns:
            tuple[list[CandidateFit | None], list[RevealedLines | None], list[int], list[np.ndarray | None],
                np.ndarray]: Fits, reveals, the ranking of usable reveals, placed candidates, and the visible area.
        """
        # Fit every candidate to the canvas's thin strokes, keeping only those within the cost limit, except that a candidate
        # drawn over the sketch's own layout stays in place whatever its cost.
        width, height, params = self._record.canvas_width, self._record.canvas_height, self.reveal_params
        started = time.perf_counter()
        canvas_gray, filled = decode_grayscale(canvas.payload), decode_grayscale(canvas.filled_payload)
        strokes = find_sketch_strokes(canvas_gray, filled)
        thin_strokes = keep_thin_strokes(strokes, params)
        in_place = [candidate.result.preserves_layout for candidate in candidates]
        fits = [fit_to_sketch(candidate.candidate_gray, thin_strokes, params, preserves_layout=layout)
                for candidate, layout in zip(candidates, in_place, strict=True)]
        fits = [fit if fit is not None and (layout or fit.cost_pixels <= params.max_alignment_cost_pixels) else None
                for fit, layout in zip(fits, in_place, strict=True)]
        timings["alignment"] = time.perf_counter() - started

        # Reveal each aligned candidate's lines away from every stroke, thick marks included, and rank the usable reveals.
        # Nothing is revealed where the camera cannot see, since a stroke hidden there would read as a new line.
        started = time.perf_counter()
        unseen = cv2.dilate(find_hidden_area(canvas_gray, filled).astype(np.uint8), make_ellipse(params.attach_distance_pixels))
        area = cv2.bitwise_and(fill_lasso(lasso.points, width, height), cv2.bitwise_not(unseen * 255))
        placed = [place_candidate(candidate.candidate_gray, fit, width, height) if fit else None
                  for candidate, fit in zip(candidates, fits, strict=True)]
        revealed = [reveal_lines(image, strokes, area, params) if image is not None else None for image in placed]

        # A candidate drawn over the sketch, such as a full SD image, shows its own pixels in the whole lasso, so it is always
        # usable when the lasso has a visible area, and the newest such candidate wins.
        area_pixels = cv2.countNonZero(area)
        if area_pixels and not params.show_outlines:
            whole_lasso = RevealedLines(mask=area, pixel_count=area_pixels, skeleton_pixels=max(count_skeleton_pixels(area), 1),
                                        attached_share=1.0, score=float(area_pixels), usable=True)
            revealed = [whole_lasso if layout else reveal for reveal, layout in zip(revealed, in_place, strict=True)]

        # With outlines on, such a candidate shows only the lines the sketch lacks, so it needs enough of them in the lasso.
        if params.show_outlines:
            revealed = [score_revealed_mask(draw_new_outlines(candidate.outlines, strokes, area, params.lines), strokes, params)
                        if layout else reveal for candidate, reveal, layout in zip(candidates, revealed, in_place, strict=True)]
        timings["reveal"] = time.perf_counter() - started
        return fits, revealed, rank_reveals(revealed, [candidate.prompt_version for candidate in candidates]), placed, area

    def _find_follow_target(self, candidate: PooledCandidate, canvas: PaperCanvas, area: np.ndarray) -> np.ndarray | None:
        """
        Find the lines a piece shown as image pixels asks the person to draw, which its follow decision is scored against.

        Args:
            candidate (PooledCandidate): Revealed candidate with its traced lines.
            canvas (PaperCanvas): Baseline capture's canvas.
            area (np.ndarray): Visible part of the lasso.

        Returns:
            np.ndarray | None: The image's longest new lines in the lasso, blank when too few to follow, or None when the
                revealed mask is already lines and is scored itself.
        """
        params = self.reveal_params
        if params.show_outlines or not candidate.result.preserves_layout:
            return None

        # The target is what the outline mode would show, the image's longest traced lines the sketch does not have yet.
        strokes = find_sketch_strokes(decode_grayscale(canvas.payload), decode_grayscale(canvas.filled_payload))
        lines = draw_new_outlines(candidate.outlines, strokes, area, params.lines)
        return lines if cv2.countNonZero(lines) >= params.min_reveal_pixels else np.zeros_like(lines)

    def reveal(self, lasso: int, *, request: RevealRequest, baseline_capture: int, canvas: PaperCanvas,
               candidates: Sequence[PooledCandidate]) -> RevealRecord | None:
        """
        Reveal the best candidate not yet shown in the lasso, save it with its mask, and add its piece to the overlay.

        Args:
            lasso (int): Lasso number.
            request (RevealRequest): Whether a lasso or Another suggestion asked.
            baseline_capture (int): Capture number the piece is scored against.
            canvas (PaperCanvas): Canvas of that capture.
            candidates (Sequence[PooledCandidate]): Pooled candidates, oldest first.

        Returns:
            RevealRecord | None: The saved reveal, or None when the lasso stopped waiting or none is usable.
        """
        with self._lock:
            self._require_candidates()

            # A lasso request reveals only in a lasso still waiting, since a newer lasso or a reveal may have settled it.
            record, lassos, reveals, stored = self._record, self.lassos, self.reveals, self._record.candidates or ()
            lasso_record = lassos[lasso - 1]
            if request == RevealRequest.LASSO and lasso_record.status != LassoStatus.PENDING:
                return None

            # Rank the pool on the baseline canvas, and pick the best candidate not yet shown in this lasso.
            timings: dict[str, float] = {}
            fits, revealed, ranking, placed, area = self._rank_candidates(lasso_record, canvas, candidates, timings)
            shown = {stored[reveal.candidate - 1].id for reveal in reveals if reveal.lasso == lasso}
            fresh = [index for index in ranking if candidates[index].id not in shown]
            if not fresh:
                return None

            # Reuse the record of a candidate shown before, or add it with its files, and save the revealed mask.
            winner, number = fresh[0], len(reveals) + 1
            known = {item.id: item for item in stored}
            candidate, files = known.get(candidates[winner].id), {}
            added: tuple[CandidateRecord, ...] = ()
            if candidate is None:
                candidate, files = build_candidate_record(len(known) + 1, candidates[winner])
                added = (candidate,)
            lines, fit, placed_gray = revealed[winner], fits[winner], placed[winner]
            assert lines is not None and fit is not None and placed_gray is not None, "A ranked candidate was placed."
            mask, mask_payload = encode_grayscale_png(lines.mask, f"reveals/reveal-{number}/revealed.png",
                                                      "The revealed piece cannot be encoded as PNG. Draw the loop again.")
            files[mask.path] = mask_payload

            # A piece shown as image pixels is scored against the new lines it adds, saved beside its mask.
            target_mask = self._find_follow_target(candidates[winner], canvas, area)
            target, target_pixels, scored_payload = None, None, mask_payload
            if target_mask is not None:
                target, target_payload = encode_grayscale_png(target_mask, f"reveals/reveal-{number}/target.png",
                                                              "The piece's lines cannot be encoded as PNG. Draw the loop again.")
                files[target.path] = target_payload
                target_pixels = cv2.countNonZero(target_mask)
                scored_payload = target_payload if target_pixels else None
            # A lasso's piece was requested with the lasso's capture, even when a later capture is its baseline.
            requested_capture = lasso_record.capture if request == RevealRequest.LASSO else baseline_capture
            shown_seconds = self.seconds_since_start
            shown_at = self._record.started_at + timedelta(seconds=shown_seconds)
            reveal = RevealRecord(number=number, id=uuid.uuid4().hex, lasso=lasso, request=request,
                                  requested_at=record.captures[requested_capture - 1].at, shown_at=shown_at,
                                  baseline_capture=baseline_capture, candidate=candidate.number, fit=fit, mask=mask,
                                  pixel_count=lines.pixel_count, skeleton_pixels=lines.skeleton_pixels,
                                  attached_share=lines.attached_share, score=lines.score, rank=ranking.index(winner) + 1,
                                  usable_candidates=len(ranking), aligned_candidates=sum(fit is not None for fit in fits),
                                  pool_candidates=len(candidates), color=PART_COLORS[(number - 1) % len(PART_COLORS)],
                                  timings_seconds=timings, target=target, target_pixels=target_pixels)

            # Another suggestion replaces the lasso's piece, and a new loop replaces the previous loop of its kind, a system
            # loop the previous system loop and a person's lasso the previous lasso piece, hidden or not, ending its window.
            def is_replaced(item: int) -> bool:
                """
                Return whether the new piece replaces an earlier piece still in its window.
                """
                earlier = lassos[reveals[item - 1].lasso - 1]
                if request == RevealRequest.ANOTHER:
                    return earlier.number == lasso

                return earlier.number != lasso and earlier.proposed == lasso_record.proposed

            replaced = [self._end_reveal(reveals[item - 1], WindowEnd.REPLACED, shown_at) for item in self._visible
                        if is_replaced(item)]
            started = time.perf_counter()
            self._save_change(replace(record, candidates=(*stored, *added),
                                      lassos=merge_numbered(lassos, replace(lasso_record, status=LassoStatus.REVEALED)),
                                      reveals=merge_numbered(reveals, *replaced, reveal)), files)

            # The saving time is known only after saving, so it reaches drawing.json with the drawing's next save.
            reveal = replace(reveal, timings_seconds=timings | {SuggestionStage.SAVING: time.perf_counter() - started})
            self._record = replace(self._record, reveals=merge_numbered(self.reveals, reveal))
            for item in replaced:
                del self._visible[item.number]
                self._dismissed.discard(item.number)
                self._hiding.discard(item.number)
            is_outlined = self.reveal_params.show_outlines and candidates[winner].result.preserves_layout
            outline_mask = lines.mask if is_outlined else None
            patch = build_reveal_patch(candidates[winner], placed_gray, area, reveal.color, outline_mask)
            self._visible[number] = VisibleReveal(number=number, color=reveal.color, mask=lines.mask, patch=patch,
                                                  click_area=area if is_outlined else lines.mask, scored_payload=scored_payload,
                                                  baseline=canvas, shown_seconds=shown_seconds,
                                                  loop=lasso_record.points if lasso_record.proposed else None)
            self._refresh_reveal_overlay()
            return reveal

    def propose_lasso(self, canvas: PaperCanvas, candidate: PooledCandidate) -> tuple[tuple[int, int], ...] | None:
        """
        Choose a loop around the next part to reveal from a traced hidden image, away from areas circled before.

        Args:
            canvas (PaperCanvas): Canvas of the frame at the pause.
            candidate (PooledCandidate): Hidden image with its traced lines.

        Returns:
            tuple[tuple[int, int], ...] | None: The loop in canvas pixels, or None when no part is long enough.
        """
        # Leave out every area circled before, so a part offered once does not come back, and what the camera cannot see.
        width, height, params = self._record.canvas_width, self._record.canvas_height, self.reveal_params
        canvas_gray, filled = decode_grayscale(canvas.payload), decode_grayscale(canvas.filled_payload)
        blocked = cv2.dilate(find_hidden_area(canvas_gray, filled).astype(np.uint8), make_ellipse(params.attach_distance_pixels))
        with self._lock:
            lassos = self._record.lassos or ()
        for lasso in lassos:
            blocked |= fill_lasso(lasso.points, width, height)
        return propose_area(candidate.outlines, find_sketch_strokes(canvas_gray, filled), blocked, params)

    def dismiss(self, captured: CapturedSketch, *, source: SketchSource, rotation: int, x: int, y: int,
                frame_age_seconds: float | None = None) -> RevealRecord | None:
        """
        Hide the newest visible piece near a click after a dismiss capture, keeping its window open until it is replaced.

        Args:
            captured (CapturedSketch): Frame at the click.
            source (SketchSource): Where the frame came from.
            rotation (int): Degrees to turn the frame clockwise before making the canvas.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame, or None. Defaults to None.

        Returns:
            RevealRecord | None: The hidden reveal, or None when the click hit no piece.
        """
        with self._lock:
            self._require_candidates()

            # A click away from every piece on the overlay changes nothing and takes no capture.
            masks = {number: self._visible[number].click_area for number in self._visible if number not in self._dismissed}
            hit = find_dismissed(masks, x, y, self.reveal_params)
            if hit is None:
                return None

            # Snapshot before adding the dismiss capture so a failed save restores the drawing whole.
            before, files_before = self._record, set(self._pending_files)
            self._take_capture(captured, source, rotation, frame_age_seconds, CaptureTrigger.DISMISS)
            hidden = replace(self.reveals[hit - 1], hidden_at=self._now())
            try:
                self._save_change(replace(self._record, reveals=merge_numbered(self.reveals, hidden)), {})
            except StoreError:
                self._record = before
                for path in set(self._pending_files) - files_before:
                    del self._pending_files[path]
                raise

            self._dismissed.add(hit)
            self._hiding.discard(hit)
            self._refresh_reveal_overlay()
            return hidden

    def hide_piece_at(self, x: int, y: int) -> int | None:
        """
        Take the newest visible piece near a click off the overlay at once, before dismiss records its dismissal.

        Args:
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.

        Returns:
            int | None: Number of the hidden piece, or None when the click hit no piece.
        """
        # Leave the piece in the record and in the follow scores, so the dismiss capture still scores it.
        with self._lock:
            masks = {number: self._visible[number].click_area for number in self._list_shown()}
            hit = find_dismissed(masks, x, y, self.reveal_params)
            if hit is not None:
                self._hiding.add(hit)
                self._refresh_reveal_overlay()
            return hit

    def show_hidden_pieces(self) -> None:
        """
        Put back on the overlay every piece hidden for a dismissal that was not recorded.

        Returns:
            None: No return value.
        """
        with self._lock:
            if self._hiding:
                self._hiding.clear()
                self._refresh_reveal_overlay()

    def has_piece_in(self, lasso: int) -> bool:
        """
        Return whether a piece of the lasso is still in its window, shown or hidden by a right click.
        """
        with self._lock:
            return any(self.reveals[number - 1].lasso == lasso for number in self._visible)

    def find_piece_at(self, x: int, y: int) -> int | None:
        """
        Return the number of the newest visible piece under a point, or None when the point misses every piece.
        """
        with self._lock:
            masks = {number: self._visible[number].click_area for number in self._list_shown()}
            return find_dismissed(masks, x, y, self.reveal_params)

    def clear_reveals(self, end: WindowEnd = WindowEnd.RESET) -> None:
        """
        End every visible piece, and after a reset cancel a waiting lasso, so suggestions start over on a clean sketch view.

        Args:
            end (WindowEnd, optional): Why the pieces end, a reset or a changed sketch, which keeps a waiting lasso waiting.
                Defaults to WindowEnd.RESET.

        Returns:
            None: No return value.
        """
        with self._lock:
            self._require_candidates()

            # End every piece still in its window, hidden ones included, and cancel a waiting lasso only after a reset.
            ended_at = self._now()
            ended = [self._end_reveal(self.reveals[number - 1], end, ended_at) for number in self._visible]
            record = replace(self._record, reveals=merge_numbered(self.reveals, *ended))
            waiting = [replace(lasso, status=LassoStatus.CANCELLED) for lasso in record.lassos or ()
                       if lasso.status == LassoStatus.PENDING and end == WindowEnd.RESET]
            if waiting:
                record = replace(record, lassos=merge_numbered(record.lassos or (), *waiting))
            self._save_change(record, {})
            self._visible, self._hiding, self._dismissed = {}, set(), set()
            self._refresh_reveal_overlay()

    def save(self) -> None:
        """
        Save the record with any events and files still pending, such as a stopping runner's drops.
        """
        # Save the record with any events and files still pending, such as a stopping runner's drops.
        with self._lock:
            self._save({})

    def log_candidate_events(self, events: Sequence[CandidateEvent]) -> None:
        """
        Keep candidate events for the next save, dropping them once the drawing has ended.

        Args:
            events (Sequence[CandidateEvent]): Events to keep.

        Returns:
            None: No return value.
        """
        with self._lock:
            # Events that arrive after the drawing ended are dropped, since its record is closed.
            if not events or not self.is_open or self._record.candidate_events is None:
                return

            # Keep them for the next save, so generation never waits for the disk.
            self._record = replace(self._record, candidate_events=(*self._record.candidate_events, *events))

    def finish(self, captured: CapturedSketch | None, *, source: SketchSource | None = None, rotation: int = Rotation.DEG_000,
               frame_age_seconds: float | None = None, end: DrawingEnd = DrawingEnd.FINISHED, prompt: str | None = None,
               prompt_suggestion_id: str | None = None, candidate_events: Sequence[CandidateEvent] = ()) -> DrawingRecord:
        """
        End the drawing, after a final capture when a frame is given, and save it, so it refuses any further change.

        Args:
            captured (CapturedSketch | None): Final frame, or None to end without a final capture.
            source (SketchSource | None, optional): Where the final frame came from, needed with a frame. Defaults to None.
            rotation (int, optional): Degrees to turn the final frame clockwise. Defaults to 0.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame, or None. Defaults to None.
            end (DrawingEnd, optional): Why the drawing ends. Defaults to finished.
            prompt (str | None, optional): Guidance prompt text at finish, or None when no page sent one. Defaults to None.
            prompt_suggestion_id (str | None, optional): ID of the prompt suggestion the page wrote into its prompt box, or
                None. Defaults to None.
            candidate_events (Sequence[CandidateEvent], optional): Events saved with the end, such as the pool's drops.
                Defaults to ().

        Returns:
            DrawingRecord: The finished drawing's record.
        """
        with self._lock:
            self._require_open()
            before, files_before = self._record, set(self._pending_files)

            # Take the final capture, whose canvas failure is kept in its record rather than stopping the finish.
            final_capture = None
            if captured is not None:
                if source is None:
                    raise SketchLoopError("A final frame needs its source, such as webcam or upload.")

                final_capture = self._take_capture(captured, source, rotation, frame_age_seconds, CaptureTrigger.FINISH)[0].number

            # Keep the final prompt as given, empty included, unless a new session replaced the drawing.
            ended_at = self._now()
            final_prompt = prompt if end == DrawingEnd.FINISHED else None
            origin = None if final_prompt is None else self._resolve_prompt_origin(final_prompt, prompt_suggestion_id, ended_at)

            # End every open reveal's window with the drawing, deciding it, and cancel a lasso still waiting.
            unfinished, unfinished_reveals, unfinished_lassos = self._record, self.reveals, self.lassos
            reveals = [self._end_reveal(unfinished_reveals[number - 1], WindowEnd(end), ended_at) for number in self._visible]
            waiting = [replace(lasso, status=LassoStatus.CANCELLED) for lasso in unfinished_lassos
                       if lasso.status == LassoStatus.PENDING]
            events = (*unfinished.candidate_events, *candidate_events) if unfinished.candidate_events is not None else None
            changed = replace(unfinished, ended_at=ended_at, end=DrawingEnd(end), final_capture=final_capture,
                              final_prompt=final_prompt, final_prompt_origin=origin,
                              reveals=merge_numbered(unfinished_reveals, *reveals),
                              lassos=merge_numbered(unfinished_lassos, *waiting), candidate_events=events)

            # Save the end in one change, and undo the final capture with it when the save fails, so finishing again adds
            # only one.
            try:
                self._save_change(changed, {})
            except StoreError:
                self._record = before
                for path in set(self._pending_files) - files_before:
                    self._pending_files.pop(path)
                raise

            self._overlay, self._visible, self._hiding, self._dismissed = None, {}, set(), set()
            return self._record

    def compose_preview(self, canvas: PaperCanvas, overlay: np.ndarray | None = None) -> bytes:
        """
        Return an RGB PNG of the canvas with the visible reveals' overlay blended over it, or the canvas alone without one.

        Args:
            canvas (PaperCanvas): Current frame's paper-frame canvas at the drawing's canvas size.
            overlay (np.ndarray | None, optional): RGBA overlay that replaces the reveals', such as a guide's suggestions, or
                None for the reveals'. Defaults to None.

        Returns:
            bytes: PNG bytes of the preview.
        """
        # Read the overlay without the lock, so a preview never waits for a reveal that is still running.
        gray = canvas.pixels if canvas.pixels is not None else decode_grayscale(canvas.payload)
        size = (self._record.canvas_width, self._record.canvas_height)
        if (gray.shape[1], gray.shape[0]) != size:
            raise ValueError(f"Preview canvas is {gray.shape[1]}x{gray.shape[0]}, not the drawing's {size[0]}x{size[1]}.")

        # Show the paper with shadows evened out, which only the display gets, since strokes are found apart from shading.
        preview = blend_overlay(flatten_shading(gray), overlay if overlay is not None else self._overlay)
        encoded, buffer = cv2.imencode(".png", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
        if not encoded:
            raise SketchLoopError("The guided preview cannot be encoded as PNG.")

        return buffer.tobytes()

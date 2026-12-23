"""
Framework-free controller that the browser page calls to run guided drawings.
"""

import numpy as np
import threading

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Final

from sketchloop.app.frames import FrameHolder, FrameInput, capture_browser_sketch
from sketchloop.app.generator_start import GeneratorStarter
from sketchloop.app.suggestions import GuideSuggestions, HiddenImageSuggestions, SUGGESTIONS_OFF_MESSAGE, SuggestionSource
from sketchloop.app.views import CandidateStatusView, CaptureView, DrawingView, RevealView, build_capture_view, build_drawing_view
from sketchloop.candidates import CandidateGenerator
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import PoolPolicy
from sketchloop.candidates.reveal import RevealParams
from sketchloop.domain import CanvasOrientation, SketchLoopError, Unavailable
from sketchloop.drawing import INTERVAL_JPEG_QUALITY, GuidedDrawing
from sketchloop.evaluation import Evaluator
from sketchloop.experiments import (SETUP_NOT_MEASURED_REASON, SETUP_REUSED_REASON, CandidateEvent, DrawingEnd,
                                    DrawingStudy, ExperimentStore, StudyCondition,
                                    check_experiment_name)
from sketchloop.experiments.recordings import FrameRecorder, RecordingEnd
from sketchloop.follow import AlignedStrokeFollowDetector, FollowDetector
from sketchloop.generation import Generator
from sketchloop.guide import GuideFactory
from sketchloop.hands import HandDetector
from sketchloop.preprocessing import (FocusArea, PaperCanvas, Preprocessor, encode_grayscale_png,
                                      find_focus_area_problem, flatten_shading)
from sketchloop.session import SketchSession


NO_FILES_MESSAGE: Final = "The browser interface shows saved image files, so it needs a store that keeps files in a folder."
NO_DRAWING_MESSAGE: Final = "No drawing is open. Enter an experiment name and start a drawing first."
FAKE_CANDIDATES_WARNING: Final = "Suggestions come from the fake candidate generator, which draws test shapes. Use it only for dry runs."  # noqa: E501
DEFAULT_CANVAS_SIZE: Final = (512, 360)  # Paper frame width and height, A4 or Letter in landscape on the latent grid
DEFAULT_SAVE_INTERVAL_SECONDS: Final = 2.0
CAPTURE_DUE_SHARE: Final = 0.8  # An interval capture is due once this share of the interval passed, so timer jitter skips none
STALE_DRAWING_MESSAGE: Final = "This drawing is no longer open. Reload the page."
NO_INITIAL_PROMPT_MESSAGE: Final = "Enter an Initial prompt that names what you will draw, then start the drawing."
RECORDING_FAILED_MESSAGE: Final = "Recording stopped, since a frame could not be saved: {error} Choose Record to start again."
RECORDING_END_FAILED_MESSAGE: Final = "The recording stopped, but its end could not be saved: {error} Its saved frames are kept."


class AppController:
    """
    Framework-free service the browser UI calls: one loaded generator and the current session, shared by all tabs.
    """
    def __init__(self, generator: Generator, store: ExperimentStore, evaluator: Evaluator | None = None, *,
                 preprocessor: Preprocessor | None = None,
                 generator_setup_seconds: float | Unavailable = Unavailable(SETUP_NOT_MEASURED_REASON),
                 canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE,
                 save_interval_seconds: float = DEFAULT_SAVE_INTERVAL_SECONDS,
                 follow_detector: FollowDetector | None = None, candidate_generator: CandidateGenerator | None = None,
                 pool_policy: PoolPolicy = PoolPolicy(), reveal_params: RevealParams = RevealParams(),
                 hand_detector: HandDetector | None = None, guide_factory: GuideFactory | None = None,
                 guide_warning: str = "", allow_remote_guides: bool = False) -> None:
        """
        Connect the shared generators, storage, drawing settings, and session state.

        Args:
            generator (Generator): Image generator reused by the session.
            store (ExperimentStore): Record and artifact storage.
            evaluator (Evaluator | None): Candidate evaluator or None for the default.
            preprocessor (Preprocessor | None): Sketch preprocessor or None for the default.
            generator_setup_seconds (float | Unavailable): Generator construction time in seconds or an unavailable
                reason.
            canvas_size (tuple[int, int]): Canvas width and height in pixels.
            save_interval_seconds (float): Seconds between saved drawing captures.
            follow_detector (FollowDetector | None): Follow detector or None for the default.
            candidate_generator (CandidateGenerator | None): Hidden-candidate generator or None for the fake.
            pool_policy (PoolPolicy): Candidate pool policy of AI drawings.
            reveal_params (RevealParams): Reveal settings of AI drawings.
            hand_detector (HandDetector | None): Palm detector the sketching light follows, or None to follow strokes only.
            guide_factory (GuideFactory | None): Makes the AI guide that replaces hidden candidates in AI drawings, or
                None for hidden candidates.
            guide_warning (str): Warning the page shows while a guide is set, such as where frames are sent.
            allow_remote_guides (bool): Whether a guide may serve study drawings, which only temporary debug runs allow.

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
        self.canvas_size = canvas_size
        self.save_interval_seconds = save_interval_seconds
        self.follow_detector = follow_detector or AlignedStrokeFollowDetector()
        self.candidate_generator = candidate_generator or FakeCandidateGenerator()
        self.pool_policy = pool_policy
        self.reveal_params = reveal_params
        self.hand_detector = hand_detector
        self.guide_factory = guide_factory
        self._guide_warning = guide_warning
        self._allow_remote_guides = allow_remote_guides
        self._suggestions: SuggestionSource | None = None  # Suggestions of the open AI drawing, None without AI or a drawing
        self._closed_suggestions: list[SuggestionSource] = []  # Closed sources kept until their workers finish before teardown
        self.generator_starter = GeneratorStarter(self.candidate_generator)  # Starts the candidate generator in the background
        self._capture_lock = threading.Lock()
        self._observer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observe")  # Runs the runner's watch off the page
        self._observing: Future[None] | None = None  # The runner's watch of the newest preview, while it runs
        self.frames = FrameHolder()  # The held sheet, the newest frame, and the latest frame's canvas
        self.focus_area: FocusArea | None = None  # Area of the turned frame the next drawing looks for the sheet in, None for all
        self.generation_paused = False  # Whether the person paused generating suggestion images
        self._recorder: FrameRecorder | None = None  # The research recording being saved, None while none is
        self._recording_lock = threading.Lock()
        self.recording_problem = ""  # Why the last recording stopped on its own, empty until one fails
        self.session = SketchSession(generator, store, evaluator, preprocessor=preprocessor,
                                     generator_setup_seconds=generator_setup_seconds)

    def _find_open_drawing(self) -> GuidedDrawing | None:
        """
        Return the latest drawing only while it is open.
        """
        # Only the session's latest drawing can be open.
        drawings = self.session.drawings
        return drawings[-1] if drawings and drawings[-1].is_open else None

    def list_stand_in_warnings(self) -> tuple[str, ...]:
        """
        Warn when the fake candidate generator stands in for a real one, so a study does not run with it by mistake.
        """
        if self.guide_factory is not None:
            return (self._guide_warning,)

        return (FAKE_CANDIDATES_WARNING,) if self.candidate_generator.identity.is_fake else ()

    def _end_open_drawing(self) -> None:
        """
        End the current drawing without a final capture when replacing its session.

        Returns:
            None: No return value.
        """
        # End an open drawing without a final capture, since the session it belongs to is being replaced.
        drawing = self._find_open_drawing()
        if drawing is not None:
            drawing.finish(None, end=DrawingEnd.NEW_SESSION, candidate_events=self._list_finish_drops())
            self._close_suggestions()

    def _list_finish_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Return the drop events closing the open drawing's suggestions would give now, or none without suggestions.
        """
        suggestions = self._suggestions
        return suggestions.list_finish_drops() if suggestions is not None else ()

    def _close_suggestions(self, keep_drops: bool = False) -> None:
        """
        Stop the open drawing's suggestions and retain ownership until its workers exit before generator teardown.
        """
        suggestions, self._suggestions = self._suggestions, None
        if suggestions is not None:
            suggestions.close(keep_drops)
            self._closed_suggestions = [old for old in self._closed_suggestions if not old.wait_until_stopped(0.0)]
            self._closed_suggestions.append(suggestions)

    def _check_drawing_inputs(self, frame: FrameInput | None) -> FrameInput:
        """
        Require an open drawing and a valid frame before reading the sketch.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.

        Returns:
            FrameInput: The checked frame.
        """
        # Refuse a missing drawing before checking the frame.
        drawing = self._find_open_drawing()
        if drawing is None:
            raise SketchLoopError(NO_DRAWING_MESSAGE)

        return self.frames.check(frame, (drawing.record.canvas_width, drawing.record.canvas_height))

    def set_canvas_orientation(self, orientation: str) -> DrawingView | None:
        """
        Reorder the canvas sides, and restart an open drawing in the new orientation, since a drawing keeps one canvas size.

        Args:
            orientation (str): Landscape for a wide canvas or portrait for a tall one, as a CanvasOrientation value.

        Returns:
            DrawingView | None: The new drawing when an open drawing was restarted, else None.
        """
        if orientation not in list(CanvasOrientation):
            raise SketchLoopError("Choose landscape or portrait.")

        # Preserve the configured side lengths, including square canvases, and change only their order.
        short_side, long_side = sorted(self.canvas_size)
        wanted = (short_side, long_side) if orientation == CanvasOrientation.PORTRAIT else (long_side, short_side)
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
        if focus_area is not None:
            left, top, width, height = focus_area
            focus_area = (float(left), float(top), float(width), float(height))
        drawing = self._find_open_drawing()
        if drawing is None or focus_area == self.focus_area:
            self.focus_area = focus_area
            self.frames.forget_sheet()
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
        drawing.finish(None, end=DrawingEnd.RESTARTED, candidate_events=self._list_finish_drops())
        self._close_suggestions()
        self.frames.forget_sheet()
        self.canvas_size, self.focus_area = canvas_size, focus_area
        assert record.initial_prompt is not None, "A drawing opened here has its Initial prompt."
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
        if condition == StudyCondition.AI and self.guide_factory is not None and not self._allow_remote_guides:
            raise SketchLoopError("Remote guides are disabled for study drawings. Use temporary debug runs for your own trials.")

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
                                        reveal_params=self.reveal_params, sheet_stabilizer=self.frames.stabilizer,
                                        focus_area=self.focus_area)
        self.frames.forget_newest()

        # Each drawing starts with suggestions on, so a pause left from the previous one cannot take an AI drawing's help.
        self.generation_paused = False

        # An AI guide serves an AI drawing in place of hidden candidates when one is set.
        if generator is not None and self.guide_factory is not None:
            folder = self.store.locate_drawing(session.session_id, drawing.record.number)
            self._suggestions = GuideSuggestions(self.guide_factory(initial_prompt, (width, height), folder), drawing)
        elif generator is not None:
            self._suggestions = HiddenImageSuggestions(drawing, generator, pool_policy=self.pool_policy,
                                                       reveal_params=self.reveal_params, follow_detector=self.follow_detector,
                                                       frames=self.frames, hand_detector=self.hand_detector)
        if self._suggestions is not None:
            self._suggestions.start()
        return drawing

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

    def _find_suggestions(self, experiment: str | None, drawing_number: int) -> SuggestionSource:
        """
        Return the suggestions of the tab's open drawing, refusing a drawing without AI help.

        Args:
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            SuggestionSource: The open drawing's suggestions.
        """
        self._find_shown_drawing(experiment, drawing_number)
        suggestions = self._suggestions
        if suggestions is None:
            raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

        return suggestions

    def request_guide_suggestion(self, experiment: str | None, drawing_number: int) -> None:
        """
        Ask the AI guide of the tab's open drawing for a suggestion at once, as the person pressed Suggest.
        """
        self._find_suggestions(experiment, drawing_number).request_suggestion()

    def reset_suggestions(self, experiment: str | None, drawing_number: int) -> None:
        """
        Clear the shown pieces and every hidden candidate of the open AI drawing, and start generating from the beginning.

        Args:
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            None: No return value.
        """
        self._find_suggestions(experiment, drawing_number).reset()

    def set_generation_paused(self, paused: bool) -> None:
        """
        Pause or resume generating suggestion images, keeping the ready ones, until this drawing ends.
        """
        self.generation_paused = paused
        suggestions = self._suggestions
        if suggestions is not None:
            suggestions.set_paused(paused)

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
        suggestions = self._suggestions
        if suggestions is not None:
            suggestions.set_guidance(version, guidance_prompt)

    def reveal_in_lasso(self, frame: FrameInput | None, *, points: Sequence[Sequence[int]], experiment: str | None,
                        drawing_number: int) -> RevealView:
        """
        Capture the frame, record the lasso, and reveal a piece from the pool, or make the lasso wait for a candidate.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            points (Sequence[Sequence[int]]): Lasso points as x and y canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            RevealView: Revealed, preparing while the lasso waits, or unavailable when the generator stopped.
        """
        return self._find_suggestions(experiment, drawing_number).reveal_in_lasso(frame, points)

    def reveal_another(self, frame: FrameInput | None, *, lasso: int, experiment: str | None, drawing_number: int) -> RevealView:
        """
        Replace the lasso's piece with the best candidate not yet shown in it, on a fresh capture.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            lasso (int): Lasso number.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            RevealView: Revealed, or none when no other candidate is usable.
        """
        return self._find_suggestions(experiment, drawing_number).reveal_another(frame, lasso)

    def dismiss_at(self, frame: FrameInput | None, *, x: int, y: int, experiment: str | None, drawing_number: int) -> int | None:
        """
        Hide the visible piece under a click and end its window, taking a capture only on a hit.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            int | None: Number of the dismissed reveal, or None when the click hit no piece.
        """
        return self._find_suggestions(experiment, drawing_number).dismiss_at(frame, x, y)

    def hide_piece_at(self, x: int, y: int, *, experiment: str | None, drawing_number: int) -> int | None:
        """
        Take the visible piece under a right click off the sketch view at once, before dismiss_at records the dismissal.

        Args:
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            int | None: Number of the hidden piece, or None when the click hit no piece.
        """
        return self._find_suggestions(experiment, drawing_number).hide_piece_at(x, y)

    def show_next_at(self, frame: FrameInput | None, *, x: int, y: int, experiment: str | None,
                     drawing_number: int) -> RevealView | None:
        """
        Replace the visible piece under a click with the next suggestion for its lasso, or do nothing off every piece.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.
            experiment (str | None): Experiment name the tab shows.
            drawing_number (int): Drawing number the tab shows.

        Returns:
            RevealView | None: The next piece's outcome, or None when the click hit no piece.
        """
        return self._find_suggestions(experiment, drawing_number).show_next_at(frame, x, y)

    def find_newest_hidden_id(self) -> str | None:
        """
        Return the ID of the newest hidden candidate, or None without one, so the hidden images view sees a new one arrive.
        """
        suggestions = self._suggestions
        return suggestions.find_newest_hidden_id() if suggestions is not None else None

    def show_hidden_image(self, index: int) -> tuple[np.ndarray | None, int]:
        """
        Return the open drawing's hidden image at the index, newest first and wrapping around, for the hidden images view.

        Args:
            index (int): Position from the newest image, wrapped around the pool.

        Returns:
            tuple[np.ndarray | None, int]: The RGB image cropped to the canvas and its 1-based position, or None and 0
                without hidden images.
        """
        suggestions = self._suggestions
        return suggestions.show_hidden_image(index) if suggestions is not None else (None, 0)

    def describe_candidates(self) -> CandidateStatusView:
        """
        Report the open drawing's hidden candidates for the status line, with any problem worded for the experimenter.

        Returns:
            CandidateStatusView: The runner's state, pool, latest lasso outcome, visible pieces, and problem.
        """
        # Without an open drawing's suggestions there is nothing to report.
        drawing, suggestions = self._find_open_drawing(), self._suggestions
        if drawing is None or suggestions is None:
            return CandidateStatusView(state=None, job_kind=None, pool_count=0, latest_lasso=None, latest_outcome=None,
                                       visible_reveals=0, problem=None)

        return suggestions.describe()

    def close(self, timeout_seconds: float | None = None) -> bool:
        """
        Stop every drawing's workers and save open drops, releasing the candidate generator only after all workers exit.

        Args:
            timeout_seconds (float | None, optional): Per-worker wait limit in seconds, or None for each worker's default.

        Returns:
            bool: True when every background worker stopped and the candidate generator was closed safely.
        """
        drawing = self._find_open_drawing()
        self.stop_recording(RecordingEnd.SERVER_STOPPED)
        self._observer.shutdown(wait=True)
        self._close_suggestions(keep_drops=drawing is not None)
        stopped_safely = False
        try:
            if drawing is not None:
                drawing.save()
        finally:
            # Wait for every closed suggestion source and the background starter before releasing the shared generator.
            remaining: list[SuggestionSource] = []
            for source in self._closed_suggestions:
                if not source.wait_until_stopped(timeout_seconds):
                    remaining.append(source)
            self._closed_suggestions = remaining
            starter_done = (self.generator_starter.wait() if timeout_seconds is None
                            else self.generator_starter.wait(timeout_seconds))
            # A worker still running may use the generator, so keep it open and let the caller decide what to do next.
            stopped_safely = not remaining and starter_done
            if stopped_safely:
                self.candidate_generator.close()
        return stopped_safely

    @property
    def recording_started_at(self) -> datetime | None:
        """
        Return when the research recording being saved started, or None while none is.
        """
        recorder = self._recorder
        return None if recorder is None else recorder.started_at

    def start_recording(self) -> datetime:
        """
        Start a research recording of the camera and the sketch view, or keep the one already running.

        Returns:
            datetime: When the recording started, in UTC.
        """
        # A recording needs a runs folder for its files.
        root = self.store.root
        if root is None:
            raise SketchLoopError(NO_FILES_MESSAGE)

        with self._recording_lock:
            if self._recorder is None:
                self._recorder = FrameRecorder(root)
                self.recording_problem = ""
            return self._recorder.started_at

    def stop_recording(self, end: RecordingEnd = RecordingEnd.STOPPED) -> None:
        """
        End the research recording being saved, doing nothing while none is.
        """
        with self._recording_lock:
            recorder, self._recorder = self._recorder, None
        if recorder is None:
            return

        # A summary that cannot be written, as on a full disk, must not stop a shutdown or a stream handler, and keeps an
        # earlier problem, which names the first cause.
        try:
            recorder.stop(end)
        except (SketchLoopError, OSError) as error:
            self.recording_problem = self.recording_problem or RECORDING_END_FAILED_MESSAGE.format(error=error)

    def record_frame(self, camera: np.ndarray, sketch_png: bytes | None, frame_age_seconds: float) -> bool:
        """
        Offer a camera frame and the sketch view sent with it to the research recording, which keeps one pair per second.

        Args:
            camera (np.ndarray): Camera frame in BGR order, as the browser sent it.
            sketch_png (bytes | None): Sketch view's PNG as sent to the page, or None when no paper was found.
            frame_age_seconds (float): Seconds since the camera frame arrived.

        Returns:
            bool: Whether the pair was saved, False while no recording runs or before the next pair is due.
        """
        recorder = self._recorder
        if recorder is None:
            return False

        # Name the open drawing, so the recording can be joined with its records, and stop a recording that cannot save.
        drawing = self._find_open_drawing()
        shown = None if drawing is None else (self.session.name, drawing.record.number)
        try:
            return recorder.record(camera, sketch_png, frame_age_seconds=frame_age_seconds, drawing=shown)
        except (SketchLoopError, OSError) as error:
            self.recording_problem = RECORDING_FAILED_MESSAGE.format(error=error)
            self.stop_recording(RecordingEnd.FAILED)
            return False

    def record_drawing_capture(self, frame: FrameInput | None) -> CaptureView | None:
        """
        Save an interval capture of the open drawing when one is due, returning at once when none is.

        Args:
            frame (FrameInput | None): Newest fresh webcam frame or uploaded file with its source, turn, and age, or None
                when there is none.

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
            if drawing is None or frame is None:
                return None

            # Keep every frame as the newest one, which a piece revealed after a wait takes as its baseline.
            self.frames.remember(frame)
            since_last = drawing.seconds_since_last_capture
            if since_last is not None and since_last < CAPTURE_DUE_SHARE * drawing.record.save_interval_seconds:
                return None

            # Check the inputs, then save the frame as JPEG with its canvas and alignment.
            frame = self._check_drawing_inputs(frame)
            captured = capture_browser_sketch(frame.sketch, INTERVAL_JPEG_QUALITY)
            capture = drawing.record_capture(captured, source=frame.source, rotation=frame.rotation,
                                             frame_age_seconds=frame.frame_age_seconds)
            return build_capture_view(drawing.record.number, capture) if capture is not None else None
        finally:
            self._capture_lock.release()

    def _watch_in_background(self, suggestions: SuggestionSource, canvas: PaperCanvas, sketch: Path | np.ndarray, rotation: int,
                             focus_area: FocusArea | None) -> None:
        """
        Let the suggestions watch the frame on their own thread, skipping it while the previous watch still runs.
        """
        if self._observing is None or self._observing.done():
            self._observing = self._observer.submit(suggestions.watch, canvas, sketch, rotation, focus_area)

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
        self.frames.follow_setup(sketch, rotation, canvas_size)
        try:
            canvas = self.frames.make_canvas(sketch, rotation, canvas_size, focus_area)
            if drawing is None:
                assert canvas.pixels is not None, "A canvas made here holds its decoded image."
                flattened = flatten_shading(canvas.pixels)
                return encode_grayscale_png(flattened, "preview.png", "The sketch preview cannot be encoded as PNG.")[1]

            # The suggestions draw over the canvas and watch the same frames to tell drawing from settling, on their own
            # thread, so the preview reaches the page without waiting for them.
            suggestions = self._suggestions
            if suggestions is None:
                return drawing.compose_preview(canvas)

            preview = suggestions.compose_preview(canvas)
            self._watch_in_background(suggestions, canvas, sketch, rotation, focus_area)
            return preview
        except (SketchLoopError, OSError, ValueError):
            return None

    def finish_drawing(self, frame: FrameInput | None, *, guidance_prompt: str | None = None,
                       experiment: str | None = None, drawing_number: int | None = None) -> DrawingView:
        """
        Finish the open drawing, keeping the current sketch as its final capture when there is one, and the final guidance.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None to finish without a capture.
            guidance_prompt (str | None, optional): Guidance prompt text at finish, empty included, or None when the page
                sent none. Defaults to None.
            experiment (str | None, optional): Experiment name shown on the tab, checked when drawing_number is supplied.
                Defaults to None.
            drawing_number (int | None, optional): Drawing number shown on the tab, checked against the open drawing so a
                stale tab cannot finish a newer drawing. Defaults to None.

        Returns:
            DrawingView: The finished drawing as the page shows it.
        """
        # Refuse a stale tab before checking the frame or mutating state.
        if drawing_number is not None:
            drawing = self._find_shown_drawing(experiment, drawing_number)
        else:
            drawing = self._find_open_drawing()
            if drawing is None:
                raise SketchLoopError(NO_DRAWING_MESSAGE)

        if frame is not None:
            frame = self._check_drawing_inputs(frame)

        # Finish with a final capture when a frame exists, saving the runner's drops with it, and stop the runner only once
        # saved, so a failed save leaves the drawing open with suggestions working.
        dropped = self._list_finish_drops()
        if frame is not None:
            drawing.finish(capture_browser_sketch(frame.sketch), source=frame.source, rotation=frame.rotation,
                           frame_age_seconds=frame.frame_age_seconds, prompt=guidance_prompt, candidate_events=dropped)
        else:
            drawing.finish(None, prompt=guidance_prompt, candidate_events=dropped)
        self._close_suggestions()

        # The next drawing gets a fresh sheet, so find it anew instead of holding this one's position.
        self.frames.forget_sheet()
        return build_drawing_view(drawing, self.session.name)

    def latest_drawing(self) -> DrawingView | None:
        """
        Return the current session's latest drawing, open or finished, or None when it has none.
        """
        # Return the session's latest drawing, open or finished, so a reload shows it again.
        drawings = self.session.drawings
        return build_drawing_view(drawings[-1], self.session.name) if drawings else None

"""
Where an AI drawing's suggestions come from: hidden images revealed in lassos, or an AI guide that suggests on its own.
"""

import cv2
import numpy as np

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from sketchloop.app.frames import FrameHolder, FrameInput, capture_browser_sketch
from sketchloop.app.generator_start import add_next_step
from sketchloop.app.views import CandidateStatusView, LASSO_OUTCOMES, RevealOutcome, RevealView
from sketchloop.candidates import CandidateGenerator
from sketchloop.candidates.pool import DropReason, PoolPolicy
from sketchloop.candidates.reveal import InvalidLassoError, RevealParams, check_lasso
from sketchloop.candidates.runner import CandidateRunner, RunnerState
from sketchloop.domain import SketchLoopError
from sketchloop.drawing import GuidedDrawing, choose_traced_candidate
from sketchloop.experiments import CandidateEvent, LassoStatus, RevealRequest
from sketchloop.follow import FollowDetector
from sketchloop.guide import Guide
from sketchloop.hands import HandDetector, find_hand_on_sheet
from sketchloop.preprocessing import FocusArea, PaperCanvas


SUGGESTIONS_OFF_MESSAGE: Final = "Suggestions are off in this drawing."
GUIDE_LASSO_MESSAGE: Final = "The guide suggests on its own when you pause. Press Suggest to ask now."


def count_sketch_resets(sketch_change: tuple[int, float] | None) -> int:
    """
    Count a runner's resets after the sketch changed, from its latest one, or 0 before one.
    """
    return 0 if sketch_change is None else sketch_change[0]


class SuggestionSource(ABC):
    """
    The suggestions of one open AI drawing, which the controller uses without knowing where they come from.
    """

    def __init__(self, drawing: GuidedDrawing) -> None:
        """
        Serve the open drawing, with suggestions on and no reset yet.
        """
        self.drawing = drawing  # The open drawing the suggestions are for
        self._paused = False  # Whether the person paused suggestions
        self._resets = 0  # Times the person reset the suggestions, plus a closed runner's resets after the sketch changed

    @abstractmethod
    def start(self) -> None:
        """
        Start making suggestions on a thread of their own.
        """

    @abstractmethod
    def set_paused(self, paused: bool) -> None:
        """
        Pause or resume making suggestions, keeping the ready ones.
        """

    @abstractmethod
    def set_guidance(self, version: int, text: str) -> None:
        """
        Take a saved Guidance prompt version into account for the next suggestions.
        """

    @abstractmethod
    def reset(self) -> None:
        """
        Clear the shown and ready suggestions and start again from the beginning.
        """

    def request_suggestion(self) -> None:
        """
        Suggest at once, as the person pressed Suggest, which only a source that suggests on its own does.
        """
        raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

    @abstractmethod
    def reveal_in_lasso(self, frame: FrameInput | None, points: Sequence[Sequence[int]]) -> RevealView | None:
        """
        Reveal a pool piece, queue a guide's area request with no reveal result, or refuse an unsupported lasso.
        """

    def reveal_another(self, frame: FrameInput | None, lasso: int) -> RevealView:
        """
        Replace a lasso's piece with another suggestion, which only lasso suggestions have.
        """
        raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

    @abstractmethod
    def show_next_at(self, frame: FrameInput | None, x: int, y: int) -> RevealView | None:
        """
        Replace the piece under a click with the next suggestion for it, or do nothing off every piece.
        """

    @abstractmethod
    def hide_piece_at(self, x: int, y: int) -> int | None:
        """
        Take the piece under a right click off the sketch view at once, returning its number or None off every piece.
        """

    @abstractmethod
    def dismiss_at(self, frame: FrameInput | None, x: int, y: int) -> int | None:
        """
        Record the dismissal of the piece under a right click, returning its number or None off every piece.
        """

    @abstractmethod
    def compose_preview(self, canvas: PaperCanvas) -> bytes:
        """
        Draw the suggestions over the live canvas for the page.
        """

    def watch(self, canvas: PaperCanvas, sketch: Path | np.ndarray, rotation: int, focus_area: FocusArea | None) -> None:
        """
        Watch the live canvas to tell drawing from pausing, which a source that sees each preview needs not do.
        """

    @abstractmethod
    def find_newest_hidden_id(self) -> str | None:
        """
        Return the ID of the newest hidden image, or None without one.
        """

    @abstractmethod
    def show_hidden_image(self, index: int) -> tuple[np.ndarray | None, int]:
        """
        Return the hidden image at the index from the newest with its 1-based position, or None and 0 without one.
        """

    @abstractmethod
    def describe(self) -> CandidateStatusView:
        """
        Report the suggestions' state for the page's status line.
        """

    def list_finish_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Return the drop events closing would give now, which only hidden images have.
        """
        return ()

    @abstractmethod
    def close(self, keep_drops: bool = False) -> None:
        """
        Stop making suggestions, logging the dropped candidates with the drawing's next save when asked.
        """

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the suggestions' thread no longer uses the generator, returning whether all work stopped.
        """
        return True


class GuideSuggestions(SuggestionSource):
    """
    Suggestions an AI guide draws on its own as it watches the paper.
    """

    def __init__(self, guide: Guide, drawing: GuidedDrawing) -> None:
        """
        Serve the open drawing with the guide's suggestions.
        """
        super().__init__(drawing)
        self.guide = guide  # The AI guide that watches the paper and suggests
        self._just_hidden: tuple[int, int] | None = None  # Position just dismissed by hide_piece_at before dismiss_at runs

    def start(self) -> None:
        """
        Start the guide's thread.
        """
        self.guide.set_paused(self._paused)
        self.guide.start_thread()

    def set_paused(self, paused: bool) -> None:
        """
        Pause or resume the guide.
        """
        self._paused = paused
        self.guide.set_paused(paused)

    def set_guidance(self, version: int, text: str) -> None:
        """
        Tell the guide the new Guidance prompt.
        """
        self.guide.set_guidance(text)

    def reset(self) -> None:
        """
        Clear the guide's suggestions, which it is told in its next turn.
        """
        self._resets += 1
        self.guide.reset()

    def request_suggestion(self) -> None:
        """
        Ask the guide for a suggestion at once.
        """
        self.guide.request_suggestion()

    def reveal_in_lasso(self, frame: FrameInput | None, points: Sequence[Sequence[int]]) -> RevealView | None:
        """
        Queue a part request where supported, or explain how to ask an autonomous guide instead.
        """
        if not self.guide.supports_focus:
            raise InvalidLassoError(GUIDE_LASSO_MESSAGE)

        self.guide.request_focus(points)
        return None

    def show_next_at(self, frame: FrameInput | None, x: int, y: int) -> RevealView | None:
        """
        Request a part at the clicked position when the guide supports focus.
        """
        if self.guide.supports_focus:
            self.guide.request_focus(((x, y),))

        return None

    def hide_piece_at(self, x: int, y: int) -> int | None:
        """
        Hide the guide's suggestion under the click, noting the spot so the follow-up dismiss_at does not hit a second one.
        """
        hit = self.guide.dismiss_at(x, y) is not None
        self._just_hidden = (x, y) if hit else None
        return 1 if hit else None

    def dismiss_at(self, frame: FrameInput | None, x: int, y: int) -> int | None:
        """
        Hide the guide's suggestion under the click, without dismissing a second overlapping piece if hide_piece_at already did.
        """
        if self._just_hidden == (x, y):
            self._just_hidden = None
            return 1

        self._just_hidden = None
        return 1 if self.guide.dismiss_at(x, y) is not None else None

    def compose_preview(self, canvas: PaperCanvas) -> bytes:
        """
        Draw the guide's suggestions over the canvas, which the guide also keeps for its next turn.
        """
        return self.drawing.compose_preview(canvas, self.guide.draw_overlay(canvas))

    def find_newest_hidden_id(self) -> str | None:
        """
        Name the guide's newest turn, or None before its first.
        """
        turns = self.guide.describe().turns
        return f"turn-{turns}" if turns else None

    def show_hidden_image(self, index: int) -> tuple[np.ndarray | None, int]:
        """
        Show the view the guide saw last with its suggestions.
        """
        return self.guide.show_latest_turn()

    def describe(self) -> CandidateStatusView:
        """
        Report a running turn as generating, the guide's suggestions as the pool, and its judgment as the light.
        """
        status = self.guide.describe()
        state = (RunnerState.UNAVAILABLE if status.stopped else
                 RunnerState.GENERATING if status.thinking_seconds is not None else RunnerState.IDLE)
        return CandidateStatusView(state=state, job_kind=None, pool_count=status.shown, pool_size=status.max_suggestions,
                                   job_seconds=status.thinking_seconds, typical_job_seconds=status.typical_turn_seconds,
                                   latest_lasso=None, latest_outcome=None, visible_reveals=status.shown,
                                   problem=status.problem, sketching=status.sketching, suggestion_resets=self._resets,
                                   guided=True, guided_focus=self.guide.supports_focus)

    def close(self, keep_drops: bool = False) -> None:
        """
        Stop the guide.
        """
        self.guide.close()

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the guide's background threads have ended, returning whether all work stopped.
        """
        return self.guide.wait_until_stopped(timeout_seconds)


class HiddenImageSuggestions(SuggestionSource):
    """
    Hidden images a candidate runner generates in the background, whose pieces show inside the person's lassos.
    """

    def __init__(self, drawing: GuidedDrawing, generator: CandidateGenerator, *, pool_policy: PoolPolicy,
                 reveal_params: RevealParams, follow_detector: FollowDetector, frames: FrameHolder,
                 hand_detector: HandDetector | None) -> None:
        """
        Serve the open drawing with hidden images from the generator.

        Args:
            drawing (GuidedDrawing): The open drawing.
            generator (CandidateGenerator): Hidden image generator, already started or starting.
            pool_policy (PoolPolicy): Candidate pool policy.
            reveal_params (RevealParams): Reveal settings.
            follow_detector (FollowDetector): Follow detector each runner scores captures with.
            frames (FrameHolder): The page's frames, the newest one, and their canvases.
            hand_detector (HandDetector | None): Palm detector the sketching light follows, or None to follow strokes only.
        """
        super().__init__(drawing)
        self.generator = generator  # Makes the hidden images
        self.pool_policy = pool_policy  # Candidate pool policy
        self.reveal_params = reveal_params  # Reveal settings
        self.follow_detector = follow_detector  # Scores captures against a piece's baseline
        self.frames = frames  # The page's frames, the newest one, and their canvases
        self.hand_detector = hand_detector  # Palm detector for the sketching light, or None
        self._runner: CandidateRunner | None = None  # The runner, replaced on each reset
        self._retired: list[CandidateRunner] = []  # Previous runners from resets, kept so close waits for all of them
        self._latest_reveal: tuple[int, RevealOutcome] | None = None  # Latest lasso and what the page was told about it
        self._proposal_due = True  # Whether the current pause in drawing may still circle a part, renewed by drawing

    @property
    def runner(self) -> CandidateRunner:
        """
        Return the running candidate runner.
        """
        if self._runner is None:
            raise SketchLoopError(SUGGESTIONS_OFF_MESSAGE)

        return self._runner

    def start(self) -> None:
        """
        Start a runner, which begins with a fresh batch.
        """
        self._runner = CandidateRunner(self.generator, self.drawing, self.pool_policy, self.reveal_params,
                                       self.follow_detector, take_frame=self.frames.take_newest)
        self._runner.set_paused(self._paused)
        self._runner.start_thread()

    def set_paused(self, paused: bool) -> None:
        """
        Pause or resume the runner, which holds a running image at its next step.
        """
        self._paused = paused
        self.runner.set_paused(paused)

    def set_guidance(self, version: int, text: str) -> None:
        """
        Let the runner adopt the Guidance prompt version once the sketch has settled.
        """
        self.runner.adopt_prompt(version, text)

    def reset(self) -> None:
        """
        End the visible pieces, then replace the runner with a new one, which starts with a fresh batch.
        """
        runner = self.runner
        self._resets += 1 + count_sketch_resets(runner.describe().sketch_change)
        self.drawing.clear_reveals()
        self.drawing.log_candidate_events(runner.close(DropReason.RESET))
        self._retired = [old for old in self._retired if not old.wait_until_stopped(0.0)]
        self._retired.append(runner)
        self._latest_reveal = None
        self.start()

    def _build_reveal_view(self, lasso: int, outcome: RevealOutcome, reveal: int | None) -> RevealView:
        """
        Remember the outcome for the status line, which follows a waiting lasso until it resolves, and describe it.

        Args:
            lasso (int): Lasso number.
            outcome (RevealOutcome): What the lasso or Another suggestion gave.
            reveal (int | None): Reveal number when revealed, else None.

        Returns:
            RevealView: The outcome as the page shows it.
        """
        self._latest_reveal = (lasso, outcome)
        record = self.drawing.record
        color = self.drawing.reveals[reveal - 1].color if reveal is not None else None
        return RevealView(drawing=record.number, lasso=lasso, outcome=outcome, reveal=reveal, color=color,
                          is_fake=self.generator.identity.is_fake)

    def _check_frame(self, frame: FrameInput | None) -> FrameInput:
        """
        Check the frame against the drawing's canvas size.
        """
        return self.frames.check(frame, (self.drawing.record.canvas_width, self.drawing.record.canvas_height))

    def _reuse_live_canvas(self, sketch: Path | np.ndarray, rotation: int) -> PaperCanvas | None:
        """
        Return the drawing's canvas of this frame, made by the preview or now, or None to let the drawing record a failure.
        """
        # A frame without a readable sheet is left to the drawing, which keeps the failure in the capture's record.
        try:
            canvas_size = (self.drawing.record.canvas_width, self.drawing.record.canvas_height)
            return self.frames.make_canvas(sketch, rotation, canvas_size, self.drawing.focus_area)
        except (SketchLoopError, OSError, ValueError):
            return None

    def reveal_in_lasso(self, frame: FrameInput | None, points: Sequence[Sequence[int]]) -> RevealView:
        """
        Capture the frame, record the lasso, and reveal a piece from the pool, or make the lasso wait for a candidate.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            points (Sequence[Sequence[int]]): Lasso points as x and y canvas pixels.

        Returns:
            RevealView: Revealed, preparing while the lasso waits, or unavailable when the generator stopped.
        """
        # Check the frame and the loop before capturing anything.
        runner, drawing = self.runner, self.drawing
        frame = self._check_frame(frame)
        record = drawing.record
        checked = check_lasso(points, record.canvas_width, record.canvas_height, self.reveal_params)
        self.frames.remember(frame)

        # Capture the frame, record the lasso, and reveal from the pool, which an unavailable generator still offers.
        capture, canvas = drawing.take_reveal_capture(capture_browser_sketch(frame.sketch), source=frame.source,
                                                      rotation=frame.rotation, frame_age_seconds=frame.frame_age_seconds,
                                                      canvas=self._reuse_live_canvas(frame.sketch, frame.rotation))
        lasso = drawing.record_lasso(checked, capture.number).number
        reveal = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                                candidates=runner.snapshot())
        if reveal is not None:
            return self._build_reveal_view(lasso, RevealOutcome.REVEALED, reveal.number)

        # With nothing usable, an unavailable generator fails the lasso, and otherwise it waits for its own candidate.
        if runner.describe().state == RunnerState.UNAVAILABLE:
            drawing.set_lasso_status(lasso, LassoStatus.FAILED)
            return self._build_reveal_view(lasso, RevealOutcome.UNAVAILABLE, None)

        runner.wait_for_lasso(lasso, capture.number, canvas)
        return self._build_reveal_view(lasso, RevealOutcome.PREPARING, None)

    def reveal_another(self, frame: FrameInput | None, lasso: int) -> RevealView:
        """
        Replace the lasso's piece with the best candidate not yet shown in it, on a fresh capture.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            lasso (int): Lasso number.

        Returns:
            RevealView: Revealed, or none when no other candidate is usable.
        """
        # Check the frame and the lasso before capturing anything.
        runner, drawing = self.runner, self.drawing
        frame = self._check_frame(frame)
        if not 1 <= lasso <= len(drawing.lassos):
            raise SketchLoopError(f"Lasso {lasso} is not part of this drawing. Draw a new loop.")

        # The fresh capture is the new piece's baseline, and only candidates not yet shown in the lasso compete.
        capture, canvas = drawing.take_reveal_capture(capture_browser_sketch(frame.sketch), source=frame.source,
                                                      rotation=frame.rotation, frame_age_seconds=frame.frame_age_seconds,
                                                      canvas=self._reuse_live_canvas(frame.sketch, frame.rotation))
        reveal = drawing.reveal(lasso, request=RevealRequest.ANOTHER, baseline_capture=capture.number, canvas=canvas,
                                candidates=runner.snapshot())
        if reveal is None:
            return self._build_reveal_view(lasso, RevealOutcome.NONE, None)

        return self._build_reveal_view(lasso, RevealOutcome.REVEALED, reveal.number)

    def show_next_at(self, frame: FrameInput | None, x: int, y: int) -> RevealView | None:
        """
        Replace the piece under a click with the next suggestion for its lasso, or do nothing off every piece.
        """
        hit = self.drawing.find_piece_at(x, y)
        if hit is None:
            return None

        return self.reveal_another(frame, self.drawing.reveals[hit - 1].lasso)

    def hide_piece_at(self, x: int, y: int) -> int | None:
        """
        Hide the visible piece under the click before its dismissal is recorded.
        """
        return self.drawing.hide_piece_at(x, y)

    def dismiss_at(self, frame: FrameInput | None, x: int, y: int) -> int | None:
        """
        Hide the visible piece under a click and end its window, taking a capture only on a hit.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.

        Returns:
            int | None: Number of the dismissed reveal, or None when the click hit no piece.
        """
        # A piece hidden ahead by hide_piece_at comes back when its dismissal cannot be recorded.
        drawing = self.drawing
        try:
            frame = self._check_frame(frame)
            dismissed = drawing.dismiss(capture_browser_sketch(frame.sketch), source=frame.source, rotation=frame.rotation, x=x,
                                        y=y, frame_age_seconds=frame.frame_age_seconds)
        except Exception:
            drawing.show_hidden_pieces()
            raise

        # Another suggestion applies to the latest lasso, so it has nothing to replace once that lasso's piece is gone.
        if dismissed is None:
            drawing.show_hidden_pieces()
            return None

        if self._latest_reveal is not None and self._latest_reveal[0] == dismissed.lasso:
            self._latest_reveal = None
        return dismissed.number

    def compose_preview(self, canvas: PaperCanvas) -> bytes:
        """
        Draw the visible pieces over the canvas.
        """
        return self.drawing.compose_preview(canvas)

    def _propose_area(self, runner: CandidateRunner, canvas: PaperCanvas) -> bool:
        """
        Circle the hidden image's likeliest next part during a pause and reveal it there, recorded as proposed by the system.

        Args:
            runner (CandidateRunner): Runner that saw the pause.
            canvas (PaperCanvas): Canvas of the frame at the pause.

        Returns:
            bool: Whether the pause had its chance, False to try again on the next frame, such as before any traced image.
        """
        # Wait while suggestions are paused, a person's lasso waits, or no frame or traced hidden image exists yet.
        drawing, received = self.drawing, self.frames.newest
        if not drawing.is_open or runner is not self._runner:
            return True

        candidate = choose_traced_candidate(runner.snapshot())
        if received is None or candidate is None or self._paused or runner.describe().waiting_lasso is not None:
            return False

        points = drawing.propose_lasso(canvas, candidate)
        snapshot = self.frames.take_newest_with_input()
        if points is None or snapshot is None:
            return True

        # Capture the newest frame and reveal in the loop from the same snapshot, so raw bytes and canvas always match.
        received_now, frame = snapshot
        try:
            live_canvas = self._reuse_live_canvas(received_now.sketch, received_now.rotation)
            capture, reveal_canvas = drawing.take_reveal_capture(frame.captured, source=frame.source, rotation=frame.rotation,
                                                                 frame_age_seconds=frame.frame_age_seconds, canvas=live_canvas)
            lasso = drawing.record_lasso(points, capture.number, proposed=True).number
            reveal = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=reveal_canvas,
                                    candidates=runner.snapshot())
        except (SketchLoopError, OSError, ValueError) as error:
            print(f"Proposing an area to reveal failed: {error}", flush=True)
            return True

        # A loop whose image changed meanwhile ends without a piece, since nothing waits for a proposal.
        if reveal is None:
            drawing.set_lasso_status(lasso, LassoStatus.NO_CANDIDATE)
            return True

        self._build_reveal_view(lasso, RevealOutcome.REVEALED, reveal.number)
        return True

    def watch(self, canvas: PaperCanvas, sketch: Path | np.ndarray, rotation: int, focus_area: FocusArea | None) -> None:
        """
        Look for a hand on the sheet in a color webcam frame when a detector is set, then let the runner watch the canvas.
        """
        # Before the start there is no runner to watch with.
        runner = self._runner
        if runner is None:
            return

        # A file or a canvas without a sheet has no hand to find, and a failed detection only leaves the light to strokes.
        hand_on_sheet = False
        if self.hand_detector is not None and isinstance(sketch, np.ndarray) and sketch.ndim == 3 and canvas.geometry is not None:
            try:
                hand_on_sheet = find_hand_on_sheet(self.hand_detector, sketch, rotation, focus_area, canvas.geometry)
            except cv2.error:
                hand_on_sheet = False

        # Each long enough pause in drawing circles and reveals the next part once when proposals are on, and drawing renews
        # the chance.
        still_seconds = runner.observe(canvas, hand_on_sheet)
        if still_seconds < self.pool_policy.proposal_pause_seconds:
            self._proposal_due = True
        elif self._proposal_due and self.reveal_params.propose_areas:
            self._proposal_due = not self._propose_area(runner, canvas)

    def find_newest_hidden_id(self) -> str | None:
        """
        Return the ID of the newest hidden candidate, or None without one.
        """
        runner = self._runner
        pool = runner.snapshot() if runner is not None else ()
        return pool[-1].id if pool else None

    def show_hidden_image(self, index: int) -> tuple[np.ndarray | None, int]:
        """
        Return the pool's image at the index, newest first and wrapping around, cropped to the canvas.

        Args:
            index (int): Position from the newest image, wrapped around the pool.

        Returns:
            tuple[np.ndarray | None, int]: The RGB image and its 1-based position, or None and 0 without hidden images.
        """
        # Read the pool's images as generated, newest first.
        runner = self._runner
        pool = list(reversed(runner.snapshot())) if runner is not None else []
        if not pool:
            return None, 0

        position = index % len(pool)
        result = pool[position].result
        left, top, width, height = result.canvas_box
        bgr = cv2.imdecode(np.frombuffer(result.payloads[result.output.path], np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None, "A candidate's image was decoded when it was made."
        rgb = cv2.cvtColor(bgr[top:top + height, left:left + width], cv2.COLOR_BGR2RGB)
        return rgb, position + 1

    def describe(self) -> CandidateStatusView:
        """
        Report the runner's state, pool, latest lasso outcome, visible pieces, and any problem worded for the experimenter.
        """
        # A lasso that was preparing reports what its recorded status became.
        drawing, status = self.drawing, self.runner.describe()
        lasso, outcome = self._latest_reveal or (None, None)
        if lasso is not None and outcome == RevealOutcome.PREPARING:
            outcome = LASSO_OUTCOMES[drawing.lassos[lasso - 1].status]

        # A lasso whose piece a changed sketch or a newer loop took away leaves Suggest nothing to replace.
        if lasso is not None and outcome == RevealOutcome.REVEALED and not drawing.has_piece_in(lasso):
            lasso, outcome = None, None
        problem = None

        # Only a stopped runner needs a restart, while a fault it recovers from clears with the next candidate.
        if status.problem and status.state == RunnerState.UNAVAILABLE:
            problem = add_next_step(f"Candidate generation stopped: {status.problem}")
        elif status.problem:
            problem = f"Candidate generation hit a problem and keeps trying: {status.problem}"
        return CandidateStatusView(state=status.state, job_kind=status.job_kind, pool_count=status.pool_count,
                                   pool_size=status.pool_size, job_seconds=status.job_seconds,
                                   typical_job_seconds=status.typical_job_seconds, latest_lasso=lasso, latest_outcome=outcome,
                                   visible_reveals=drawing.visible_reveal_count, problem=problem, sketching=status.sketching,
                                   sketch_change=status.sketch_change,
                                   suggestion_resets=self._resets + count_sketch_resets(status.sketch_change))

    def list_finish_drops(self) -> tuple[CandidateEvent, ...]:
        """
        Return the drop events the runner's close would give now.
        """
        return self.runner.list_finish_drops()

    def close(self, keep_drops: bool = False) -> None:
        """
        Stop the runner, logging its dropped candidates with the drawing's next save when asked.
        """
        runner = self.runner
        events = runner.close()
        if keep_drops:
            self.drawing.log_candidate_events(events)

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the current and any reset runners' threads end, keeping still-running handles owned on timeout.
        """
        still_running: list[CandidateRunner] = []
        runners = (*self._retired, self._runner) if self._runner is not None else tuple(self._retired)
        for runner in runners:
            stopped = runner.wait_until_stopped() if timeout_seconds is None else runner.wait_until_stopped(timeout_seconds)
            if not stopped:
                still_running.append(runner)
        self._retired = [runner for runner in still_running if runner is not self._runner]
        return not still_running

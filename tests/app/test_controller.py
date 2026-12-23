"""
Tests of the browser controller's guided drawings, captures, and reveals.
"""

import cv2
import json
import numpy as np
import pytest
import re
import threading
import time

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from sketchloop.app import FAKE_CANDIDATES_WARNING, NO_DRAWING_MESSAGE, NO_INITIAL_PROMPT_MESSAGE, AppController
from sketchloop.app.frames import FrameInput
from sketchloop.app.views import GeneratorReadiness, RevealOutcome
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate, encode_png
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import DropReason, JobKind, PoolPolicy
from sketchloop.candidates.reveal import InvalidLassoError, LASSO_MESSAGE
from sketchloop.candidates.runner import STOP_TIMEOUT_SECONDS, CandidateRunner, RunnerState
from sketchloop.capture import InvalidSketchError
from sketchloop.domain import SketchLoopError, SketchSource
from sketchloop.experiments import (CandidateEventKind, DrawingEnd, DrawingRecord, ExperimentNameTakenError, FolderStore,
                                    LassoStatus, PromptOrigin, PromptOriginKind, RevealRequest, StoreError, StudyCondition,
                                    WindowEnd, load_session)
from sketchloop.experiments.recordings import FRAMES_FILE, RECORDING_FILE, RECORDINGS_FOLDER, FrameRecorder
from sketchloop.preprocessing import decode_grayscale
from tests.conftest import FAKE_FIT_PARAMS, GatedCandidateGenerator, load_saved


LOWER_LASSO = [[170, 225], [330, 225], [330, 340], [170, 340]]  # Below the sheet's rectangle, where the fake adds a ring
CORNER_LASSO = [[10, 10], [100, 10], [100, 60], [10, 60]]  # Blank paper at the top left, where the fake draws nothing


def webcam(sketch: np.ndarray) -> FrameInput:
    """
    Wrap a webcam frame as the page sends it, unturned and without an age.
    """
    return FrameInput(sketch=sketch, source=SketchSource.WEBCAM, rotation=0)


@pytest.mark.sanity
def test_app_guided_drawing_in_named_folder(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    Starting a drawing names the session folder and keeps its Initial prompt.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), generator_setup_seconds=3.0)
    started = controller.start_drawing("participant1_car", initial_prompt="a car")
    preview_payload = controller.preview_guided_sketch(sheet_frame, 0)
    assert preview_payload is not None, "An open drawing must have a preview"
    preview = cv2.imdecode(np.frombuffer(preview_payload, np.uint8), cv2.IMREAD_COLOR)
    finished = controller.finish_drawing(webcam(sheet_frame))
    folder = tmp_path / "runs" / "participant1_car"
    saved = load_session(folder)

    # The experiment's folder is its name and holds the drawing, with the unrecorded setup time carried over.
    assert controller.session.folder == folder and saved.session.name == "participant1_car", f"Unexpected folder {folder}"
    assert len(saved.drawings) == 1 and saved.problems == (), f"Unexpected session {saved}"
    setup_seconds = saved.session.generator_setup_seconds
    assert setup_seconds == 3.0, f"The unrecorded setup time must be carried over, got {setup_seconds}"

    # The views report the drawing and its Initial prompt, with the empty Guidance prompt at Start as version 1.
    assert started.is_open and started.experiment == "participant1_car", f"Unexpected start view {started}"
    versions = [version.text for version in saved.drawings[0].prompt_versions]
    prompts = (finished.initial_prompt, finished.guidance_prompt, saved.drawings[0].initial_prompt)
    assert versions == [""] and prompts == ("a car", "", "a car"), f"Unexpected prompts {prompts} and versions {versions}"
    assert not finished.is_open and controller.latest_drawing() == finished, "latest_drawing must restore the finished view"

    # The guided preview has the canvas size.
    assert preview.shape[:2] == (360, 512), f"Expected a 512x360 preview, got {preview.shape}"


@pytest.mark.sanity
def test_app_drawing_operations_need_an_open_drawing(controller: AppController, sheet_frame: np.ndarray) -> None:
    """
    Without an open drawing, finish is refused, a taken name keeps an open drawing, and another experiment ends it.
    """
    with pytest.raises(SketchLoopError, match=NO_DRAWING_MESSAGE):
        controller.finish_drawing(webcam(sheet_frame))

    # The page keeps its ordinary preview, there is no drawing to restore, and the default generator is the labeled fake.
    assert controller.preview_guided_sketch(sheet_frame, 0) is not None, "Without a drawing the plain sheet must show"
    assert controller.candidate_generator.identity.is_fake, "The default candidate generator is the labeled fake"
    warnings = controller.list_stand_in_warnings()
    assert warnings == (FAKE_CANDIDATES_WARNING,), f"Expected only the fake candidate warning, got {warnings}"
    assert controller.latest_drawing() is None, "No drawing to restore yet"

    # With a drawing open, a missing frame is refused before anything is read.
    controller.start_drawing("p1", initial_prompt="a car")
    with pytest.raises(InvalidSketchError):
        controller.reveal_in_lasso(None, points=LOWER_LASSO, experiment="p1", drawing_number=1)
    assert controller.preview_guided_sketch(None, 0) is None, "No frame means no guided preview"

    # A name taken in another letter case is refused, and the session and its open drawing stay as they were.
    session = controller.session
    with pytest.raises(ExperimentNameTakenError):
        controller.start_drawing("P1", initial_prompt="a car")
    assert controller.session is session and controller.latest_drawing().is_open, "The current drawing must stay open"
    assert [path.name for path in controller.store.root.iterdir()] == ["p1"], "A refused name must create nothing"

    # Starting another experiment ends the open drawing as new_session, without a final capture.
    drawing_file = controller.session.folder / "drawing-1" / "drawing.json"
    started = controller.start_drawing("p2", initial_prompt="a car")
    data = json.loads(drawing_file.read_text(encoding="utf-8"))
    assert (data["end"], data["final_capture"]) == ("new_session", None), f"Unexpected end {data['end']}"
    assert started.experiment == "p2" and started.is_open, f"The next experiment must open its drawing, got {started}"


class ManualClock:
    """
    Test clock for time.monotonic that moves only when the test advances it.
    """

    def __init__(self) -> None:
        """
        Start the clock at 1000 s.
        """
        self.now = 1000.0

    def __call__(self) -> float:
        """
        Return the current time.
        """
        return self.now


@pytest.mark.sanity
def test_app_records_interval_captures_when_due(tmp_path: Path, sheet_frame: np.ndarray,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Interval captures are saved as JPEG at most once per 0.8 of the interval, and none when unusable, refused, or busy.
    """
    clock = ManualClock()
    monkeypatch.setattr(time, "monotonic", clock)
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), reveal_params=FAKE_FIT_PARAMS)

    # Nothing is saved before a drawing starts, without a frame, or while another capture is saving.
    assert controller.record_drawing_capture(webcam(sheet_frame)) is None, "No drawing means no capture"
    controller.start_drawing("p1", initial_prompt="a car")
    assert controller.record_drawing_capture(None) is None, "No frame means no capture"
    with controller._capture_lock:
        assert controller.record_drawing_capture(webcam(sheet_frame)) is None, "A busy call must save nothing"

    # An unsupported rotation or a frame age for an upload is refused before anything is saved.
    with pytest.raises(SketchLoopError, match="Rotation must be one of"):
        controller.record_drawing_capture(FrameInput(sketch=sheet_frame, source=SketchSource.WEBCAM, rotation=45))
    with pytest.raises(SketchLoopError, match="Only a streamed webcam frame has a frame age"):
        aged_upload = FrameInput(sketch=sheet_frame, source=SketchSource.UPLOAD, rotation=0, frame_age_seconds=0.2)
        controller.record_drawing_capture(aged_upload)
    assert controller.latest_drawing().capture_count == 0, "A refused or busy capture must save nothing"

    # The first call saves capture 1, an immediate repeat is turned away, and one after 1.6 s saves capture 2.
    aged_frame = FrameInput(sketch=sheet_frame, source=SketchSource.WEBCAM, rotation=0, frame_age_seconds=0.2)
    first = controller.record_drawing_capture(aged_frame)
    clock.now += 1.5
    early = controller.record_drawing_capture(webcam(sheet_frame))
    clock.now += 0.1
    second = controller.record_drawing_capture(webcam(sheet_frame))
    assert (first.drawing, first.number, early, second.number) == (1, 1, None, 2), f"Unexpected captures {first}, {early}"
    assert not first.canvas_failed, f"Expected a plain capture, got {first}"

    # The interval frames are JPEG on disk, and the saved drawing loads with every file matching.
    saved = load_saved(controller.session)
    raw_paths = [capture.raw.path for capture in saved.drawings[0].captures]
    assert all(path.endswith("-raw.jpg") for path in raw_paths), f"Unexpected raw formats {raw_paths}"
    assert saved.problems == (), f"Expected no problems, got {saved.problems}"


@pytest.mark.sanity
def test_app_no_ai_drawing_refuses_ai_help(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    An unknown condition or a blank Initial prompt creates nothing, and a drawing without AI records the typed guidance.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), reveal_params=FAKE_FIT_PARAMS)
    with pytest.raises(SketchLoopError, match="Study condition must be one of ai, no_ai"):
        controller.start_drawing("p1_car", "maybe", initial_prompt="a car")  # pyright: ignore[reportArgumentType]
    with pytest.raises(SketchLoopError, match=re.escape(NO_INITIAL_PROMPT_MESSAGE)):
        controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="  ")
    assert not controller.store.root.exists() and controller.latest_drawing() is None, "A refused start must create nothing"
    started = controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")

    # The view carries the condition and says the page offers no AI help, with a local start time.
    assert started.condition == StudyCondition.NO_AI and not started.suggestions_enabled, f"Unexpected view {started}"
    assert started.started_at.utcoffset() == datetime.now().astimezone().utcoffset(), f"Expected local time, got {started}"

    # Finishing records the typed final prompt, and the drawing holds the condition and no prompt suggestions.
    controller.finish_drawing(webcam(sheet_frame), guidance_prompt="a fast car")
    drawing = load_saved(controller.session).drawings[0]
    assert drawing.study.condition == StudyCondition.NO_AI and drawing.suggester is None, f"Unexpected drawing {drawing.study}"
    assert drawing.prompt_suggestions == (), f"Expected no prompt suggestions, got {drawing.prompt_suggestions}"
    typed = PromptOrigin(kind=PromptOriginKind.TYPED, prompt_suggestion=None)
    final = (drawing.final_prompt, drawing.final_prompt_origin)
    assert final == ("a fast car", typed), f"Expected the typed final prompt, got {final}"


@pytest.mark.sanity
def test_app_records_research_frames_beside_drawings_and_stops_on_failure(tmp_path: Path, sheet_frame: np.ndarray,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A recording keeps frames inside and outside drawings, ends as stopped or server_stopped, and stops when saving fails.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), reveal_params=FAKE_FIT_PARAMS)
    started_at = controller.start_recording()

    # Recording again keeps the running recording, and a frame outside a drawing names none.
    assert controller.start_recording() == started_at == controller.recording_started_at, "Record must keep its recording"
    assert controller.record_frame(sheet_frame, None, 0.1), "The first frame of a recording must be saved"
    folder = next((tmp_path / "runs" / RECORDINGS_FOLDER).iterdir())
    controller.stop_recording()
    summary = json.loads((folder / RECORDING_FILE).read_text(encoding="utf-8"))
    line = json.loads((folder / FRAMES_FILE).read_text(encoding="utf-8"))
    assert summary["end"] == "stopped" and line["drawing"] is None, f"Bad recording {summary}, {line}"
    assert controller.recording_started_at is None and not controller.record_frame(sheet_frame, None, 0.1), "Must stop"

    # A frame during a drawing names it, and a failed save stops the recording with a problem for the page.
    controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")
    controller.start_recording()
    assert controller.record_frame(sheet_frame, b"png", 0.1), "A frame during a drawing must be saved"
    drawn = sorted((tmp_path / "runs" / RECORDINGS_FOLDER).iterdir())[-1]
    assert json.loads((drawn / FRAMES_FILE).read_text(encoding="utf-8"))["drawing"] == {"experiment": "p1_car", "number": 1}

    def fail(*args: object, **kwargs: object) -> bool:
        """
        Fail as a full disk would.
        """
        raise OSError("No space left on device.")

    monkeypatch.setattr(FrameRecorder, "record", fail)
    assert not controller.record_frame(sheet_frame, None, 0.1), "A failed save must report no frame"
    assert "No space left" in controller.recording_problem and controller.recording_started_at is None, "Must stop with a problem"

    # A summary that cannot be written either keeps the frame's error and raises nothing into the stream handler.
    controller.start_recording()
    monkeypatch.setattr(FrameRecorder, "_write_summary", fail)
    assert not controller.record_frame(sheet_frame, None, 0.1), "A failed save must report no frame"
    problem = controller.recording_problem
    assert "a frame could not be saved" in problem, f"Expected the frame's cause, got {problem}"
    monkeypatch.undo()

    # A new recording clears the problem, and closing the controller ends it as server_stopped.
    controller.start_recording()
    assert controller.recording_problem == "", "A new recording must clear the problem"
    last = sorted((tmp_path / "runs" / RECORDINGS_FOLDER).iterdir())[-1]
    controller.close()
    assert json.loads((last / RECORDING_FILE).read_text(encoding="utf-8"))["end"] == "server_stopped", "Close must end it"


@pytest.mark.sanity
def test_app_close_finishes_shutdown_when_the_recording_end_cannot_be_saved(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Closing with a recording whose summary cannot be written still saves the open drawing and releases the generator.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), reveal_params=FAKE_FIT_PARAMS)
    controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")
    controller.start_recording()

    def fail(*args: object, **kwargs: object) -> None:
        """
        Fail as a full disk would.
        """
        raise OSError("No space left on device.")

    monkeypatch.setattr(FrameRecorder, "_write_summary", fail)

    # Close goes on past the failed summary, names it for the page, and keeps the drawing saved.
    assert controller.close(), "Close must still release the generator"
    problem = controller.recording_problem
    assert "end could not be saved" in problem, f"Expected the end's cause, got {problem}"
    assert (tmp_path / "runs" / "p1_car" / "drawing-1" / "drawing.json").is_file(), "The open drawing must stay saved"


class StoppingCandidateGenerator(FakeCandidateGenerator):
    """
    Test-only fake candidate generator that can refuse to start and fails every call after a set number of candidates.
    """

    def __init__(self, *, start_error: Exception | None = None, successes: int = 0) -> None:
        """
        Set the start error and the number of candidates generated before every call fails.
        """
        super().__init__()
        self.start_error = start_error
        self.successes = successes
        self.starts = 0

    def start(self) -> None:
        """
        Count the start and raise the configured error, if any.
        """
        self.starts += 1
        if self.start_error is not None:
            raise self.start_error

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Generate as the fake does while successes remain, then fail.
        """
        if self.successes <= 0:
            raise CandidateGenerationError("The stopping test generator fails by request.")

        self.successes -= 1
        return super().generate(request, strokes_payload)


class WheelCandidateGenerator(FakeCandidateGenerator):
    """
    Fake candidate generator whose images keep the sketch in place and add a wheel below it, as full SD images do.
    """

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Return the strokes in place with a wheel below the sheet's rectangle, marked as keeping the sketch's layout.
        """
        result = super().generate(request, strokes_payload)
        picture = decode_grayscale(result.payloads[result.model_input.path]).copy()
        cv2.circle(picture, (250, 262), 25, 30, 3)
        output, payload = encode_png(picture, result.output.path)
        return replace(result, output=output, payloads=dict(result.payloads) | {output.path: payload}, preserves_layout=True)


def wait_until(check: Callable[[], bool]) -> bool:
    """
    Poll the check for up to 10 s and return whether it became true.
    """
    deadline = time.monotonic() + 10
    while not check() and time.monotonic() < deadline:
        time.sleep(0.02)

    return check()


def wait_for_outcome(controller: AppController, outcome: RevealOutcome) -> RevealOutcome | None:
    """
    Poll the candidate status for up to 10 s until the latest lasso has the outcome, and return the last one seen.
    """
    deadline = time.monotonic() + 10
    latest = controller.describe_candidates().latest_outcome
    while latest != outcome and time.monotonic() < deadline:
        time.sleep(0.02)
        latest = controller.describe_candidates().latest_outcome

    return latest


def list_finish_drops(record: DrawingRecord) -> list[str | None]:
    """
    List the IDs of the candidates a drawing record says were dropped because the drawing ended.
    """
    return [event.candidate for event in record.candidate_events
            if event.kind == CandidateEventKind.DROPPED and event.reason == DropReason.FINISHED]


def test_app_lasso_prepares_then_reveals_and_refuses_stale_tabs(tmp_path: Path, sheet_frame: np.ndarray,
                                                                gated_candidate_generator: GatedCandidateGenerator,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A lasso before any usable candidate is prepared and revealed later, stale tabs and bad loops are refused, and close stops.
    """
    # A pool of two holds only the Start batch, so a third suggestion finds none.
    generator = gated_candidate_generator
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=generator,
                               pool_policy=PoolPolicy(pool_size=2), reveal_params=FAKE_FIT_PARAMS)
    before_start = controller.generator_starter.readiness
    controller.generator_starter.start()
    ready = wait_until(lambda: controller.generator_starter.readiness == GeneratorReadiness.READY)
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    with pytest.raises(SketchLoopError, match=re.escape("This drawing is no longer open. Reload the page.")):
        controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, experiment="p1_car", drawing_number=2)
    with pytest.raises(InvalidLassoError, match=re.escape(LASSO_MESSAGE)):
        controller.reveal_in_lasso(webcam(sheet_frame), points=[[1, 1], [2, 2]], **shown)
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    assert generator.started.wait(10), "The Start batch must begin generating once the preview shows strokes"
    prepared = controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    preparing = controller.describe_candidates()
    generator.release.set()
    revealed = wait_for_outcome(controller, RevealOutcome.REVEALED)
    status = controller.describe_candidates()

    # The generator was starting until started, then ready with no problem.
    assert before_start == GeneratorReadiness.STARTING, f"Expected starting before the start, got {before_start}"
    problem = controller.generator_starter.problem
    assert ready and problem is None, f"Expected no problem, got {problem}"

    # The lasso found nothing while the first Start batch candidate was still generating, then that candidate was revealed.
    assert (prepared.outcome, prepared.lasso, prepared.reveal) == (RevealOutcome.PREPARING, 1, None), f"Got {prepared}"
    expected_status = (RunnerState.GENERATING, JobKind.BATCH, 1)
    assert (preparing.state, preparing.job_kind, preparing.latest_lasso) == expected_status, f"Unexpected status {preparing}"
    assert revealed == RevealOutcome.REVEALED and status.visible_reveals == 1, f"Expected a revealed piece, got {status}"

    # Once the batch's second candidate fills the pool, a left click on the piece shows it in that lasso, a third finds none, and
    # clicks away from the pieces show and dismiss nothing.
    batch_done = wait_until(lambda: controller.describe_candidates().pool_count == 2)
    first_mask = controller.session.folder / "drawing-1" / controller.session.drawings[0].record.reveals[0].mask.path
    rows, columns = np.nonzero(decode_grayscale(first_mask.read_bytes()))
    another = controller.show_next_at(webcam(sheet_frame), x=int(columns[0]), y=int(rows[0]), **shown)
    none_left = controller.reveal_another(webcam(sheet_frame), lasso=1, **shown)
    missed = (controller.show_next_at(webcam(sheet_frame), x=500, y=5, **shown),
              controller.dismiss_at(webcam(sheet_frame), x=500, y=5, **shown))
    outcomes = (batch_done, another.outcome, another.reveal, none_left.outcome, missed)
    assert outcomes == (True, RevealOutcome.REVEALED, 2, RevealOutcome.NONE, (None, None)), f"Unexpected outcomes {outcomes}"

    # A click on the newest piece dismisses it, and a finish whose save fails leaves the drawing open with its runner.
    reveal = controller.session.drawings[0].record.reveals[-1]
    rows, columns = np.nonzero(decode_grayscale((controller.session.folder / "drawing-1" / reveal.mask.path).read_bytes()))
    dismissed = controller.dismiss_at(webcam(sheet_frame), x=int(columns[0]), y=int(rows[0]), **shown)
    save_drawing = controller.store.save_drawing
    failures = [StoreError("Cannot save drawing.json: No space left on device. Free disk space, then retry.")]

    def fail_first_finish(session_id: str, record: DrawingRecord, files: dict[str, bytes]) -> None:
        """
        Fail the first save of a finished record, as a full disk would, and save everything else.
        """
        if record.end is not None and failures:
            raise failures.pop()

        save_drawing(session_id, record, files)

    monkeypatch.setattr(controller.store, "save_drawing", fail_first_finish)
    with pytest.raises(StoreError, match="No space left"):
        controller.finish_drawing(webcam(sheet_frame), guidance_prompt="")
    still_open = (controller.session.drawings[0].is_open, controller.describe_candidates().state is not None)
    assert dismissed == 2 and still_open == (True, True), f"Expected the drawing and its runner kept, got {still_open}"

    # Finishing again stops the runner and saves every file it names, with the pool dropped as finished.
    controller.finish_drawing(webcam(sheet_frame), guidance_prompt="")
    saved = load_saved(controller.session)
    drawing = saved.drawings[0]
    assert controller.describe_candidates().state is None, "Finishing must stop the runner"
    assert saved.problems == () and drawing.lassos[0].status == LassoStatus.REVEALED, f"Unexpected {saved.problems}"
    requests = [(item.request, drawing.candidates[item.candidate - 1].job) for item in drawing.reveals]
    expected_requests = [(RevealRequest.LASSO, "batch"), (RevealRequest.ANOTHER, "batch")]
    assert requests == expected_requests, f"Unexpected reveals {requests}"
    assert list_finish_drops(drawing), "The pool's drops must be saved with the finish"

    # Closing the controller closes the candidate generator.
    controller.close()
    assert generator.closed, "close must close the candidate generator"


def test_app_reports_stopped_generation_and_still_reveals_from_the_pool(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    A generator that cannot start is reported once with a next step, and a stopped runner still reveals pooled candidates.
    """
    broken = StoppingCandidateGenerator(start_error=CandidateGenerationError("No model weights. Run scripts/download_models.py."))
    unstartable = AppController(FakeGenerator(), FolderStore(tmp_path / "unstartable"), candidate_generator=broken)
    unstartable.generator_starter.start()
    unstartable.generator_starter.start()
    failed = wait_until(lambda: unstartable.generator_starter.readiness == GeneratorReadiness.FAILED)

    # The failed start is one line naming the cause and the next step, and a second request starts nothing.
    expected = "The candidate generator could not start: CandidateGenerationError: No model weights. Run scripts/download_models.py. Finish this drawing and restart SketchLoop."  # noqa: E501
    assert failed and unstartable.generator_starter.problem == expected, f"Got {unstartable.generator_starter.problem}"
    assert broken.starts == 1, f"The generator must start once, got {broken.starts} starts"

    # Two Start batch candidates succeed and fill the first lasso, and the next failure, for the second lasso, stops the runner.
    generator = StoppingCandidateGenerator(successes=2)
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=generator,
                               pool_policy=PoolPolicy(max_consecutive_failures=1), reveal_params=FAKE_FIT_PARAMS)
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    pooled = wait_until(lambda: controller.describe_candidates().pool_count == 2)
    controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    first = wait_for_outcome(controller, RevealOutcome.REVEALED)
    controller.reveal_in_lasso(webcam(sheet_frame), points=CORNER_LASSO, **shown)
    stopped = wait_for_outcome(controller, RevealOutcome.UNAVAILABLE)
    status = controller.describe_candidates()
    pool = controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    empty = controller.reveal_in_lasso(webcam(sheet_frame), points=CORNER_LASSO, **shown)

    # The runner stopped after its first failure, and its problem ends with the next step.
    assert (pooled, first, stopped) == (True, RevealOutcome.REVEALED, RevealOutcome.UNAVAILABLE), "Expected a stop"
    assert status.state == RunnerState.UNAVAILABLE and status.job_kind is None, f"Unexpected status {status}"
    assert status.problem.endswith("by request. Finish this drawing and restart SketchLoop."), f"Got {status.problem}"

    # The stopped runner's pool still fills a lasso where a candidate fits, and a lasso where none fits fails at once.
    assert (pool.outcome, empty.outcome) == (RevealOutcome.REVEALED, RevealOutcome.UNAVAILABLE), f"Got {pool}, {empty}"
    statuses = [lasso.status for lasso in controller.session.drawings[0].record.lassos]
    expected_statuses = [LassoStatus.REVEALED, LassoStatus.FAILED, LassoStatus.REVEALED, LassoStatus.FAILED]
    assert statuses == expected_statuses, f"Unexpected lasso statuses {statuses}"

    # Stopping the server with the drawing open saves its pool's drops to disk.
    pool_count = controller.describe_candidates().pool_count
    controller.close()
    drops = list_finish_drops(load_saved(controller.session).drawings[0])
    assert len(drops) == pool_count > 0, f"Expected {pool_count} drops saved at close, got {len(drops)}"


def test_app_pause_and_reset_start_suggestions_over(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    Pause keeps a reset pool empty until Resume and ends with the drawing, Reset ends the shown pieces, and the hidden
    images view follows the pool.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), pool_policy=PoolPolicy(settle_seconds=0),
                               reveal_params=FAKE_FIT_PARAMS)
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    pooled = wait_until(lambda: controller.describe_candidates().pool_count >= 1)
    image, position = controller.show_hidden_image(0)
    newest = controller.find_newest_hidden_id()
    controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    revealed = wait_for_outcome(controller, RevealOutcome.REVEALED)

    # The hidden images view shows the newest pooled image cropped to the canvas.
    width, height = controller.canvas_size
    assert pooled and image.shape == (height, width, 3) and newest is not None, f"Expected a canvas image, got {image.shape}"
    assert position == 1, f"Expected the newest image first, got position {position}"

    # Dismissing the latest lasso's piece leaves Another suggestion nothing to replace, until a new lasso shows a piece.
    drawing = controller.session.drawings[0]
    hit = next((x, y) for y in range(225, 340, 2) for x in range(170, 330, 2) if drawing.find_piece_at(x, y) is not None)
    controller.dismiss_at(webcam(sheet_frame), x=hit[0], y=hit[1], **shown)
    after_dismissal = controller.describe_candidates().latest_lasso
    controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    assert after_dismissal is None and wait_for_outcome(controller, RevealOutcome.REVEALED) == RevealOutcome.REVEALED, \
        f"Expected no latest lasso after the dismissal, got {after_dismissal}"

    # A paused reset empties the pool and the sketch view, and the pool stays empty while paused, even with a new frame.
    controller.set_generation_paused(True)
    controller.reset_suggestions(**shown)
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    time.sleep(1.0)
    status = controller.describe_candidates()
    hidden = (controller.show_hidden_image(0), controller.find_newest_hidden_id())
    after_reset = (revealed, status.pool_count, status.visible_reveals, *hidden)
    assert after_reset == (RevealOutcome.REVEALED, 0, 0, (None, 0), None), f"Got {after_reset}"
    assert status.suggestion_resets == 1, f"Expected the reset counted for the page's animation, got {status.suggestion_resets}"

    # Resume fills the new pool, and the record ends the shown piece and drops the old pool as reset.
    controller.set_generation_paused(False)
    resumed = wait_until(lambda: controller.describe_candidates().pool_count >= 1)
    record = controller.session.drawings[0].record
    reset_drops = [event for event in record.candidate_events if event.reason == DropReason.RESET]
    ends = [reveal.window.end for reveal in record.reveals]
    assert resumed and ends == [WindowEnd.REPLACED, WindowEnd.RESET] and reset_drops, f"Expected the reset recorded, got {ends}"
    assert record.reveals[0].hidden_at is not None, "The right click must record when it hid the first piece"

    # A new focus area restarts the drawing, and a piece on screen ends its window as restarted.
    controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown)
    assert wait_for_outcome(controller, RevealOutcome.REVEALED) == RevealOutcome.REVEALED, "Expected a piece before the restart"
    controller.set_focus_area((0.0, 0.0, 1.0, 1.0))
    restarted = controller.session.drawings[0].record
    ends = (restarted.end, restarted.reveals[-1].window.end)
    assert ends == (DrawingEnd.RESTARTED, WindowEnd.RESTARTED), f"Expected the piece ended by the restart, got {ends}"

    # A pause left on when the drawing ends does not carry into the next drawing.
    controller.set_generation_paused(True)
    controller.finish_drawing(webcam(sheet_frame))
    controller.start_drawing("p1_ship", StudyCondition.AI, initial_prompt="a ship")
    assert not controller.generation_paused, "A new drawing must start with suggestions on"


@pytest.mark.sanity
def test_app_no_ai_drawing_keeps_the_prompt_and_refuses_reveals(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    A drawing without AI starts no runner, saves Guidance edits, and refuses every reveal call.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=FakeCandidateGenerator(),
                               reveal_params=FAKE_FIT_PARAMS)
    controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    controller.save_guidance_prompt("red wheels", **shown)
    restored = controller.latest_drawing()
    status = controller.describe_candidates()

    # No runner runs, so the status is empty.
    empty = (status.state, status.pool_count, status.latest_lasso, status.latest_outcome, status.visible_reveals)
    assert empty == (None, 0, None, None, 0), f"A no-AI drawing must have no candidate status, got {status}"

    # Each reveal call is refused before anything is captured.
    calls = [lambda: controller.reveal_in_lasso(webcam(sheet_frame), points=LOWER_LASSO, **shown),
             lambda: controller.reveal_another(webcam(sheet_frame), lasso=1, **shown),
             lambda: controller.dismiss_at(webcam(sheet_frame), x=10, y=10, **shown)]
    for call in calls:
        with pytest.raises(SketchLoopError, match="Suggestions are off in this drawing."):
            call()

    # A reload restores both prompts, and the finished drawing holds both Guidance versions, the final guidance, no captures
    # from the refused calls, and no candidate records.
    controller.finish_drawing(None, guidance_prompt="red wheels")
    drawing = load_saved(controller.session).drawings[0]
    assert (restored.initial_prompt, restored.guidance_prompt) == ("a car", "red wheels"), f"Unexpected view {restored}"
    texts = [version.text for version in drawing.prompt_versions]
    prompts = (drawing.initial_prompt, drawing.final_prompt)
    assert texts == ["", "red wheels"] and prompts == ("a car", "red wheels"), f"Unexpected versions {texts} or {prompts}"
    assert drawing.captures == (), f"Expected no captures, got {drawing.captures}"
    assert (drawing.candidate_method, drawing.lassos, drawing.candidate_events) == (None, (), ()), "No candidate records"


def test_app_pause_circles_and_reveals_the_next_part_once(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    With proposals on, a pause circles the hidden image's wheel and reveals it, once per pause, recorded as proposed.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=WheelCandidateGenerator(),
                               reveal_params=replace(FAKE_FIT_PARAMS, propose_areas=True),
                               pool_policy=PoolPolicy(settle_seconds=0.3, proposal_pause_seconds=0.6))
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    controller.record_drawing_capture(webcam(sheet_frame))
    drawing = controller.session.drawings[0]

    def show_frame() -> bool:
        """
        Show the still sheet once more and say whether the system has circled an area and finished revealing in it.
        """
        controller.preview_guided_sketch(sheet_frame, rotation=0)
        lassos = drawing.record.lassos
        return bool(lassos) and lassos[0].status != LassoStatus.PENDING

    # The still sheet counts as a pause, which circles the wheel below the rectangle and reveals the hidden image there.
    proposed = wait_until(show_frame)
    lasso = drawing.record.lassos[0] if proposed else None
    assert lasso is not None and lasso.proposed and lasso.status == LassoStatus.REVEALED, f"Expected a proposal, got {lasso}"
    width, height = controller.canvas_size
    inside = cv2.pointPolygonTest(np.array(lasso.points, dtype=np.int32), (250, 262), False)
    assert inside > 0, f"The loop must hold the wheel, got {lasso.points}"
    assert controller.describe_candidates().visible_reveals == 1, "The proposed piece must show on the sketch view"

    # The same pause proposes nothing more, also after its piece is hidden, since that area was circled already.
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        show_frame()
        time.sleep(0.05)
    hit = next((x, y) for y in range(0, height, 2) for x in range(0, width, 2) if drawing.find_piece_at(x, y) is not None)
    controller.dismiss_at(webcam(sheet_frame), x=hit[0], y=hit[1], experiment="p1_car", drawing_number=1)
    show_frame()
    time.sleep(0.3)
    lassos = drawing.record.lassos or ()
    assert len(lassos) == 1, f"Expected one proposal per pause, got {len(lassos)}"

    # The saved drawing keeps the loop as proposed by the system.
    controller.finish_drawing(webcam(sheet_frame), guidance_prompt="")
    saved = load_saved(controller.session)
    assert saved.problems == () and saved.drawings[0].lassos[0].proposed, f"Expected the proposal saved, got {saved.problems}"
    controller.close()


def test_close_waits_for_finished_and_reset_workers_before_releasing_generator(tmp_path: Path, sheet_frame: np.ndarray,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Finishing or resetting a drawing while generation is active retains worker ownership so close() releases the generator
    only after every worker has exited, and returns False without unsafe teardown on timeout.
    """
    entered, release = threading.Event(), threading.Event()
    events: list[str] = []

    class BlockingCandidateGenerator(FakeCandidateGenerator):
        """
        Fake candidate generator that pauses its first generate() call until released and logs close order.
        """

        def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
            """
            Hold the first generation call until released, recording start and end order.
            """
            if not entered.is_set():
                events.append("generate-start")
                entered.set()
                events.append("generate-end" if release.wait(5.0) else "generate-timeout")
            return super().generate(request, strokes_payload)

        def close(self) -> None:
            """
            Record when the shared generator is released.
            """
            events.append("generator-close")

    # Note when a close with a long limit starts waiting for a runner, so the test releases generation only then.
    waiting, wait_for_runner = threading.Event(), CandidateRunner.wait_until_stopped

    def note_long_wait(runner: CandidateRunner, timeout_seconds: float = STOP_TIMEOUT_SECONDS) -> bool:
        """
        Signal that close reached a runner's join with a long limit, then join as usual.
        """
        if timeout_seconds >= 1.0:
            waiting.set()
        return wait_for_runner(runner, timeout_seconds)

    monkeypatch.setattr(CandidateRunner, "wait_until_stopped", note_long_wait)
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=BlockingCandidateGenerator(),
                               reveal_params=FAKE_FIT_PARAMS)
    close_results: list[bool] = []
    close_thread: threading.Thread | None = None
    try:
        # Hold a worker inside generate(), reset suggestions, finish drawing 1, and open drawing 2.
        controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
        controller.preview_guided_sketch(sheet_frame, rotation=0)
        assert entered.wait(3.0), "Candidate worker did not enter generate()"
        controller.reset_suggestions(experiment="p1_car", drawing_number=1)
        controller.finish_drawing(None)
        controller.start_drawing("p1_chair", StudyCondition.AI, initial_prompt="a chair")

        # A timed-out close refuses to release the shared generator while the finished drawing's worker is still running.
        assert not controller.close(timeout_seconds=0.05), "Timed-out close must return False"
        assert "generator-close" not in events, f"Generator closed while worker was still alive: {events}"

        # Once a full close waits and the worker finishes, generator teardown happens strictly after generate-end.
        close_thread = threading.Thread(target=lambda: close_results.append(controller.close(timeout_seconds=5.0)))
        close_thread.start()
        assert waiting.wait(3.0), "Close never started waiting for the held worker"
        assert "generator-close" not in events, f"Generator closed before worker finished: {events}"
        release.set()
        close_thread.join(timeout=5.0)
        assert close_results == [True], f"Expected clean close after release, got {close_results}"
        assert events == ["generate-start", "generate-end", "generator-close"], f"Bad teardown order: {events}"
    finally:
        release.set()
        if close_thread is not None and close_thread.is_alive():
            close_thread.join(timeout=2.0)

"""
Tests of the browser controller's rounds, selections, history, and new sessions.
"""

import cv2
import hashlib
import json
import numpy as np
import pytest
import re
import time

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from sketchloop.app import (FAKE_CANDIDATES_WARNING, NO_DRAWING_MESSAGE, NO_INITIAL_PROMPT_MESSAGE, AppController,
                            GeneratorReadiness, RevealOutcome)
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidate_generators.fake import FakeCandidateGenerator
from sketchloop.candidate_pool import DropReason, JobKind, PoolPolicy
from sketchloop.candidate_runner import RunnerState
from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate
from sketchloop.capture import InvalidSketchError
from sketchloop.domain import (BackendIdentity, ExecutionKind, InvalidSelectionError, SketchLoopError, Unavailable,
                               UnsupportedConfigurationError)
from sketchloop.experiments import (OUTSIDE_SESSION_REASON, SETUP_REUSED_REASON, CandidateEventKind, DrawingRecord,
                                    ExperimentNameTakenError, FolderStore, LassoStatus, PromptOrigin, PromptOriginKind,
                                    PromptSuggestionStatus, RevealRequest, StoreError, StudyCondition, load_session)
from sketchloop.preprocessing import decode_grayscale
from sketchloop.reveal import LASSO_MESSAGE, InvalidLassoError
from sketchloop.suggestion import STYLE_TEMPLATES, FlorenceSuggester, PromptSuggester, TemplateSuggester


LOWER_LASSO = [[170, 225], [330, 225], [330, 340], [170, 340]]  # Below the sheet's rectangle, where the fake adds a ring
CORNER_LASSO = [[10, 10], [100, 10], [100, 60], [10, 60]]  # Blank paper at the top left, where the fake draws nothing


class StubPromptSuggester(PromptSuggester):
    """
    Test-only prompt suggester that returns fixed prompts, counts its runs, and can fail as a missing model would.
    """

    def __init__(self, prompts: tuple[str, ...] = ("a chair, studio render", "a chair, watercolor")) -> None:
        self.prompts = prompts
        self.error: Exception | None = None
        self.calls = 0

    @property
    def identity(self) -> BackendIdentity:
        """
        Name the stub as a fake prompt suggester.
        """
        return BackendIdentity(adapter="tests.stub-prompts", adapter_version="1", execution=ExecutionKind.FAKE, model_id="stub")

    def suggest(self, sketch_payload: bytes) -> tuple[str, ...]:
        """
        Count the run, then raise the configured error or return the fixed prompts.
        """
        self.calls += 1
        if self.error is not None:
            raise self.error

        return self.prompts


def write_sketch_png(path: Path, channels: int) -> Path:
    """
    Write a synthetic light page with one dark rectangle as an RGB or RGBA PNG, like a browser webcam or upload file.
    """
    page = np.full((600, 900, channels), 210, dtype=np.uint8)
    cv2.rectangle(page, (500, 100), (700, 200), (30,) * channels, 4)

    # Keep an RGBA page fully opaque, as a browser upload of a scanned page would be.
    if channels == 4:
        page[..., 3] = 255

    path.write_bytes(cv2.imencode(".png", page)[1].tobytes())
    return path


@pytest.fixture
def sketch_file(tmp_path: Path) -> Path:
    """
    Provide a synthetic RGB PNG sketch standing in for the browser's file.
    """
    return write_sketch_png(tmp_path / "browser-sketch.png", channels=3)


@pytest.fixture
def controller(tmp_path: Path) -> AppController:
    """
    Provide a controller with the deterministic fake backend and a runs folder under tmp_path.
    """
    return AppController(FakeGenerator(), FolderStore(tmp_path / "runs"))


@pytest.fixture(name="prompt_suggester")
def provide_prompt_suggester() -> StubPromptSuggester:
    """
    Provide a stub prompt suggester with two fixed prompts.
    """
    return StubPromptSuggester()


def read_round_files(controller: AppController) -> dict[str, bytes]:
    """
    Read every round.json of the controller's current session, keyed by round folder name.
    """
    return {path.parent.name: path.read_bytes() for path in sorted(controller.session.folder.glob("round-*/round.json"))}


def test_app_round_records_browser_source(tmp_path: Path, controller: AppController) -> None:
    """
    An uploaded RGBA file gives fake-labeled candidates on disk, and records the upload source and the file's own bytes.
    """
    sketch = write_sketch_png(tmp_path / "upload.png", 4)
    raw_bytes, source = sketch.read_bytes(), "upload"
    view = controller.run_round(sketch, source, "modern chair", n_candidates=3, seed=4)
    round_folder = controller.session.folder / "round-1"
    data = json.loads((round_folder / "round.json").read_text(encoding="utf-8"))
    saved = load_session(controller.session.folder)

    # The view is round 1 with the requested candidates, each stored under the round's candidates folder.
    candidate_folders = {candidate.image_path.resolve().parent for candidate in view.candidates}
    assert view.number == 1 and len(view.candidates) == 3, f"Expected round 1 with 3 candidates, got {view}"
    assert candidate_folders == {(round_folder / "candidates").resolve()}, f"Candidates stored elsewhere: {candidate_folders}"
    assert all(candidate.image_path.is_file() for candidate in view.candidates), "Every candidate image must exist"
    assert view.sketch_path.is_file() and view.selection is None, f"Expected a stored sketch and no selection, got {view}"

    # The fake backend is labeled on the view and on every caption.
    labels = [candidate.label for candidate in view.candidates]
    assert view.is_fake and labels == ["1 (fake backend)", "2 (fake backend)", "3 (fake backend)"], f"Bad labels {labels}"

    # The record names the browser source, and the raw sketch holds the uploaded file's bytes.
    expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    assert data["input"]["source"] == source, f"Expected input.source {source}, got {data['input'].get('source')}"
    assert data["input"]["raw_sketch"]["sha256"] == expected_sha256, "The raw sketch must hold the frame or file bytes"

    # The source loads back unchanged and every file matches its checksum.
    assert saved.rounds[0].source == source and saved.problems == (), f"Bad reload: {saved.rounds[0].source}, {saved.problems}"

    # The upload load is the capture stage, and the view carries the saved total.
    assert "capture" in data["timings_seconds"], f"The round must time its capture, got {data['timings_seconds']}"
    assert view.total_seconds == data["total_seconds"], f"The view total {view.total_seconds} must equal the saved total"


@pytest.mark.parametrize(("sketch_kind", "source", "prompt", "options", "error", "message"), [
    ("text", "upload", "chair", {}, InvalidSketchError, "Sketch notes.png is not a PNG or JPEG file."),
    ("png", "upload", "   ", {}, SketchLoopError, "Enter a prompt, then generate."),
    ("png", "upload", "chair", {"rotation": 90, "use_raw": True}, SketchLoopError,
     "Rotation cannot be combined with the raw sketch option, which skips preprocessing."),
    ("png", "upload", "chair", {"frame_age_seconds": 0.4}, SketchLoopError, "Only a streamed webcam frame has a frame age"),
], ids=["not-an-image", "blank-prompt", "rotation-with-raw", "frame-age-with-upload"])
def test_app_rejects_input_before_writing(tmp_path: Path, controller: AppController, sketch_file: Path, sketch_kind: str,
                                          source: str, prompt: str, options: dict[str, object], error: type[Exception],
                                          message: str) -> None:
    """
    A non-image sketch, a blank prompt, rotation with raw, or a frame age with an upload saves nothing.
    """
    text_file = tmp_path / "notes.png"
    text_file.write_text("synthetic text, not an image", encoding="utf-8")
    sketch = {"text": text_file, "png": sketch_file}[sketch_kind]

    # The controller raises the documented one-line message.
    with pytest.raises(error, match=re.escape(message)):
        controller.run_round(sketch, source, prompt, n_candidates=2, **options)

    # No session folder is created for refused input.
    assert not controller.store.root.exists(), "Refused input must not create a session folder"


def test_app_selection_rules(controller: AppController, sketch_file: Path) -> None:
    """
    Candidates 1 and 3 are saved, none is explicit, and nothing to select, a repeat, a stale page, or a foreign ID is refused.
    """
    # Nothing can be selected before the first round.
    with pytest.raises(InvalidSelectionError, match=re.escape("No round to select from yet. Generate first.")):
        controller.record_selection(None, [])

    first = controller.run_round(sketch_file, "upload", "chair", n_candidates=3)
    picked = controller.record_selection(first.iteration_id, [first.candidates[0].candidate_id, first.candidates[2].candidate_id])
    round1_data = json.loads((controller.session.folder / "round-1" / "round.json").read_text(encoding="utf-8"))

    # The pick is shown as "1, 3" and saved with the two candidate IDs.
    expected_ids = [first.candidates[0].candidate_id, first.candidates[2].candidate_id]
    assert picked.selection == "1, 3", f"Expected selection 1, 3, got {picked.selection}"
    assert round1_data["selection"]["candidate_ids"] == expected_ids, f"Saved selection differs: {round1_data['selection']}"

    # A second selection for the same round is refused without touching its record.
    before = read_round_files(controller)
    repeat_message = "Round 1 already has a recorded selection. Generate the next round."
    with pytest.raises(InvalidSelectionError, match=re.escape(repeat_message)):
        controller.record_selection(first.iteration_id, [])
    assert read_round_files(controller) == before, "A refused repeat selection must not change any round.json"

    # A stale tab still showing round 1 cannot record a choice once round 2 exists.
    second = controller.run_round(sketch_file, "upload", "lamp", n_candidates=2)
    before = read_round_files(controller)
    stale_message = "This page shows an older round. Reload the page to see round 2."
    with pytest.raises(InvalidSelectionError, match=re.escape(stale_message)):
        controller.record_selection(first.iteration_id, [])
    assert read_round_files(controller) == before, "A stale selection must leave every round.json unchanged"

    # A candidate from round 1 cannot be selected in round 2.
    with pytest.raises(InvalidSelectionError):
        controller.record_selection(second.iteration_id, [first.candidates[0].candidate_id])
    assert read_round_files(controller) == before, "A foreign candidate ID must leave every round.json unchanged"

    # An empty pick is recorded as an explicit none.
    declined = controller.record_selection(second.iteration_id, [])
    round2_data = json.loads((controller.session.folder / "round-2" / "round.json").read_text(encoding="utf-8"))
    assert declined.selection == "none", f"An empty pick must show none, got {declined.selection}"
    assert round2_data["selection"]["candidate_ids"] == [], f"An explicit none must be saved, got {round2_data['selection']}"

    # A tab still showing round 1 of the old session cannot record none for round 1 of a new session.
    controller.start_new_session()
    controller.run_round(sketch_file, "upload", "stool", n_candidates=1)
    with pytest.raises(InvalidSelectionError, match=re.escape("Reload the page to see round 1.")):
        controller.record_selection(first.iteration_id, [])


def test_app_history_refresh_and_new_session(tmp_path: Path, sketch_file: Path) -> None:
    """
    Rounds link, a failed round joins the history but not the view, a reload view matches, and a new session keeps the backend.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), generator_setup_seconds=2.0)
    generator = controller.session.generator
    empty_view, empty_history = controller.latest_round(), controller.list_history()
    first = controller.run_round(cv2.imread(str(sketch_file)), "webcam", "chair", n_candidates=2, frame_age_seconds=0.4)
    picked = controller.record_selection(first.iteration_id, [first.candidates[1].candidate_id])
    reloaded_first = controller.latest_round()
    second = controller.run_round(sketch_file, "upload", "lamp", n_candidates=1, use_raw=True)
    with pytest.raises(UnsupportedConfigurationError):
        controller.run_round(sketch_file, "upload", "vase", n_candidates=99)

    history = controller.list_history()
    saved = load_session(controller.session.folder)
    old_folder = controller.session.folder

    # Before any round there is nothing to restore and no history.
    assert empty_view is None and empty_history == (), f"Expected no view or history, got {empty_view}, {empty_history}"

    # A reload shows the latest completed round with its recorded selection, even after a failed round.
    assert reloaded_first == picked and picked.selection == "2", f"A reload must show round 1 picked as 2, got {reloaded_first}"
    assert controller.latest_round() == second, f"A failed round must not replace round 2, got {controller.latest_round()}"

    # The webcam round records its frame age and the first session the setup time.
    assert saved.rounds[0].frame_age_seconds == 0.4, f"Expected frame age 0.4, got {saved.rounds[0].frame_age_seconds}"
    assert saved.session.generator_setup_seconds == 2.0, f"Expected setup 2.0, got {saved.session.generator_setup_seconds}"

    # Round 2 links to round 1, and the history lists all three rounds, including the failure.
    rows = [(row.number, row.status, row.prompt) for row in history]
    assert saved.rounds[1].iteration.parent_id == saved.rounds[0].iteration.id, "Round 2 must link to round 1"
    assert rows == [(1, "complete", "chair"), (2, "complete", "lamp"), (3, "failed", "vase")], f"Unexpected history {rows}"
    outcomes = [row.outcome for row in history]
    assert outcomes[:2] == ["selected 2", "not selected"], f"Unexpected outcomes {outcomes}"
    assert outcomes[2].startswith("failed during generation: "), f"Round 3 must fail in generation, got {outcomes[2]}"

    # A new session starts empty, keeps the loaded generator, and saves its first round in a new unlinked folder.
    controller.start_new_session()
    new_history, new_view = controller.list_history(), controller.latest_round()
    restarted = controller.run_round(sketch_file, "webcam", "stool", n_candidates=1)
    new_saved = load_session(controller.session.folder)
    assert new_history == () and new_view is None, f"A new session must start empty, got {new_history}, {new_view}"
    assert controller.session.generator is generator, "A new session must reuse the loaded generator"
    assert controller.session.folder != old_folder and restarted.number == 1, "A new session must number rounds from 1 anew"
    assert new_saved.rounds[0].iteration.parent_id is None, "The first round of a new session must not link to the old one"
    reused = new_saved.session.generator_setup_seconds
    assert reused == Unavailable(SETUP_REUSED_REASON), f"A new session must record the reused reason, got {reused}"


def test_app_guided_drawing_in_named_folder(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    Starting a drawing names the session folder, keeps its Initial prompt, and a round lands in the same folder.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), generator_setup_seconds=3.0)
    started = controller.start_drawing("participant1_car", initial_prompt="a car")
    preview = cv2.imdecode(np.frombuffer(controller.preview_guided_sketch(sheet_frame, 0), np.uint8), cv2.IMREAD_COLOR)
    controller.run_round(sheet_frame, "webcam", "a car", n_candidates=1)
    finished = controller.finish_drawing(sheet_frame, "webcam", rotation=0)
    folder = tmp_path / "runs" / "participant1_car"
    saved = load_session(folder)

    # The experiment's folder is its name and holds the drawing and the round, with the unrecorded setup time carried over.
    assert controller.session.folder == folder and saved.session.name == "participant1_car", f"Unexpected folder {folder}"
    assert len(saved.drawings) == 1 and len(saved.rounds) == 1 and saved.problems == (), f"Unexpected session {saved}"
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


def test_app_drawing_operations_need_an_open_drawing(controller: AppController, sheet_frame: np.ndarray) -> None:
    """
    Without an open drawing, finish is refused, a taken name keeps an open drawing, and a new session ends it.
    """
    with pytest.raises(SketchLoopError, match=NO_DRAWING_MESSAGE):
        controller.finish_drawing(sheet_frame, "webcam", rotation=0)

    # The page keeps its ordinary preview, there is no drawing to restore, and the default generator is the labeled fake.
    assert controller.preview_guided_sketch(sheet_frame, 0) is not None, "Without a drawing the plain sheet must show"
    assert controller.candidate_generator.identity.is_fake, "The default candidate generator is the labeled fake"
    assert controller.latest_drawing() is None, "No drawing to restore yet"

    # With a drawing open, a missing frame is refused before anything is read.
    controller.start_drawing("p1", initial_prompt="a car")
    with pytest.raises(InvalidSketchError):
        controller.reveal_in_lasso(None, "webcam", rotation=0, points=LOWER_LASSO, experiment="p1", drawing_number=1)
    assert controller.preview_guided_sketch(None, 0) is None, "No frame means no guided preview"

    # A name taken in another letter case is refused, and the session and its open drawing stay as they were.
    session = controller.session
    with pytest.raises(ExperimentNameTakenError):
        controller.start_drawing("P1", initial_prompt="a car")
    assert controller.session is session and controller.latest_drawing().is_open, "The current drawing must stay open"
    assert [path.name for path in controller.store.root.iterdir()] == ["p1"], "A refused name must create nothing"

    # Starting a new session ends the open drawing as new_session, without a final capture.
    drawing_file = controller.session.folder / "drawing-1" / "drawing.json"
    controller.start_new_session()
    data = json.loads(drawing_file.read_text(encoding="utf-8"))
    assert (data["end"], data["final_capture"]) == ("new_session", None), f"Unexpected end {data['end']}"
    assert controller.latest_drawing() is None, "The new session has no drawing yet"


class ManualClock:
    """
    Test clock for time.monotonic that moves only when the test advances it.
    """

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        """
        Return the current time.
        """
        return self.now


def test_app_records_interval_captures_when_due(tmp_path: Path, sheet_frame: np.ndarray,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Interval captures are saved as JPEG at most once per 0.8 of the interval, and none when unusable, refused, or busy.
    """
    clock = ManualClock()
    monkeypatch.setattr(time, "monotonic", clock)
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"))

    # Nothing is saved before a drawing starts, without a frame, or while another capture is saving.
    assert controller.record_drawing_capture(sheet_frame, "webcam", rotation=0) is None, "No drawing means no capture"
    controller.start_drawing("p1", initial_prompt="a car")
    assert controller.record_drawing_capture(None, "webcam", rotation=0) is None, "No frame means no capture"
    with controller._capture_lock:
        assert controller.record_drawing_capture(sheet_frame, "webcam", rotation=0) is None, "A busy call must save nothing"

    # An unsupported rotation or a frame age for an upload is refused before anything is saved.
    with pytest.raises(SketchLoopError, match="Rotation must be one of"):
        controller.record_drawing_capture(sheet_frame, "webcam", rotation=45)
    with pytest.raises(SketchLoopError, match="Only a streamed webcam frame has a frame age"):
        controller.record_drawing_capture(sheet_frame, "upload", rotation=0, frame_age_seconds=0.2)
    assert controller.latest_drawing().capture_count == 0, "A refused or busy capture must save nothing"

    # The first call saves capture 1, an immediate repeat is turned away, and one after 1.6 s saves capture 2.
    first = controller.record_drawing_capture(sheet_frame, "webcam", rotation=0, frame_age_seconds=0.2)
    clock.now += 1.5
    early = controller.record_drawing_capture(sheet_frame, "webcam", rotation=0)
    clock.now += 0.1
    second = controller.record_drawing_capture(sheet_frame, "webcam", rotation=0)
    assert (first.drawing, first.number, early, second.number) == (1, 1, None, 2), f"Unexpected captures {first}, {early}"
    assert first.follow is None and not first.canvas_failed, f"Expected a plain capture, got {first}"

    # The interval frames are JPEG on disk, and the saved drawing loads with every file matching.
    saved = load_session(controller.session.folder)
    raw_paths = [capture.raw.path for capture in saved.drawings[0].captures]
    assert all(path.endswith("-raw.jpg") for path in raw_paths), f"Unexpected raw formats {raw_paths}"
    assert saved.problems == (), f"Expected no problems, got {saved.problems}"


def make_study_controller(tmp_path: Path, prompt_suggester: StubPromptSuggester) -> AppController:
    """
    Create a controller with the fake backend, the fake candidate generator, and the given prompt suggester.
    """
    return AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), suggester=prompt_suggester)


def test_app_no_ai_drawing_refuses_ai_help(tmp_path: Path, sheet_frame: np.ndarray,
                                           prompt_suggester: StubPromptSuggester) -> None:
    """
    An unknown condition or a blank Initial prompt creates nothing, and a drawing without AI refuses prompt suggestions and
    records the typed guidance.
    """
    controller = make_study_controller(tmp_path, prompt_suggester)
    with pytest.raises(SketchLoopError, match="Study condition must be one of ai, no_ai"):
        controller.start_drawing("p1_car", "maybe", initial_prompt="a car")
    with pytest.raises(SketchLoopError, match=re.escape(NO_INITIAL_PROMPT_MESSAGE)):
        controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="  ")
    assert not controller.store.root.exists() and controller.latest_drawing() is None, "A refused start must create nothing"
    started = controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")

    # The view carries the condition and says the page offers no AI help, with a local start time.
    assert started.condition == StudyCondition.NO_AI and not started.suggestions_enabled, f"Unexpected view {started}"
    assert started.started_at.utcoffset() == datetime.now().astimezone().utcoffset(), f"Expected local time, got {started}"

    # A prompt suggestion is refused before the suggester runs.
    with pytest.raises(SketchLoopError, match="Suggestions are off in this drawing."):
        controller.request_prompt_suggestion(sheet_frame, 0, False)
    assert prompt_suggester.calls == 0, f"The suggester must not run, ran {prompt_suggester.calls} times"

    # Finishing records the typed final prompt, and the drawing holds the condition and no prompt suggestions.
    controller.finish_drawing(sheet_frame, "webcam", rotation=0, guidance_prompt="a fast car")
    drawing = load_session(controller.session.folder).drawings[0]
    assert drawing.study.condition == StudyCondition.NO_AI and drawing.suggester is None, f"Unexpected drawing {drawing.study}"
    assert drawing.prompt_suggestions == (), f"Expected no prompt suggestions, got {drawing.prompt_suggestions}"
    typed = PromptOrigin(kind=PromptOriginKind.TYPED, prompt_suggestion=None)
    final = (drawing.final_prompt, drawing.final_prompt_origin)
    assert final == ("a fast car", typed), f"Expected the typed final prompt, got {final}"


def test_app_ai_drawing_records_prompt_suggestions_and_origins(tmp_path: Path, sheet_frame: np.ndarray,
                                                               prompt_suggester: StubPromptSuggester) -> None:
    """
    Prompt suggestion presses are recorded with their runs and origins, and a failed run reaches the page as one line.
    """
    controller = make_study_controller(tmp_path, prompt_suggester)
    started = controller.start_drawing("p1_car", "ai", initial_prompt="a chair")
    first = controller.request_prompt_suggestion(sheet_frame, 0, False)
    second = controller.request_prompt_suggestion(sheet_frame, 0, False)
    controller.finish_drawing(sheet_frame, "webcam", rotation=0, guidance_prompt="a red chair",
                              prompt_suggestion_id=first.suggestion_id)
    saved = load_session(controller.session.folder)
    drawing = saved.drawings[0]

    # A page value for the condition is accepted, and the view offers AI help.
    assert started.condition == StudyCondition.AI and started.suggestions_enabled, f"Unexpected view {started}"

    # The first press ran the suggester and the second took the next entry, both recorded under the returned IDs.
    records = drawing.prompt_suggestions
    assert [record.id for record in records] == [first.suggestion_id, second.suggestion_id], f"Unexpected IDs {records}"
    assert (first.text, second.text) == prompt_suggester.prompts, f"Expected the prompts in order, got {first}, {second}"
    ran = [(record.ran_suggester, record.list_position, record.status) for record in records]
    assert ran == [(True, 0, "shown"), (False, 1, "shown")], f"Unexpected runs {ran}"
    assert records[0].suggester_seconds >= 0 and records[1].suggester_seconds is None, "Only a run is timed"
    assert prompt_suggester.calls == 1 and records[0].suggester.adapter == "tests.stub-prompts", "The stub ran once"

    # The final prompt was edited from the first suggestion.
    edited = PromptOrigin(kind=PromptOriginKind.EDITED, prompt_suggestion=first.suggestion_id)
    assert drawing.final_prompt_origin == edited, f"Expected an edited final prompt, got {drawing.final_prompt_origin}"
    assert saved.problems == (), f"Expected no problems, got {saved.problems}"

    # A new experiment forgets the cached list, so its first press runs the suggester again, which fails here.
    controller.start_drawing("p1_boat", StudyCondition.AI, initial_prompt="a boat")
    error = RuntimeError("MPS backend out of memory\nstack details")
    prompt_suggester.error = error
    message = "Prompt suggestion failed: MPS backend out of memory. Retry, or type a prompt."
    with pytest.raises(SketchLoopError, match=re.escape(message)):
        controller.request_prompt_suggestion(sheet_frame, 0, False)
    assert prompt_suggester.calls == 2, f"A new experiment must run the suggester again, ran {prompt_suggester.calls} times"

    # The drawing records a failed press with the error's class and first line only.
    records = load_session(controller.session.folder).drawings[0].prompt_suggestions
    failure = records[0].failure
    assert len(records) == 1 and records[0].status == PromptSuggestionStatus.FAILED, f"Expected one failed press, got {records}"
    assert failure.error == type(error).__name__ and "stack details" not in failure.message, f"Unexpected failure {failure}"
    assert records[0].ran_suggester and records[0].text is None, f"A failed run is timed and has no text, got {records[0]}"


def test_app_prompt_suggestion_outside_drawing_goes_to_the_next_round(tmp_path: Path, sketch_file: Path,
                                                                      prompt_suggester: StubPromptSuggester) -> None:
    """
    A prompt suggestion shown outside a drawing is held by the next round, and a stale ID is recorded as unavailable.
    """
    controller = make_study_controller(tmp_path, prompt_suggester)
    shown = controller.request_prompt_suggestion(sketch_file, 0, False)
    controller.run_round(sketch_file, "upload", shown.text, n_candidates=1, prompt_suggestion_id=shown.suggestion_id)
    controller.run_round(sketch_file, "upload", "a lamp", n_candidates=1, prompt_suggestion_id="from-a-stale-tab")
    rounds = load_session(controller.session.folder).rounds

    # The first round holds the suggestion and its prompt came from it, and the second round names the stale ID as unavailable.
    assert [item.id for item in rounds[0].prompt_suggestions] == [shown.suggestion_id], f"Got {rounds[0].prompt_suggestions}"
    suggested = PromptOrigin(kind=PromptOriginKind.SUGGESTED, prompt_suggestion=shown.suggestion_id)
    assert rounds[0].prompt_origin == suggested, f"Expected a suggested prompt, got {rounds[0].prompt_origin}"
    assert rounds[1].prompt_suggestions == () and rounds[1].prompt_origin == Unavailable(OUTSIDE_SESSION_REASON), "Bad round 2"


def test_app_describes_prompt_suggester_and_stand_ins(tmp_path: Path, sketch_file: Path) -> None:
    """
    Each prompt suggester and stand-in is named, and Florence-2 gives the next style on each press for the same drawing.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), suggester=TemplateSuggester())
    real = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"),
                         suggester=FlorenceSuggester(tmp_path, captioner=lambda payload: "a drawing of a chair"))

    # The templates say they use no model, and Florence-2 is named by its repository.
    description = controller.describe_prompt_suggester()
    assert description == "Prompt suggestions: fixed style templates, no model.", f"Unexpected description {description!r}"
    florence = real.describe_prompt_suggester()
    assert florence.startswith("Prompt suggestions: florence-community/Florence-2-base@"), f"Unexpected {florence!r}"

    # Both stand-ins are warned about, and the fake candidate generator is still one with Florence-2 prompts.
    warnings = controller.list_stand_in_warnings()
    assert len(warnings) == 2 and warnings[0] == FAKE_CANDIDATES_WARNING, f"Unexpected warnings {warnings}"
    assert "templates" in warnings[1], f"Expected a template warning, got {warnings}"
    real_warnings = real.list_stand_in_warnings()
    assert real_warnings == (FAKE_CANDIDATES_WARNING,), f"Expected only the fake candidate warning, got {real_warnings}"

    # The first press names the drawing in the first style, and the next press for the same drawing gives the next style.
    first = real.request_prompt_suggestion(sketch_file, 0, False).text
    second = real.request_prompt_suggestion(sketch_file, 0, False).text
    assert first == f"a chair, {STYLE_TEMPLATES[0].split(', ', 1)[1]}", f"Unexpected first suggestion {first!r}"
    assert second == f"a chair, {STYLE_TEMPLATES[1].split(', ', 1)[1]}", f"Expected the second style, got {second!r}"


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


def list_finish_drops(record: DrawingRecord) -> list[str]:
    """
    List the IDs of the candidates a drawing record says were dropped because the drawing ended.
    """
    return [event.candidate for event in record.candidate_events
            if event.kind == CandidateEventKind.DROPPED and event.reason == DropReason.FINISHED]


def test_app_lasso_prepares_then_reveals_and_refuses_stale_tabs(tmp_path: Path, sheet_frame: np.ndarray,
                                                                gated_candidate_generator: FakeCandidateGenerator,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A lasso before any usable candidate is prepared and revealed later, stale tabs and bad loops are refused, and close stops.
    """
    generator = gated_candidate_generator
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=generator)
    before_start = controller.generator_readiness
    controller.start_candidate_generator()
    ready = wait_until(lambda: controller.generator_readiness == GeneratorReadiness.READY)
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    with pytest.raises(SketchLoopError, match=re.escape("This drawing is no longer open. Reload the page.")):
        controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, experiment="p1_car", drawing_number=2)
    with pytest.raises(InvalidLassoError, match=re.escape(LASSO_MESSAGE)):
        controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=[[1, 1], [2, 2]], **shown)
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    assert generator.started.wait(10), "The Start batch must begin generating once the preview shows strokes"
    prepared = controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, **shown)
    preparing = controller.describe_candidates()
    generator.release.set()
    revealed = wait_for_outcome(controller, RevealOutcome.REVEALED)
    status = controller.describe_candidates()

    # The generator was starting until started, then ready with no problem.
    assert before_start == GeneratorReadiness.STARTING, f"Expected starting before the start, got {before_start}"
    assert ready and controller.generator_problem is None, f"Expected a ready generator, got {controller.generator_problem}"

    # The lasso found nothing while the first Start batch candidate was still generating, then that candidate was revealed.
    assert (prepared.outcome, prepared.lasso, prepared.reveal) == (RevealOutcome.PREPARING, 1, None), f"Got {prepared}"
    expected_status = (RunnerState.GENERATING, JobKind.BATCH, 1)
    assert (preparing.state, preparing.job_kind, preparing.latest_lasso) == expected_status, f"Unexpected status {preparing}"
    assert revealed == RevealOutcome.REVEALED and status.visible_reveals == 1, f"Expected a revealed piece, got {status}"

    # Once the batch's second candidate is pooled, another suggestion shows it, a third finds none, and a click away from the
    # pieces dismisses nothing.
    batch_done = wait_until(lambda: controller.describe_candidates().pool_count == 2)
    another = controller.reveal_another(sheet_frame, "webcam", rotation=0, lasso=1, **shown)
    none_left = controller.reveal_another(sheet_frame, "webcam", rotation=0, lasso=1, **shown)
    missed = controller.dismiss_at(sheet_frame, "webcam", rotation=0, x=500, y=5, **shown)
    outcomes = (batch_done, another.outcome, another.reveal, none_left.outcome, missed)
    assert outcomes == (True, RevealOutcome.REVEALED, 2, RevealOutcome.NONE, None), f"Unexpected outcomes {outcomes}"

    # A click on the newest piece dismisses it, and a finish whose save fails leaves the drawing open with its runner.
    reveal = controller.session.drawings[0].record.reveals[-1]
    rows, columns = np.nonzero(decode_grayscale((controller.session.folder / "drawing-1" / reveal.mask.path).read_bytes()))
    dismissed = controller.dismiss_at(sheet_frame, "webcam", rotation=0, x=int(columns[0]), y=int(rows[0]), **shown)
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
        controller.finish_drawing(sheet_frame, "webcam", rotation=0, guidance_prompt="")
    still_open = (controller.session.drawings[0].is_open, controller.describe_candidates().state is not None)
    assert dismissed == 2 and still_open == (True, True), f"Expected the drawing and its runner kept, got {still_open}"

    # Finishing again stops the runner and saves every file it names, with the pool dropped as finished.
    controller.finish_drawing(sheet_frame, "webcam", rotation=0, guidance_prompt="")
    saved = load_session(controller.session.folder)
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
    unstartable.start_candidate_generator()
    unstartable.start_candidate_generator()
    failed = wait_until(lambda: unstartable.generator_readiness == GeneratorReadiness.FAILED)

    # The failed start is one line naming the cause and the next step, and a second request starts nothing.
    expected = "The candidate generator could not start: CandidateGenerationError: No model weights. Run scripts/download_models.py. Finish this drawing and restart SketchLoop."  # noqa: E501
    assert failed and unstartable.generator_problem == expected, f"Unexpected problem {unstartable.generator_problem}"
    assert broken.starts == 1, f"The generator must start once, got {broken.starts} starts"

    # Two Start batch candidates succeed and fill the first lasso, and the next failure, for the second lasso, stops the runner.
    generator = StoppingCandidateGenerator(successes=2)
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=generator,
                               pool_policy=PoolPolicy(max_consecutive_failures=1))
    controller.start_drawing("p1_car", StudyCondition.AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    controller.preview_guided_sketch(sheet_frame, rotation=0)
    pooled = wait_until(lambda: controller.describe_candidates().pool_count == 2)
    controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, **shown)
    first = wait_for_outcome(controller, RevealOutcome.REVEALED)
    controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=CORNER_LASSO, **shown)
    stopped = wait_for_outcome(controller, RevealOutcome.UNAVAILABLE)
    status = controller.describe_candidates()
    pool = controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, **shown)
    empty = controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=CORNER_LASSO, **shown)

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
    drops = list_finish_drops(load_session(controller.session.folder).drawings[0])
    assert len(drops) == pool_count > 0, f"Expected {pool_count} drops saved at close, got {len(drops)}"


def test_app_no_ai_drawing_keeps_the_prompt_and_refuses_reveals(tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    A drawing without AI starts no runner, saves Guidance edits, and refuses every reveal call.
    """
    controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), candidate_generator=FakeCandidateGenerator())
    controller.start_drawing("p1_car", StudyCondition.NO_AI, initial_prompt="a car")
    shown = {"experiment": "p1_car", "drawing_number": 1}
    controller.save_guidance_prompt("red wheels", **shown)
    restored = controller.latest_drawing()
    status = controller.describe_candidates()

    # No runner runs, so the status is empty.
    empty = (status.state, status.pool_count, status.latest_lasso, status.latest_outcome, status.visible_reveals)
    assert empty == (None, 0, None, None, 0), f"A no-AI drawing must have no candidate status, got {status}"

    # Each reveal call is refused before anything is captured.
    calls = [lambda: controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, **shown),
             lambda: controller.reveal_another(sheet_frame, "webcam", rotation=0, lasso=1, **shown),
             lambda: controller.dismiss_at(sheet_frame, "webcam", rotation=0, x=10, y=10, **shown)]
    for call in calls:
        with pytest.raises(SketchLoopError, match="Suggestions are off in this drawing."):
            call()

    # A reload restores both prompts, and the finished drawing holds both Guidance versions, the final guidance, no captures
    # from the refused calls, and no candidate records.
    controller.finish_drawing(None, "webcam", rotation=0, guidance_prompt="red wheels")
    drawing = load_session(controller.session.folder).drawings[0]
    assert (restored.initial_prompt, restored.guidance_prompt) == ("a car", "red wheels"), f"Unexpected view {restored}"
    texts = [version.text for version in drawing.prompt_versions]
    prompts = (drawing.initial_prompt, drawing.final_prompt)
    assert texts == ["", "red wheels"] and prompts == ("a car", "red wheels"), f"Unexpected versions {texts} or {prompts}"
    assert drawing.captures == (), f"Expected no captures, got {drawing.captures}"
    assert (drawing.candidate_method, drawing.lassos, drawing.candidate_events) == (None, (), ()), "No candidate records"

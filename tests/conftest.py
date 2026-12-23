"""
Shared pytest fixtures and test doubles for evaluators, generators, pipelines, clocks, guided drawing frames, and legacy drawings.
"""

import cv2
import hashlib
import json
import numpy as np
import os
import pytest
import threading
import time

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

from sketchloop.app import AppController
from sketchloop.backends.diffusers import PipelineRunner
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates import CandidateRequest, GeneratedCandidate, encode_png
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import JobKind, PooledCandidate
from sketchloop.candidates.reveal import RevealParams, decode_candidate, trace_candidate
from sketchloop.candidates.runner import CandidateRunner
from sketchloop.capture import CapturedSketch, encode_frame
from sketchloop.domain import (BackendIdentity, Candidate, ColorMode, ExecutionKind, GenerationRequest, ImageRef,
                               SketchSource, Unavailable)
from sketchloop.drawing import GuidedDrawing
from sketchloop.evaluation import Evaluator
from sketchloop.experiments import (SESSION_FILE, DrawingEnd, DrawingStudy, FolderStore, PromptSuggestionRecord,
                                    PromptSuggestionStatus, SavedSession, StudyCondition, load_session)
from sketchloop.generation import GenerationOutput
from sketchloop.preprocessing import decode_grayscale, extract_canvas_strokes, make_paper_canvas
from sketchloop.session import SketchSession


# A finished AI study drawing saved by the removed stroke suggester: Initial and Guidance prompts, a prompt suggestion, a
# shown suggestion whose first part was drawn, and a final prompt edited from the prompt suggestion.
LEGACY_DRAWING: Final = Path(__file__).parent / "fixtures" / "legacy-drawing.json"
# The fake candidate generator draws the strokes at a scale from 0.8 to 1.0, which the fit undoes at 1.0 to 1.25, so tests
# search only the 7 steps of the default 33-scale grid around that range, which give the same fits several times faster.
DEFAULT_FIT_SCALES: Final = np.geomspace(RevealParams().min_scale, RevealParams().max_scale, RevealParams().scale_count)
FAKE_FIT_PARAMS: Final = RevealParams(min_scale=float(DEFAULT_FIT_SCALES[17]), max_scale=float(DEFAULT_FIT_SCALES[23]),
                                      scale_count=7)


@pytest.fixture(autouse=True)
def stop_candidate_workers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    Stop and join each test's candidate workers before native libraries shut down.
    """
    runners: list[CandidateRunner] = []
    start_thread = CandidateRunner.start_thread

    def track_runner(runner: CandidateRunner) -> None:
        """
        Track a runner before starting its real background thread.
        """
        runners.append(runner)
        start_thread(runner)

    # Track real workers even when a test constructs its controller directly or fails before closing it.
    monkeypatch.setattr(CandidateRunner, "start_thread", track_runner)
    yield

    # Keep thread handles before closing runners, since close signals a stop without waiting for native work to finish.
    workers = [thread for thread in threading.enumerate() if thread.name == "candidate-runner"]
    for runner in runners:
        runner.close()

    # An unfinished worker must fail teardown rather than crash Python after pytest reports success.
    for worker in workers:
        worker.join(timeout=10)
        assert not worker.is_alive(), f"Candidate worker {worker.name} did not stop after test cleanup"


class RecordingRunner(PipelineRunner):
    """
    Test-only stand-in for the Diffusers pipeline that records each call and returns a flat gray image.
    """

    def __init__(self) -> None:
        """
        Start with no recorded calls.
        """
        self.calls: list[dict[str, Any]] = []

    def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
        """
        Record the seed and pipeline arguments and return a gray RGB image of the requested size.
        """
        self.calls.append({"seed": seed, **pipeline_kwargs})
        return np.full((pipeline_kwargs["height"], pipeline_kwargs["width"], 3), 0.5, dtype=np.float32)


class ConstantEvaluator(Evaluator):
    """
    Evaluator that gives every candidate a score of 0.5.
    """

    def evaluate(self, candidates: Sequence[Candidate], payloads: Mapping[str, bytes],
                 request: GenerationRequest) -> Mapping[str, float]:
        """
        Score every candidate 0.5.
        """
        return {candidate.id: 0.5 for candidate in candidates}

    def describe_scores(self) -> Mapping[str, str]:
        """
        Say that the score is a fixed test value.
        """
        return {"score": "0.5 for every candidate, a test value"}


class FirstLoadGenerator(FakeGenerator):
    """
    Test-only fake generator that reports a 5 s model load on its first call only, like a lazily loading backend.
    """

    def __init__(self) -> None:
        """
        Start with no model loaded.
        """
        super().__init__()
        self.loaded = False

    def generate(self, request: GenerationRequest, sketch_payload: bytes) -> GenerationOutput:
        """
        Generate fake candidates, reporting a load only on the first call.
        """
        output = super().generate(request, sketch_payload)
        load_seconds = None if self.loaded else 5.0
        self.loaded = True
        return replace(output, load_seconds=load_seconds)


class GatedCandidateGenerator(FakeCandidateGenerator):
    """
    Test-only fake candidate generator that waits inside generate until released, as a real model takes seconds.
    """

    def __init__(self) -> None:
        """
        Set up the start and release events and the closed flag.
        """
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Signal that generation started, wait for the release, then generate as the fake does.
        """
        self.started.set()
        self.release.wait(10)
        return super().generate(request, strokes_payload)

    def close(self) -> None:
        """
        Note that the generator was closed.
        """
        self.closed = True


def read_refusal(call: Callable[[], object], error_type: type[Exception]) -> str:
    """
    Call and return the text of the error_type error it raised, or "accepted" when it raised none.
    """
    try:
        call()
    except error_type as error:
        return str(error)

    return "accepted"


@pytest.fixture(name="read_refusal")
def provide_refusal_reader() -> Callable[[Callable[[], object], type[Exception]], str]:
    """
    Provide a function that names the refusal a call raised, so one test can check many refused cases with clear messages.
    """
    return read_refusal


def draw_sheet_frame() -> np.ndarray:
    """
    Draw a synthetic 640x480 webcam frame of a light landscape sheet on a dark table, with one rectangle drawn on it.
    """
    frame = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(frame, (60, 50), (580, 430), (215, 215, 215), -1)
    cv2.rectangle(frame, (220, 150), (400, 290), (30, 30, 30), 4)
    return frame


def capture_frame(frame: np.ndarray) -> CapturedSketch:
    """
    Encode a frame as the PNG raw sketch the browser controller would capture, with a fixed 0.01 s capture time.
    """
    image, payload = encode_frame(frame)
    return CapturedSketch(image=image, payload=payload, capture_seconds=0.01)


def load_saved(session: SketchSession) -> SavedSession:
    """
    Load what a session saved, since the tests' sessions always save to a folder.
    """
    assert session.folder is not None, "The session must be saved in a folder"
    return load_session(session.folder)


class CountingClock:
    """
    Test clock for time.perf_counter that moves forward by a fixed step on every read, plus any explicit advance.
    """

    def __init__(self, step_seconds: float) -> None:
        """
        Start at zero with no reads, moving by the given step on each read.
        """
        self.step_seconds = step_seconds
        self.now = 0.0
        self.reads = 0

    def __call__(self) -> float:
        """
        Advance by one step and return the new time.
        """
        self.reads += 1
        self.now += self.step_seconds
        return self.now

    def advance(self, seconds: float) -> None:
        """
        Move the clock forward without a read, standing in for time that passes between reads.
        """
        self.now += seconds


@pytest.fixture
def controller(tmp_path: Path) -> AppController:
    """
    Provide a controller with the deterministic fake backend and a runs folder under tmp_path.
    """
    return AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), reveal_params=FAKE_FIT_PARAMS)


@pytest.fixture(name="recording_runner")
def provide_recording_runner() -> type[RecordingRunner]:
    """
    Provide the recording pipeline stand-in class, so a test can make one runner per generator.
    """
    return RecordingRunner


@pytest.fixture
def small_sketch() -> tuple[ImageRef, bytes]:
    """
    Provide a 64 x 48 white PNG sketch with one black square, as its reference and bytes.
    """
    pixels = np.full((48, 64), 255, dtype=np.uint8)
    pixels[10:20, 10:20] = 0
    payload = cv2.imencode(".png", pixels)[1].tobytes()
    sketch = ImageRef(path="sketch.png", width=64, height=48, mode=ColorMode.L, media_type="image/png",
                      sha256=hashlib.sha256(payload).hexdigest())
    return sketch, payload


@pytest.fixture
def counting_clock(monkeypatch: pytest.MonkeyPatch) -> CountingClock:
    """
    Replace time.perf_counter with a clock that advances 7 s per read, longer than FirstLoadGenerator's 5 s load.
    """
    clock = CountingClock(step_seconds=7.0)
    monkeypatch.setattr(time, "perf_counter", clock)
    return clock


@pytest.fixture
def gated_candidate_generator() -> GatedCandidateGenerator:
    """
    Provide a fake candidate generator that waits in generate until the test sets its release event.
    """
    return GatedCandidateGenerator()


@pytest.fixture
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Run the test from its empty tmp_path, so relative paths such as runs/ never reach the repository.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def constant_evaluator() -> Evaluator:
    """
    Provide an evaluator that scores every candidate 0.5, recorded under the class name ConstantEvaluator.
    """
    return ConstantEvaluator()


@pytest.fixture
def first_load_generator() -> FirstLoadGenerator:
    """
    Provide a fake generator that reports a 5 s model load on its first call only.
    """
    return FirstLoadGenerator()


@pytest.fixture
def sheet_frame() -> np.ndarray:
    """
    Provide a synthetic webcam frame of a sheet on a table with one rectangle drawn on it.
    """
    return draw_sheet_frame()


@pytest.fixture
def sheet_capture(sheet_frame: np.ndarray) -> CapturedSketch:
    """
    Provide the sheet frame with a rectangle as a captured PNG raw sketch.
    """
    return capture_frame(sheet_frame)


@pytest.fixture
def blank_capture() -> CapturedSketch:
    """
    Provide an evenly white frame, whose paper canvas has no strokes, as a captured PNG raw sketch.
    """
    return capture_frame(np.full((480, 640, 3), 255, dtype=np.uint8))



def draw_part_on_sheet(frame: np.ndarray, part_mask: bytes) -> np.ndarray:
    """
    Draw a suggested part's mask in dark pencil on the sheet frame, mapping canvas pixels onto the sheet's corners.
    """
    mask = decode_grayscale(part_mask)
    drawn = frame.copy()
    on_sheet = cv2.resize(mask, (521, 381), interpolation=cv2.INTER_NEAREST) > 0
    drawn[50:431, 60:581][on_sheet] = 30
    return drawn


@pytest.fixture(name="draw_part_on_sheet")
def provide_part_drawer() -> Callable[[np.ndarray, bytes], np.ndarray]:
    """
    Provide a function that draws a suggested part's mask on the sheet frame, as a person following it would.
    """
    return draw_part_on_sheet


def build_fake_pool(captured: CapturedSketch, seeds: Sequence[int]) -> list[PooledCandidate]:
    """
    Generate a fake candidate from the capture's strokes for each seed, oldest first, as the runner pools them.
    """
    strokes = extract_canvas_strokes(make_paper_canvas(captured.payload, 0, 512, 360).payload)
    results = [FakeCandidateGenerator().generate(CandidateRequest(strokes=strokes.image, prompt="a car", seed=seed),
                                                 strokes.payload) for seed in seeds]
    return [PooledCandidate(id=f"seed-{result.seed}", job=JobKind.BATCH, prompt_version=1, prompt="a car", seed=result.seed,
                            source_seconds=0.0, after_capture=None, generated_seconds=0.1, result=result,
                            candidate_gray=decode_candidate(result), fit=None) for result in results]


def make_layout_candidate(candidate: PooledCandidate, draw: Callable[[np.ndarray], np.ndarray]) -> PooledCandidate:
    """
    Stand in for an image drawn over the sketch, whose picture the function makes from the sketch, traced as the runner does.
    """
    width, height = 512, 360
    sketch = decode_grayscale(candidate.result.payloads[candidate.result.model_input.path])
    output, payload = encode_png(draw(sketch.copy()), candidate.result.output.path)
    payloads = dict(candidate.result.payloads) | {output.path: payload}
    result = replace(candidate.result, output=output, payloads=payloads, canvas_box=(0, 0, width, height), preserves_layout=True)
    return replace(candidate, result=result, outlines=trace_candidate(result))


def draw_wheel(picture: np.ndarray) -> np.ndarray:
    """
    Add a dark wheel below the sketch's rectangle, inside the lower lasso but off its middle.
    """
    return cv2.circle(picture, (230, 290), 32, 30, -1)


@pytest.fixture(name="make_pool")
def provide_pool_maker() -> Callable[[CapturedSketch, Sequence[int]], list[PooledCandidate]]:
    """
    Provide a function that pools one fake candidate per seed from a capture's strokes on the 512x360 canvas.
    """
    return build_fake_pool


def encode_placeholder(image: Mapping[str, Any]) -> bytes:
    """
    Encode a white image of the recorded size, mode, and format.
    """
    # A white image of the recorded size, mode, and format, since loading checks only that the bytes match the checksum.
    channels = {"L": (), "RGB": (3,), "RGBA": (4,)}[image["mode"]]
    pixels = np.full((image["height"], image["width"], *channels), 255, dtype=np.uint8)
    return cv2.imencode(".jpg" if image["media_type"] == "image/jpeg" else ".png", pixels)[1].tobytes()


def write_placeholder_images(data: object, folder: Path) -> None:
    """
    Write a placeholder for every image reference in the record and point its checksum at those bytes.
    """
    # Write a placeholder for every image reference in the record, and point its checksum at those bytes.
    if isinstance(data, list):
        for item in data:
            write_placeholder_images(item, folder)
    elif isinstance(data, dict):
        if "sha256" in data and "media_type" in data:
            payload = encode_placeholder(data)
            (folder / data["path"]).parent.mkdir(parents=True, exist_ok=True)
            (folder / data["path"]).write_bytes(payload)
            data["sha256"] = hashlib.sha256(payload).hexdigest()
        for value in data.values():
            write_placeholder_images(value, folder)


def reopen_legacy_drawing(data: dict[str, Any]) -> None:
    """
    Undo the legacy drawing's finish, dropping its final capture and reopening the windows the finish ended.
    """
    # Undo the finish: drop the final capture, the end, and the final prompt, and reopen the windows the finish ended.
    data["captures"] = [capture for capture in data["captures"] if capture["number"] != data["final_capture"]]
    data.update(ended_at=None, end=None, final_capture=None, final_prompt=None, final_prompt_origin=None)
    for suggestion in data["suggestions"]:
        if suggestion["window"] is not None and suggestion["window"]["end"] == "finished":
            suggestion.update(window=None, decision=None)


def write_legacy_drawing(session_folder: Path, number: int = 1, *, finished: bool = True) -> dict[str, Any]:
    """
    Write the legacy drawing, finished or open, into a saved session's folder with placeholder images, and return its JSON.
    """
    data = json.loads(LEGACY_DRAWING.read_text(encoding="utf-8"))
    data["drawing"] = number
    if not finished:
        reopen_legacy_drawing(data)

    # Write the images first, so drawing.json holds their checksums.
    folder = session_folder / f"drawing-{number}"
    write_placeholder_images(data, folder)
    (folder / "drawing.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


@pytest.fixture(name="write_legacy_drawing")
def provide_legacy_drawing_writer() -> Callable[..., dict[str, Any]]:
    """
    Provide a function that writes the legacy drawing with stroke suggestions into a saved session's folder.
    """
    return write_legacy_drawing


def save_legacy_session(runs_dir: Path, name: str, *, finished: bool = True) -> Path:
    """
    Save a named session whose only drawing is the legacy one, finished or open, and return its folder.
    """
    # A named session whose only drawing is the legacy one, finished or still open.
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir), name=name)
    session.ensure_session_record()
    assert session.folder is not None, "The session must be saved in a folder"
    write_legacy_drawing(session.folder, finished=finished)
    return session.folder


def build_prompt_suggestion(text: str, suggestion_id: str = "prompt-1", *, number: int = 1) -> PromptSuggestionRecord:
    """
    Build a shown template prompt suggestion that was pressed and shown just before now.
    """
    # A shown template suggestion, pressed two seconds ago and shown one second ago, so a press made now comes after it.
    now = datetime.now(timezone.utc)
    suggester = BackendIdentity(adapter="sketchloop.prompt-templates", adapter_version="1", execution=ExecutionKind.IN_PROCESS,
                                model_id=Unavailable("fixed style templates, no model"))
    return PromptSuggestionRecord(number=number, id=suggestion_id, status=PromptSuggestionStatus.SHOWN,
                                  requested_at=now - timedelta(seconds=2), shown_at=now - timedelta(seconds=1),
                                  suggester=suggester, text=text, list_position=0, ran_suggester=True,
                                  suggester_seconds=0.01, after_capture=None, failure=None)


@pytest.fixture(name="make_prompt_suggestion")
def provide_prompt_suggestion_maker() -> Callable[..., PromptSuggestionRecord]:
    """
    Provide the builder of shown template prompt suggestions.
    """
    return build_prompt_suggestion


def refuse_canvas(*_: object, **__: object) -> None:
    """
    Stand in for a canvas maker that finds no sheet in the frame.
    """
    # Stand in for a final frame whose sheet cannot be found.
    raise ValueError("no sheet found")


def start_study_drawing(runs_dir: Path, name: str | None,
                        condition: StudyCondition | None) -> tuple[SketchSession, GuidedDrawing]:
    """
    Start a named or time-named session holding one open drawing, with fake candidates except without AI.
    """
    # A named or time-named session holding one open drawing, with fake candidates only in the AI condition.
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir), name=name)
    study = DrawingStudy(condition=condition) if condition is not None else None
    generator = FakeCandidateGenerator() if condition != StudyCondition.NO_AI else None
    drawing = session.start_drawing(generator, canvas_width=512, canvas_height=360, save_interval_seconds=2.0, study=study)
    return session, drawing


def build_study_runs(runs_dir: Path, capture: CapturedSketch) -> Path:
    """
    Build a runs folder with exportable study drawings and one session or folder per reason a drawing is skipped.
    """
    # Two exportable drawings, the legacy one with AI and one without, then one per missing reason, p3 legacy and open.
    save_legacy_session(runs_dir, "p1_car")
    start_study_drawing(runs_dir, "p2_car", StudyCondition.NO_AI)[1].finish(capture, source=SketchSource.UPLOAD, prompt="")
    save_legacy_session(runs_dir, "p3_car", finished=False)
    start_study_drawing(runs_dir, "p4_car", StudyCondition.NO_AI)[1].finish(None, prompt="a car")
    start_study_drawing(runs_dir, "p5_old", None)[1].finish(capture, source=SketchSource.UPLOAD, prompt="a car")
    start_study_drawing(runs_dir, "p6_car", StudyCondition.NO_AI)[1].finish(None, end=DrawingEnd.NEW_SESSION)

    # The final frame of p7 cannot become a canvas, and the final canvas of p8 changes after the drawing ends.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sketchloop.drawing.make_paper_canvas", refuse_canvas)
        start_study_drawing(runs_dir, "p7_car", StudyCondition.NO_AI)[1].finish(capture, source=SketchSource.UPLOAD, prompt="")
    session, changed = start_study_drawing(runs_dir, "p8_car", StudyCondition.AI)
    changed.finish(capture, source=SketchSource.UPLOAD, prompt="")
    (session.folder / "drawing-1" / changed.record.captures[-1].canvas.path).write_bytes(b"changed")

    # A broken session, a time-named session, and a folder that is not a session.
    (runs_dir / "p9_broken").mkdir()
    (runs_dir / "p9_broken" / SESSION_FILE).write_text("{", encoding="utf-8")
    start_study_drawing(runs_dir, None, StudyCondition.AI)[1].finish(capture, source=SketchSource.UPLOAD, prompt="")
    (runs_dir / "notes").mkdir()
    return runs_dir


@pytest.fixture
def study_runs(tmp_path: Path, sheet_capture: CapturedSketch) -> Path:
    """
    Provide a runs folder holding saved study drawings.
    """
    return build_study_runs(tmp_path / "runs", sheet_capture)


FAILED_REPORTS: list[pytest.TestReport] = []  # Failed test reports, kept to annotate them on GitHub Actions


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Add --quick, which keeps only the sanity tests and every test in the named files.
    """
    parser.addoption("--quick", default=None, help="run only the sanity tests and every test in these comma-separated files")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """
    Deselect every test that is neither marked sanity nor in a file --quick names.
    """
    quick = config.getoption("--quick")
    if quick is None:
        return

    files = {(config.rootpath / name).resolve() for name in quick.split(",") if name}
    kept = [item for item in items if item.get_closest_marker("sanity") or item.path.resolve() in files]
    config.hook.pytest_deselected(items=[item for item in items if item not in kept])
    items[:] = kept


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """
    Keep each failed test report on GitHub Actions, whose annotations show without a sign-in.
    """
    if report.failed and os.environ.get("GITHUB_ACTIONS") == "true":
        FAILED_REPORTS.append(report)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """
    Print a GitHub Actions error annotation for each failed test, naming the test, its line, and the failure.
    """
    for report in FAILED_REPORTS:
        path, line, _ = report.location
        crash = getattr(report.longrepr, "reprcrash", None)
        message = crash.message if crash is not None else str(report.longrepr).strip().splitlines()[-1]
        message = f"{report.when}: {message}"[:1000].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        title = report.nodeid.replace("%", "%25").replace(":", "%3A").replace(",", "%2C")
        terminalreporter.write_line(f"::error file={path},line={(line or 0) + 1},title={title}::{message}")

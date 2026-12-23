"""
Tests that saved sessions load back unchanged and that damaged records are refused.
"""

import json
import pytest

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from repository_paths import EXAMPLE_SKETCH
from sketchloop.backends.fake import FakeGenerator
from sketchloop.capture import load_sketch_file
from sketchloop.domain import (Candidate, GenerationRequest, Guidance, SketchSource, Unavailable, UnsupportedConfigurationError,
                               record_no_selection, select_candidates)
from sketchloop.evaluation import EvaluationError, Evaluator
from sketchloop.experiments import (MISSING_FRAME_AGE_REASON, MISSING_HARDWARE_REASON, MISSING_SETUP_REASON,
                                    MISSING_TOTAL_REASON, ORIGIN_NOT_RECORDED, BenchmarkPlan, ExperimentRecordError, FolderStore,
                                    PromptOrigin, PromptSuggestionRecord, drawing_from_dict)
from sketchloop.session import SketchSession
from tests.conftest import load_saved


# Run every test from its empty tmp_path, so relative paths such as runs/ never reach the repository.
pytestmark = pytest.mark.usefixtures("isolated_cwd")


PromptMaker = Callable[..., PromptSuggestionRecord]  # Builds a shown prompt suggestion from its text and ID
LegacyWriter = Callable[..., dict[str, Any]]  # Writes the legacy drawing with stroke suggestions into a session folder


def run_two_rounds(runs_dir: Path) -> SketchSession:
    """
    Run two fake rounds, a file round picking candidate 1 and a raw camera round picking none.
    """
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir))
    chair = Guidance(prompt="chair")
    round1 = session.run_round(raw_sketch, raw_payload, chair, source=SketchSource.FILE, n_candidates=2, seed=7)
    session.record_selection(select_candidates(round1.iteration, [round1.iteration.result.candidates[0].id]))
    lamp = Guidance(prompt="lamp", controls={"steps": 8})
    round2 = session.run_round(raw_sketch, raw_payload, lamp, source=SketchSource.CAMERA, use_raw=True)
    session.record_selection(record_no_selection(round2.iteration))
    return session


@pytest.mark.sanity
def test_records_round_trip(tmp_path: Path) -> None:
    """
    Two rounds and a failed third save their files and load back with equal iterations, steps, selections, sources, and checksums.
    """
    session = run_two_rounds(tmp_path)
    round1_folder = session.folder / "round-1"
    round1_files = sorted(path.relative_to(round1_folder).as_posix() for path in round1_folder.rglob("*.*"))
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    with pytest.raises(UnsupportedConfigurationError):
        session.run_round(raw_sketch, raw_payload, Guidance(prompt="vase"), source=SketchSource.WEBCAM, n_candidates=99)
    (session.folder / "round-1" / "round.json.tmp").write_text("{", encoding="utf-8")

    saved = load_saved(session)
    round1, round2, round3 = saved.rounds
    outcomes = session.rounds

    # Round 1 holds its sketches, candidates, and record, and the raw round 2 writes no processed sketch.
    expected_files = ["candidates/candidate-1.png", "candidates/candidate-2.png", "round.json", "sketch-raw.jpg", "sketch.png"]
    assert round1_files == expected_files, f"Round 1 must hold the sketches, candidates, and record, got {round1_files}"
    assert not (session.folder / "round-2" / "sketch.png").exists(), "A raw round must skip preprocessing"

    # The saved records reload into the same iterations, preprocessing steps, and round-to-round lineage.
    iterations_equal = [round1.iteration, round2.iteration] == [outcome.iteration for outcome in outcomes]
    assert iterations_equal, "Loaded requests, results, and effective settings must equal the session's"
    assert round1.steps == outcomes[0].steps and round2.steps == (), "Preprocessing steps must load unchanged"
    assert round2.iteration.parent_id == round1.iteration.id, "Round 2 must link to round 1"

    # Selections, stage timings, the failed round, and every file checksum survive the save and load.
    selections = [round1.selection, round2.selection]
    assert selections == [session.selections[outcome.iteration.id] for outcome in outcomes], f"Selections changed: {selections}"
    assert set(round1.timings_seconds) == {"preprocessing", "generation", "evaluation", "saving"}, "Round 1 must time every stage"
    assert round3.status == "failed" and round3.failure.stage == "generation", f"Round 3 must fail in generation: {round3}"
    assert saved.problems == () and saved.checked_files == 8, f"All files must match: {saved.problems}"

    # Each round's sketch source, including the failed round's, loads back unchanged.
    sources = [record.source for record in saved.rounds]
    assert sources == ["file", "camera", "webcam"], f"Sources changed on reload: {sources}"

    # Package versions are recorded as real versions or as unavailable with a reason, never invented.
    versions = list(saved.session.environment.packages.values())
    assert all(isinstance(value, str | Unavailable) for value in versions), f"Unexpected versions {versions}"


class BrokenEvaluator(Evaluator):
    """
    An evaluator whose chosen step raises until it is repaired.
    """

    def __init__(self, broken_step: str) -> None:
        """
        Break the named step: load, evaluate, or describe_scores.
        """
        self.broken_step: str | None = broken_step

    def _check(self, step: str) -> None:
        """
        Raise when the step is the broken one.
        """
        if step == self.broken_step:
            raise EvaluationError(f"synthetic {step} failure")

    def load(self) -> None:
        """
        Load nothing, unless loading is broken.
        """
        self._check("load")

    def evaluate(self, candidates: Sequence[Candidate], payloads: Mapping[str, bytes],
                 request: GenerationRequest) -> dict[str, float]:
        """
        Score every candidate 0.5, unless scoring is broken.
        """
        self._check("evaluate")
        return {candidate.id: 0.5 for candidate in candidates}

    def describe_scores(self) -> Mapping[str, str]:
        """
        Describe the scores, unless describing them is broken.
        """
        self._check("describe_scores")
        return {"meaning": "synthetic"}


@pytest.mark.sanity
@pytest.mark.parametrize("broken_step", ["load", "evaluate", "describe_scores"])
def test_round_failing_in_evaluation_keeps_its_images_and_lineage(tmp_path: Path, broken_step: str) -> None:
    """
    A round whose evaluator fails after generating keeps its images, settings, and seeds, and the next round still loads.
    """
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    evaluator = BrokenEvaluator(broken_step)
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path), evaluator)
    with pytest.raises(EvaluationError):
        session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.FILE, n_candidates=2, seed=7)
    evaluator.broken_step = None
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="lamp"), source=SketchSource.FILE, seed=3)
    saved = load_saved(session)
    failed, complete = saved.rounds

    # The failed round names the evaluation stage and keeps the iteration it generated, with its seeds and settings.
    assert failed.status == "failed" and failed.failure.stage == "evaluation", f"Expected an evaluation failure, got {failed}"
    assert failed.iteration == session.records[0].iteration, "The kept iteration must load unchanged"
    seeds = [candidate.seed for candidate in failed.iteration.result.candidates]
    assert seeds == [7, 8] and failed.iteration.result.effective.prompt == "chair", f"Unexpected kept result {failed.iteration}"
    assert failed.scores == {} and failed.evaluator is None, f"A failed evaluation keeps no scores, got {failed.scores}"

    # Both rounds' files match their checksums, including the failed round's candidates.
    candidates = sorted(path.name for path in (session.folder / "round-1" / "candidates").iterdir())
    assert candidates == ["candidate-1.png", "candidate-2.png"], f"Expected the failed round's candidates, got {candidates}"
    assert saved.problems == () and saved.checked_files == 7, f"All files must match: {saved.problems}"

    # The next round completes and links to no earlier round, since the failed round is no parent.
    assert complete.status == "complete" and complete.iteration.parent_id is None, f"Unexpected lineage {complete.iteration}"


@pytest.mark.sanity
def test_damaged_candidates_listed(tmp_path: Path) -> None:
    """
    A changed and a deleted candidate file are each listed as one problem instead of failing the load.
    """
    session = run_two_rounds(tmp_path)
    candidates = session.folder / "round-1" / "candidates"
    payload = bytearray((candidates / "candidate-1.png").read_bytes())
    payload[-1] ^= 1
    (candidates / "candidate-1.png").write_bytes(payload)
    (candidates / "candidate-2.png").unlink()

    # Each damaged file is one problem naming the file, while the session still loads.
    problems = load_saved(session).problems
    expected = ("round-1/candidates/candidate-1.png does not match its recorded checksum.",
                "round-1/candidates/candidate-2.png is missing.")
    assert problems == expected, f"Expected one problem per damaged file, got {problems}"


GENERATION_FAILURE: Final = {"stage": "generation", "error": "E", "message": "m"}  # A failure before any image was made


@pytest.mark.parametrize(("file_name", "edit", "message"), [
    ("round-1/round.json", lambda data: data["input"]["raw_sketch"].update(path="../x.png"), "outside its folder"),
    ("session.json", lambda data: data.update(schema_version=2), "schema version 2"),
    ("round-2/round.json", lambda data: data.update(parent_id="0" * 32), "does not link to round-1"),
    ("round-1/round.json", lambda data: data["evaluation"].update(scores={"x": float("nan")}), "finite"),
    ("round-1/round.json", lambda data: data.update(status="failed", failure=GENERATION_FAILURE), "failed after generating"),
], ids=["path-traversal", "schema-version", "broken-lineage", "non-finite-score", "result-before-generation"])
def test_invalid_records_rejected(tmp_path: Path, file_name: str, edit: Callable[[dict], None], message: str) -> None:
    """
    A path outside the folder, an unknown schema, broken lineage, a non-finite score, or a result kept by a round that failed
    before generating refuses to load.
    """
    session = run_two_rounds(tmp_path)
    record_file = session.folder / file_name
    data = json.loads(record_file.read_text(encoding="utf-8"))
    edit(data)
    record_file.write_text(json.dumps(data), encoding="utf-8")

    # Loading refuses the damaged record with a one-line error that names the reason, which show prints instead of a traceback.
    with pytest.raises(ExperimentRecordError, match=message) as raised:
        load_saved(session)
    assert "\n" not in str(raised.value), f"The error must be one line, got {raised.value!r}"


@pytest.mark.sanity
def test_session_fields_round_trip_and_older_files_load(tmp_path: Path, constant_evaluator: Evaluator) -> None:
    """
    Timings, frame age, hardware, setup, the benchmark plan, and score details reload, and older files load as unavailable.
    """
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path), constant_evaluator,
                            benchmark=BenchmarkPlan(warmup_rounds=1, measured_rounds=2), generator_setup_seconds=2.5)
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.WEBCAM, capture_seconds=0.1,
                      frame_age_seconds=0.3)
    saved = load_saved(session)
    record, expected = saved.rounds[0], session.records[0]

    # The round and session fields load back as recorded, with the evaluator's description of its scores.
    loaded_round = (record.timings_seconds, record.total_seconds, record.frame_age_seconds, dict(record.score_details))
    expected_round = (expected.timings_seconds, expected.total_seconds, 0.3, dict(constant_evaluator.describe_scores()))
    assert loaded_round == expected_round, f"Round fields changed: {loaded_round}"
    loaded_session = (saved.session.environment.hardware, saved.session.generator_setup_seconds, saved.session.benchmark)
    expected_session = (session.session_record.environment.hardware, 2.5, BenchmarkPlan(warmup_rounds=1, measured_rounds=2))
    assert loaded_session == expected_session, f"Session fields changed: {loaded_session}"

    # Delete the newer keys to stand in for files written before they were tracked.
    session_file, round_file = session.folder / "session.json", session.folder / "round-1" / "round.json"
    session_data = json.loads(session_file.read_text(encoding="utf-8"))
    round_data = json.loads(round_file.read_text(encoding="utf-8"))
    removals = [(session_data["environment"], "hardware"), (session_data, "generator_setup_seconds"), (session_data, "benchmark"),
                (session_data, "name"), (round_data, "total_seconds"), (round_data["input"], "frame_age_seconds"),
                (round_data["evaluation"], "score_details")]
    for data, key in removals:
        del data[key]
    session_file.write_text(json.dumps(session_data), encoding="utf-8")
    round_file.write_text(json.dumps(round_data), encoding="utf-8")
    older = load_saved(session)

    # Each missing value loads as unavailable with its reason, and a missing plan, name, or description as none.
    older_session, older_round = older.session, older.rounds[0]
    assert older_session.environment.hardware == Unavailable(MISSING_HARDWARE_REASON), "Missing hardware must be unavailable"
    assert older_session.generator_setup_seconds == Unavailable(MISSING_SETUP_REASON), "Missing setup must be unavailable"
    assert older_round.total_seconds == Unavailable(MISSING_TOTAL_REASON), "A missing total must be unavailable"
    assert older_round.frame_age_seconds == Unavailable(MISSING_FRAME_AGE_REASON), "A missing frame age must be unavailable"
    nothing = (older_session.benchmark, older_session.name, dict(older_round.score_details), older.drawings)
    assert nothing == (None, None, {}, ()) and older_round.scores, f"Expected no plan, name, details, or drawings, got {nothing}"


def save_legacy_drawing(runs_dir: Path, write_legacy_drawing: LegacyWriter) -> tuple[SketchSession, dict[str, Any]]:
    """
    Save a named session holding the finished legacy drawing, with its stroke suggestions and an interval capture.
    """
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir), name="p1_car")
    session.ensure_session_record()
    return session, write_legacy_drawing(session.folder)


@pytest.mark.sanity
def test_drawing_loads_and_reports_changed_mask(tmp_path: Path, write_legacy_drawing: LegacyWriter) -> None:
    """
    A legacy drawing loads equal to its record, and a changed mask or a drawing folder without drawing.json is a problem.
    """
    session, data = save_legacy_drawing(tmp_path, write_legacy_drawing)
    record = drawing_from_dict(data)
    saved = load_saved(session)
    (session.folder / "drawing-1" / "suggestions" / "suggestion-1" / "part-1.png").write_bytes(b"changed")
    (session.folder / "drawing-1" / "captures" / "capture-0002-raw.jpg").unlink()
    (session.folder / "drawing-2").mkdir()
    damaged = load_saved(session)

    # The drawing loads unchanged with every file matching, three per capture and five for the shown suggestion.
    assert saved.drawings == (record,) and saved.problems == (), f"Expected the drawing unchanged, got {saved.problems}"
    assert saved.checked_files == len(record.captures) * 3 + 5, f"Unexpected checked file count {saved.checked_files}"

    # A missing interval frame, a changed mask, and an interrupted drawing are listed as problems, not errors.
    expected = ("drawing-1/captures/capture-0002-raw.jpg is missing.",
                "drawing-1/suggestions/suggestion-1/part-1.png does not match its recorded checksum.",
                "drawing-2 has no drawing.json, so the drawing was interrupted.")
    assert damaged.problems == expected, f"Unexpected problems {damaged.problems}"


@pytest.mark.sanity
@pytest.mark.parametrize(("edit", "message"), [
    (lambda data: data["captures"][0]["raw"].update(path="../x.png"), "outside its folder"),
    (lambda data: data["captures"][1].update(number=3), "Capture numbers must run from 1 without gaps"),
    (lambda data: data["suggestions"][0].update(baseline_capture=2), "baseline must be a suggestion capture"),
    (lambda data: data["captures"][1]["follow"].update(suggestion=2), "not the one open when it was taken"),
], ids=["path-traversal", "capture-gap", "wrong-baseline", "foreign-suggestion"])
def test_invalid_drawing_rejected(tmp_path: Path, write_legacy_drawing: LegacyWriter, edit: Callable[[dict], None],
                                  message: str) -> None:
    """
    A drawing.json with an outside path, a capture gap, a wrong baseline, or a foreign alignment fails.
    """
    session, _ = save_legacy_drawing(tmp_path, write_legacy_drawing)
    drawing_file = session.folder / "drawing-1" / "drawing.json"
    data = json.loads(drawing_file.read_text(encoding="utf-8"))
    edit(data)
    drawing_file.write_text(json.dumps(data), encoding="utf-8")

    # Loading names the file and the broken rule.
    with pytest.raises(ExperimentRecordError, match=message) as caught:
        load_saved(session)
    assert str(caught.value).startswith("drawing-1/drawing.json"), f"The error must name the file, got {caught.value}"


def run_prompted_rounds(runs_dir: Path, make_prompt_suggestion: PromptMaker) -> SketchSession:
    """
    Show a prompt suggestion outside a drawing, use it unchanged in round 1, and use it edited in round 2.
    """
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir))
    session.record_prompt_suggestion(make_prompt_suggestion("a chair, concept art", "prompt-a"))
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="a chair, concept art"), source=SketchSource.FILE,
                      prompt_suggestion_id="prompt-a")
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="a chair, ink"), source=SketchSource.FILE,
                      prompt_suggestion_id="prompt-a")
    return session


@pytest.mark.sanity
def test_round_prompt_fields_round_trip_and_older_rounds_load(tmp_path: Path, make_prompt_suggestion: PromptMaker) -> None:
    """
    Rounds reload their prompt suggestions and origins, an unknown origin ID is a problem, and older rounds load without.
    """
    session = run_prompted_rounds(tmp_path, make_prompt_suggestion)
    saved = load_saved(session)
    round1_file, round2_file = session.folder / "round-1" / "round.json", session.folder / "round-2" / "round.json"
    round1, round2 = (json.loads(path.read_text(encoding="utf-8")) for path in (round1_file, round2_file))

    # Both rounds load with their prompt suggestions and origins, the second naming the first round's suggestion.
    loaded = [(record.prompt_suggestions, record.prompt_origin) for record in saved.rounds]
    expected = [(record.prompt_suggestions, record.prompt_origin) for record in session.records]
    assert loaded == expected and saved.problems == (), f"Prompt fields changed on reload: {loaded}, {saved.problems}"
    origin = saved.rounds[1].prompt_origin
    assert isinstance(origin, PromptOrigin) and origin.kind == "edited", f"Round 2 must be edited, got {origin}"

    # The new keys follow the evaluation in round.json.
    keys = list(round1)
    position = keys.index("evaluation")
    assert keys[position + 1:position + 3] == ["prompt_suggestions", "prompt_origin"], f"Unexpected key order {keys}"

    # Round 2 names an unknown suggestion, and round 1 loses its keys, standing in for a round saved before them.
    round2["prompt_origin"]["prompt_suggestion"] = "unknown"
    del round1["prompt_suggestions"], round1["prompt_origin"]
    round1_file.write_text(json.dumps(round1), encoding="utf-8")
    round2_file.write_text(json.dumps(round2), encoding="utf-8")
    changed = load_saved(session)

    # The unknown ID is one problem line, and the older round has no list and an origin not recorded.
    problems = ("round-2 prompt origin names prompt suggestion unknown, which is not in this session.",)
    assert changed.problems == problems, f"Expected one problem, got {changed.problems}"
    older = changed.rounds[0]
    assert older.prompt_suggestions is None, f"An older round has no prompt suggestion list, got {older.prompt_suggestions}"
    assert older.prompt_origin == Unavailable(ORIGIN_NOT_RECORDED), f"Expected not recorded, got {older.prompt_origin}"

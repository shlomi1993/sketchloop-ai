"""
Tests of what the show subcommand prints for current, older, and benchmark sessions.
"""

import json
import numpy as np
import pytest
import re

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

from repository_paths import EXAMPLE_SKETCH
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import DropReason, JobKind, PooledCandidate
from sketchloop.capture import CapturedSketch, encode_frame, load_sketch_file
from sketchloop.cli import main
from sketchloop.cli.show import CANDIDATES_NOT_RECORDED
from sketchloop.domain import Guidance, SketchSource
from sketchloop.drawing import GuidedDrawing
from sketchloop.evaluation import EvaluationError, Evaluator
from sketchloop.experiments import (CandidateEvent, CandidateEventKind, DrawingStudy, FolderStore, RevealRecord, RevealRequest,
                                    StudyCondition)
from sketchloop.preprocessing import decode_grayscale
from sketchloop.session import SketchSession
from tests.conftest import FAKE_FIT_PARAMS


LOWER_LASSO: Final = ((170, 225), (330, 225), (330, 340), (170, 340))  # Below the sheet's rectangle, where the fake adds a ring
LegacyWriter = Callable[..., dict[str, Any]]  # Writes the legacy drawing with stroke suggestions into a session folder
PoolMaker = Callable[[CapturedSketch, Sequence[int]], list[PooledCandidate]]  # Pools one fake candidate per seed


def show_text(folder: Path | None, capsys: pytest.CaptureFixture[str]) -> str:
    """
    Run sketchloop dev show on a session folder and return its output with line wrapping removed.
    """
    assert folder is not None, "The session must be saved in a folder"
    exit_code = main(["dev", "show", str(folder)])
    assert exit_code == 0, f"show must succeed, got exit code {exit_code}"
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.sanity
def test_show_prints_round_timings_scores_and_older_records(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                            constant_evaluator: Evaluator) -> None:
    """
    show prints setup, hardware, timings, frame age, and scores, and names what a session saved by an older version lacks.
    """
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path / "runs"), constant_evaluator, generator_setup_seconds=1.25)
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.WEBCAM, capture_seconds=0.1,
                      frame_age_seconds=0.42)
    folder = session.folder
    output = show_text(folder, capsys)

    # The session header and the round name every measurement and what the scores mean.
    assert "Generator setup: 1.25 s" in output and "Hardware: " in output, "show must print the setup time and hardware"
    assert "Timings: capture 0.10 s" in output and "total " in output, "show must print the capture and the total"
    assert "(source: webcam), frame age 0.42 s" in output, "show must print the webcam frame age"
    assert "Scores: ConstantEvaluator, score=0.5 for every candidate, a test value" in output, f"Missing score line in {output}"
    assert "Recorded by an older sketchloop" not in output, "A current round must not get the older-timings note"

    # A time-named session without drawings prints no experiment or drawing.
    assert "Experiment:" not in output and "Drawing 1" not in output, f"Unexpected experiment or drawing in {output}"

    # Delete the timing and hardware keys, standing in for older files.
    session_file, round_file = folder / "session.json", folder / "round-1" / "round.json"
    session_data = json.loads(session_file.read_text(encoding="utf-8"))
    round_data = json.loads(round_file.read_text(encoding="utf-8"))
    del session_data["environment"]["hardware"], session_data["generator_setup_seconds"], round_data["total_seconds"]
    session_file.write_text(json.dumps(session_data), encoding="utf-8")
    round_file.write_text(json.dumps(round_data), encoding="utf-8")
    older = show_text(folder, capsys)

    # Each missing value is named with its reason, and the round gets the older-timings note.
    assert "Hardware: unavailable (recorded before hardware was tracked)" in older, "Missing hardware must be named"
    assert "Generator setup: unavailable (recorded before generator setup was timed)" in older, "Missing setup must be named"
    assert "Recorded by an older sketchloop: generation may include the model load" in older, "An older round must get the note"


@pytest.mark.sanity
def test_show_prints_the_images_a_round_kept_after_failing_evaluation(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                      constant_evaluator: Evaluator,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """
    show prints a round that failed in evaluation with its failure, then the backend, settings, and kept candidates.
    """
    def fail_to_score(*arguments: object) -> None:
        """
        Fail as a broken evaluator would.
        """
        raise EvaluationError("synthetic scoring failure")

    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    monkeypatch.setattr(constant_evaluator, "evaluate", fail_to_score)
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path / "runs"), constant_evaluator)
    with pytest.raises(EvaluationError):
        session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.FILE, seed=7)
    output = show_text(session.folder, capsys)

    # The failure comes first, then what the round generated, which nobody selected.
    assert "Failed during evaluation: EvaluationError: synthetic scoring failure" in output, f"Missing failure in {output}"
    assert "Backend: sketchloop.fake" in output and "candidates/candidate-1.png" in output, f"Missing kept result in {output}"
    assert "Selection: not recorded" in output, f"Expected no selection in {output}"


def capture_webcam_frame(frame: np.ndarray) -> CapturedSketch:
    """
    Encode a frame as a captured PNG raw sketch with a fixed capture time.
    """
    image, payload = encode_frame(frame)
    return CapturedSketch(image=image, payload=payload, capture_seconds=0.01)


@pytest.mark.sanity
def test_show_prints_a_drawing_open_finished_and_older(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                      write_legacy_drawing: LegacyWriter) -> None:
    """
    show decides a legacy drawing's open window itself, prints its recorded decisions once finished, and rules older ones.
    """
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path / "runs"), name="participant1_car")
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.FILE)
    write_legacy_drawing(session.folder, finished=False)
    unfinished = show_text(session.folder, capsys)

    # The unfinished drawing's open window is decided by show and labelled as such.
    assert "Drawing 1: not finished, 2 captures" in unfinished, f"Expected an unfinished drawing in {unfinished}"
    assert "followed, computed by show, not recorded: part 1 followed" in unfinished, f"Missing computed result in {unfinished}"
    assert "Window open, 1 captures so far." in unfinished, f"Expected an open window in {unfinished}"

    write_legacy_drawing(session.folder)
    output = show_text(session.folder, capsys)

    # The experiment heads the session, and the round is printed as before.
    assert "Experiment: participant1_car" in output, f"Missing experiment name in {output}"
    assert "Round 1 (complete)" in output and "Prompt: chair" in output, "The round must still be printed"

    # The drawing names its state, captures, final drawing, suggester, fake warning, and rule, with any elapsed time.
    drawing_line = r"Drawing 1: finished after \d+ s, 3 captures, canvas 512x360, final drawing captures/capture-0003\.png"
    assert re.search(drawing_line, output), f"Missing drawing line in {output}"
    assert "Suggester: FakeStrokeSuggester, sketchloop.fake-strokes" in output, f"Missing suggester in {output}"
    assert "follow method aligned-strokes 3" in output and "FAKE SUGGESTER" in output, f"Missing method or warning {output}"
    assert "Rule: coverage_16 >= 0.35 and precision_16 >= 0.4" in output, f"Missing rule in {output}"

    # Suggestion 1 keeps its typed prompt and its recorded decision.
    first_line = r'Suggestion 1 at \+\d\d:\d\d: "a \[bold\]car, studio render", origin suggested 1, 2 parts, seed'
    assert re.search(first_line, output), f"Missing suggestion 1 in {output}"
    window_line = r"followed: part 1 followed, part 2 not followed\. Window \d+ s, 2 captures, ended by finished\."
    assert re.search(window_line, output), f"Missing decision line in {output}"
    assert "computed by show" not in output, "A finished drawing's decisions are recorded, not computed"
    assert "files match their recorded checksums" in output, f"Expected matching files in {output}"

    # A drawing without the single Prompt names its Prompt versions and hidden candidates as not recorded.
    assert "Prompt versions: not recorded" in output and CANDIDATES_NOT_RECORDED in output, f"Expected unrecorded values {output}"

    # Delete the rule and decisions, standing in for a drawing saved before them, and change a mask.
    drawing_file = session.folder / "drawing-1" / "drawing.json"
    data = json.loads(drawing_file.read_text(encoding="utf-8"))
    del data["rule"]
    for suggestion in data["suggestions"]:
        del suggestion["window"], suggestion["decision"]
    drawing_file.write_text(json.dumps(data), encoding="utf-8")
    (session.folder / "drawing-1" / "suggestions" / "suggestion-1" / "part-2.png").write_bytes(b"changed")
    older = show_text(session.folder, capsys)

    # The rule is named as applied by show, the result is marked as computed, and the changed mask is a problem.
    assert "Rule, not recorded, so show applies the provisional one: coverage_16 >= 0.35" in older, older
    assert "followed, computed by show, not recorded" in older, f"Missing computed result in {older}"
    assert "drawing-1/suggestions/suggestion-1/part-2.png does not match its recorded checksum." in older, older


@pytest.mark.sanity
def test_show_prints_study_conditions_prompt_suggestions_and_final_prompts(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], sheet_capture: CapturedSketch,
        write_legacy_drawing: LegacyWriter) -> None:
    """
    show prints each drawing's condition, prompt suggestions, and final prompt, and names them unrecorded in older records.
    """
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path / "runs"), name="p1_car")
    raw_sketch, raw_payload = load_sketch_file(EXAMPLE_SKETCH)
    session.run_round(raw_sketch, raw_payload, Guidance(prompt="chair"), source=SketchSource.FILE)
    without_ai = session.start_drawing(None, canvas_width=512, canvas_height=360, save_interval_seconds=2.0,
                                       study=DrawingStudy(condition=StudyCondition.NO_AI))
    without_ai.finish(sheet_capture, source=SketchSource.UPLOAD, prompt="")
    write_legacy_drawing(session.folder, 2)
    output = show_text(session.folder, capsys)

    # Each drawing names its condition and final prompt with how it came about.
    assert "Condition: with AI" in output and "Condition: without AI" in output, f"Missing conditions in {output}"
    assert 'Final prompt: "a red car", origin edited 1' in output, f"Missing edited final prompt in {output}"
    assert "Final prompt: (empty), origin typed Suggestions: off" in output, f"Missing typed final prompt in {output}"

    # The prompt suggestion is listed with its suggester, text, and position, and the stroke suggestion names it.
    assert "Prompt suggester: sketchloop.prompt-templates 1, model unavailable (fixed style templates" in output, output
    suggestion_line = r'Prompt suggestion 1 at \+00:00: "a \[bold\]car, studio render", list position 0, suggester ran 0\.01 s'
    assert re.search(suggestion_line, output), f"Missing prompt suggestion line in {output}"
    assert '"a [bold]car, studio render", origin suggested 1, 2 parts' in output, f"Missing suggested origin in {output}"

    # Delete the keys T10 added, standing in for records saved before it.
    round_file = session.folder / "round-1" / "round.json"
    round_data = json.loads(round_file.read_text(encoding="utf-8"))
    del round_data["prompt_origin"], round_data["prompt_suggestions"]
    round_file.write_text(json.dumps(round_data), encoding="utf-8")
    for number in (1, 2):
        drawing_file = session.folder / f"drawing-{number}" / "drawing.json"
        drawing_data = json.loads(drawing_file.read_text(encoding="utf-8"))
        for key in ("study", "prompt_suggestions", "final_prompt", "final_prompt_origin"):
            del drawing_data[key]
        for suggestion in drawing_data["suggestions"]:
            del suggestion["prompt_origin"]
        drawing_file.write_text(json.dumps(drawing_data), encoding="utf-8")
    older = show_text(session.folder, capsys)

    # Every missing value says it was not recorded, and no condition is invented.
    assert "Prompt origin: unavailable (not recorded before prompt origins were)" in older, f"Missing round origin in {older}"
    assert older.count("Prompt suggestions: not recorded") == 2, f"Expected the round and AI drawing lists unrecorded in {older}"
    assert "Final prompt: unavailable (not recorded in drawings saved before final prompts were)" in older, older
    assert '"a [bold]car, studio render", origin unavailable (not recorded before prompt origins were)' in older, older
    assert "Condition:" not in older, f"An older drawing has no condition, got {older}"


def reveal_in_new_lasso(drawing: GuidedDrawing, captured: CapturedSketch, pool: Sequence[PooledCandidate]) -> RevealRecord:
    """
    Take a reveal capture and reveal the best pooled candidate in a new lasso below the sheet's rectangle.
    """
    capture, canvas = drawing.take_reveal_capture(captured, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(LOWER_LASSO, capture.number)
    revealed = drawing.reveal(lasso.number, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                              candidates=pool)
    assert revealed is not None, "A pooled candidate must reveal in the new lasso"
    return revealed


def test_show_prints_prompt_versions_lassos_reveals_and_candidate_events(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
        draw_part_on_sheet: Callable[[np.ndarray, bytes], np.ndarray], make_pool: PoolMaker) -> None:
    """
    show prints the Initial prompt, Guidance versions, candidate counts and failures, lassos, and reveals, deciding an open
    window itself.
    """
    session = SketchSession(FakeGenerator(), FolderStore(tmp_path / "runs"), name="p1_car")
    drawing = session.start_drawing(FakeCandidateGenerator(), canvas_width=512, canvas_height=360, save_interval_seconds=2.0,
                                    initial_prompt="a car", study=DrawingStudy(condition=StudyCondition.AI),
                                    reveal_params=FAKE_FIT_PARAMS)
    drawing.save_guidance_prompt("red wheels")
    revealed = reveal_in_new_lasso(drawing, sheet_capture, make_pool(sheet_capture, (0, 5)))
    drawing.log_candidate_events([
        CandidateEvent(kind=CandidateEventKind.DROPPED, seconds_since_start=1.0, candidate="seed-9", job=JobKind.TOP_UP,
                       prompt_version=1, reason=DropReason.OLD_PROMPT),
        CandidateEvent(kind=CandidateEventKind.FAILED, seconds_since_start=2.0, job=JobKind.TOP_UP, prompt_version=2,
                       message="CandidateWorkerError: the worker stopped"),
    ])
    mask = (session.folder / "drawing-1" / revealed.mask.path).read_bytes()
    with_piece = capture_webcam_frame(draw_part_on_sheet(sheet_frame, mask))
    drawing.record_capture(with_piece, source=SketchSource.UPLOAD, rotation=0)
    unfinished = show_text(session.folder, capsys)

    # The prompts, candidate counts, failure, generator, and lasso are each printed on their own line.
    prompts = 'Initial prompt: "a car" Guidance version 1 at +00:00: (empty) Guidance version 2 at +00:00: "red wheels"'
    assert prompts in unfinished, f"Missing prompts in {unfinished}"
    assert "Candidate generator: sketchloop.fake-candidates 1" in unfinished and "FAKE CANDIDATES" in unfinished, unfinished
    counts = "Candidates: 1 revealed, 0 generated, 1 failed, 1 dropped, 0 worker restarted, 0 sketch changed, drop reasons old"
    assert counts in unfinished, f"Missing candidate counts in {unfinished}"
    assert "Candidate failed at +00:02: CandidateWorkerError: the worker stopped" in unfinished, f"Missing failure {unfinished}"
    assert "Lasso 1 at +00:00: capture 1, 4 points, revealed" in unfinished, f"Missing lasso in {unfinished}"

    # The reveal names its lasso, rank, and pixels, and its open window is decided by show and labelled as such.
    reveal_line = r"Reveal 1 at \+\d\d:\d\d: lasso 1, candidate 1, rank 1 of 2 usable, 2 aligned, 2 in the pool, \d+ pixels"
    assert re.search(reveal_line, unfinished), f"Missing reveal line in {unfinished}"
    computed = r"followed, computed by show, not recorded: capture 2 coverage_16 [\d.]+ against 0\.35, precision_16"
    assert re.search(computed, unfinished), f"Missing computed decision in {unfinished}"
    assert "Window open, 1 captures so far." in unfinished, f"Expected an open window in {unfinished}"

    # Dismiss the piece where it was revealed, then finish.
    rows, columns = np.nonzero(decode_grayscale(mask))
    drawing.dismiss(with_piece, source=SketchSource.UPLOAD, rotation=0, x=int(columns[0]), y=int(rows[0]))
    drawing.finish(with_piece, source=SketchSource.UPLOAD)
    output = show_text(session.folder, capsys)

    # The right click hides the piece while its window runs on to the finish, whose decision is recorded rather than computed.
    assert re.search(r"followed: capture \d coverage_16", output), f"Missing recorded decision in {output}"
    window = r"Window \d+ s, 3 captures, ended by finished\. Hidden by a right click at \+\d\d:\d\d\."
    assert re.search(window, output), f"Missing hidden piece's window in {output}"
    assert "computed by show" not in output, f"An ended reveal's decision is recorded, got {output}"

"""
Tests of the study subcommand: the export printout, its default folder, the Git check, and the summary table.
"""

import pytest
import re
import shutil
import subprocess

from collections.abc import Callable, Sequence
from pathlib import Path
from rich.console import Console

from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import PooledCandidate
from sketchloop.capture import CapturedSketch
from sketchloop.cli import main
from sketchloop.cli.study import GIT_MISSING_NOTE, HANDOVER_NOTE, OUTSIDE_GIT_NOTE, check_ignored_by_git
from sketchloop.domain import SketchSource
from sketchloop.experiments import KEY_FILE, DrawingEnd, DrawingStudy, ExportError, FolderStore, RevealRequest, StudyCondition
from sketchloop.session import SketchSession


def run_study(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    """
    Run a study subcommand and return its exit code and output.
    """
    # Run the command and return its exit code and its output and errors with line wrapping removed.
    exit_code = main(["study", *arguments])
    captured = capsys.readouterr()
    return exit_code, " ".join((captured.out + captured.err).split())


def test_export_command_refuses_prints_and_defaults(study_runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    export refuses an output in the runs folder in one line, prints counts and reasons, and defaults to a new dated folder.
    """
    refused_exit, refused = run_study(["export", "--runs-dir", str(study_runs), "--output", str(study_runs / "export")], capsys)

    # An output inside the runs folder is refused with one line, and nothing is created.
    assert refused_exit == 1 and "is inside the runs folder" in refused, f"Expected a refusal, got {refused_exit}: {refused}"
    assert not (study_runs / "export").exists(), "A refused export must create nothing"

    exit_code, output = run_study(["export", "--runs-dir", str(study_runs), "--output", str(tmp_path / "export")], capsys)

    # The export succeeds outside Git, saying the check was skipped, and prints the counts and every missing reason.
    assert exit_code == 0, f"Expected success, got {exit_code}: {output}"
    assert OUTSIDE_GIT_NOTE in output, f"Expected the skipped Git check in {output}"
    assert "Exported 2 drawings to" in output and "5 missing, 0 restarted." in output, f"Missing counts in {output}"
    assert "Missing: p3_car drawing 1: not finished: the server stopped during it" in output, f"Missing reason in {output}"
    assert "Missing: p8_car drawing 1: final canvas is missing or changed" in output, f"Missing reason in {output}"

    # The broken session is named, the others counted, and the key's place and the handover rule are given.
    assert "Skipped p9_broken: session.json is not valid JSON" in output, f"Missing skipped session in {output}"
    assert "Passed over 3 runs-folder entries without study drawings." in output, f"Missing passed-over count in {output}"
    assert f"/export/{KEY_FILE}" in output and HANDOVER_NOTE in output, f"Missing key or handover note in {output}"

    # Without --output the export lands in one export-<UTC time> folder under the configured folder.
    (tmp_path / "sketchloop.toml").write_text('[storage]\nexport_dir = "exports"\n', encoding="utf-8")
    default_exit, default_output = run_study(["export", "--config", "sketchloop.toml", "--runs-dir", str(study_runs),
                                               "--match", "p1_*"], capsys)
    folders = [path.name for path in (tmp_path / "exports").iterdir()]
    assert default_exit == 0, f"Expected success, got {default_exit}: {default_output}"
    assert len(folders) == 1 and re.fullmatch(r"export-\d{8}-\d{6}", folders[0]), f"Unexpected export folders {folders}"
    assert (tmp_path / "exports" / folders[0] / KEY_FILE).is_file(), "The default folder must hold the key"


def run_git(folder: Path, *arguments: str) -> None:
    """
    Run a Git command in the folder, failing the test if it fails.
    """
    subprocess.run(["git", "-C", str(folder), *arguments], check=True, capture_output=True)


@pytest.mark.sanity
@pytest.mark.skipif(shutil.which("git") is None, reason="Git is not installed")
def test_git_check_refuses_a_folder_git_does_not_ignore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An export under a path Git tracks is refused, and the check is skipped with a note outside Git or without Git.
    """
    repository = tmp_path / "repository"
    repository.mkdir()
    run_git(repository, "init", "--quiet")
    (repository / ".gitignore").write_text("/ignored/\n", encoding="utf-8")
    console = Console(record=True)

    # A folder under an ignored path passes, even before it exists, and one under a tracked path is refused.
    check_ignored_by_git(repository / "ignored" / "export-1", console)
    with pytest.raises(ExportError, match="is not ignored by Git, so participant data could be committed"):
        check_ignored_by_git(repository / "tracked" / "export-1", console)
    assert OUTSIDE_GIT_NOTE not in console.export_text(), "Inside a repository the check must run"

    # Outside any working tree, the check is skipped with one line.
    console = Console(record=True, width=200)
    check_ignored_by_git(tmp_path / "export-1", console)
    assert OUTSIDE_GIT_NOTE in console.export_text(), "Expected the outside-Git note"

    # Without Git, the check is skipped with one line too.
    def refuse_git(*_: object, **__: object) -> None:
        """
        Fail as a missing git executable does.
        """
        raise FileNotFoundError("git")

    monkeypatch.setattr("sketchloop.cli.study.subprocess.run", refuse_git)
    check_ignored_by_git(tmp_path / "export-1", console)
    assert GIT_MISSING_NOTE in console.export_text(), "Expected the missing-Git note"


def reveal_open_candidate(runs_dir: Path, captured: CapturedSketch, pool: Sequence[PooledCandidate]) -> None:
    """
    Save an open hidden-candidate study drawing named p0_car whose one fake piece is revealed in a lasso and still open.
    """
    session = SketchSession(FakeGenerator(), FolderStore(runs_dir), name="p0_car")
    drawing = session.start_drawing(FakeCandidateGenerator(), canvas_width=512, canvas_height=360, save_interval_seconds=2.0,
                                    initial_prompt="a car", study=DrawingStudy(condition=StudyCondition.AI))
    capture, canvas = drawing.take_reveal_capture(captured, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(((170, 225), (330, 225), (330, 340), (170, 340)), capture.number)
    drawing.reveal(lasso.number, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas, candidates=pool)


def test_summary_prints_one_row_per_study_drawing(
        study_runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
        sheet_capture: CapturedSketch, make_pool: Callable[[CapturedSketch, Sequence[int]], list[PooledCandidate]]) -> None:
    """
    summary prints one row per study drawing, marks computed results, names missing drawings, and says when none match.
    """
    monkeypatch.setenv("COLUMNS", "220")
    reveal_open_candidate(study_runs, sheet_capture, make_pool(sheet_capture, (5,)))
    restarted = SketchSession(FakeGenerator(), FolderStore(study_runs), name="p5_car")
    restarted.start_drawing(None, canvas_width=512, canvas_height=360, save_interval_seconds=2.0, initial_prompt="a car",
                            study=DrawingStudy(condition=StudyCondition.NO_AI)).finish(None, end=DrawingEnd.RESTARTED)
    exit_code, output = run_study(["summary", "--runs-dir", str(study_runs)], capsys)

    # Each study drawing has one row, and p1's row has its condition, counts, prompt origins, and final drawing.
    assert exit_code == 0, f"Expected success, got {exit_code}: {output}"
    rows = re.findall(r"(p\d_car) 1 with", output)
    expected_rows = ["p0_car", "p1_car", "p2_car", "p3_car", "p4_car", "p5_car", "p6_car", "p7_car", "p8_car"]
    assert rows == expected_rows, f"Unexpected rows {rows}"
    assert re.search(r"p5_car 1 without AI restarted \d+ s", output), f"A restarted drawing must say so in {output}"
    first_row = r"p1_car 1 with AI finished \d+ s 3 1/0 1/0/0 not recorded not recorded not recorded 1 0/1/0 edited yes"
    assert re.search(first_row, output), f"Unexpected p1_car row in {output}"
    second_row = r"p2_car 1 without AI finished \d+ s 1 0/0 0/0/0 0/0/0/0 0/0/0 0/0/0 0 0/0/0 typed yes"
    assert re.search(second_row, output), f"Unexpected p2_car row in {output}"

    # Open stroke and reveal windows are decided by summary and marked, and missing final drawings and skipped sessions are named.
    open_row = r"p3_car 1 with AI not finished - 2 1/0 1/0/0\* not recorded not recorded not recorded 1 0/1/0 - no"
    assert re.search(open_row, output), f"Unexpected p3_car row in {output}"
    reveal_row = r"p0_car 1 with AI not finished - 1 0/0 0/0/0 1/0/1/0 0/0/1\* 0/0/0 0 0/0/0 - no"
    assert re.search(reveal_row, output), f"Unexpected p0_car row in {output}"
    assert "* includes a result computed by summary from an open window, not recorded." in output, f"Missing note in {output}"
    assert "p4_car drawing 1 has no final drawing: finished without a final frame" in output, f"Missing reason in {output}"
    assert "Skipped p9_broken" in output and "Passed over 3 runs-folder entries" in output, f"Missing notes in {output}"
    assert "Problem in p8_car:" in output and "does not match its recorded checksum" in output, f"Missing problem in {output}"

    # Without a legacy drawing listed, the stroke and prompt suggestion columns are left out.
    _, newer = run_study(["summary", "--runs-dir", str(study_runs), "--match", "p2_*"], capsys)
    compact_row = r"p2_car 1 without AI finished \d+ s 1 0/0/0/0 0/0/0 0/0/0 yes"
    assert re.search(compact_row, newer) and "Strokes" not in newer and "Prompt" not in newer, f"Unexpected columns in {newer}"

    # An empty runs folder is reported, not an error.
    (tmp_path / "empty-runs").mkdir()
    empty_exit, empty = run_study(["summary", "--runs-dir", str(tmp_path / "empty-runs"), "--match", "p1_*"], capsys)
    assert empty_exit == 0 and "No study drawings in" in empty and "match 'p1_*'" in empty, f"Unexpected output {empty}"

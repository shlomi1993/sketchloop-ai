"""
The study subcommand, which exports the final study drawings under random codes or prints one row per study drawing.
"""

import argparse
import os
import subprocess

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from rich import box
from rich.console import Console
from rich.table import Table
from typing import Final

from sketchloop.cli.arguments import StudyAction
from sketchloop.cli.show import CONDITION_WORDS, format_duration
from sketchloop.domain import Unavailable
from sketchloop.experiments import (DRAWINGS_FOLDER, KEY_FILE, DrawingEnd, DrawingRecord, ExportError, ExportStatus,
                                    FoundStudyDrawings, PromptOrigin, PromptOriginKind, PromptSuggestionStatus, SavedSession,
                                    StudyExport, SuggestionStatus, WindowEnd, decide_reveal, decide_suggestion,
                                    export_study_drawings, find_study_drawings, plan_export_entry)
from sketchloop.follow import PROVISIONAL_RULE, FollowResult, FollowRule


HANDOVER_NOTE: Final = "Hand over only the drawings folder. key.csv and export.json link codes to experiments and stay on this machine."  # noqa: E501
GIT_MISSING_NOTE: Final = "Git is not installed, so whether the export folder is ignored by Git was not checked."
OUTSIDE_GIT_NOTE: Final = "The export folder is outside a Git working tree, so whether it is ignored by Git was not checked."
COMPUTED_MARK: Final = "*"
COMPUTED_NOTE: Final = "* includes a result computed by summary from an open window, not recorded."
RESULTS_COLUMN: Final = "Followed/\nnot/\nundetermined"
REVEAL_RESULTS_COLUMN: Final = "Lasso pieces\nfollowed/\nnot/\nundetermined"
LOOP_RESULTS_COLUMN: Final = "System loops\nfollowed/\nnot/\nundetermined"
STROKES_COLUMN: Final = "Strokes\nshown/\nfailed"
PROMPT_SUGGESTIONS_COLUMN: Final = "Prompt\nsuggestions"
PROMPT_ORIGINS_COLUMN: Final = "Prompts\ntyped/\nsuggested/\nedited"
FINAL_PROMPT_COLUMN: Final = "Final\nprompt"
SUMMARY_COLUMNS: Final = ("Experiment", "Drawing", "Condition", "State", "Length", "Captures", STROKES_COLUMN, RESULTS_COLUMN,
                          "Lassos/\nloops/\nreveals/\ndismissed", REVEAL_RESULTS_COLUMN, LOOP_RESULTS_COLUMN,
                          PROMPT_SUGGESTIONS_COLUMN, PROMPT_ORIGINS_COLUMN,
                          FINAL_PROMPT_COLUMN, "Final\ndrawing")
LEGACY_COLUMNS: Final = (STROKES_COLUMN, RESULTS_COLUMN, PROMPT_SUGGESTIONS_COLUMN, PROMPT_ORIGINS_COLUMN, FINAL_PROMPT_COLUMN)
STATE_WORDS: Final[dict[DrawingEnd | None, str]] = {
    None: "not finished",
    DrawingEnd.FINISHED: "finished",
    DrawingEnd.NEW_SESSION: "new session",
    DrawingEnd.RESTARTED: "restarted",
}


def find_existing_folder(path: Path) -> Path:
    """
    Find the nearest existing directory at or above the path.
    """
    # The export folder may not exist yet, so Git runs in its nearest existing parent.
    return next(folder for folder in (path, *path.parents) if folder.is_dir())


def run_git(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """
    Run Git in the given folder and capture its output.
    """
    return subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True, check=False)


def check_ignored_by_git(output: Path, console: Console) -> None:
    """
    Require an ignored export destination before writing study artifacts.

    Args:
        output (Path): Destination export folder.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    resolved = output.resolve()
    folder = find_existing_folder(resolved)

    # Skip the check, saying so, when Git is missing or the folder is outside a working tree.
    try:
        inside = run_git(folder, "rev-parse", "--is-inside-work-tree")
    except OSError:
        console.print(GIT_MISSING_NOTE, style="yellow")
        return

    if inside.returncode != 0 or inside.stdout.strip() != "true":
        console.print(OUTSIDE_GIT_NOTE, style="yellow")
        return

    # Refuse a folder Git would offer to commit, and one Git cannot judge.
    ignored = run_git(folder, "check-ignore", "--quiet", "--", str(resolved))
    if ignored.returncode == 1:
        raise ExportError(f"Export folder {output.as_posix()} is not ignored by Git, so participant data could be committed. Choose a folder under data/ or another ignored folder.")  # noqa: E501

    if ignored.returncode != 0:
        reason = ignored.stderr.strip().splitlines()[0] if ignored.stderr.strip() else f"exit code {ignored.returncode}"
        raise ExportError(f"Git cannot tell whether export folder {output.as_posix()} is ignored: {reason}. Choose a folder under data/.")  # noqa: E501


def print_search_notes(skipped: tuple[str, ...], passed_over: int, console: Console) -> None:
    """
    Report skipped sessions and the count of entries without study drawings.

    Args:
        skipped (tuple[str, ...]): Load failures to report.
        passed_over (int): Count of entries without study drawings.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    # Name each session that failed to load, and count the entries that hold no study drawing.
    for line in skipped:
        console.print(f"Skipped {line}", style="yellow", markup=False, soft_wrap=True)

    if passed_over:
        console.print(f"Passed over {passed_over} runs-folder entries without study drawings.")


def print_file_problems(found: FoundStudyDrawings, console: Console) -> None:
    """
    Name each missing or changed file and each interrupted drawing in the listed experiments' folders.
    """
    # Each session once, in the order listed, with every problem its loading found.
    sessions = {saved.folder: saved for saved, _ in found.drawings}
    for saved in sessions.values():
        for problem in saved.problems:
            console.print(f"Problem in {saved.folder.name}: {problem}", style="yellow", markup=False, soft_wrap=True)


def print_export(export: StudyExport, console: Console) -> None:
    """
    Print export counts, output location, and missing drawings.

    Args:
        export (StudyExport): Completed study export.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    # Give the counts and where the drawings are, then each missing drawing with its reason.
    exported = [entry for entry in export.entries if entry.status == ExportStatus.EXPORTED]
    missing = [entry for entry in export.entries if entry.status == ExportStatus.MISSING]
    restarted = sum(entry.status == ExportStatus.RESTARTED for entry in export.entries)
    # Drop "configs/.." and the like from the folder a settings file named, so the printed paths read plainly.
    folder = Path(os.path.normpath(export.folder))
    drawings_folder = (folder / DRAWINGS_FOLDER).as_posix()
    summary = f"Exported {len(exported)} drawings to {drawings_folder}, {len(missing)} missing, {restarted} restarted."
    console.print(summary, markup=False, soft_wrap=True)
    for entry in missing:
        console.print(f"Missing: {entry.experiment} drawing {entry.drawing}: {entry.reason}", style="yellow", markup=False,
                      soft_wrap=True)

    # Say where the key is and that it stays here.
    print_search_notes(export.skipped, export.passed_over, console)
    console.print(f"Key: {(folder / KEY_FILE).as_posix()}", markup=False, soft_wrap=True)
    console.print(HANDOVER_NOTE, style="bold")


def export_study(args: argparse.Namespace, console: Console) -> None:
    """
    Validate the export destination and export matching study drawings.

    Args:
        args (argparse.Namespace): Parsed action arguments and effective settings.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    # Default to a new time-named folder under the configured export folder, and check Git before writing anything.
    settings = args.settings
    output = args.output or settings.storage.export_dir / f"export-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    check_ignored_by_git(output, console)
    print_export(export_study_drawings(settings.storage.runs_dir, output, match=args.match), console)


def find_rule(record: DrawingRecord) -> FollowRule | None:
    """
    Return the drawing's recorded follow rule, the provisional rule for an older scored drawing, or None.
    """
    return record.rule if record.rule is not None else PROVISIONAL_RULE if record.follow_detector else None


def count_results(record: DrawingRecord) -> tuple[Counter[FollowResult], bool]:
    """
    Count recorded or computed suggestion decisions for a drawing.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        tuple[Counter[FollowResult], bool]: Counts by follow result and whether any decision was computed.
    """
    # Count recorded decisions, and decide an open window from its scores as show does, saying it was computed.
    rule, results, computed = find_rule(record), Counter(), False
    for suggestion in record.suggestions:
        if suggestion.status != SuggestionStatus.SHOWN:
            continue

        decision = suggestion.decision
        if decision is None and rule is not None:
            decision, computed = decide_suggestion(record, suggestion, rule), True
        if decision is not None:
            results[decision.result] += 1

    return results, computed


def format_results(results: Counter[FollowResult], computed: bool) -> str:
    """
    Join the counts of each follow result with slashes, marked when any decision was computed.
    """
    counts = "/".join(str(results[result]) for result in FollowResult)
    return f"{counts}{COMPUTED_MARK}" if computed else counts


def describe_results(record: DrawingRecord) -> str:
    """
    Format follow-result counts and mark computed decisions.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        str: Follow-result counts with a marker when computed.
    """
    return format_results(*count_results(record))


def describe_reveals(record: DrawingRecord) -> tuple[str, str, str]:
    """
    Count a drawing's lassos, system loops, reveals, and dismissals, and the follow results of the pieces of each kind of loop,
    as show decides them.

    Args:
        record (DrawingRecord): Drawing to summarize.

    Returns:
        tuple[str, str, str]: Lasso, loop, reveal, and dismissal counts, then the follow-result counts of lasso pieces and of
            system loops, or "not recorded" for all three.
    """
    # A drawing saved before hidden candidates has no lassos or reveals.
    if record.reveals is None:
        return "not recorded", "not recorded", "not recorded"

    lassos = record.lassos or ()

    # Count lassos, reveals, and dismissals, which newer drawings record as a hidden time and older ones as a dismissed window,
    # and decide an open window from its scores as show does.
    dismissed = sum(reveal.hidden_at is not None or (reveal.window is not None and reveal.window.end == WindowEnd.DISMISSED)
                    for reveal in record.reveals)
    rule = find_rule(record)
    results: dict[bool, Counter[FollowResult]] = {False: Counter(), True: Counter()}
    computed = {False: False, True: False}
    for reveal in record.reveals:
        proposed, decision = lassos[reveal.lasso - 1].proposed, reveal.decision
        if decision is None and rule is not None:
            decision, computed[proposed] = decide_reveal(record, reveal, rule), True
        if decision is not None:
            results[proposed][decision.result] += 1

    # Count the person's lassos and the system's loops apart.
    loops = sum(lasso.proposed for lasso in lassos)
    counts = f"{len(lassos) - loops}/{loops}/{len(record.reveals)}/{dismissed}"
    return counts, format_results(results[False], computed[False]), format_results(results[True], computed[True])


def describe_prompt_suggestions(record: DrawingRecord) -> str:
    """
    Summarize shown and failed prompt suggestions.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        str: Shown and failed prompt counts or a not-recorded label.
    """
    # Count shown prompt suggestions, adding failed ones when there were any.
    if record.prompt_suggestions is None:
        return "not recorded"

    statuses = Counter(item.status for item in record.prompt_suggestions)
    failed = statuses[PromptSuggestionStatus.FAILED]
    shown = str(statuses[PromptSuggestionStatus.SHOWN])
    return f"{shown}, {failed} failed" if failed else shown


def describe_prompt_origins(record: DrawingRecord) -> str:
    """
    Summarize typed, suggested, edited, and unknown prompt origins.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        str: Origin counts and the count of unavailable origins.
    """
    # Count how the prompts sent with stroke suggestions came about, adding those whose origin is unknown.
    origins = [suggestion.prompt_origin for suggestion in record.suggestions]
    kinds = Counter(origin.kind for origin in origins if isinstance(origin, PromptOrigin))
    counts = "/".join(str(kinds[kind]) for kind in PromptOriginKind)
    unknown = sum(isinstance(origin, Unavailable) for origin in origins)
    return f"{counts}, {unknown} unknown" if unknown else counts


def describe_final_prompt_origin(record: DrawingRecord) -> str:
    """
    Describe the final prompt origin or its absence.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        str: Origin label, unavailable reason, or a dash when absent.
    """
    origin = record.final_prompt_origin
    if origin is None:
        return "-"

    return "not recorded" if isinstance(origin, Unavailable) else str(origin.kind)


def build_summary_row(saved: SavedSession, record: DrawingRecord, has_final_drawing: bool) -> list[str]:
    """
    Build one study-summary table row for a drawing.

    Args:
        saved (SavedSession): Loaded session and its artifact location.
        record (DrawingRecord): Record to validate, save, or summarize.
        has_final_drawing (bool): Whether a usable final drawing is available.

    Returns:
        list[str]: Formatted values for one drawing in the study summary.
    """
    # Give the length of an ended drawing only, since an open one stopped at an unknown time.
    assert record.study is not None and saved.session.name is not None, "A study drawing belongs to a named experiment."
    length = format_duration((record.ended_at - record.started_at).total_seconds()) if record.ended_at else "-"
    statuses = Counter(suggestion.status for suggestion in record.suggestions)
    strokes = f"{statuses[SuggestionStatus.SHOWN]}/{statuses[SuggestionStatus.FAILED]}"
    return [saved.session.name, str(record.number), CONDITION_WORDS[record.study.condition], STATE_WORDS[record.end], length,
            str(len(record.captures)), strokes, describe_results(record), *describe_reveals(record),
            describe_prompt_suggestions(record), describe_prompt_origins(record), describe_final_prompt_origin(record),
            "yes" if has_final_drawing else "no"]


def print_summary(found: FoundStudyDrawings, console: Console) -> None:
    """
    Print a table of study drawings and their export readiness.

    Args:
        found (FoundStudyDrawings): Matching study drawings and skipped-session notes.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    # Tabulate one row per study drawing, deciding each final drawing as the export would.
    rows, missing = [], []
    for saved, record in found.drawings:
        entry, canvas = plan_export_entry(saved, record)
        rows.append(build_summary_row(saved, record, canvas is not None))
        missing += [f"{entry.experiment} drawing {entry.drawing} has no final drawing: {entry.reason}"] if canvas is None else []

    # Show the stroke and prompt suggestion columns only when a listed drawing has them, since newer drawings never do, and
    # keep experiment names whole.
    has_legacy = any(record.suggestions or record.prompt_suggestions for _, record in found.drawings)
    shown = [index for index, column in enumerate(SUMMARY_COLUMNS) if has_legacy or column not in LEGACY_COLUMNS]
    table = Table(box=box.SIMPLE_HEAD)
    for index in shown:
        table.add_column(SUMMARY_COLUMNS[index], overflow="fold", no_wrap=index == 0)
    for row in rows:
        table.add_row(*(row[index] for index in shown))
    console.print(table)

    # Explain computed results, then say why each final drawing is missing.
    results_columns = [SUMMARY_COLUMNS.index(column) for column in (RESULTS_COLUMN, REVEAL_RESULTS_COLUMN, LOOP_RESULTS_COLUMN)]
    if any(row[column].endswith(COMPUTED_MARK) for row in rows for column in results_columns):
        console.print(COMPUTED_NOTE)
    for line in missing:
        console.print(line, style="yellow", markup=False, soft_wrap=True)


def summarize_study(args: argparse.Namespace, console: Console) -> None:
    """
    Find matching study drawings and print their summary.

    Args:
        args (argparse.Namespace): Parsed action arguments and effective settings.
        console (Console): Console used for user-facing output.

    Returns:
        None: No return value.
    """
    # Read the runs folder only, and say so when no study drawing matches.
    runs_dir = args.settings.storage.runs_dir
    found = find_study_drawings(runs_dir, args.match)
    if found.drawings:
        print_summary(found, console)
        print_file_problems(found, console)
    else:
        console.print(f"No study drawings in {runs_dir.as_posix()} match {args.match!r}.", markup=False, soft_wrap=True)
    print_search_notes(found.skipped, found.passed_over, console)


def run_study(args: argparse.Namespace, console: Console) -> None:
    """
    Dispatch the requested study data action.
    """
    actions = {StudyAction.EXPORT: export_study, StudyAction.SUMMARY: summarize_study}
    actions[args.study_action](args, console)

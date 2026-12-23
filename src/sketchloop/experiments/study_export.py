"""
Blinded export of study drawings: final canvases under random codes, with a key that stays on this machine.
"""

import csv
import cv2
import fnmatch
import hashlib
import json
import numpy as np
import secrets
import shutil

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Final

from sketchloop.domain import SketchLoopError, first_line
from sketchloop.experiments.drawings import DrawingEnd, DrawingRecord, StudyCondition
from sketchloop.experiments.loading import load_session
from sketchloop.experiments.provenance import read_package_version, redact_paths
from sketchloop.experiments.records import SESSION_FILE, ExperimentRecordError, SavedSession
from sketchloop.experiments.serialization import encode_value


EXPORT_CODE_ALPHABET: Final = "23456789ABCDEFGHJKMNPQRSTVWXYZ"  # No 0, 1, I, L, O, or U, so codes read aloud without confusion
EXPORT_CODE_LENGTH: Final = 6
MAX_CODE_ATTEMPTS: Final = 100
DRAWINGS_FOLDER: Final = "drawings"
KEY_FILE: Final = "key.csv"
EXPORT_FILE: Final = "export.json"
EXPORT_SCHEMA_VERSION: Final = 1
EXPORTED_IMAGE: Final = "final paper canvas, grayscale PNG re-encoded without metadata"
KEY_COLUMNS: Final = ("code", "experiment", "drawing", "condition", "status", "reason", "final_capture", "source",
                      "source_sha256", "exported_sha256")
NOT_FINISHED_REASON: Final = "not finished: the server stopped during it"
NEW_SESSION_REASON: Final = "ended by a new session"
RESTARTED_REASON: Final = "restarted, for example after an orientation change"
NO_FINAL_FRAME_REASON: Final = "finished without a final frame"
CHANGED_CANVAS_REASON: Final = "final canvas is missing or changed"


class ExportError(SketchLoopError, RuntimeError):
    """
    An export failure with a recovery action for the caller.
    """
    pass


class ExportStatus(StrEnum):
    """
    Whether a study drawing was exported, is missing, or was restarted, so a later drawing continues its task.
    """
    EXPORTED = "exported"
    MISSING = "missing"
    RESTARTED = "restarted"


@dataclass(frozen=True, slots=True, kw_only=True)
class ExportEntry:
    """
    The private mapping and integrity data for one blinded drawing.
    """
    code: str | None  # Random code naming the exported file, None when missing
    experiment: str  # Experiment name, which is the session folder's name
    drawing: int  # Drawing number in the session
    condition: StudyCondition  # Condition recorded on the drawing
    status: ExportStatus  # exported, missing, or restarted
    reason: str | None  # Why it is missing, None when exported
    final_capture: int | None  # Number of the final capture, None when there is none
    source: str | None  # Final canvas path relative to the runs folder, None when there is none
    source_sha256: str | None  # Recorded checksum of the final canvas, None when there is none
    exported_sha256: str | None  # Checksum of the exported PNG, None when missing


@dataclass(frozen=True, slots=True, kw_only=True)
class FoundStudyDrawings:
    """
    Matching study drawings and notes about skipped sessions.
    """
    drawings: tuple[tuple[SavedSession, DrawingRecord], ...]  # Study drawings of matching experiments, by experiment and drawing
    skipped: tuple[str, ...]  # One line per matching runs-folder entry that could not be loaded
    passed_over: int  # Matching runs-folder entries with no study drawing, such as time-named sessions or older drawings


@dataclass(frozen=True, slots=True, kw_only=True)
class StudyExport:
    """
    The completed export folder and its drawing entries.
    """
    folder: Path  # The export folder that was created
    entries: tuple[ExportEntry, ...]  # One per study drawing found, sorted by experiment and drawing
    skipped: tuple[str, ...]  # One line per runs-folder entry that could not be loaded
    passed_over: int  # Matching runs-folder entries with no study drawing


def make_export_code() -> str:
    """
    Draw a random code for a blinded drawing filename.
    """
    # Draw each character from the operating system's random source, never from a name, time, or order.
    return "".join(secrets.choice(EXPORT_CODE_ALPHABET) for _ in range(EXPORT_CODE_LENGTH))


def matches_experiment(name: str, match: str) -> bool:
    """
    Match an experiment name against a glob without case sensitivity.
    """
    # Compare ignoring case, as experiment names are claimed ignoring case.
    return fnmatch.fnmatchcase(name.lower(), match.lower())


def describe_load_error(error: Exception) -> str:
    """
    Describe a load failure without exposing local paths.

    Args:
        error (Exception): Failure to describe or record.

    Returns:
        str: Load failure reason without an absolute path.
    """
    # An OSError's text names the absolute path, so only its reason is kept.
    if isinstance(error, OSError):
        return error.strerror or type(error).__name__

    return redact_paths(first_line(error))


def find_study_drawings(runs_dir: Path, match: str = "*") -> FoundStudyDrawings:
    """
    Find matching study drawings and report unreadable or unrelated sessions.

    Args:
        runs_dir (Path): Directory containing recorded sessions.
        match (str): Case-insensitive experiment-name glob.

    Returns:
        FoundStudyDrawings: Matching drawings, skipped-session notes, and unrelated-entry count.
    """
    # A missing runs folder is a mistyped path, not an empty study.
    if not runs_dir.is_dir():
        raise ExportError(f"Runs folder {runs_dir.as_posix()} does not exist. Give the folder the study saved into with --runs-dir.")  # noqa: E501

    found, skipped, passed_over = [], [], 0
    for entry in sorted(runs_dir.iterdir()):
        # Look only at folders whose name, which is the experiment name, matches.
        if not entry.is_dir() or not matches_experiment(entry.name, match):
            continue

        # A folder without session.json is not a session, such as an earlier export placed there by hand.
        if not (entry / SESSION_FILE).is_file():
            passed_over += 1
            continue

        # Report a session that fails to load, and go on with the others.
        try:
            saved = load_session(entry)
        except (ExperimentRecordError, OSError) as error:
            skipped.append(f"{entry.name}: {describe_load_error(error)}")
            continue

        # Only named experiments hold study drawings, and time-named sessions or T09 drawings are passed over.
        study_drawings = [drawing for drawing in saved.drawings if drawing.study is not None]
        if saved.session.name is None or not study_drawings:
            passed_over += 1
            continue

        found += [(saved, drawing) for drawing in study_drawings]

    found.sort(key=lambda pair: (pair[0].session.name, pair[1].number))
    return FoundStudyDrawings(drawings=tuple(found), skipped=tuple(skipped), passed_over=passed_over)


def find_missing_reason(record: DrawingRecord) -> str | None:
    """
    Explain why a drawing has no exportable final canvas.

    Args:
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        str | None: Reason the final drawing is missing, or None when usable.
    """
    # Say why a drawing has no final canvas from its record alone, or None when the record names one.
    if record.end is None:
        return NOT_FINISHED_REASON

    if record.end == DrawingEnd.NEW_SESSION:
        return NEW_SESSION_REASON

    if record.end == DrawingEnd.RESTARTED:
        return RESTARTED_REASON

    if record.final_capture is None:
        return NO_FINAL_FRAME_REASON

    final = record.captures[record.final_capture - 1]
    if final.canvas is not None:
        return None

    assert final.failure is not None, "A capture without a canvas has its failure."
    return f"final frame has no canvas: {final.failure.message}"


def plan_export_entry(saved: SavedSession, record: DrawingRecord) -> tuple[ExportEntry, bytes | None]:
    """
    Plan a drawing's export entry and read its usable final canvas.

    Args:
        saved (SavedSession): Loaded session and its artifact location.
        record (DrawingRecord): Record to validate, save, or summarize.

    Returns:
        tuple[ExportEntry, bytes | None]: Planned entry and final canvas bytes, or None when missing.
    """
    assert record.study is not None and saved.session.name is not None, "A study drawing belongs to a named experiment."
    experiment, condition = saved.session.name, record.study.condition
    reason = find_missing_reason(record)
    final = record.captures[record.final_capture - 1] if record.final_capture else None
    canvas = final.canvas if final else None
    source = f"{saved.folder.name}/drawing-{record.number}/{canvas.path}" if canvas else None
    entry = ExportEntry(code=None, experiment=experiment, drawing=record.number, condition=condition, status=ExportStatus.MISSING,
                        reason=reason, final_capture=record.final_capture, source=source,
                        source_sha256=canvas.sha256 if canvas else None, exported_sha256=None)
    if reason is not None:
        status = ExportStatus.RESTARTED if record.end == DrawingEnd.RESTARTED else ExportStatus.MISSING
        return replace(entry, status=status), None

    # Read the canvas only from inside its drawing folder, and only when it still matches its recorded checksum.
    assert canvas is not None, "A drawing with no missing reason has its final canvas."
    drawing_folder = saved.folder / f"drawing-{record.number}"
    target = drawing_folder / canvas.path
    inside = target.resolve().is_relative_to(drawing_folder.resolve())
    payload = target.read_bytes() if inside and target.is_file() else None
    if payload is None or hashlib.sha256(payload).hexdigest() != canvas.sha256:
        return replace(entry, reason=CHANGED_CANVAS_REASON), None

    return replace(entry, status=ExportStatus.EXPORTED), payload


def check_output_folder(runs_dir: Path, output: Path) -> None:
    """
    Reject a nonempty output folder or a destination inside the runs folder.

    Args:
        runs_dir (Path): Directory containing recorded sessions.
        output (Path): Destination export folder.

    Returns:
        None: No return value.
    """
    # An export never replaces or mixes with another one.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ExportError(f"Export folder {output.as_posix()} is not empty. Choose a new folder, since an export never replaces another.")  # noqa: E501

    # A folder in the runs folder would look like a session and block that experiment name.
    if output.resolve().is_relative_to(runs_dir.resolve()):
        raise ExportError(f"Export folder {output.as_posix()} is inside the runs folder, where it would look like a session. Choose a folder outside it, such as one under data/.")  # noqa: E501


def draw_unique_code(make_code: Callable[[], str], used: set[str]) -> str:
    """
    Draw a valid export code not yet used in this export.

    Args:
        make_code (Callable[[], str]): Factory for blinded random codes.
        used (set[str]): Codes already assigned, updated in place.

    Returns:
        str: New valid code also added to the used-code set.
    """
    # Draw again on a collision within this export, and refuse a code that could not name a file safely.
    for _ in range(MAX_CODE_ATTEMPTS):
        code = make_code()
        valid = isinstance(code, str) and len(code) == EXPORT_CODE_LENGTH and all(char in EXPORT_CODE_ALPHABET for char in code)
        if not valid:
            raise ExportError(f"Export code {code!r} is not {EXPORT_CODE_LENGTH} characters of the code alphabet. Use make_export_code.")  # noqa: E501

        if code not in used:
            used.add(code)
            return code

    raise ExportError(f"No unused export code after {MAX_CODE_ATTEMPTS} attempts. Use make_export_code, which draws random codes.")  # noqa: E501


def reencode_png(payload: bytes) -> bytes:
    """
    Re-encode image pixels as PNG without copying source metadata.

    Args:
        payload (bytes): Encoded image bytes.

    Returns:
        bytes: Re-encoded PNG bytes without source metadata.
    """
    # Decode the pixels and encode them again, so no chunk of the recorded file, such as text or a time, is carried over.
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("the final canvas cannot be decoded")

    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise ValueError("the final canvas cannot be encoded as PNG")

    return buffer.tobytes()


def entry_to_row(entry: ExportEntry) -> list[str]:
    """
    Format an export key entry as CSV cells.
    """
    # Write every value as text and a missing value as an empty cell.
    values = (entry.code, entry.experiment, entry.drawing, entry.condition, entry.status, entry.reason, entry.final_capture,
              entry.source, entry.source_sha256, entry.exported_sha256)
    return ["" if value is None else str(value) for value in values]


def write_key_file(path: Path, entries: tuple[ExportEntry, ...]) -> None:
    """
    Write the private mapping from blinded codes to study drawings.

    Args:
        path (Path): File or folder path.
        entries (tuple[ExportEntry, ...]): Planned or completed drawing export entries.

    Returns:
        None: No return value.
    """
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(KEY_COLUMNS)
        writer.writerows(entry_to_row(entry) for entry in entries)


def build_export_record(entries: tuple[ExportEntry, ...], found: FoundStudyDrawings, match: str) -> dict[str, object]:
    """
    Build export provenance and outcome counts.
    """
    counts = {status: sum(entry.status == status for entry in entries) for status in ExportStatus}
    return {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sketchloop_version": encode_value(read_package_version("sketchloop-ai")),
        "image": EXPORTED_IMAGE,
        "match": match,
        "exported": counts[ExportStatus.EXPORTED],
        "missing": counts[ExportStatus.MISSING],
        "restarted": counts[ExportStatus.RESTARTED],
        "passed_over": found.passed_over,
        "skipped": list(found.skipped),
    }


def write_export(folder: Path, entries: tuple[ExportEntry, ...], payloads: dict[str, bytes], record: dict[str, object]) -> None:
    """
    Write blinded drawing files, the private key, and export provenance.

    Args:
        folder (Path): Directory used for this operation.
        entries (tuple[ExportEntry, ...]): Planned or completed drawing export entries.
        payloads (dict[str, bytes]): Blinded codes mapped to encoded PNG bytes.
        record (dict[str, object]): Record to validate, save, or summarize.

    Returns:
        None: No return value.
    """
    # Write the drawings in code order, so the file order carries nothing of the experiments, then the key and the record.
    (folder / DRAWINGS_FOLDER).mkdir()
    for code in sorted(payloads):
        (folder / DRAWINGS_FOLDER / f"{code}.png").write_bytes(payloads[code])

    write_key_file(folder / KEY_FILE, entries)
    (folder / EXPORT_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")


def describe_write_error(step: str, error: Exception) -> str:
    """
    Describe an export write failure with a recovery action and no local paths.
    """
    # An OSError's text names the absolute path, so only its reason is kept.
    reason = describe_load_error(error)
    return f"Cannot write the export while {step}: {reason}. Check free disk space and write access to the export folder, then retry."  # noqa: E501


def code_and_encode(planned: list[tuple[ExportEntry, bytes | None]],
                    make_code: Callable[[], str]) -> tuple[tuple[ExportEntry, ...], dict[str, bytes]]:
    """
    Assign blinded codes and re-encode the exportable canvases.

    Args:
        planned (list[tuple[ExportEntry, bytes | None]]): Export entries paired with usable canvases or None.
        make_code (Callable[[], str]): Factory for blinded random codes.

    Returns:
        tuple[tuple[ExportEntry, ...], dict[str, bytes]]: Export entries and blinded codes mapped to PNG bytes.
    """
    # Give each exportable drawing a fresh code and its re-encoded PNG, keeping missing ones as planned.
    entries, payloads, used = [], {}, set()
    for entry, canvas in planned:
        if canvas is None:
            entries.append(entry)
            continue

        code = draw_unique_code(make_code, used)
        payloads[code] = reencode_png(canvas)
        entries.append(replace(entry, code=code, exported_sha256=hashlib.sha256(payloads[code]).hexdigest()))

    return tuple(entries), payloads


def place_export_folder(temporary: Path, resolved_output: Path) -> None:
    """
    Move a completed staging folder into the resolved destination, preserving an empty current working directory.
    """
    # Removing the process's current working directory fails on POSIX and Windows, so move staged entries into it instead.
    if resolved_output.exists() and Path.cwd().resolve() == resolved_output:
        moved: list[Path] = []
        try:
            for item in temporary.iterdir():
                target = resolved_output / item.name
                item.rename(target)
                moved.append(target)
            temporary.rmdir()
        except BaseException:
            for target in moved:
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
            raise

        return

    # Replace an existing empty output folder, which Windows cannot rename onto directly.
    if resolved_output.exists():
        resolved_output.rmdir()
    temporary.rename(resolved_output)


def export_study_drawings(runs_dir: Path, output: Path, *, match: str = "*",
                          make_code: Callable[[], str] = make_export_code) -> StudyExport:
    """
    Export final study canvases under blinded codes through a temporary folder.

    Args:
        runs_dir (Path): Directory containing recorded sessions.
        output (Path): Destination export folder.
        match (str): Case-insensitive experiment-name glob.
        make_code (Callable[[], str]): Factory for blinded random codes.

    Returns:
        StudyExport: Completed export folder and entries.
    """
    # Refuse an unusable output folder and an export with nothing to hand over, before anything is written.
    found = find_study_drawings(runs_dir, match)
    check_output_folder(runs_dir, output)
    if not found.drawings:
        raise ExportError(f"No study drawings in {runs_dir.as_posix()} match {match!r}. Check --runs-dir and --match.")

    planned = [plan_export_entry(saved, record) for saved, record in found.drawings]
    if all(canvas is None for _, canvas in planned):
        missing = "; ".join(f"{entry.experiment} drawing {entry.drawing}: {entry.reason}" for entry, _ in planned)
        raise ExportError(f"No study drawing has a usable final canvas: {missing}.")

    # Write into a temporary sibling folder and move it into place at the end, so a partial export never looks complete.
    resolved_output = output.resolve()
    temporary = resolved_output.with_name(f"{resolved_output.name}.partial-{secrets.token_hex(4)}")
    step = "re-encoding the drawings"
    try:
        entries, payloads = code_and_encode(planned, make_code)
        step = "creating the folder"
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        step = "writing the files"
        write_export(temporary, entries, payloads, build_export_record(entries, found, match))

        step = "renaming the folder"
        place_export_folder(temporary, resolved_output)
    except BaseException as error:
        # Remove the partial folder, and turn an unexpected failure into one line.
        shutil.rmtree(temporary, ignore_errors=True)
        if isinstance(error, ExportError) or not isinstance(error, OSError | ValueError | cv2.error):
            raise

        raise ExportError(describe_write_error(step, error)) from error

    return StudyExport(folder=output, entries=entries, skipped=found.skipped, passed_over=found.passed_over)

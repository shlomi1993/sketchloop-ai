"""
Experiment store interface with a folder store for real runs and a memory store for tests.
"""

import json
import os

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

from sketchloop.domain import first_line
from sketchloop.experiments.drawings import DRAWING_FILE, DrawingRecord, drawing_to_dict
from sketchloop.experiments.records import (ROUND_FILE, SESSION_FILE, ExperimentNameTakenError, RoundRecord, SessionRecord,
                                            StoreError)
from sketchloop.experiments.serialization import round_to_dict, session_to_dict


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    """
    Write a file through a temporary one in the same folder, so a crash never leaves it half written.

    Args:
        path (Path): Target file.
        payload (bytes): The whole new content.
    """
    # Flush to disk before the rename, so the replaced file is complete even after a power loss.
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)
    except BaseException:
        # Remove the partial temporary file, so a failed save leaves only the previous file.
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Mapping[str, object]) -> None:
    """
    Write JSON through a temporary file in the same folder, so a crash never leaves a half-written record.

    Args:
        path (Path): Target file.
        data (Mapping[str, object]): JSON-ready data.
    """
    # Serialize in one call, which is several times faster than streaming the indented text.
    write_bytes_atomic(path, json.dumps(data, indent=2, allow_nan=False).encode("utf-8"))


def write_files(folder: Path, files: Mapping[str, bytes]) -> None:
    """
    Write each payload to its relative path under the folder, creating subfolders as needed.

    Args:
        folder (Path): Folder the relative paths resolve against.
        files (Mapping[str, bytes]): Payload by relative POSIX path.
    """
    # Create each file's subfolder, and sync each file to disk before the record that names it is written, so a power loss
    # cannot leave a record naming files whose bytes were never stored.
    for path, payload in files.items():
        target_file = folder / path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with target_file.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())


def describe_taken_name(session_id: str) -> str:
    """
    Say that an experiment name is taken and ask for another, in one line.
    """
    return f"An experiment named {session_id} already exists in the runs folder. Choose another name."


class ExperimentStore(ABC):
    """
    Write side of experiment storage: where sessions live, and saving session, round, and drawing records with their files.
    """

    @property
    @abstractmethod
    def root(self) -> Path | None:
        """
        Return the local folder that holds all saved sessions, or None when files are not kept on disk.
        """
        ...

    @abstractmethod
    def locate_session(self, session_id: str) -> Path | None:
        """
        Return the session's folder, which may not exist yet, or None when files are not kept on disk.
        """
        ...

    @abstractmethod
    def locate_round(self, session_id: str, number: int) -> Path | None:
        """
        Return the round's folder, or None when files are not kept on disk.
        """
        ...

    @abstractmethod
    def locate_drawing(self, session_id: str, number: int) -> Path | None:
        """
        Return the drawing's folder, or None when files are not kept on disk.
        """
        ...

    @abstractmethod
    def claim_session(self, session_id: str) -> None:
        """
        Reserve a named session before anything of it is saved, raising ExperimentNameTakenError when the name is in use.
        """
        ...

    @abstractmethod
    def save_session(self, record: SessionRecord) -> None:
        """
        Create the session and save its record, raising StoreError when it cannot.
        """
        ...

    @abstractmethod
    def save_files(self, session_id: str, number: int, files: Mapping[str, bytes]) -> None:
        """
        Save a round's files without its record, so the session can time saving before it writes the record.

        Args:
            session_id (str): Session the round belongs to.
            number (int): Round number.
            files (Mapping[str, bytes]): Payload by relative POSIX path.
        """
        ...

    @abstractmethod
    def save_round(self, session_id: str, record: RoundRecord, files: Mapping[str, bytes]) -> None:
        """
        Save the files, then the record, replacing an earlier record of the same round number.

        Args:
            session_id (str): Session the round belongs to.
            record (RoundRecord): Round record to save.
            files (Mapping[str, bytes]): Payload by relative POSIX path, empty to replace only the record.
        """
        ...

    @abstractmethod
    def save_drawing(self, session_id: str, record: DrawingRecord, files: Mapping[str, bytes]) -> None:
        """
        Save the files, then the record, replacing an earlier record of the same drawing number.

        Args:
            session_id (str): Session the drawing belongs to.
            record (DrawingRecord): Drawing record to save.
            files (Mapping[str, bytes]): Payload by POSIX path relative to the drawing folder, empty to replace only the record.
        """
        ...


class FolderStore(ExperimentStore):
    """
    Store that keeps each session in a folder under the runs folder, with session.json and round-<n>/round.json.
    """

    def __init__(self, runs_dir: Path) -> None:
        """
        Keep the root folder used for session records and artifacts.
        """
        self.runs_dir = runs_dir

    @property
    def root(self) -> Path | None:
        """
        Return the runs folder.
        """
        return self.runs_dir

    def locate_session(self, session_id: str) -> Path | None:
        """
        Return the session's folder under the runs folder.
        """
        return self.runs_dir / session_id

    def locate_round(self, session_id: str, number: int) -> Path | None:
        """
        Return the round's folder inside its session folder.
        """
        return self.runs_dir / session_id / f"round-{number}"

    def locate_drawing(self, session_id: str, number: int) -> Path | None:
        """
        Return the drawing's folder inside its session folder.
        """
        return self.runs_dir / session_id / f"drawing-{number}"

    @contextmanager
    def _report_failure(self, target: Path) -> Generator[None, None, None]:
        """
        Wrap a storage failure in a recoverable error without exposing absolute paths.

        Args:
            target (Path): Record or artifact path being written.

        Returns:
            Generator[None, None, None]: Context yielding no value and translating storage failures.
        """
        # Name the file relative to the runs folder, which keeps user names out of the message.
        try:
            yield
        except OSError as error:
            label = target.relative_to(self.runs_dir).as_posix()
            reason = error.strerror or type(error).__name__
            message = f"Cannot save {label}: {reason}. Free disk space or check write access to the runs folder, then retry."
            raise StoreError(message) from error
        except (TypeError, ValueError) as error:
            label = target.relative_to(self.runs_dir).as_posix()
            raise StoreError(f"Cannot save {label}: {first_line(error)}. Check the record values, then retry.") from error

    def claim_session(self, session_id: str) -> None:
        """
        Create the named session's folder, refusing a name equal, ignoring case, to any entry of the runs folder.

        Args:
            session_id (str): Experiment name that becomes the session folder's name.
        """
        # Compare ignoring case, so the check behaves the same on case-insensitive macOS and Windows as on Linux.
        folder = self.runs_dir / session_id
        with self._report_failure(folder):
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            taken = any(entry.name.lower() == session_id.lower() for entry in self.runs_dir.iterdir())

            # Create the folder exclusively, which also catches another process claiming the name after the check.
            try:
                if not taken:
                    folder.mkdir()
            except FileExistsError:
                taken = True

        if taken:
            raise ExperimentNameTakenError(describe_taken_name(session_id))

    def save_session(self, record: SessionRecord) -> None:
        """
        Create the session folder and atomically write session.json.

        Args:
            record (SessionRecord): Session record to save.
        """
        folder = self.runs_dir / record.session_id
        with self._report_failure(folder / SESSION_FILE):
            folder.mkdir(parents=True, exist_ok=True)
            write_json_atomic(folder / SESSION_FILE, session_to_dict(record))

    def save_files(self, session_id: str, number: int, files: Mapping[str, bytes]) -> None:
        """
        Write a round's files one at a time, so a failure names the file that could not be saved.

        Args:
            session_id (str): Session the round belongs to.
            number (int): Round number.
            files (Mapping[str, bytes]): Payload by relative POSIX path.
        """
        round_folder = self.runs_dir / session_id / f"round-{number}"
        for path, payload in files.items():
            with self._report_failure(round_folder / path):
                write_files(round_folder, {path: payload})

    def save_round(self, session_id: str, record: RoundRecord, files: Mapping[str, bytes]) -> None:
        """
        Write the round's files, then atomically write round.json, so the record never names an unsaved file.

        Args:
            session_id (str): Session the round belongs to.
            record (RoundRecord): Round record to save.
            files (Mapping[str, bytes]): Payload by relative POSIX path, empty to replace only the record.
        """
        # Write the files first, and the record last.
        round_folder = self.runs_dir / session_id / f"round-{record.number}"
        self.save_files(session_id, record.number, files)
        with self._report_failure(round_folder / ROUND_FILE):
            round_folder.mkdir(parents=True, exist_ok=True)
            write_json_atomic(round_folder / ROUND_FILE, round_to_dict(record))

    def save_drawing(self, session_id: str, record: DrawingRecord, files: Mapping[str, bytes]) -> None:
        """
        Write the drawing's files one at a time, then atomically write drawing.json, so the record never names an unsaved file.

        Args:
            session_id (str): Session the drawing belongs to.
            record (DrawingRecord): Drawing record to save.
            files (Mapping[str, bytes]): Payload by POSIX path relative to the drawing folder, empty to replace only the record.
        """
        # Write the files first, each named in its own error, and the record last.
        drawing_folder = self.runs_dir / session_id / f"drawing-{record.number}"
        for path, payload in files.items():
            with self._report_failure(drawing_folder / path):
                write_files(drawing_folder, {path: payload})

        with self._report_failure(drawing_folder / DRAWING_FILE):
            drawing_folder.mkdir(parents=True, exist_ok=True)
            write_json_atomic(drawing_folder / DRAWING_FILE, drawing_to_dict(record))


class MemoryStore(ExperimentStore):
    """
    Store that keeps records and file bytes in process memory, for tests and library callers that need no files.
    """

    def __init__(self) -> None:
        """
        Create empty in-memory record and artifact collections.

        Returns:
            None: No return value.
        """
        self.sessions: dict[str, SessionRecord] = {}
        self.rounds: dict[tuple[str, int], RoundRecord] = {}
        self.files: dict[tuple[str, int, str], bytes] = {}
        self.claimed: set[str] = set()
        self.drawings: dict[tuple[str, int], DrawingRecord] = {}
        self.drawing_files: dict[tuple[str, int, str], bytes] = {}

    @property
    def root(self) -> Path | None:
        """
        Return None, since no files are kept on disk.
        """
        return None

    def locate_session(self, session_id: str) -> Path | None:
        """
        Return None, since sessions have no folder.
        """
        return None

    def locate_round(self, session_id: str, number: int) -> Path | None:
        """
        Return None, since rounds have no folder.
        """
        return None

    def locate_drawing(self, session_id: str, number: int) -> Path | None:
        """
        Return None, since drawings have no folder.
        """
        return None

    def claim_session(self, session_id: str) -> None:
        """
        Reserve the name, refusing one equal, ignoring case, to a kept or claimed session.
        """
        if session_id.lower() in {name.lower() for name in self.claimed | set(self.sessions)}:
            raise ExperimentNameTakenError(describe_taken_name(session_id))

        self.claimed.add(session_id)

    def _check_encodable(self, label: str, encode: Callable[[], Mapping[str, object]]) -> None:
        """
        Verify record data can be encoded before changing stored artifacts.

        Args:
            label (str): Field or image label used in errors.
            encode (Callable[[], Mapping[str, object]]): Callable producing JSON-ready record data.

        Returns:
            None: No return value.
        """
        # Encode as the folder store would, discarding the text, so a record it could not write fails here too.
        try:
            json.dumps(encode(), allow_nan=False)
        except (TypeError, ValueError) as error:
            raise StoreError(f"Cannot keep {label}: {first_line(error)}. Check the record values, then retry.") from error

    def save_session(self, record: SessionRecord) -> None:
        """
        Keep the session record after checking that it encodes as JSON.

        Args:
            record (SessionRecord): Session record to keep.
        """
        self._check_encodable(f"{record.session_id}/{SESSION_FILE}", lambda: session_to_dict(record))
        self.sessions[record.session_id] = record

    def save_files(self, session_id: str, number: int, files: Mapping[str, bytes]) -> None:
        """
        Keep a round's file bytes without its record.

        Args:
            session_id (str): Session the round belongs to.
            number (int): Round number.
            files (Mapping[str, bytes]): Payload by relative POSIX path.
        """
        self.files |= {(session_id, number, path): payload for path, payload in files.items()}

    def save_round(self, session_id: str, record: RoundRecord, files: Mapping[str, bytes]) -> None:
        """
        Keep the round's files, then its record, replacing an earlier record of the same round number.

        Args:
            session_id (str): Session the round belongs to.
            record (RoundRecord): Round record to keep.
            files (Mapping[str, bytes]): Payload by relative POSIX path, empty to replace only the record.
        """
        self.save_files(session_id, record.number, files)
        self._check_encodable(f"{session_id}/round-{record.number}/{ROUND_FILE}", lambda: round_to_dict(record))
        self.rounds[(session_id, record.number)] = record

    def save_drawing(self, session_id: str, record: DrawingRecord, files: Mapping[str, bytes]) -> None:
        """
        Keep the drawing's files, then its record, replacing an earlier record of the same drawing number.

        Args:
            session_id (str): Session the drawing belongs to.
            record (DrawingRecord): Drawing record to keep.
            files (Mapping[str, bytes]): Payload by POSIX path relative to the drawing folder, empty to replace only the record.
        """
        self.drawing_files |= {(session_id, record.number, path): payload for path, payload in files.items()}
        self._check_encodable(f"{session_id}/drawing-{record.number}/{DRAWING_FILE}", lambda: drawing_to_dict(record))
        self.drawings[(session_id, record.number)] = record

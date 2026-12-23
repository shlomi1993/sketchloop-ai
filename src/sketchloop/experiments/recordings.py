"""
Saves research recordings: the camera frame and the sketch view as the page showed it, one timestamped pair per interval.
"""

import json
import numpy as np
import threading
import time

from collections.abc import Callable
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Final

from sketchloop.capture import encode_frame_jpeg
from sketchloop.experiments.records import RECORDINGS_FOLDER
from sketchloop.experiments.stores import write_bytes_atomic, write_json_atomic


RECORDING_FILE: Final = "recording.json"  # The recording's summary, rewritten at its start and end
FRAMES_FILE: Final = "frames.jsonl"  # One line per saved frame pair, appended as it is saved
RECORDING_SCHEMA_VERSION: Final = 1
RECORDING_INTERVAL_SECONDS: Final = 1.0  # Shortest time between two saved frame pairs
CAMERA_JPEG_QUALITY: Final = 90  # JPEG quality of camera frames, as drawing captures keep them


class RecordingEnd(StrEnum):
    """
    How a recording ended.
    """
    STOPPED = "stopped"  # The experimenter chose Stream or Off
    SERVER_STOPPED = "server_stopped"  # The server stopped during the recording
    FAILED = "failed"  # A frame could not be saved, so the recording stopped


def name_recording_folder(runs_dir: Path, started_at: datetime) -> Path:
    """
    Choose a new folder for a recording, named by its UTC start time, with a number added when that name is taken.
    """
    base = runs_dir / RECORDINGS_FOLDER / f"recording-{started_at:%Y%m%d-%H%M%S}"
    folder, suffix = base, 2
    while folder.exists():
        folder, suffix = base.with_name(f"{base.name}-{suffix}"), suffix + 1
    return folder


class FrameRecorder:
    """
    One recording's folder, which keeps at most one camera and sketch pair per interval until it is stopped.
    """

    def __init__(self, runs_dir: Path, interval_seconds: float = RECORDING_INTERVAL_SECONDS, *,
                 clock: Callable[[], float] = time.monotonic, now: Callable[[], datetime] | None = None) -> None:
        """
        Create the recording's folder and write its summary.

        Args:
            runs_dir (Path): Runs folder that holds the recordings folder.
            interval_seconds (float, optional): Shortest time between two saved pairs. Defaults to RECORDING_INTERVAL_SECONDS.
            clock (Callable[[], float], optional): Monotonic clock in seconds. Defaults to time.monotonic.
            now (Callable[[], datetime] | None, optional): Current UTC time, or None for the system clock. Defaults to None.
        """
        self._lock = threading.Lock()
        self._clock = clock
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.interval_seconds = interval_seconds
        self.started_at = self._now()
        self._start_clock = clock()
        self._last_saved_clock: float | None = None
        self.frame_count = 0
        self.end: RecordingEnd | None = None

        # Make the folder and its two image folders, then record that the recording started.
        self.folder = name_recording_folder(runs_dir, self.started_at)
        (self.folder / "camera").mkdir(parents=True)
        (self.folder / "sketch").mkdir()
        self._write_summary(None)

    def _write_summary(self, ended_at: datetime | None) -> None:
        """
        Write the recording's summary, with its end once it has one.
        """
        summary = {
            "schema_version": RECORDING_SCHEMA_VERSION,
            "started_at": self.started_at.isoformat(),
            "ended_at": None if ended_at is None else ended_at.isoformat(),
            "end": None if self.end is None else str(self.end),
            "interval_seconds": self.interval_seconds,
            "frame_count": self.frame_count,
            "camera_jpeg_quality": CAMERA_JPEG_QUALITY,
        }
        write_json_atomic(self.folder / RECORDING_FILE, summary)

    def record(self, camera: np.ndarray, sketch_png: bytes | None, *, frame_age_seconds: float,
               drawing: tuple[str | None, int] | None) -> bool:
        """
        Save the camera frame and the sketch view as the next pair, unless the last pair is newer than the interval.

        Args:
            camera (np.ndarray): Camera frame in BGR order, as the browser sent it.
            sketch_png (bytes | None): Sketch view's PNG as the page showed it, or None when no paper was found.
            frame_age_seconds (float): Seconds since the camera frame arrived.
            drawing (tuple[str | None, int] | None): Open drawing's experiment and number, or None outside a drawing.

        Returns:
            bool: Whether the pair was saved.
        """
        with self._lock:
            moment = self._clock()
            is_due = self._last_saved_clock is None or moment - self._last_saved_clock >= self.interval_seconds
            if self.end is not None or not is_due:
                return False

            # Save both images first, so an index line always names files that exist.
            number = self.frame_count + 1
            camera_path = f"camera/frame-{number:05d}.jpg"
            write_bytes_atomic(self.folder / camera_path, encode_frame_jpeg(camera, CAMERA_JPEG_QUALITY)[1])
            sketch_path = None
            if sketch_png is not None:
                sketch_path = f"sketch/frame-{number:05d}.png"
                write_bytes_atomic(self.folder / sketch_path, sketch_png)

            # Append the pair's line, so a recording cut off by a crash keeps every pair saved before it.
            line = {
                "frame": number,
                "at": self._now().isoformat(),
                "seconds_since_start": round(moment - self._start_clock, 3),
                "frame_age_seconds": round(frame_age_seconds, 3),
                "camera": camera_path,
                "sketch": sketch_path,
                "drawing": None if drawing is None else {"experiment": drawing[0], "number": drawing[1]},
            }
            with (self.folder / FRAMES_FILE).open("a", encoding="utf-8") as file:
                file.write(json.dumps(line) + "\n")
            self.frame_count, self._last_saved_clock = number, moment
            return True

    def stop(self, end: RecordingEnd) -> None:
        """
        End the recording and write its summary with the end, doing nothing when it already ended.
        """
        with self._lock:
            if self.end is not None:
                return

            self.end = end
            self._write_summary(self._now())

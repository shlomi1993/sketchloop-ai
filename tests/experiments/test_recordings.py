"""
Tests that research recordings keep one timestamped camera and sketch pair per interval, and record how they ended.
"""

import cv2
import json
import numpy as np
import pytest

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sketchloop.experiments.recordings import (FRAMES_FILE, RECORDING_FILE, RECORDINGS_FOLDER, FrameRecorder,
                                               RecordingEnd)


START: datetime = datetime(2026, 12, 23, 9, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    """
    A monotonic clock and a UTC clock that move only when a test moves them.
    """

    def __init__(self) -> None:
        """
        Start both clocks at the test's start.
        """
        self.seconds = 100.0

    def monotonic(self) -> float:
        """
        Return the monotonic time in seconds.
        """
        return self.seconds

    def now(self) -> datetime:
        """
        Return the UTC time that matches the monotonic time.
        """
        return START + timedelta(seconds=self.seconds - 100.0)


def make_sketch_png() -> bytes:
    """
    Provide a small white PNG standing in for the sketch view.
    """
    return cv2.imencode(".png", np.full((36, 51), 255, np.uint8))[1].tobytes()


def read_lines(folder: Path) -> list[dict[str, Any]]:
    """
    Read a recording's index lines.
    """
    return [json.loads(line) for line in (folder / FRAMES_FILE).read_text(encoding="utf-8").splitlines()]


@pytest.mark.sanity
def test_recorder_keeps_one_pair_per_interval_with_its_times_and_drawing(tmp_path: Path) -> None:
    """
    Pairs offered faster than the interval are skipped, and each saved pair names its files, times, and drawing.
    """
    clock = FakeClock()
    recorder = FrameRecorder(tmp_path, 1.0, clock=clock.monotonic, now=clock.now)
    camera = np.zeros((48, 64, 3), np.uint8)
    saved = []
    for step_seconds, sketch, drawing in ((0.0, make_sketch_png(), None), (0.5, make_sketch_png(), None),
                                          (1.0, None, ("p1_car", 1))):
        clock.seconds += step_seconds
        saved.append(recorder.record(camera, sketch, frame_age_seconds=0.2, drawing=drawing))

    # The second pair came half an interval after the first, so only the first and third were saved.
    assert saved == [True, False, True], f"Expected one pair per interval, got {saved}"
    assert recorder.folder == tmp_path / RECORDINGS_FOLDER / "recording-20261223-090000", f"Bad folder {recorder.folder}"

    # Each line names its files, its times, and the open drawing, and a missing sketch is null with no file.
    lines = read_lines(recorder.folder)
    assert [line["frame"] for line in lines] == [1, 2], f"Expected frames 1 and 2, got {lines}"
    assert lines[1]["seconds_since_start"] == 1.5 and lines[1]["at"] == "2026-12-23T09:00:01.500000+00:00", f"Bad {lines[1]}"
    assert lines[0]["sketch"] == "sketch/frame-00001.png" and lines[1]["sketch"] is None, f"Bad sketch paths {lines}"
    assert lines[1]["drawing"] == {"experiment": "p1_car", "number": 1} and lines[0]["drawing"] is None, f"Bad drawings {lines}"
    files = sorted(path.relative_to(recorder.folder).as_posix() for path in recorder.folder.rglob("*.*"))
    expected = ["camera/frame-00001.jpg", "camera/frame-00002.jpg", FRAMES_FILE, RECORDING_FILE, "sketch/frame-00001.png"]
    assert files == expected, f"Unexpected files {files}"


@pytest.mark.sanity
def test_recorder_writes_its_end_once_and_saves_nothing_after(tmp_path: Path) -> None:
    """
    Stopping writes the end and frame count, a second stop changes nothing, and later pairs are refused.
    """
    clock = FakeClock()
    recorder = FrameRecorder(tmp_path, 1.0, clock=clock.monotonic, now=clock.now)
    summary = json.loads((recorder.folder / RECORDING_FILE).read_text(encoding="utf-8"))

    # A new recording's summary has a start and no end.
    assert summary["ended_at"] is None and summary["end"] is None, f"A new recording must have no end, got {summary}"
    recorder.record(np.zeros((8, 8, 3), np.uint8), None, frame_age_seconds=0.0, drawing=None)
    clock.seconds += 5.0
    recorder.stop(RecordingEnd.STOPPED)
    recorder.stop(RecordingEnd.SERVER_STOPPED)
    clock.seconds += 5.0
    later = recorder.record(np.zeros((8, 8, 3), np.uint8), None, frame_age_seconds=0.0, drawing=None)

    # The first stop wins, its time and count are saved, and the stopped recorder keeps no more pairs.
    summary = json.loads((recorder.folder / RECORDING_FILE).read_text(encoding="utf-8"))
    assert summary["end"] == "stopped" and summary["frame_count"] == 1, f"Bad summary {summary}"
    assert summary["ended_at"] == "2026-12-23T09:00:05+00:00", f"Bad end time {summary['ended_at']}"
    assert later is False and len(read_lines(recorder.folder)) == 1, "A stopped recording must save nothing more"


@pytest.mark.sanity
def test_recordings_started_in_the_same_second_get_their_own_folders(tmp_path: Path) -> None:
    """
    A second recording in the same second gets a numbered folder instead of sharing the first one's.
    """
    clock = FakeClock()
    first = FrameRecorder(tmp_path, clock=clock.monotonic, now=clock.now)
    second = FrameRecorder(tmp_path, clock=clock.monotonic, now=clock.now)

    # Both folders exist, and the second carries a number.
    assert second.folder.name == f"{first.folder.name}-2", f"Expected a numbered folder, got {second.folder.name}"

"""
Tests for the holder of the page's newest frame, the sheet held between frames, and the latest frame's canvas.
"""

import numpy as np
import pytest

from sketchloop.app.frames import FrameHolder, FrameInput
from sketchloop.domain import SketchSource

CANVAS_SIZE = (320, 240)


@pytest.mark.sanity
def test_newest_frame_is_kept_aged_and_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The newest webcam frame ages by the time since it arrived, and a new drawing starts without one.
    """
    holder, clock = FrameHolder(), iter([100.0, 102.5])
    monkeypatch.setattr("sketchloop.app.frames.time.monotonic", lambda: next(clock))
    frame = FrameInput(sketch=np.full((40, 60, 3), 255, np.uint8), source=SketchSource.WEBCAM, rotation=90, frame_age_seconds=0.5)

    # Before any frame, nothing can be taken.
    assert holder.newest is None and holder.take_newest() is None, "Expected no frame before one arrives"

    # The kept frame is the one the page sent, aged by the 2.5 s since it arrived.
    holder.remember(frame)
    live = holder.take_newest()
    assert holder.newest is frame, "Expected the remembered frame to be the newest"
    assert live is not None and live.frame_age_seconds == pytest.approx(3.0), f"Expected an age of 3 s, got {live}"
    assert (live.source, live.rotation) == (SketchSource.WEBCAM, 90), f"Expected the frame's source and rotation, got {live}"

    # Forgetting it leaves nothing to take.
    holder.forget_newest()
    assert holder.newest is None and holder.take_newest() is None, "Expected the newest frame to be forgotten"


@pytest.mark.sanity
def test_sheet_is_forgotten_only_when_the_setup_changes() -> None:
    """
    The held sheet is forgotten when the source, rotation, or canvas size changes, and kept for another frame alike.
    """
    holder = FrameHolder()
    first, second = np.zeros((40, 60, 3), np.uint8), np.ones((40, 60, 3), np.uint8)

    # A first setup and a new frame from the same webcam setup forget the sheet once.
    holder.follow_setup(first, 0, CANVAS_SIZE)
    holder.follow_setup(second, 0, CANVAS_SIZE)
    assert holder.stabilizer.resets == 1, f"Expected one reset for one setup, got {holder.stabilizer.resets}"

    # A new rotation forgets it again.
    holder.follow_setup(second, 90, CANVAS_SIZE)
    assert holder.stabilizer.resets == 2, f"Expected a reset for a new rotation, got {holder.stabilizer.resets}"


@pytest.mark.sanity
def test_canvas_is_reused_for_the_same_frame_until_the_sheet_is_forgotten(sheet_frame: np.ndarray) -> None:
    """
    The same frame and settings share one canvas, while a new frame or a forgotten sheet makes another.
    """
    holder = FrameHolder()
    canvas = holder.make_canvas(sheet_frame, 0, CANVAS_SIZE, None)

    # The same array with the same settings gives the same canvas.
    assert holder.make_canvas(sheet_frame, 0, CANVAS_SIZE, None) is canvas, "Expected the same frame's canvas to be reused"

    # A copy of the frame is a new frame and gets a new canvas.
    assert holder.make_canvas(sheet_frame.copy(), 0, CANVAS_SIZE, None) is not canvas, "Expected a new frame to get a canvas"

    # Forgetting the sheet makes the next canvas anew.
    latest = holder.make_canvas(sheet_frame, 0, CANVAS_SIZE, None)
    holder.forget_sheet()
    assert holder.make_canvas(sheet_frame, 0, CANVAS_SIZE, None) is not latest, "Expected a new canvas after a reset"

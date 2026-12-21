"""
Tests of palm decoding and of telling whether a palm lies on the sheet, with a stand-in detector instead of the model.
"""

import numpy as np
import pytest

from pathlib import Path

from sketchloop.domain import SketchLoopError
from sketchloop.hands import (PALM_INPUT_PIXELS, HandDetector, Palm, PalmDetector, StillPalmFilter, decode_palms,
                              find_hand_on_sheet, letterbox_frame, make_palm_anchors)
from sketchloop.preprocessing import SheetGeometry


class FixedPalmDetector(HandDetector):
    """
    Test-only detector that finds one palm at a fixed point and remembers the frame it was given.
    """

    def __init__(self, center: tuple[float, float]) -> None:
        """
        Place the palm.
        """
        self.center = center
        self.frames: list[np.ndarray] = []

    def find_palms(self, frame: np.ndarray) -> tuple[Palm, ...]:
        """
        Remember the frame and return the fixed palm.
        """
        self.frames.append(frame)
        return (Palm(center=self.center, score=0.9),)


@pytest.mark.sanity
def test_decoded_palms_land_in_frame_pixels() -> None:
    """
    A confident anchor becomes a palm at its center in the frame's own pixels, past the letterbox, and a weak one is dropped.
    """
    anchors = make_palm_anchors()
    model_input, scale, padding = letterbox_frame(np.zeros((300, 600, 3), dtype=np.uint8))

    # The model's two grids give 2016 anchors, and a wide frame is padded above and below into the square input.
    layout = (len(anchors), model_input.shape, round(scale, 2), padding)
    assert layout == (2016, (1, PALM_INPUT_PIXELS, PALM_INPUT_PIXELS, 3), 0.32, (0, 48)), f"Unexpected input {layout}"

    # Anchor 0 sits at input pixel (4, 4), so a 4 px offset puts the palm at input (8, 8), above the frame's top edge.
    logits = np.full(len(anchors), -5.0)
    logits[[0, 1000]] = (3.0, -0.5)
    box_deltas = np.zeros((len(anchors), 18), dtype=np.float32)
    box_deltas[0, :2] = 4.0
    palms = decode_palms(box_deltas, logits, anchors, scale, padding)
    found = [(round(palm.center[0], 1), round(palm.center[1], 1), round(palm.score, 2)) for palm in palms]
    assert found == [(25.0, -125.0, 0.95)], f"Expected one palm in frame pixels, got {found}"


@pytest.mark.sanity
def test_a_palm_counts_only_on_the_sheet_of_the_turned_and_cut_frame(tmp_path: Path) -> None:
    """
    The frame is turned and cut as the canvas was before the detector sees it, and only a palm inside the sheet counts.
    """
    corners = ((10.0, 10.0), (90.0, 10.0), (90.0, 70.0), (10.0, 70.0))
    sheet = SheetGeometry(frame_width=100, frame_height=80, rotation=180, corners=corners, tilt_degrees=0.0, crop=None)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[-1, -1] = 255
    inside, outside = FixedPalmDetector((50.0, 40.0)), FixedPalmDetector((95.0, 40.0))

    # The detector gets the frame turned upright, then cut to the focus area, so its last pixel is now near the top left.
    on_sheet = find_hand_on_sheet(inside, frame, 180, (0.0, 0.0, 0.5, 0.4), sheet)
    seen = inside.frames[0]
    assert seen.shape == (80, 100, 3) and seen[0, 0, 0] == 255, f"Expected the turned focus area, got {seen.shape}"

    # A palm inside the corners counts, one beside the sheet does not, and the sheet's box stands in for hidden corners.
    boxed = SheetGeometry(frame_width=100, frame_height=80, rotation=0, corners=None, tilt_degrees=0.0, crop=(0, 0, 100, 80))
    counted = (on_sheet, find_hand_on_sheet(outside, frame, 180, None, sheet), find_hand_on_sheet(outside, frame, 0, None, boxed))
    assert counted == (True, False, True), f"Expected inside, beside, and inside the box, got {counted}"

    # Without the downloaded model, the detector says how to get it.
    with pytest.raises(SketchLoopError, match="download_models.py --models palm"):
        PalmDetector(tmp_path)


@pytest.mark.sanity
def test_a_palm_that_stays_at_its_spot_is_dropped_but_a_moving_one_is_kept() -> None:
    """
    A palm found at the same spot for four seconds is dropped as still, a palm that moved on is kept, and a spot is forgotten
    once its palms are older than the memory.
    """
    detector = FixedPalmDetector((50.0, 40.0))
    clock = [0.0]
    still_filter = StillPalmFilter(detector, clock=lambda: clock[0])
    frame = np.zeros((80, 100, 3), dtype=np.uint8)

    # Seen at one spot every second, the palm counts for its first four seconds and then no longer.
    kept = []
    for _ in range(6):
        kept.append(len(still_filter.find_palms(frame)))
        clock[0] += 1.0
    assert kept == [1, 1, 1, 1, 0, 0], f"Expected the still palm dropped after four seconds, got {kept}"

    # A palm beside the old spot, past the reach of 3 px in this frame, is new and counts.
    detector.center = (60.0, 40.0)
    moved = len(still_filter.find_palms(frame))
    assert moved == 1, f"Expected the moved palm kept, got {moved}"

    # After the memory's 30 s with no palm, the first spot is forgotten and a palm there counts again.
    clock[0] += 31.0
    detector.center = (50.0, 40.0)
    returned = len(still_filter.find_palms(frame))
    assert returned == 1, f"Expected a palm at a forgotten spot kept, got {returned}"


@pytest.mark.sanity
def test_is_on_sheet_maps_upright_point_into_tilted_cornerless_crop() -> None:
    """
    A palm on a tilted cornerless sheet is checked against the tilt-straightened crop rather than upright coordinates.
    """
    from sketchloop.hands import is_on_sheet
    from sketchloop.preprocessing import SheetGeometry, build_tilt_matrix

    matrix, _, _ = build_tilt_matrix(640, 480, 20.0)
    cx = int(round(matrix[0, 0] * 320.0 + matrix[0, 1] * 190.0 + matrix[0, 2]))
    cy = int(round(matrix[1, 0] * 320.0 + matrix[1, 1] * 190.0 + matrix[1, 2]))
    geometry = SheetGeometry(frame_width=640, frame_height=480, rotation=0, corners=None, tilt_degrees=20.0,
                             crop=(cx - 50, cy - 50, 100, 100))

    # The point at the sheet center maps inside the tilted crop, while a far point stays outside.
    assert is_on_sheet((320.0, 190.0), geometry), "Center of a tilted cornerless sheet must register on the sheet"
    assert not is_on_sheet((20.0, 20.0), geometry), "A corner far off the sheet must stay outside"

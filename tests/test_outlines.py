"""
Tests of the outlines traced from hidden images, on synthetic pictures of an object.
"""

import cv2
import numpy as np
import pytest

from sketchloop.line_parts import LinePartParams
from sketchloop.outlines import draw_new_outlines, trace_outlines


BODY = ((100, 120), (400, 220))  # Corners of the object's body, which the sketch already has
WHEEL_CENTER, WHEEL_RADIUS = (180, 260), 35  # A wheel below the body that the sketch lacks
EVERYWHERE = np.full((360, 512), 255, dtype=np.uint8)


def make_picture() -> tuple[np.ndarray, np.ndarray]:
    """
    Make a red body with a dark wheel on a ground line over white, and the sketch of the body alone, black on white.
    """
    picture = np.full((360, 512, 3), 255, dtype=np.uint8)
    cv2.line(picture, (40, 296), (470, 296), (120, 120, 120), 3)
    cv2.rectangle(picture, *BODY, (40, 40, 200), -1)
    cv2.circle(picture, WHEEL_CENTER, WHEEL_RADIUS, (30, 30, 30), -1)
    sketch = np.full((360, 512), 255, dtype=np.uint8)
    cv2.rectangle(sketch, *BODY, 0, 3)
    return picture, sketch


@pytest.mark.sanity
@pytest.mark.parametrize("shrink", [1, 3], ids=["large", "small"])
def test_outlines_show_the_missing_part_without_the_sketch_or_the_ground(shrink: int) -> None:
    """
    The wheel's outline is drawn where it lies, large or small, while the body's own strokes and the ground line are not.
    """
    picture, sketch = make_picture()
    if shrink > 1:
        matrix = np.float32([[1 / shrink, 0, 0], [0, 1 / shrink, 0]])
        picture = cv2.warpAffine(picture, matrix, (512, 360), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        sketch = cv2.warpAffine(sketch, matrix, (512, 360), flags=cv2.INTER_AREA, borderValue=255)

    strokes = np.where(sketch < 128, 255, 0).astype(np.uint8)
    mask = draw_new_outlines(trace_outlines(picture, sketch), strokes, EVERYWHERE, LinePartParams())
    rows, columns = np.nonzero(mask)
    assert len(rows), "The wheel's outline must be drawn"

    # Every line lies on the wheel's edge, so neither the body nor the ground line is drawn.
    center, radius = (WHEEL_CENTER[0] / shrink, WHEEL_CENTER[1] / shrink), WHEEL_RADIUS / shrink
    away = np.abs(np.hypot(columns - center[0], rows - center[1]) - radius)
    assert away.max() <= 5, f"Lines must follow the wheel's edge, but one lies {away.max():.1f} px from it"

    # Most of the wheel below the body is drawn, with a gap where it touches the ground line.
    angles = np.degrees(np.arctan2(rows - center[1], columns - center[0])) % 360
    covered = len(np.unique(angles[(angles > 10) & (angles < 170)] // 10))
    assert covered >= 9, f"Expected most of the wheel's lower half, got {covered} of 16 sectors"


@pytest.mark.sanity
def test_outlines_stay_inside_the_area_and_need_an_object() -> None:
    """
    Lines are cut at the asked area's edge, and an empty picture or sketch gives none.
    """
    picture, sketch = make_picture()
    strokes = np.where(sketch < 128, 255, 0).astype(np.uint8)
    area = np.zeros((360, 512), dtype=np.uint8)
    area[230:, :180] = 255
    mask = draw_new_outlines(trace_outlines(picture, sketch), strokes, area, LinePartParams())
    assert mask.any() and not mask[area == 0].any(), "Lines must show inside the area only"

    # Without an object or a sketch there is nothing to trace, and drawing no lines gives an empty mask.
    blank = np.full_like(sketch, 255)
    assert trace_outlines(np.full_like(picture, 255), sketch) == (), "A white picture has no outlines"
    assert trace_outlines(picture, blank) == (), "An empty sketch has no outlines to continue"
    assert not draw_new_outlines((), strokes, EVERYWHERE, LinePartParams()).any(), "No outlines must draw nothing"

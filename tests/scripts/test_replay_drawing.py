"""
Tests of the drawing replay script: activity between saved captures, settles at the saved captures' pace, and resets.
"""

import numpy as np
import pytest

from replay_drawing import Frame, find_resets, find_settles, measure_activity


def make_frame(capture: int, seconds: float, boxes: list[tuple[int, int, int, int]]) -> Frame:
    """
    Build a frame whose strokes are the outlines of the given boxes, as top, left, bottom, right, with nothing hidden.
    """
    strokes = np.zeros((200, 200), np.uint8)
    for top, left, bottom, right in boxes:
        strokes[top:bottom, left] = strokes[top:bottom, right] = strokes[top, left:right] = strokes[bottom, left:right] = 255
    return Frame(capture, seconds, strokes, np.zeros((200, 200), bool))


@pytest.mark.sanity
def test_activity_counts_only_strokes_that_moved() -> None:
    """
    Unchanged strokes count no activity, and a new box counts its outline's pixels.
    """
    box, new_box = (20, 20, 60, 60), (100, 100, 150, 150)
    moved = measure_activity([make_frame(1, 0.0, [box]), make_frame(2, 2.0, [box]), make_frame(3, 4.0, [box, new_box])])

    # The repeated frame moves nothing, and the added box moves about its 200-pixel outline.
    assert moved[0] == 0, f"Expected no activity between identical frames, got {moved[0]}"
    assert 180 <= moved[1] <= 220, f"Expected about 200 moved pixels for the new box, got {moved[1]}"


@pytest.mark.sanity
def test_settles_follow_quiet_spells_between_saved_captures() -> None:
    """
    With captures two seconds apart, the sketch settles after each quiet spell and not during drawing.
    """
    still, drawn = [(20, 20, 60, 60)], [(20, 20, 60, 60), (100, 100, 150, 150)]
    frames = [make_frame(number, 2.0 * number, drawn if number >= 4 else still) for number in range(1, 8)]
    settles = find_settles(frames, measure_activity(frames), threshold=40)

    # Each quiet spell settles once it outlasts the window, two captures after it starts, at its first and after the new box.
    captures = [frames[index].capture for index in settles]
    assert captures == [3, 6], f"Expected settles at captures 3 and 6, got {captures}"


@pytest.mark.sanity
def test_resets_need_both_the_share_and_enough_changed_pixels() -> None:
    """
    A settle resets at shares up to the changed share, and not when too few pixels changed.
    """
    frames = [make_frame(1, 0.0, [(20, 20, 60, 60)]), make_frame(2, 2.0, [(20, 20, 60, 60), (100, 100, 180, 180)])]

    # The new box is about two thirds of the strokes, so shares up to 0.6 reset and 0.7 does not.
    resets = find_resets(frames, [0, 1], (0.5, 0.6, 0.7), min_changed_pixels=100)
    assert resets == {0.5: [2], 0.6: [2], 0.7: []}, f"Unexpected resets: {resets}"

    # A higher pixel minimum stops every reset.
    resets = find_resets(frames, [0, 1], (0.5,), min_changed_pixels=1000)
    assert resets == {0.5: []}, f"Expected no reset below the pixel minimum, got {resets}"

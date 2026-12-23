"""
Tests of the drawing replay script: activity, settles at the saved captures' pace, resets, and line-target rescoring.
"""

import json
import numpy as np
import pytest

from pathlib import Path

from replay_drawing import Frame, find_resets, find_settles, measure_activity, rescore_with_line_targets
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.capture import CapturedSketch
from sketchloop.domain import SketchSource
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import FolderStore, RevealRequest, load_drawings
from tests.conftest import FAKE_FIT_PARAMS, build_fake_pool, capture_frame, draw_part_on_sheet, draw_wheel, make_layout_candidate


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


def test_rescoring_traces_the_line_target_of_an_image_piece_saved_without_one(tmp_path: Path, sheet_frame: np.ndarray,
                                                                             sheet_capture: CapturedSketch) -> None:
    """
    An image piece saved before follow targets is rescored against the wheel its saved image adds, which tracing follows.
    """
    drawing = GuidedDrawing(FolderStore(tmp_path), "session", 1, FakeCandidateGenerator(), canvas_width=512, canvas_height=360,
                            save_interval_seconds=2.0, initial_prompt="a car", reveal_params=FAKE_FIT_PARAMS)
    pool = [make_layout_candidate(build_fake_pool(sheet_capture, (0,))[0], draw_wheel)]
    capture, canvas = drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(((170, 225), (330, 225), (330, 340), (170, 340)), capture.number)
    reveal = drawing.reveal(lasso.number, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                            candidates=pool)
    folder = tmp_path / "session" / "drawing-1"
    traced = draw_part_on_sheet(sheet_frame, (folder / reveal.target.path).read_bytes())
    drawing.record_capture(capture_frame(traced), source=SketchSource.UPLOAD, rotation=0)
    drawing.finish(None)

    # Remove the target from the saved drawing, as a drawing saved before targets has none.
    data = json.loads((folder / "drawing.json").read_text(encoding="utf-8"))
    for item in data["reveals"]:
        del item["target"], item["target_pixels"]
    (folder / "drawing.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / reveal.target.path).unlink()
    records, problems, _ = load_drawings(tmp_path / "session")

    # The rescore traces the wheel again from the saved image and finds it followed, as recorded.
    assert problems == [], f"The edited drawing must load cleanly, got {problems}"
    assert rescore_with_line_targets(folder, records[0]) == [(1, "followed", "followed")], "The traced wheel must be followed"

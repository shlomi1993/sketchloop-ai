"""
Verify subscription CLI replies, generated-image registration, and page events without a network or login.
"""

import cv2
import json
import numpy as np
import os
import pytest
import subprocess
import sys
import threading
import time

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from sketchloop.cli.serve import make_guide_factory
from sketchloop.experiments.online_guides.claude_guide import (GuideReply, GuideReplyError, GuideShape, GuideSketching,
                                                               GuideSuggestion, describe_place, draw_guide_overlay,
                                                               find_suggestion_at)
from sketchloop.experiments.online_guides.codex_guide import (CODEX_WARNING, CodexGuide, CodexPhase, CodexProcess,
                                                              choose_completion_box, find_drawing_ink,
                                                              make_image_strokes, measure_tracking_distance,
                                                              track_sketch_ink)
from sketchloop.preprocessing import encode_grayscale_png, flatten_shading, make_paper_canvas
from sketchloop.settings import DebugSettings, Settings


IMAGE_REPLY = json.dumps({"sketching": "pausing", "note": "Try a curved detail.", "remove": [],
                          "show": [{"id": "s1", "label": "curved detail", "image": "$IMAGE"}]})
WAIT_REPLY = json.dumps({"sketching": "pausing", "note": "Waiting.", "remove": [], "show": []})


def make_process_factory(images_root: Path) -> Callable[..., CodexProcess]:
    """
    Return what starts a CodexProcess that reads its generated images from the test's folder.
    """
    def start_process(command: Sequence[str], model: str, prompt: str, error_log: Path | None) -> CodexProcess:
        """
        Start the process on the test\'s images folder.
        """
        return CodexProcess(command, model, prompt, error_log, images_root=images_root)

    return start_process


def draw_reference() -> np.ndarray:
    """
    Draw an asymmetric outline, whose anchors register an image and whose edges test subtraction.
    """
    canvas = np.full((360, 512), 255, np.uint8)
    cv2.rectangle(canvas, (140, 90), (330, 180), 70, 2)
    cv2.line(canvas, (140, 180), (125, 285), 70, 2)
    cv2.line(canvas, (330, 180), (350, 270), 70, 2)
    return canvas


def test_image_strokes_align_and_preserve_nearby_detail() -> None:
    """
    A shifted image is aligned and gives only its new strokes, and an unrelated, stretched, or sheared one is refused.
    """
    original = draw_reference()
    generated = original.copy()
    cv2.line(generated, (145, 183), (325, 183), 50, 2)
    moved = cv2.warpAffine(generated, np.array([[1.1, 0, -20], [0, 1.1, -10]], dtype=np.float32), (512, 360), borderValue=255)
    payload = cv2.imencode(".png", cv2.resize(moved, (1024, 720)))[1].tobytes()
    strokes, details = make_image_strokes(payload, original)

    # Registration recovers the shifted edit, keeps the close parallel line, and removes the repeated original edge.
    assert details["resized"] and details["native_size"] == [1024, 720], f"Unexpected normalization {details}"
    assert strokes.shape == original.shape and np.count_nonzero(strokes[182:186, 170:300]) > 80, "New nearby line lost"
    assert np.count_nonzero(strokes[88:93, 160:310]) < 8, "Repeated source edge was left in the overlay"
    assert describe_place((), np.zeros_like(original)) == "outside the canvas", "Off-screen raster broke turn placement"

    # Unrelated or blank images are refused instead of displaying an unregistered suggestion.
    blank = cv2.imencode(".png", np.full_like(original, 255))[1].tobytes()
    with pytest.raises(GuideReplyError, match="cannot be aligned"):
        make_image_strokes(blank, original)

    # Native near-square rounding is acceptable when unchanged source anchors still verify its placement.
    near_square = cv2.resize(original, (200, 206), interpolation=cv2.INTER_AREA)
    rounded = near_square.copy()
    cv2.line(rounded, (150, 185), (180, 185), 50, 2)
    payload = cv2.imencode(".png", cv2.resize(rounded, (256, 256)))[1].tobytes()
    rounded_strokes, _ = make_image_strokes(payload, near_square)
    assert np.count_nonzero(rounded_strokes[182:190, 150:180]) > 40, "Near-square native rounding lost the completion"

    # A major aspect change remains a refusal rather than stretching the concept onto the person's drawing.
    portrait = cv2.imencode(".png", cv2.resize(rounded, (256, 512)))[1].tobytes()
    with pytest.raises(GuideReplyError, match="page proportions"):
        make_image_strokes(portrait, near_square)

    # A matching sketch that needs excessive shear is refused instead of deforming the new concept to fit.
    sheared = cv2.warpAffine(original, np.array([[1, 0.25, -45], [0, 1, 0]], dtype=np.float32), (512, 360), borderValue=255)
    with pytest.raises(GuideReplyError, match="implausible alignment"):
        make_image_strokes(cv2.imencode(".png", sheared)[1].tobytes(), original)


@pytest.mark.sanity
def test_image_strokes_preserve_a_completion_larger_than_the_source() -> None:
    """
    A completion with much more geometry than the sketch keeps all its new strokes, also when it is displaced.
    """
    original = np.full((360, 512), 255, np.uint8)
    cv2.rectangle(original, (200, 130), (290, 180), 70, 2)
    cv2.line(original, (200, 180), (190, 205), 70, 2)
    anchors = original.copy()
    generated = original.copy()

    # One tentative leg stroke differs from the concept, while the rest of the existing structure agrees exactly.
    cv2.line(original, (210, 200), (210, 224), 70, 2)
    cv2.ellipse(generated, (245, 95), (90, 65), 0, 180, 360, 50, 2)
    cv2.line(generated, (155, 95), (200, 180), 50, 2)
    cv2.line(generated, (335, 95), (290, 180), 50, 2)

    # A coordinated back, support frame, and legs dominate the image while keeping the person's seat unchanged.
    for column in (155, 180, 205, 230, 255, 280, 305, 335):
        cv2.line(generated, (column, 95), (245 + (column - 245) // 2, 135), 50, 2)
    for column in (195, 205, 285, 295):
        cv2.line(generated, (column, 180), (column + (column - 245) // 2, 320), 50, 2)
    cv2.line(generated, (170, 270), (320, 270), 50, 2)
    cv2.line(generated, (170, 278), (320, 278), 50, 2)
    strokes, details = make_image_strokes(cv2.imencode(".png", generated)[1].tobytes(), original)

    # Extra geometry must survive even when whole-image correlation cannot match this substantially changed image.
    assert details["alignment_distance_p80_pixels"] <= 3, f"The original anchors moved: {details}"
    assert details["alignment_method"] in {"unchanged", "translated"}, "A tentative stroke distorted the whole concept"
    assert np.count_nonzero(strokes[:125]) > 1500, "The completed back was lost"
    assert np.count_nonzero(strokes[210:]) > 1500, "The completed frame and legs were lost"
    assert not np.any(strokes[128:133, 210:280]), "The existing seat was repeated in the overlay"

    # A displaced completion with much more geometry is translated as a whole without requiring global correlation.
    moved = cv2.warpAffine(generated, np.array([[1, 0, 12], [0, 1, -8]], dtype=np.float32), (512, 360), borderValue=255)
    translated, details = make_image_strokes(cv2.imencode(".png", moved)[1].tobytes(), anchors)
    assert details["alignment_method"] == "translated", f"Expected anchor translation, got {details}"
    assert details["alignment_distance_p95_pixels"] <= 1.4, f"The fixed anchors were not recovered: {details}"
    assert np.count_nonzero(translated[:125]) > 1500, "Translation discarded the completed back"


@pytest.mark.sanity
def test_completion_reference_gives_a_small_sketch_room_without_page_edges() -> None:
    """
    The close-up is a square with room around a small sketch, ignores a page edge, and is the whole page when blank.
    """
    canvas = np.full((512, 360), 255, np.uint8)
    cv2.ellipse(canvas, (180, 280), (40, 12), -10, 0, 360, 80, 1)
    cv2.line(canvas, (195, 270), (210, 225), 80, 1)
    cv2.line(canvas, (0, 105), (155, 105), 80, 1)
    left, top, right, bottom = choose_completion_box(canvas)

    # The edit target includes breathing room around the sketch without letting a thin page edge dominate the crop.
    assert 0 < left < 140 and 105 < top < 225, f"The sketch was not isolated: {(left, top, right, bottom)}"
    assert 220 < right < 360 and 300 < bottom < 512, "The completion has no room to extend the source drawing"
    assert right - left == bottom - top, "A compact sketch should get a square edit target"
    assert choose_completion_box(np.full_like(canvas, 255)) == (0, 0, 360, 512), "Blank paper should keep its full extent"


@pytest.mark.sanity
def test_live_tracking_follows_the_drawing_and_rejects_distracting_page_edges() -> None:
    """
    Tracking follows the moved drawing despite a fixed page edge and another contour, and gives up without the drawing.
    """
    sketch = draw_reference()
    reference = sketch.copy()
    cv2.line(reference, (0, 335), (511, 335), 40, 2)
    expected = np.array([[1.1, 0, 20], [0, 1.1, -5]], dtype=np.float32)
    moved = cv2.warpAffine(sketch, expected, (512, 360), borderValue=255)
    cv2.line(moved, (0, 335), (511, 335), 40, 2)
    cv2.ellipse(moved, (490, 150), (25, 90), 0, 0, 360, 60, 2)
    source, current = find_drawing_ink(reference), find_drawing_ink(moved)
    warp = track_sketch_ink(source, current, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))

    # A fixed page edge and another large contour cannot hold the guide at the old drawing position.
    assert warp is not None, "The moved drawing was not recovered"
    points = np.array([[140, 90], [330, 180], [125, 285], [350, 270]], dtype=np.float32)
    fitted = points @ warp[:, :2].T + warp[:, 2]
    intended = points @ expected[:, :2].T + expected[:, 2]
    assert float(np.linalg.norm(fitted - intended, axis=1).max()) < 4, f"The tracker followed a page edge: {warp}"
    assert measure_tracking_distance(source, current, warp) <= 2.5, "The recovered placement does not match the drawing"
    assert track_sketch_ink(source, np.zeros_like(source), warp) is None, "An obscured drawing retained an unsafe placement"


@pytest.mark.sanity
def test_tracking_keeps_thin_interior_lines_and_leaves_out_page_edges() -> None:
    """
    Thin physical pencil lines remain anchors while boundary-connected page edges are excluded.
    """
    points = np.array([(90, 180), (135, 168), (180, 180), (225, 168), (270, 180)], np.int32)
    masks = []
    for thickness in (1, 2):
        canvas = np.full((360, 512), 255, np.uint8)
        cv2.polylines(canvas, [points], False, 60, thickness)
        cv2.line(canvas, (0, 335), (511, 335), 60, thickness)
        ink = find_drawing_ink(canvas)
        masks.append(ink)

        # Pencil-width changes must not remove the drawing while a border-connected line stays excluded.
        assert np.count_nonzero(ink) >= 100, "A thin interior pencil stroke disappeared from the tracking map"
        assert not ink[332:339].any(), "A page edge became a drawing anchor"

    # Both apparent widths still describe the same place on the paper.
    identity = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    assert measure_tracking_distance(masks[0], masks[1], identity) <= 2.5, "Pencil-edge jitter lost its placement"


def test_overlay_recovers_a_move_on_its_first_frame_and_keeps_partial_anchors(sheet_frame: np.ndarray) -> None:
    """
    A guide follows the first moved frame, survives partial anchor loss, and hides when the drawing is lost.
    """
    reference = draw_reference()
    canvas = replace(make_paper_canvas(sheet_frame, 0, 512, 360), pixels=reference)
    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=None)
    suggestion = GuideSuggestion(id="draft", label="car", shapes=(GuideShape(polyline=((370, 100), (400, 130))),))
    reply = GuideReply(sketching=GuideSketching.PAUSING, note="A car concept.", remove=(), show=(suggestion,))
    try:
        guide.observe(canvas)
        guide._apply_reply(reply, 1, guide._make_reference_map(reference))
        baseline = guide.draw_overlay(canvas)

        # A proposal starts with verified source anchors.
        assert baseline is not None and baseline[:, :, 3].any(), "The initial concept was not shown"

        # Partial missing lines keep an already verified pose instead of hiding the whole concept.
        partial = reference.copy()
        partial[70:145, 100:340] = 255
        overlay = guide.draw_overlay(replace(canvas, pixels=partial))
        assert overlay is not None and overlay[:, :, 3].any(), "Partial anchor loss erased the concept"

        # The first moved frame must find its placement without a background thread repairing it later.
        shift = np.array([[1, 0, 35], [0, 1, 18]], np.float32)
        moved = cv2.warpAffine(reference, shift, (512, 360), borderValue=255)
        overlay = guide.draw_overlay(replace(canvas, pixels=moved))
        assert overlay is not None and overlay[116:151, 403:438, 3].any(), "The first moved frame hid or misplaced the concept"

        # An actually lost drawing still hides immediately, and hidden preview pixels do not block the next refinement.
        lost = guide.draw_overlay(replace(canvas, pixels=np.full_like(reference, 255)))
        assert lost is not None and not lost[:, :, 3].any(), "Blank paper retained an unverified overlay"
        guide._last_activity_at = None
        text = guide._describe_turn([], guide.list_suggestions(), "", [])
        assert "Guide phase: refine" in text, "A hidden preview stalled its pending refinement"
    finally:
        guide.close()


def test_physical_drawing_keeps_the_concept_until_a_pause_review(sheet_frame: np.ndarray) -> None:
    """
    Drawing and stale replies preserve the guide, and a pause allows a usable next part to replace it.
    """
    now = [0.0]
    reference = draw_reference()
    canvas = replace(make_paper_canvas(sheet_frame, 0, 512, 360), pixels=reference)
    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=None,
                       clock=lambda: now[0])
    suggestion = GuideSuggestion(id="draft", label="car", shapes=(GuideShape(polyline=((370, 100), (400, 130))),))
    first = GuideReply(sketching=GuideSketching.PAUSING, note="Keep drawing.", remove=(), show=(suggestion,))
    try:
        guide.observe(canvas)
        guide._apply_reply(first, 1, guide._make_reference_map(reference))
        guide.draw_overlay(canvas)

        # Moving the same sketch alone does not count as new physical drawing.
        now[0] = 5.0
        moved = cv2.warpAffine(reference, np.array([[1, 0, 35], [0, 1, 18]], np.float32), (512, 360), borderValue=255)
        guide.observe(replace(canvas, pixels=moved))
        assert not guide._is_drawing_now(), "A camera shift was mistaken for drawing"
        guide.observe(canvas)
        now[0] = 20.0
        changed = reference.copy()
        cv2.line(changed, (180, 220), (280, 250), 60, 2)
        guide.draw_overlay(replace(canvas, pixels=changed))
        removal = replace(first, show=(), remove=(("draft", "followed"),))
        held = guide._apply_reply(removal, 2, None)

        # New strokes keep the accepted concept even if a remote response says the part was already followed.
        assert held and [item.id for item in guide.list_suggestions()] == ["draft"], "Drawing removed the current concept"
        text = guide._describe_turn([], guide.list_suggestions(), "", [])
        assert "Guide phase: observe" in text, "Active drawing started another slow image generation"

        # A quiet pause requests one fresh review, whose decision can then end the existing proposal.
        now[0] = 23.0
        guide.observe(replace(canvas, pixels=changed))
        assert sum("person paused drawing" in event for event in guide._events) == 1, "The pause did not request one review"
        guide._thinking_since = 19.0
        assert guide._apply_reply(removal, 3, None), "A response to the sketch before drawing was accepted after the pause"
        assert guide.list_suggestions(), "An obsolete response erased the concept before the fresh review"
        guide._thinking_since = 23.0
        assert guide._apply_reply(removal, 4, None) == [], "A fresh pause decision was still held"
        assert guide.list_suggestions(), "A removal without a replacement left the person without a guide"
        next_part = replace(first, show=(replace(suggestion, id="next-part"),))
        guide._apply_reply(next_part, 5, guide._make_reference_map(changed))
        assert [item.id for item in guide.list_suggestions()] == ["next-part"], "A valid next part could not replace the guide"
    finally:
        guide.close()


@pytest.mark.sanity
def test_suggest_waits_for_a_pause_and_requires_a_fresh_concept(sheet_frame: np.ndarray) -> None:
    """
    Suggest waits for a drawing pause, survives refusals, and permits a requested replacement before the age limit.
    """
    now = [0.0]
    reference = draw_reference()
    canvas = replace(make_paper_canvas(sheet_frame, 0, 512, 360), pixels=reference)
    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=None,
                       clock=lambda: now[0])
    original = GuideSuggestion(id="original", label="car", shapes=(GuideShape(polyline=((370, 100), (400, 130))),))
    first = GuideReply(sketching=GuideSketching.PAUSING, note="First concept.", remove=(), show=(original,))
    try:
        guide.observe(canvas)
        guide._apply_reply(first, 1, guide._make_reference_map(reference))
        now[0] = 1.0
        changed = reference.copy()
        cv2.line(changed, (180, 220), (280, 250), 60, 2)
        guide.observe(replace(canvas, pixels=changed))
        guide.request_suggestion()
        guide.request_suggestion()

        # Repeated clicks stay queued during drawing and leave the existing concept available.
        assert not guide._is_turn_due(now[0]), "An observation consumed a request while drawing"
        assert guide._fresh_concept_requested and guide.list_suggestions(), "The request or existing concept was lost"
        now[0] = 4.0
        guide.observe(replace(canvas, pixels=changed))
        turn = guide._wait_for_turn()
        assert turn is not None, "The queued Suggest did not run after the pause"
        text = guide._describe_turn(turn[1], turn[2], turn[3], [])
        assert "Guide phase: quick" in text and "Pending person request:" in text, "Suggest became a passive observation"
        revision = guide._request_revision
        guide.request_suggestion()
        assert guide._request_revision == revision, "Another click invalidated the running requested concept"

        # A refused image or a response that just keeps the old concept cannot fulfil the explicit request.
        refused = replace(first, show=(), refused=("The image could not be aligned.",))
        guide._apply_reply(refused, 2, None)
        guide._apply_reply(replace(first, show=()), 3, None)
        text = guide._describe_turn([], guide.list_suggestions(), "", [])
        assert "Guide phase: quick" in text and guide._fresh_concept_requested, "A refused or empty reply lost Suggest"

        # The requested replacement bypasses the automatic ten-second age guard and fulfils the coalesced clicks once.
        fresh = replace(first, show=(replace(original, id="fresh"),))
        held = guide._apply_reply(fresh, 4, guide._make_reference_map(changed))
        assert not held and [item.id for item in guide.list_suggestions()] == ["fresh"], "The young concept blocked Suggest"
        assert not guide._fresh_concept_requested, "The completed request remained queued"
        assert guide._log["suggestions"]["original"]["removed_reason"] == "outdated", "The replacement lost its provenance"
    finally:
        guide.close()


@pytest.mark.sanity
def test_completion_replacement_preserves_the_previous_idea_until_the_new_one_can_be_shown() -> None:
    """
    A concept stays through its minimum time and failed or held replacements, then is swapped for the new one.
    """
    now = 0.0

    def read_clock() -> float:
        """
        Return the test's current time.
        """
        return now

    guide = CodexGuide(["unused"], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                       clock=read_clock)
    first = GuideSuggestion(id="first", label="curved frame", shapes=(GuideShape(polyline=((370, 100), (400, 130))),))
    second = replace(first, id="second", label="sculpted frame", shapes=(GuideShape(polyline=((370, 140), (400, 160))),))
    initial = GuideReply(sketching=GuideSketching.PAUSING, note="A complete frame.", remove=(), show=(first,))
    replacement = replace(initial, show=(second,))
    try:
        guide._apply_reply(initial, 1, None)
        now = 5.0
        guide._apply_reply(replacement, 2, None)

        # A competing completion cannot bypass the original ten-second minimum.
        assert [suggestion.id for suggestion in guide.list_suggestions()] == ["first"], "The young concept was replaced"
        overlay = guide.draw_overlay()
        assert overlay is not None and overlay[100, 370, 3] > 0, "The protected part has no visible guide pixels"
        now = 20.0
        refused = replace(initial, remove=(("first", "outdated"),), show=(), refused=("Image could not be aligned.",))
        guide._apply_reply(refused, 3, None)
        held = replace(replacement, sketching=GuideSketching.DRAWING, remove=(("first", "outdated"),))
        guide._apply_reply(held, 4, None)

        # A failed or drawing-held replacement leaves the usable concept visible while a new one is prepared.
        assert [suggestion.id for suggestion in guide.list_suggestions()] == ["first"], "A failed refresh erased the concept"
        guide._apply_reply(replacement, 5, None)

        # A successful replacement swaps the complete direction instead of accumulating overlapping whole objects.
        assert [suggestion.id for suggestion in guide.list_suggestions()] == ["second"], "Competing concepts were stacked"
        overlay = guide.draw_overlay()
        assert overlay is not None and overlay[140, 370, 3] > 0, "The replacement part has no visible guide pixels"
        assert guide._log["suggestions"]["first"]["removed_reason"] == "outdated", "The replaced idea was not recorded"
    finally:
        guide.close()


@pytest.mark.parametrize("image_reference", ["generated", "$IMAGE"])
def test_codex_guide_reads_images_resumes_and_delivers_page_events(tmp_path: Path, sheet_frame: np.ndarray,
                                                                 fake_codex: Callable, wait_until: Callable,
                                                                 image_reference: str) -> None:
    """
    A generated image becomes a tracked overlay, and the resumed session gets every page event, with all of it logged.
    """
    canvas = make_paper_canvas(sheet_frame, 0, 512, 360)
    assert canvas.pixels is not None, "The sheet must give a canvas"
    gray = flatten_shading(canvas.pixels)
    left, top, right, bottom = choose_completion_box(gray)
    center = (right - 35, top + 35)
    generated = gray.copy()
    cv2.circle(generated, center, 24, 30, 2)
    image_path = tmp_path / "generated.png"
    cv2.imwrite(str(image_path), generated[top:bottom, left:right])
    reply = IMAGE_REPLY.replace("$IMAGE", image_reference)
    command, received, images_root = fake_codex([reply, WAIT_REPLY], [image_path])
    folder = tmp_path / "drawing"
    guide = CodexGuide(command, model="test-codex", initial_prompt="a chair", canvas_size=(512, 360), folder=folder,
                       idle_seconds=60, start_process=make_process_factory(images_root))
    guide.start_thread()
    try:
        guide.observe(canvas)
        shown = wait_until(lambda: guide.describe().shown == 1)
        suggestions = guide.list_suggestions()

        # The registered image becomes a colored overlay with a pixel-based hit target.
        assert shown and suggestions[0].raster is not None, f"Expected a raster suggestion, got {suggestions}"
        assert suggestions[0].raster[center[1], center[0] + 24] > 20, "The close-up was not placed back on the paper"
        overlay = draw_guide_overlay(suggestions, 512, 360)
        assert overlay is not None and int(overlay[:, :, 3].max()) > 0, "Expected visible pencil pixels"
        rows, columns = np.nonzero(suggestions[0].raster > 20)
        edge = int(np.argmax(columns))
        hit = (int(columns[edge]), int(rows[edge]))
        assert find_suggestion_at(suggestions, *hit, 512, 360) == "s1", f"Raster hit missed at {hit}"

        # Tracking moves the image while turns are paused, and a click near its new pixels still dismisses it.
        guide.set_paused(True)
        moved = cv2.warpAffine(canvas.pixels, np.array([[1, 0, 20], [0, 1, 12]], dtype=np.float32), (512, 360), borderValue=255)
        moved_ref, moved_payload = encode_grayscale_png(moved, "canvas.png", "Cannot encode the moved test canvas.")
        moved_canvas = replace(canvas, image=moved_ref, payload=moved_payload, pixels=moved)
        immediate = guide.draw_overlay(moved_canvas)

        # The very first preview after movement must not draw a stale warp while the tracker catches up.
        assert immediate is None or immediate[hit[1], hit[0], 3] == 0, "A stale overlay was drawn on the new frame"
        near_moved = (hit[0] + 24, hit[1] + 12)
        tracked = wait_until(lambda: find_suggestion_at(guide.list_suggestions(), *near_moved, 512, 360) == "s1")
        assert tracked, "The raster suggestion did not follow the moved paper"

        # Already drawn pixels stay physical ink when the person follows part of a delayed image.
        followed = moved.copy()
        cv2.circle(followed, (center[0] + 20, center[1] + 12), 24, 30, 2)
        traced = guide.draw_overlay(replace(moved_canvas, pixels=followed))
        assert traced is not None and traced[center[1] + 12, center[0] + 44, 3] == 0, "Traced ink remained a colored ghost"

        # Losing the drawing hides the overlay, and restoring the paper restores the same concept without generation.
        hidden = guide.draw_overlay(replace(moved_canvas, pixels=np.full_like(moved, 255)))
        assert hidden is None or not np.any(hidden[:, :, 3]), "The guide floated over a missing drawing"
        restored = guide.draw_overlay(moved_canvas)
        assert restored is not None and np.any(restored[:, :, 3]), "The recovered placement did not restore the concept"
        assert guide.dismiss_at(*near_moved) == "s1", "Expected the nearby right click to hide the tracked image"

        # The resumed session receives the pending dismissal, Suggest, Reset, and Guidance after Pause.
        guide.set_guidance("curved armrests")
        guide.request_suggestion()
        guide.reset()
        guide.set_paused(False)
        delivered = wait_until(lambda: received.exists() and len(received.read_text().splitlines()) >= 2)
        assert delivered, "Expected a resumed CLI turn"
    finally:
        guide.close()

    # The actual CLI arguments preserve the session and send the fresh paper view with the accumulated page events.
    entries = [json.loads(line) for line in received.read_text().splitlines()]
    second = entries[1]
    assert second["resumed"] and second["image_exists"] and second["reference_exists"], f"Unexpected CLI input {second}"
    events = ["hid s1", "pressed Suggest", "curved armrests", "Reset"]
    assert all(event in second["prompt"] for event in events), f"Page events missing from the resumed turn: {second}"
    assert second["model"] == "test-codex" and "read-only" in second["arguments"], f"Bad CLI options {second}"
    assert "--" in entries[0]["arguments"], "Initial image arguments would consume the prompt without a separator"

    # The log retains native image bytes, derived strokes, CLI identity, and the person's dismissal separately.
    log = json.loads((folder / "guide.json").read_text())
    artifact = log["turns"][0]["images"][0]
    assert (folder / artifact["image"]).read_bytes() == image_path.read_bytes(), "Native image was changed or lost"
    assert (folder / artifact["strokes"]).exists(), f"Missing derived strokes {artifact}"
    assert artifact["reference_box"] == [left, top, right, bottom], f"Missing reference crop provenance: {artifact}"
    assert artifact["canvas_size"] == [512, 360], f"The layer does not use full-paper coordinates: {artifact}"
    assert log["cli_version"] == "codex-cli fake", f"Missing CLI identity in {log}"
    assert log["suggestions"]["s1"]["removed_by"] == "person", f"The person's dismissal was not recorded: {log}"


@pytest.mark.sanity
def test_generated_reference_refuses_missing_or_ambiguous_native_artifacts() -> None:
    """
    A reply that names the generated image is refused unless the turn made exactly one.
    """
    guide = CodexGuide(["unused"], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None)
    try:
        # Neither a missing native image nor several unused alternatives may be guessed into a completion.
        for images in ({}, {"first": b"unused", "second": b"unused"}):
            result = {"result": IMAGE_REPLY.replace("$IMAGE", "generated"), "generated_images": images}
            reply = guide._read_reply(result, draw_reference(), 1)
            assert not reply.show, "An ambiguous or missing image was displayed"
            assert "exactly one image" in reply.refused[0], f"Missing native-binding refusal: {reply}"
    finally:
        guide.close()


@pytest.mark.parametrize("valid_image", [True, False])
def test_quick_concept_stays_visible_during_refinement_and_tracks_a_moved_paper(tmp_path: Path, sheet_frame: np.ndarray,
                                                                            fake_codex: Callable, wait_until: Callable,
                                                                            valid_image: bool) -> None:
    """
    The quick part stays through image generation, tracks movement, and clips a valid refinement to that same part.
    """
    canvas = make_paper_canvas(sheet_frame, 0, 512, 360)
    assert canvas.pixels is not None, "The sheet must give a canvas"
    gray = flatten_shading(canvas.pixels)
    left, top, right, bottom = choose_completion_box(gray)
    center = (right - 35, top + 35)
    generated = gray.copy()
    cv2.circle(generated, center, 24, 30, 2)
    extra_center = (left + 25, bottom - 25)
    cv2.circle(generated, extra_center, 12, 30, 2)
    image = generated[top:bottom, left:right] if valid_image else np.full((bottom - top, right - left), 255, np.uint8)
    image_path = tmp_path / "refined.png"
    cv2.imwrite(str(image_path), image)
    quick = json.dumps({"sketching": "pausing", "note": "Try a connected curved frame.", "remove": [],
                        "show": [{"id": "draft", "label": "curved frame", "shapes": [{"ellipse": [*center, 24, 24]}]}]})
    command, received, images_root = fake_codex([quick, IMAGE_REPLY, WAIT_REPLY], [None, image_path], [0, 1.5])
    now = 0.0

    def read_clock() -> float:
        """
        Return the test's current time.
        """
        return now

    guide = CodexGuide(command, model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=tmp_path / "drawing",
                       idle_seconds=60, clock=read_clock, start_process=make_process_factory(images_root))
    guide.start_thread()
    try:
        guide.observe(canvas)
        refining = wait_until(lambda: received.exists() and len(received.read_text().splitlines()) >= 2)
        shown = guide.list_suggestions()

        # A usable preview is already on screen while the slow native image command is still running.
        assert refining and shown and shown[0].id == "draft", "The quick concept waited for the image renderer"
        assert shown[0].image is None and guide.describe().thinking_seconds is not None, "Expected a pending refinement"
        assert guide.describe().typical_turn_seconds is None, "A quick turn supplied the first image turn's estimate"

        # The drawing moves during generation, and the fake clock represents a mature concept by completion.
        moved = cv2.warpAffine(canvas.pixels, np.array([[1, 0, 20], [0, 1, 12]], dtype=np.float32), (512, 360), borderValue=255)
        moved_canvas = replace(canvas, pixels=moved)
        guide.draw_overlay(moved_canvas)
        now = 20.0
        finished = wait_until(lambda: guide.describe().turns >= 2)
        shown = guide.list_suggestions()
        assert finished and len(shown) == 1, "Refinement lost the existing concept"
        assert (shown[0].image is not None) == valid_image, "An invalid refinement replaced the preview"
        attached = wait_until(lambda: find_suggestion_at(guide.list_suggestions(), center[0] + 44, center[1] + 12,
                                                        512, 360) is not None)
        assert attached, "The completed guide used the old paper position"

        # Extra native-image parts remain in the artifact but cannot escape the current part's display region.
        if valid_image:
            extra = find_suggestion_at(shown, extra_center[0] + 32, extra_center[1] + 12, 512, 360)
            assert extra is None, "Native refinement displayed an unrelated part outside the focus region"
    finally:
        guide.close()

    # Only refinement enables the native image tools, and every stage uses the same subscription session.
    entries = [json.loads(line) for line in received.read_text().splitlines()]
    first, second = entries[:2]
    assert "Guide phase: quick" in first["prompt"] and "Guide phase: refine" in second["prompt"], "Stages were not routed"
    assert first["arguments"].count("--image") == 1, "The quick stage sent a confusing second coordinate frame"
    assert second["arguments"].count("--image") == 2 and second["resumed"], "Refinement lost its reference or session"
    assert first["arguments"][first["arguments"].index("image_generation") - 1] == "--disable", "Quick image tools stayed on"
    assert second["arguments"][second["arguments"].index("image_generation") - 1] == "--enable", "Refinement tools stayed off"


@pytest.mark.skipif(os.name == "nt", reason="Owned descendant process-group termination is verified on POSIX.")
@pytest.mark.parametrize("phase", ["quick", "refine"])
def test_a_new_request_cancels_slow_work_without_waiting_for_its_timeout(tmp_path: Path, sheet_frame: np.ndarray,
                                                                            fake_codex: Callable, wait_until: Callable,
                                                                            phase: str) -> None:
    """
    Suggest or focus interrupts obsolete quick or image work, delivering the new part without counting a provider failure.
    """
    quick = json.dumps({"sketching": "pausing", "note": "Try a curved frame.", "remove": [],
                        "show": [{"id": "draft", "label": "curved frame", "shapes": [{"ellipse": [430, 90, 24, 24]}]}]})
    fresh = quick.replace('"draft"', '"fresh"')
    replies = [quick, IMAGE_REPLY, fresh, WAIT_REPLY] if phase == "refine" else [quick, fresh, WAIT_REPLY]
    delays = [0, 30, 0, 1.5] if phase == "refine" else [30, 0, 1.5]
    command, received, images_root = fake_codex(replies, delays_seconds=delays)
    now = 0.0

    def read_clock() -> float:
        """
        Return the test's current time.
        """
        return now

    guide = CodexGuide(command, model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=tmp_path / "drawing",
                       idle_seconds=60, clock=read_clock, start_process=make_process_factory(images_root))
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        running_turn = 2 if phase == "refine" else 1
        refining = wait_until(lambda: received.exists() and len(received.read_text().splitlines()) >= running_turn)
        assert refining, f"The fake slow {phase} turn did not start"
        now = 20.0
        requested_at = time.monotonic()
        if phase == "refine":
            guide.request_suggestion()
        else:
            guide.request_focus(((430, 90),))
        delivered = wait_until(lambda: any(item.id == "fresh" for item in guide.list_suggestions()))

        # A new idea is delivered promptly, and the obsolete image cannot reappear as a failure or a stale suggestion.
        assert delivered and time.monotonic() - requested_at < 5, "Suggest waited behind the obsolete refinement"
        assert any(turn.get("cancelled") for turn in guide._log["turns"]), "The interrupted refinement was not recorded"
        assert guide.describe().problem is None and not guide.describe().stopped, "Intentional cancellation counted as failure"
        assert all(item.image is None for item in guide.list_suggestions()), "An obsolete image replaced the fresh preview"
        next_refinement = wait_until(lambda: len(received.read_text().splitlines()) >= running_turn + 2)
        assert next_refinement and guide.describe().typical_turn_seconds is None, "Cancelled work supplied a false image estimate"
    finally:
        guide.close()


HELPER_HOLDING_PIPES: Final = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print("ready", flush=True)
time.sleep(60)
"""  # A turn's command that starts a helper sharing its output pipes, as Codex's tool host does


def test_stopping_a_turn_ends_a_helper_that_holds_its_output(fake_codex: Callable) -> None:
    """
    Stopping a turn also ends the helper its command started, on every system, so reading the turn's output returns.
    """
    command, _, images_root = fake_codex([WAIT_REPLY])
    codex = CodexProcess(command, "test", "prompt", None, images_root=images_root)
    process = subprocess.Popen([sys.executable, "-c", HELPER_HOLDING_PIPES], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=os.name != "nt")
    try:
        assert process.stdout is not None and process.stdout.readline().strip() == "ready", "The helper did not start"
        started = time.monotonic()
        codex._stop_process(process)
        process.communicate(timeout=20)
    finally:
        process.kill()
        codex.close()

    # The output closed well before the helper's own minute ran out.
    elapsed = time.monotonic() - started
    assert elapsed < 20, f"Reading the stopped turn's output took {elapsed:.1f} s"


def test_a_request_as_a_refinement_ends_is_answered_by_the_next_turn(sheet_frame: np.ndarray, fake_codex: Callable,
                                                                     wait_until: Callable) -> None:
    """
    Suggest pressed after a refinement's process ended, but before its reply is applied, reaches the next turn.
    """
    quick = json.dumps({"sketching": "pausing", "note": "Try a curved frame.", "remove": [],
                        "show": [{"id": "draft", "label": "curved frame", "shapes": [{"ellipse": [430, 90, 24, 24]}]}]})
    command, received, images_root = fake_codex([quick, WAIT_REPLY])

    class LateRequestGuide(CodexGuide):
        """
        Guide on which the person presses Suggest while the second turn's reply is being read.
        """
        def _read_reply(self, result: dict[str, Any], gray: np.ndarray, number: int) -> GuideReply:
            """
            Press Suggest once in the second turn, then read the reply.
            """
            if number == 2:
                self.request_suggestion()
            return super()._read_reply(result, gray, number)

    guide = LateRequestGuide(command, model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                             idle_seconds=60, start_process=make_process_factory(images_root))
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        delivered = wait_until(lambda: received.exists() and "pressed Suggest" in received.read_text())
        assert delivered, "The late Suggest was lost"
        assert wait_until(lambda: guide.describe().turns >= 3), "The turn after the late Suggest did not end"
        errors = [turn["error"] for turn in guide._log["turns"]]
        assert errors == [None] * len(errors), f"The late Suggest failed a turn: {errors}"
    finally:
        guide.close()


@pytest.mark.parametrize("reply", [IMAGE_REPLY, "invalid reply", '{"sketching":"pausing","show":1}'])
def test_codex_refusals_reach_the_next_turn_and_bad_turns_stop(tmp_path: Path, sheet_frame: np.ndarray,
                                                             fake_codex: Callable, wait_until: Callable, reply: str) -> None:
    """
    A refused image is explained in the next turn, and malformed replies stop the guide after three turns.
    """
    command, received, images_root = fake_codex([reply, reply, reply])
    guide = CodexGuide(command, model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=tmp_path / "drawing",
                       idle_seconds=0.02, min_turn_seconds=0.01, start_process=make_process_factory(images_root))
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        if reply == IMAGE_REPLY:
            refused = wait_until(lambda: received.exists() and "generated in this turn" in received.read_text())

            # An unregistered image is refused and explained in the next message, with no suggestion shown.
            assert refused and guide.describe().shown == 0, "Expected an image refusal delivered to the next turn"
        else:
            stopped = wait_until(lambda: guide.describe().stopped)

            # Repeated malformed JSON stops the guide after three failed turns, leaving the failure visible.
            assert stopped and guide.describe().turns == 3, f"Expected three failed turns, got {guide.describe()}"
    finally:
        guide.close()


def test_codex_guide_replaces_hidden_candidates_in_the_app(fake_codex: Callable, line_reply: str,
                                                           check_guide_in_app: Callable) -> None:
    """
    The app shows the Codex guide's suggestions in place of hidden candidates and routes every page action to it.
    """
    command, received, images_root = fake_codex([line_reply])

    def make_app_guide(initial_prompt: str, canvas_size: tuple[int, int], folder: Path | None) -> CodexGuide:
        """
        Make a guide that answers from the stand-in command.
        """
        return CodexGuide(command, model="test", initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,
                          idle_seconds=60.0, start_process=make_process_factory(images_root))

    check_guide_in_app(make_app_guide, CODEX_WARNING, received)


@pytest.mark.sanity
def test_settings_make_a_codex_guide() -> None:
    """
    The guide named codex in the settings is a CodexGuide with the configured command, model, and shared limits.
    """
    debug = DebugSettings(guide="codex", temporary_runs=True, guide_command=sys.executable, guide_model="configured-model",
                          guide_idle_seconds=25.0, guide_max_suggestions=2)
    chosen = make_guide_factory(Settings(debug=debug))
    assert chosen is not None and chosen[1] == CODEX_WARNING, "Expected a Codex guide factory with its warning"
    guide = chosen[0]("a chair", (512, 360), None)
    try:
        assert isinstance(guide, CodexGuide) and guide._model == "configured-model", "Codex model or guide type was lost"
        assert guide._idle_seconds == 25.0, "Shared guide settings were lost"
        assert guide.describe().max_suggestions == 1, "Codex guide must report its single-concept capacity"
    finally:
        guide.close()


@pytest.mark.sanity
@pytest.mark.parametrize(("catalog", "expected"), [
    ('{"models": [{"slug": "new", "display_name": "New-One", "visibility": "list"},'
     ' {"slug": "old", "display_name": "Old", "visibility": "hide"}]}', [("gpt-6-sol", "GPT-6 Sol"), ("new", "New One")]),
    ("not json", [("gpt-6-sol", "GPT-6 Sol")]),
], ids=["catalog", "unreadable"])
def test_codex_models_come_from_its_catalog(monkeypatch: pytest.MonkeyPatch, catalog: str,
                                            expected: list[tuple[str, str]]) -> None:
    """
    The settings page offers the models Codex CLI lists after the default, and the default alone when it cannot say.
    """
    reply = subprocess.CompletedProcess([], 0, stdout=catalog.encode())
    monkeypatch.setattr(subprocess, "run", lambda *arguments, **options: reply)
    models = [(model.name, model.label) for model in CodexGuide.list_models()]
    assert models == expected, f"Expected {expected}, got {models}"


@pytest.mark.sanity
@pytest.mark.parametrize("max_suggestions", [1, 3])
def test_fast_refinement_replaces_young_preview_atomically(max_suggestions: int) -> None:
    """
    A valid refinement replaces its own young preview atomically below 10 s while preserving refusal, drawing, and age guards.
    """
    now = [0.0]
    guide = CodexGuide([sys.executable], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                       max_suggestions=max_suggestions, idle_seconds=60.0, clock=lambda: now[0])
    preview = GuideSuggestion(id="preview", label="curved frame", shapes=(GuideShape(polyline=((40, 40), (120, 40))),))
    raster = np.zeros((360, 512), np.uint8)
    raster[60:80, 60:120] = 200
    refined = GuideSuggestion(id="refined", label="curved frame", shapes=(), image="refined.png", raster=raster)
    competing = GuideSuggestion(id="other", label="other frame", shapes=(GuideShape(polyline=((40, 90), (120, 90))),))

    # Show the quick preview at t=0, which queues refinement.
    guide._reply_phase = CodexPhase.QUICK
    draft = GuideReply(sketching=GuideSketching.PAUSING, note="draft", remove=(), show=(preview,))
    assert guide._apply_reply(draft, 1, None) == [], "Preview must not be held"
    assert guide._refinement_pending, "Quick preview must queue refinement"

    # Below 10 s, a refused refinement, a refinement while drawing, and a competing quick concept all keep the preview.
    now[0] = 5.0
    guide._reply_phase = CodexPhase.REFINE
    refused = GuideReply(sketching=GuideSketching.PAUSING, note="bad image", remove=(("preview", "outdated"),), show=(),
                         refused=("Image was blank.",))
    assert guide._apply_reply(refused, 2, None), "Expected refusal message in held"
    assert [item.id for item in guide.list_suggestions()] == ["preview"] and guide._refinement_pending, "Refusal dropped preview"

    drawing_reply = GuideReply(sketching=GuideSketching.DRAWING, note="drawing", remove=(("preview", "outdated"),),
                               show=(refined,))
    assert guide._apply_reply(drawing_reply, 3, None), "Expected drawing hold message"
    assert [item.id for item in guide.list_suggestions()] == ["preview"] and guide._refinement_pending, "Drawing replaced preview"

    guide._reply_phase = CodexPhase.QUICK
    compete = GuideReply(sketching=GuideSketching.PAUSING, note="competing", remove=(), show=(competing,))
    assert guide._apply_reply(compete, 4, None), "Expected age hold"
    assert [item.id for item in guide.list_suggestions()] == ["preview"], "Competing concept replaced young preview"

    # A valid refinement below 10 s replaces the preview atomically with honest outdated provenance and clears pending state.
    guide._reply_phase = CodexPhase.REFINE
    refine_reply = GuideReply(sketching=GuideSketching.PAUSING, note="refined", remove=(), show=(refined,))
    held = guide._apply_reply(refine_reply, 5, None)
    shown = guide.list_suggestions()
    assert held == [] and not guide._refinement_pending, f"Unexpected held={held} pending={guide._refinement_pending}"
    assert len(shown) == 1 and shown[0].id == "refined" and shown[0].raster is not None, f"Expected single raster, got {shown}"
    assert guide._log["suggestions"]["preview"]["removed_reason"] == "outdated", "Preview must record outdated provenance"

    # Once refined, a competing raster below 10 s still obeys the minimum display guard.
    swap = GuideReply(sketching=GuideSketching.PAUSING, note="swap", remove=(), show=(replace(refined, id="refined-2"),))
    assert guide._apply_reply(swap, 6, None), "Young raster must be kept"
    assert [item.id for item in guide.list_suggestions()] == ["refined"], "Young raster was replaced before 10 s"


@pytest.mark.sanity
def test_still_noisy_frames_do_not_trigger_drawing_activity_and_pause_fires_without_new_frames() -> None:
    """
    Webcam sensor noise around faint pencil strokes must not falsely mark drawing activity, while genuine new strokes wake
    the pause review after 2 s even with no subsequent frames, and background tracking keeps small parts.
    """
    from types import SimpleNamespace

    now = [0.0]
    guide = CodexGuide([sys.executable], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                       idle_seconds=60.0, min_turn_seconds=2.0, clock=lambda: now[0])
    base = np.full((360, 512), 235, np.uint8)
    cv2.rectangle(base, (120, 100), (260, 220), 60, 2)
    # Add faint lines near the 12-level ink threshold that flicker under Gaussian sensor noise.
    cv2.line(base, (290, 140), (315, 140), 223, 1)
    cv2.line(base, (290, 160), (315, 160), 224, 1)

    rng = np.random.default_rng(42)
    for step in range(10):
        now[0] = step * 0.5
        noisy = np.clip(base.astype(np.int16) + rng.normal(0, 2.5, base.shape).round().astype(np.int16), 0, 255).astype(np.uint8)
        guide.observe(SimpleNamespace(pixels=noisy, payload=b""))  # type: ignore[arg-type]
    assert guide._last_activity_at is None and not guide._review_after_pause, "Still noisy frames falsely triggered drawing"

    # A genuine dark stroke triggers activity, and after 2 quiet seconds _is_turn_due wakes with zero extra frames.
    drawn = base.copy()
    cv2.line(drawn, (300, 120), (380, 200), 40, 2)
    now[0] = 6.0
    guide.observe(SimpleNamespace(pixels=drawn, payload=b""))  # type: ignore[arg-type]
    guide._last_turn_at = 6.0
    guide._sent = guide._shrink_newest()
    guide._events.clear()
    assert guide._is_drawing_now() and guide._review_after_pause, "Real stroke must mark drawing activity"
    now[0] = 8.5
    assert not guide._is_drawing_now() and guide._is_turn_due(now[0]), "Pause review must become due without a new frame"

    # Background tracking map keeps small existing parts even beside a large component.
    with_small = np.full((360, 512), 255, np.uint8)
    cv2.rectangle(with_small, (50, 50), (350, 300), 40, 4)
    cv2.line(with_small, (400, 180), (430, 180), 40, 2)
    tracked = guide._make_tracking_map(with_small)
    assert np.count_nonzero(tracked[170:190, 395:435]) > 0, "Background tracking map must preserve small existing parts"


@pytest.mark.sanity
def test_held_feedback_does_not_spin_retry_loops_and_suggest_recovers_after_empty_reply(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Held drawing messages do not wake immediate retries, refinement refusals stop after the retry cap, Suggest stays
    clickable after an empty reply, and ending a suggestion clears Codex tracking metadata.
    """
    from types import SimpleNamespace

    now = [0.0]
    guide = CodexGuide([sys.executable], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                       idle_seconds=15.0, min_turn_seconds=2.0, clock=lambda: now[0])
    blank = np.full((360, 512), 255, np.uint8)
    cv2.rectangle(blank, (150, 120), (280, 240), 40, 2)
    guide.observe(SimpleNamespace(pixels=blank, payload=b""))  # type: ignore[arg-type]
    guide._last_turn_at = 0.0
    guide._sent = guide._shrink_newest()
    preview = GuideSuggestion(id="s1", label="frame", shapes=(GuideShape(polyline=((160, 130), (260, 130))),))

    def answer_during_drawing(image: np.ndarray, text: str) -> dict[str, object]:
        """
        Return a concept while local activity still says the person is drawing.
        """
        return {"result": json.dumps({"sketching": "pausing", "note": "try", "remove": [], "show": [
            {"id": "s1", "label": "frame", "shapes": [{"polyline": [[160, 130], [260, 130]]}]}]})}

    # Exercise the real turn handler so routing held feedback to the waking event queue fails this check.
    monkeypatch.setattr(guide, "_ask", answer_during_drawing)
    guide._last_activity_at = 0.0
    guide._take_turn(blank, [], [], "")
    held = guide._log["turns"][0]["held"]
    assert held and "waited for the person to pause" in held[0], f"Expected empty-screen wait reason, got {held}"
    now[0] = 0.01
    assert not guide._is_turn_due(now[0]), "Model feedback during drawing must not spin an immediate retry loop"

    # A quick preview caps refinement refusals at MAX_REFINEMENT_ATTEMPTS and keeps the preview on screen.
    now[0] = 5.0
    guide._feedback.clear()
    guide._reply_phase = CodexPhase.QUICK
    guide._apply_reply(GuideReply(sketching=GuideSketching.PAUSING, note="draft", remove=(), show=(preview,)), 2, None)
    guide._events.clear()
    guide._reply_phase = CodexPhase.REFINE
    bad_refine = GuideReply(sketching=GuideSketching.PAUSING, note="bad", remove=(), show=(), refused=("Blank image.",))
    guide._apply_reply(bad_refine, 3, None)
    assert guide._refinement_pending, "First refusal should allow one bounded retry"
    guide._apply_reply(bad_refine, 4, None)
    assert not guide._refinement_pending and [item.id for item in guide.list_suggestions()] == ["s1"], "Refusal cap failed"

    # After an empty quick reply to Suggest, pressing Suggest again is accepted instead of being locked out for 15 s.
    guide.request_suggestion()
    guide._events.clear()
    guide._turn_requested = True
    guide._reply_phase = CodexPhase.QUICK
    guide._apply_reply(GuideReply(sketching=GuideSketching.PAUSING, note="empty", remove=(), show=()), 5, None)
    guide._thinking_since = None
    guide._last_turn_at = 5.0
    now[0] = 5.5
    guide.request_suggestion()
    assert guide._events and guide._is_turn_due(now[0]), "Suggest must remain clickable after an empty quick reply"

    # Ending a suggestion cleans up _verified_warps and _placement_visible for its turn.
    guide._verified_warps[2] = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    guide._placement_visible[2] = True
    guide._end_suggestion("s1", "dismissed", "person")
    assert 2 not in guide._verified_warps and 2 not in guide._placement_visible, "Ended turn leaked tracking metadata"


@pytest.mark.sanity
def test_concurrent_previews_return_overlays_for_their_own_frames(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Competing previews return visible suggestion pixels aligned with each caller's own paper frame.
    """
    from types import SimpleNamespace

    guide = CodexGuide(["unused"], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None)
    first = np.full((360, 512), 255, np.uint8)
    cv2.rectangle(first, (120, 80), (250, 180), 40, 2)
    moved = cv2.warpAffine(first, np.array([[1, 0, 40], [0, 1, 25]], dtype=np.float32), (512, 360), borderValue=255)
    first_canvas = SimpleNamespace(pixels=first, payload=b"")
    guide.observe(first_canvas)  # type: ignore[arg-type]
    proposal = GuideSuggestion(id="s1", label="detail", shapes=(GuideShape(polyline=((270, 90), (300, 110))),))
    guide._apply_reply(GuideReply(sketching=GuideSketching.PAUSING, note="try", remove=(), show=(proposal,)),
                       1, guide._make_reference_map(first))
    ready, release = threading.Event(), threading.Event()
    overlays: dict[str, np.ndarray | None] = {}
    errors: list[Exception] = []
    original_list = guide.list_suggestions

    def list_suggestions() -> tuple[GuideSuggestion, ...]:
        """
        Pause the first preview before reading its placement so another frame can compete.
        """
        # Hold the first caller at the boundary where unprotected frame state could be replaced.
        if threading.current_thread() is first_worker:
            ready.set()
            assert release.wait(5.0), "The competing preview did not release the first preview"

        return original_list()

    def render_first() -> None:
        """
        Capture the original frame's overlay or its exception.
        """
        try:
            overlays["first"] = guide.draw_overlay(first_canvas)  # type: ignore[arg-type]
        except Exception as error:
            errors.append(error)

    def render_moved() -> None:
        """
        Render the moved frame before the first placement whenever the lock permits it.
        """
        # Commit the competing frame first whenever the first preview has left the placement unprotected.
        can_interleave = guide._condition.acquire(blocking=False)
        if can_interleave:
            guide._condition.release()
        else:
            release.set()

        try:
            overlays["moved"] = guide.draw_overlay(SimpleNamespace(pixels=moved, payload=b""))  # type: ignore[arg-type]
        except Exception as error:
            errors.append(error)
        finally:
            release.set()

    monkeypatch.setattr(guide, "list_suggestions", list_suggestions)
    first_worker = threading.Thread(target=render_first)
    moved_worker = threading.Thread(target=render_moved)

    # Release both workers even if an assertion fails while coordinating their previews.
    try:
        first_worker.start()
        assert ready.wait(5.0), "The first preview did not reach placement"
        moved_worker.start()
        first_worker.join(5.0)
        moved_worker.join(5.0)
    finally:
        release.set()
        first_worker.join(5.0)
        if moved_worker.ident is not None:
            moved_worker.join(5.0)

        guide.close()

    # Each caller must receive pixels aligned with its own frame, even when the other frame has moved.
    assert not first_worker.is_alive() and not moved_worker.is_alive(), "Concurrent previews did not finish"
    assert not errors, f"Concurrent previews raised: {errors}"
    for name, center in (("first", (285, 100)), ("moved", (325, 125))):
        overlay = overlays[name]
        assert overlay is not None, f"The {name} frame lost its suggestion"
        rows, columns = np.nonzero(overlay[:, :, 3])
        assert len(rows) > 0, f"The {name} frame has no visible suggestion pixels"
        actual = (float(np.median(columns)), float(np.median(rows)))
        assert np.allclose(actual, center, atol=2), f"The {name} overlay used another frame's pose: {actual}"


@pytest.mark.sanity
def test_frame_preparation_keeps_pause_and_status_responsive(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Pause and status answer while another thread is still preparing a camera frame.
    """
    import sketchloop.experiments.online_guides.codex_guide as codex_module

    from types import SimpleNamespace

    guide = CodexGuide(["unused"], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None)
    entered, release, controlled = threading.Event(), threading.Event(), threading.Event()
    original_flatten = codex_module.flatten_shading
    errors: list[Exception] = []

    def slow_flatten(gray: np.ndarray) -> np.ndarray:
        """
        Hold expensive frame preparation until the control caller has answered.
        """
        entered.set()
        assert release.wait(5.0), "Frame preparation was not released"
        return original_flatten(gray)

    def render() -> None:
        """
        Prepare a blank preview or capture its exception.
        """
        try:
            guide.draw_overlay(SimpleNamespace(pixels=np.full((360, 512), 255, np.uint8)))  # type: ignore[arg-type]
        except Exception as error:
            errors.append(error)

    def pause_and_read_status() -> None:
        """
        Exercise the public controls before preparation finishes.
        """
        guide.set_paused(True)
        guide.describe()
        controlled.set()

    monkeypatch.setattr(codex_module, "flatten_shading", slow_flatten)
    preview_worker = threading.Thread(target=render)
    control_worker = threading.Thread(target=pause_and_read_status)

    # Keep the frame blocked until both control calls have completed, releasing it on failure too.
    try:
        preview_worker.start()
        assert entered.wait(5.0), "The preview did not start frame preparation"
        control_worker.start()
        assert controlled.wait(5.0), "Pause and status blocked behind frame preparation"
    finally:
        release.set()
        preview_worker.join(5.0)
        if control_worker.ident is not None:
            control_worker.join(5.0)

        guide.close()

    # Preparation must finish normally after the controls have already answered.
    assert not preview_worker.is_alive() and not control_worker.is_alive(), "Preview or control thread did not finish"
    assert not errors, f"Frame preparation raised: {errors}"


@pytest.mark.sanity
def test_codex_process_collects_quantized_mtime_images_and_keeps_reply_when_error_log_fails(tmp_path: Path) -> None:
    """
    CodexProcess._collect_images accepts new files whose filesystem mtime truncates slightly below started_ns, and an
    unwritable error log warns without discarding a valid completed reply.
    """
    # Build a fake codex command that prints a version and a valid session reply.
    script = tmp_path / "fake_codex.py"
    script.write_text(
        "import json, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('codex 0.1.0')\n"
        "    sys.exit(0)\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'sess-1'}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'ok'}}))\n",
        encoding="utf-8",
    )
    # Use a directory path as error_log so opening it as a file raises OSError on every platform.
    unwritable_log = tmp_path / "error_log_dir"
    unwritable_log.mkdir()
    images_root = tmp_path / "images"
    process = CodexProcess([sys.executable, str(script)], "gpt-6-sol", "prompt", unwritable_log, images_root=images_root)
    try:
        # Unwritable error_log must not discard the valid completed stdout from _run_command.
        code, stdout = process._run_command([sys.executable, str(script)], 5.0)
        assert code == 0 and "sess-1" in stdout, f"Expected completed reply despite log failure, got code={code} out={stdout}"

        # A brand-new image whose mtime truncated 200 ms below started_ns must still be collected.
        process._session = "sess-1"
        session_folder = images_root / "sess-1"
        session_folder.mkdir(parents=True)
        image_file = session_folder / "new.png"
        image_file.write_bytes(b"png-bytes")
        started_ns = image_file.stat().st_mtime_ns + 200_000_000
        collected = process._collect_images(set(), started_ns)
        assert collected == {str(image_file): b"png-bytes"}, f"Expected quantized-mtime image collected, got {collected}"
    finally:
        process.close()


@pytest.mark.parametrize("bad_kind", ["empty", "outside", "malformed-region"])
def test_focused_replacement_keeps_the_old_part_until_a_visible_alternative_arrives(
        tmp_path: Path, sheet_frame: np.ndarray, monkeypatch: pytest.MonkeyPatch, bad_kind: str) -> None:
    """
    Failed focused replies retain the old part, retries retain the chosen polygon, and valid alternatives track within it.
    """
    from sketchloop.candidates.reveal import fill_lasso

    now = [0.0]
    reference = draw_reference()
    canvas = replace(make_paper_canvas(sheet_frame, 0, 512, 360), pixels=reference)
    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=tmp_path,
                       clock=lambda: now[0])
    original = GuideSuggestion(id="original", label="wheel", shapes=(GuideShape(polyline=((380, 100), (440, 110))),))
    region = ((380, 120), (470, 120), (450, 210), (400, 210))
    reply = {"sketching": "pausing", "note": "Another wheel.", "remove": [{"id": "original", "reason": "outdated"}],
             "show": [{"id": "new", "label": "wheel", "shapes": [{"polyline": [[0, 150], [511, 150]]}]}]}
    bad = json.loads(json.dumps(reply))
    if bad_kind == "empty":
        bad["show"] = []
    elif bad_kind == "outside":
        bad["show"][0]["shapes"] = [{"polyline": [[10, 30], [80, 30]]}]
    else:
        bad["show"][0]["region"] = [0, 0, 999, 999]

    initial = {"sketching": "pausing", "note": "wheel", "remove": [],
               "show": [{"id": original.id, "label": original.label, "shapes": [shape.to_json() for shape in original.shapes]}]}
    answers = iter((initial, bad, reply))

    def answer(image: np.ndarray, text: str) -> dict[str, object]:
        """
        Return the initial part, a failed alternative, and a usable replacement through the real turn handler.
        """
        return {"result": json.dumps(next(answers))}

    monkeypatch.setattr(guide, "_ask", answer)
    try:
        guide.observe(canvas)
        guide._take_turn(reference, [], [], "")
        guide.draw_overlay(canvas)
        now[0] = 1.0
        guide.request_focus(region)
        turn = guide._wait_for_turn()
        assert turn is not None, "The focused request never became a turn"
        guide._take_turn(*turn)

        # Empty, out-of-area, and malformed replies cannot clear a guide that is still useful to copy.
        held = guide.draw_overlay(canvas)
        assert held is not None and held[100, 380, 3] > 0, f"The {bad_kind} reply erased the old guide"
        guide.request_suggestion()
        shift = np.array([[1, 0, 20], [0, 1, 12]], dtype=np.float32)
        moved = cv2.warpAffine(reference, shift, (512, 360), borderValue=255)
        canvas = replace(canvas, pixels=moved)
        guide.observe(canvas)
        turn = guide._wait_for_turn()
        assert turn is not None, "Suggest could not retry a failed part request"
        guide._take_turn(*turn)
        overlay = guide.draw_overlay(canvas)

        # Even a model that draws across the whole sheet is displayed only inside the chosen polygon.
        focus_mask = cv2.warpAffine(fill_lasso(region, 512, 360), shift, (512, 360)) > 0
        tolerated_focus = cv2.dilate(focus_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        assert overlay is not None and np.any(overlay[:, :, 3]), "The usable focused alternative was not shown"
        assert not np.any(overlay[:, :, 3][~tolerated_focus]), "The model's whole sketch leaked outside the requested part"
        assert guide._log["suggestions"]["original"]["removed_reason"] == "outdated", "Replacement provenance was lost"

        # Part bounds and their displayed pixels follow the same paper move.
        moved = cv2.warpAffine(moved, shift, (512, 360), borderValue=255)
        placed = guide.draw_overlay(replace(canvas, pixels=moved))
        moved_mask = cv2.warpAffine(focus_mask.astype(np.uint8), shift, (512, 360)) > 0
        tolerated = cv2.dilate(moved_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        assert placed is not None and np.any(placed[:, :, 3]), "The focused part disappeared after paper movement"
        assert not np.any(placed[:, :, 3][~tolerated]), "The focus region stayed behind when the part moved"
        before_rows, before_columns = np.nonzero(overlay[:, :, 3])
        after_rows, after_columns = np.nonzero(placed[:, :, 3])
        movement = (np.median(after_columns) - np.median(before_columns), np.median(after_rows) - np.median(before_rows))
        assert np.allclose(movement, (20, 12), atol=2), f"The part moved independently of the paper: {movement}"
    finally:
        guide.close()

    # Focus geometry is retained alongside the raw reply so the displayed part can be interpreted later.
    log = json.loads((tmp_path / "guide.json").read_text())
    recorded = log["turns"][-1]["focus_region"]
    assert np.allclose(recorded, np.array(region) + (20, 12), atol=2), "The queued focus did not follow paper movement"
    assert log["suggestions"]["new"]["region"] == recorded, "The displayed crop was not recorded"


@pytest.mark.sanity
def test_hand_coverage_keeps_the_verified_guide_on_stable_paper_and_hides_a_lost_sheet(
        tmp_path: Path, sheet_frame: np.ndarray) -> None:
    """
    Covered anchors retain a verified guide on stable paper, while changed geometry or blank paper still hides it.
    """
    reference = draw_reference()
    canvas = replace(make_paper_canvas(sheet_frame, 0, 512, 360), pixels=reference)
    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=tmp_path)
    proposal = GuideSuggestion(id="part", label="window", shapes=(GuideShape(polyline=((400, 100), (440, 130))),))
    try:
        guide.observe(canvas)
        guide._apply_reply(GuideReply(sketching=GuideSketching.PAUSING, note="window", remove=(), show=(proposal,)),
                           1, guide._make_reference_map(reference))
        baseline = guide.draw_overlay(canvas)
        assert baseline is not None and baseline[:, :, 3].any(), "The guide did not obtain an initial verified pose"
        covered = reference.copy()
        cv2.rectangle(covered, (100, 70), (370, 310), 35, -1)
        held = guide.draw_overlay(replace(canvas, pixels=covered))

        # A hand covering the original anchors must not remove the part still visible beside it.
        assert held is not None and held[100, 400, 3] > 0, "A hand erased the entire guide on stationary paper"
        assert not held[70:311, 100:371, 3].any(), "Guide pixels were painted over the hand"
        next_part = GuideReply(sketching=GuideSketching.PAUSING, note="next", remove=(("part", "followed"),),
                               show=(replace(proposal, id="next"),))
        guide._apply_reply(next_part, 2, guide._make_reference_map(reference))
        assert [item.id for item in guide.list_suggestions()] == ["part"], "Occlusion allowed premature replacement"
        assert canvas.geometry is not None, "The synthetic camera frame did not supply paper geometry"
        changed_geometry = replace(canvas.geometry, rotation=(canvas.geometry.rotation + 90) % 360)
        unsafe = guide.draw_overlay(replace(canvas, pixels=covered, geometry=changed_geometry))
        assert unsafe is not None and not unsafe[:, :, 3].any(), "An unverified changed sheet retained a floating guide"
        lost = guide.draw_overlay(replace(canvas, pixels=np.full_like(reference, 255)))
        assert lost is not None and not lost[:, :, 3].any(), "Blank paper retained a guide without placement evidence"
    finally:
        guide.close()

    # Retaining geometry is distinct from a measured ink match in the saved tracking evidence.
    log = json.loads((tmp_path / "guide.json").read_text())
    assert any(item["retained_by_geometry"] for item in log["tracking"]), "The held pose has no recorded geometry evidence"


@pytest.mark.sanity
def test_focus_change_during_process_construction_prevents_the_obsolete_call() -> None:
    """
    A focus request made during transport construction cancels the old turn before it can call the model.
    """
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []
    results: list[dict[str, object]] = []

    class Process:
        """
        Record whether the superseded turn ever reaches transport.
        """
        def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
            """
            Record an unexpected model call.
            """
            calls.append("ask")
            return {"result": WAIT_REPLY}

        def kill(self) -> None:
            """
            Record cancellation of an already running call.
            """
            calls.append("kill")

        def close(self) -> None:
            """
            Record disposal of the superseded transport.
            """
            calls.append("close")

    def construct(*args: object) -> Process:
        """
        Hold construction until a different focus has been selected.
        """
        entered.set()
        assert release.wait(5.0), "Process construction was not released"
        return Process()

    guide = CodexGuide(["unused"], model="test", initial_prompt="a car", canvas_size=(512, 360), folder=None,
                       start_process=construct)

    def ask() -> None:
        """
        Attempt the old turn and capture its cancellation result.
        """
        results.append(guide._ask(draw_reference(), "Guide phase: quick"))

    worker = threading.Thread(target=ask)
    try:
        worker.start()
        assert entered.wait(5.0), "The old turn did not start constructing its process"
        guide.request_focus(((430, 150),))
    finally:
        release.set()
        worker.join(5.0)
        guide.close()

    # A request superseded before transport is ready must not spend a model call or count as a provider failure.
    assert not worker.is_alive(), "The obsolete turn did not stop"
    assert calls == ["close"], f"The old request launched a model call after focus changed: {calls}"
    assert len(results) == 1 and results[0].get("cancelled"), f"Intentional cancellation was not identified: {results}"


@pytest.mark.sanity
def test_codex_guide_reports_single_capacity_hidden_tracking_place_and_list_models_env(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    CodexGuide caps describe().max_suggestions at 1, reports temporarily hidden suggestions clearly in turn prompts,
    and passes configured command and sanitized environment to list_models().
    """
    guide = CodexGuide([sys.executable], model="test", initial_prompt="a chair", canvas_size=(512, 360), folder=None,
                       max_suggestions=3, idle_seconds=60.0)
    assert guide.describe().max_suggestions == 1, f"Expected single-concept capacity, got {guide.describe().max_suggestions}"

    # Temporarily hidden suggestions describe tracking occlusion rather than outside the canvas.
    guide._placement_visible[1] = False
    hidden = GuideSuggestion(id="s1", label="curved arm", shapes=(), turn=1, shown_at=0.0)
    prompt_text = guide._describe_turn([], [hidden], "", [])
    assert "temporarily hidden while tracking" in prompt_text, f"Expected tracking wording, got {prompt_text}"
    assert "outside the canvas" not in prompt_text, f"Unexpected off-canvas wording in {prompt_text}"

    # list_models respects configured_command and strips OPENAI_API_KEY via build_codex_environment.
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    recorded: dict[str, Any] = {}

    def fake_run(arguments: Sequence[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        """
        Record the command and environment passed to subprocess.run.
        """
        recorded["arguments"] = list(arguments)
        recorded["env"] = options.get("env")
        return subprocess.CompletedProcess(list(arguments), 0, stdout=b'{"models": []}')

    monkeypatch.setattr(subprocess, "run", fake_run)
    CodexGuide.list_models("custom-codex --profile work")
    assert recorded["arguments"] == ["custom-codex", "--profile", "work", "debug", "models"], f"Bad cmd: {recorded}"
    assert isinstance(recorded["env"], dict) and "OPENAI_API_KEY" not in recorded["env"], f"Env leaked key: {recorded}"

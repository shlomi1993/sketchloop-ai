"""
Tests of the lasso reveal: lasso checks, candidate alignment, new-line reveal, ranking, and dismissal.
"""

import cv2
import hashlib
import math
import numpy as np
import pytest

from collections.abc import Callable

from sketchloop.candidates import CandidateRequest
from sketchloop.candidates.generators.fake import FakeCandidateGenerator, describe_fake_transform
from sketchloop.candidates.reveal import (InvalidLassoError, LASSO_MESSAGE, RevealParams, RevealedLines, check_lasso,
                                          decode_candidate, fill_lasso, find_dismissed, find_sketch_strokes,
                                          fit_candidate, keep_thin_strokes, propose_area, rank_reveals, reveal_lines)
from sketchloop.domain import ColorMode, ImageRef


WIDTH, HEIGHT = 512, 360
PARAMS = RevealParams()


def draw_car_body(canvas: np.ndarray) -> None:
    """
    Draw an asymmetric car-like outline, a box with a raised cabin, in black.
    """
    cv2.rectangle(canvas, (150, 160), (350, 220), 0, 3)
    cv2.polylines(canvas, [np.array([(190, 160), (220, 110), (300, 110), (320, 160)], np.int32)], False, 0, 3)


def make_canvas() -> np.ndarray:
    """
    Return a white canvas with the car body drawn on it.
    """
    canvas = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    draw_car_body(canvas)
    return canvas


def encode_request(canvas: np.ndarray, seed: int) -> tuple[CandidateRequest, bytes]:
    """
    Encode a canvas as the strokes of a candidate request with the given seed.
    """
    payload = cv2.imencode(".png", canvas)[1].tobytes()
    image = ImageRef(path="strokes.png", width=WIDTH, height=HEIGHT, mode=ColorMode.L, media_type="image/png",
                     sha256=hashlib.sha256(payload).hexdigest())
    return CandidateRequest(strokes=image, prompt="a car", seed=seed), payload


def trace_circle(center: tuple[int, int], radius: int) -> np.ndarray:
    """
    Return a closed circle as an Nx2 array of x, y points, as a traced outline of a hidden image.
    """
    angles = np.linspace(0, 2 * np.pi, 120)
    return np.stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)], axis=1)


def make_reveal(score: float, usable: bool = True) -> RevealedLines:
    """
    Build revealed lines with the given score, for ranking.
    """
    return RevealedLines(mask=np.zeros((2, 2), np.uint8), pixel_count=int(score), skeleton_pixels=1, attached_share=1.0,
                         score=score, usable=usable)


@pytest.mark.parametrize("seed", [0, 44])
def test_fit_recovers_the_fake_transform(seed: int) -> None:
    """
    Aligning a fake candidate recovers its scale within one search step and puts its copy of the sketch within 3 px of it.
    """
    canvas = make_canvas()
    strokes = find_sketch_strokes(canvas, None)
    request, payload = encode_request(canvas, seed)
    candidate = decode_candidate(FakeCandidateGenerator().generate(request, payload))
    fit = fit_candidate(candidate, strokes, PARAMS)
    scale, shift_x, shift_y = describe_fake_transform(seed)

    # The fit inverts the fake's scale, within one geometric step of the search.
    step = (PARAMS.max_scale / PARAMS.min_scale) ** (1 / (PARAMS.scale_count - 1))
    assert abs(math.log(fit.scale * scale)) <= math.log(step), f"Fit scale {fit.scale}, expected about {1 / scale}"

    # The candidate's copy of the body's centre lands within 3 px of it, which a scale off by part of a step cannot move.
    x, y = 250, 165
    placed = (fit.scale * (x * scale + shift_x) + fit.shift_x, fit.scale * (y * scale + shift_y) + fit.shift_y)
    assert abs(placed[0] - x) <= 3 and abs(placed[1] - y) <= 3, f"Centre {(x, y)} placed at {placed} by {fit}"
    assert fit.cost_pixels <= PARAMS.max_alignment_cost_pixels, f"An exact copy must align, got cost {fit.cost_pixels}"


def test_fit_cost_rejects_unrelated_candidates_and_needs_strokes() -> None:
    """
    A candidate without the sketch's shape costs more than the limit, and a blank sketch gives no fit.
    """
    canvas = make_canvas()
    unrelated = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    cv2.circle(unrelated, (100, 100), 30, 0, 3)
    fit = fit_candidate(unrelated, find_sketch_strokes(canvas, None), PARAMS)

    # The circle cannot cover the car body at any scale or shift.
    assert fit.cost_pixels > PARAMS.max_alignment_cost_pixels, f"Expected a cost over the limit, got {fit}"

    # With no strokes there is nothing to align to.
    blank = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    assert fit_candidate(canvas, find_sketch_strokes(blank, None), PARAMS) is None, "A blank sketch must give no fit"


@pytest.mark.sanity
def test_reveal_shows_new_lines_only_inside_the_lasso_and_off_the_strokes() -> None:
    """
    An attached wheel inside the lasso is revealed, lines outside it and on strokes stay hidden, and solid marks are handled.
    """
    canvas = make_canvas()
    strokes = find_sketch_strokes(canvas, None)
    placed = canvas.copy()
    cv2.circle(placed, (200, 248), 28, 0, 3)  # Wheel touching the body's bottom edge, inside the lasso
    cv2.circle(placed, (420, 80), 28, 0, 3)  # Shape outside the lasso
    lasso = fill_lasso(((160, 200), (250, 200), (250, 300), (160, 300)), WIDTH, HEIGHT)
    revealed = reveal_lines(placed, strokes, lasso, PARAMS)

    # Nothing shows outside the lasso or on the existing strokes.
    assert not np.any(revealed.mask[lasso == 0]), "Lines outside the lasso must stay hidden"
    assert not np.any(revealed.mask[strokes > 0]), "The sketch's own strokes must never be revealed"

    # The wheel shows, attached to the body, so the reveal is usable with a score of its attached pixels.
    assert revealed.pixel_count >= PARAMS.min_reveal_pixels, f"Expected the wheel revealed, got {revealed.pixel_count} px"
    assert revealed.attached_share == 1.0 and revealed.usable, f"Expected an attached, usable reveal, got {revealed}"
    assert revealed.score == revealed.pixel_count, f"Score must be pixels times attached share, got {revealed.score}"

    # A solid mark the size of a clipboard clip's end mostly does not anchor alignment, while the thin lines keep every pixel.
    clipped = make_canvas()
    cv2.rectangle(clipped, (8, 100), (18, 125), 0, -1)
    clip_strokes = find_sketch_strokes(clipped, None)
    thin = keep_thin_strokes(clip_strokes, PARAMS)
    kept, before = cv2.countNonZero(thin[:, :40]), cv2.countNonZero(clip_strokes[:, :40])
    assert kept * 5 < before, f"Most of a solid clip must not anchor alignment, kept {kept} of {before} px"
    assert np.array_equal(thin[:, 40:], strokes[:, 40:]), "Removing the clip must leave the drawn lines whole"

    # A candidate that redraws the person's own thick ring adds nothing, although the ring does not anchor alignment.
    ringed = make_canvas()
    cv2.circle(ringed, (200, 250), 28, 0, 9)
    redrawn = reveal_lines(ringed, find_sketch_strokes(ringed, None), lasso, PARAMS)
    assert not redrawn.usable, f"A redrawn existing ring must not be revealed as new, got {redrawn.pixel_count} px"

    # A filled area, such as a shaded tire, is revealed as its outline.
    filled = canvas.copy()
    cv2.circle(filled, (200, 240), 20, 0, -1)
    outline = reveal_lines(filled, strokes, lasso, PARAMS).mask
    assert outline[240, 200] == 0 and outline[259, 200] > 0, "A filled area must show its edge, not its inside"

    # A filled area cut by the lasso shows only its own edge, with no band along the cut.
    cut = reveal_lines(filled, strokes, fill_lasso(((200, 200), (250, 200), (250, 300), (200, 300)), WIDTH, HEIGHT), PARAMS)
    assert not cut.mask[233:257, 200:206].any(), "The lasso's cut through a filled area must not show as a line"


@pytest.mark.sanity
def test_detached_shape_is_not_usable_and_ranking_prefers_attached() -> None:
    """
    A shape away from the strokes is revealed but not usable, and ranking keeps usable reveals, newer Prompt versions first.
    """
    canvas = make_canvas()
    strokes = find_sketch_strokes(canvas, None)
    detached = canvas.copy()
    cv2.circle(detached, (200, 290), 28, 0, 3)
    lasso = fill_lasso(((160, 200), (250, 200), (250, 340), (160, 340)), WIDTH, HEIGHT)
    revealed = reveal_lines(detached, strokes, lasso, PARAMS)

    # The floating circle has pixels but none attached.
    assert revealed.pixel_count >= PARAMS.min_reveal_pixels and revealed.attached_share == 0.0, f"Got {revealed}"
    assert not revealed.usable and revealed.score == 0.0, f"A detached shape must not be usable, got {revealed}"

    # Unusable and missing reveals are skipped, the higher score wins, and equal scores go to the newer candidate.
    reveals = [make_reveal(300.0), revealed, None, make_reveal(500.0), make_reveal(300.0), make_reveal(900.0, usable=False)]
    order = rank_reveals(reveals, [1] * len(reveals))
    assert order == [3, 4, 0], f"Expected usable reveals by score, newer first on ties, got {order}"

    # A candidate from a newer Prompt version goes before a better-scored one from an older version.
    order = rank_reveals(reveals, [2, 1, 1, 1, 2, 3])
    assert order == [4, 0, 3], f"Expected the newer Prompt version first, then the score, got {order}"


@pytest.mark.sanity
def test_check_lasso_refuses_unusable_loops_and_clamps_usable_ones(read_refusal: Callable[..., str]) -> None:
    """
    Too few points, no area, a tiny area, too many points, or malformed points are refused with the one-line message, while
    points beyond the canvas are clamped and repeats dropped.
    """
    unusable = {
        "too-few": [(10, 10), (10, 10), (50, 50), (50, 50)],
        "zero-area": [(10, 10), (60, 10), (110, 10), (160, 10)],
        "too-small": [(10, 10), (12, 10), (12, 12)],
        "too-many": [(x, (x * 7) % 300) for x in range(1001)],
        "not-a-point": [(10, 10), (50, 10), "x"],
        "not-ints": [(10, 10), (50, 10), (50.5, 50)],
    }

    # Each unusable loop is refused with the message that tells the participant what to draw.
    for name, points in unusable.items():
        refusal = read_refusal(lambda: check_lasso(points, WIDTH, HEIGHT, PARAMS), InvalidLassoError)
        assert refusal == LASSO_MESSAGE, f"Expected the lasso message for {name}, got {refusal!r}"

    # A loop beyond the canvas becomes the whole canvas's corners, without the repeated and closing points.
    checked = check_lasso([[-20, -5], [-20, -5], [600, 0], [600, 400], [0, 400], [-20, -5]], WIDTH, HEIGHT, PARAMS)
    assert checked == ((0, 0), (511, 0), (511, 359), (0, 359)), f"Unexpected checked lasso {checked}"


@pytest.mark.sanity
def test_find_dismissed_hits_the_newest_piece_within_reach() -> None:
    """
    A click near overlapping pieces dismisses the newest, and a click beyond the reach dismisses nothing.
    """
    older, newer = np.zeros((HEIGHT, WIDTH), np.uint8), np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.line(older, (100, 100), (200, 100), 255, 3)
    cv2.line(newer, (150, 105), (250, 105), 255, 3)
    masks = {1: older, 2: newer}

    # Near both, the newer wins, near only the older, the older, and beyond the reach, none.
    hits = [find_dismissed(masks, x, y, PARAMS) for x, y in ((160, 103), (110, 105), (110, 109), (-5, 100))]
    assert hits == [2, 1, None, None], f"Unexpected dismissals {hits}"


@pytest.mark.sanity
def test_propose_area_circles_the_longest_new_part_beside_the_sketch() -> None:
    """
    A wheel beside the car body is circled, its existing body line and a shape far from the sketch are not, and a blocked
    wheel leaves nothing to propose.
    """
    canvas = make_canvas()
    strokes = find_sketch_strokes(canvas, None)
    body_line = np.array([(150.0, 220.0), (350.0, 220.0)])  # The body's bottom edge, which the sketch already has
    outlines = (trace_circle((200, 250), 25), trace_circle((460, 40), 25), body_line)
    loop = propose_area(outlines, strokes, np.zeros_like(strokes), PARAMS)
    inside = fill_lasso(loop, WIDTH, HEIGHT) if loop is not None else np.zeros_like(strokes)

    # The loop holds the whole wheel with a margin and stays away from the far shape.
    assert loop is not None and inside[250, 200] and inside[250, 172] and inside[250, 228], f"The wheel is not circled: {loop}"
    assert not inside[40, 460], "A shape far from the sketch must stay unproposed, since paper there stays white"

    # With the wheel's area blocked, as after it was circled once, nothing near the sketch is left to propose.
    blocked = fill_lasso(loop, WIDTH, HEIGHT) if loop is not None else strokes
    assert propose_area(outlines, strokes, blocked, PARAMS) is None, "A blocked part must not be proposed again"

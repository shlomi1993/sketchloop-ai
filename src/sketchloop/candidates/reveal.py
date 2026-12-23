"""
Pure lasso reveal functions: lasso checks, candidate alignment by scale and shift, new-line reveal, ranking, and dismissal.
"""

import cv2
import math
import numpy as np

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Final

from sketchloop.candidates import CandidateGenerationError, GeneratedCandidate
from sketchloop.domain import ControlValue, SketchLoopError, require
from sketchloop.follow import find_occluders, make_ellipse
from sketchloop.line_parts import (LinePartParams, count_skeleton_pixels, drop_specks, extract_new_lines,
                                   list_extraction_settings)
from sketchloop.outlines import OUTLINE_METHOD, draw_new_outlines, trace_outlines
from sketchloop.preprocessing import decode_grayscale, encode_grayscale_png, extract_canvas_strokes


REVEAL_METHOD: Final = ("aligned-lasso-reveal", "5")  # Name and version, bumped whenever results change
LASSO_MESSAGE: Final = "Circle a larger, closed area on the screen with the mouse."
STROKE_LEVEL: Final = 128  # Pixels of the extracted strokes darker than this are strokes
PROPOSAL_METHOD: Final = ("longest-new-outlines", "1")  # Name and version of how a pause's area is chosen, bumped when it changes
PROPOSAL_REACH_PIXELS: Final = 60  # A proposed part lies this close to the sketch, since paper far from it stays white
PROPOSAL_JOIN_PIXELS: Final = 12  # New lines this close together count as one part
PROPOSAL_MARGIN_PIXELS: Final = 12  # Space a proposed loop leaves around its part


class InvalidLassoError(SketchLoopError, ValueError):
    """
    Raised for a lasso the system cannot use, with a one-line reason.
    """
    pass  # A lasso the system cannot use, with a one-line reason


@dataclass(frozen=True, slots=True, kw_only=True)
class RevealParams:
    """
    Settings for lasso checks, candidate alignment, new-line reveal, and dismissal.
    """
    min_scale: float = 0.35  # Smallest candidate scale searched
    max_scale: float = 2.2  # Largest candidate scale searched, for a generator that draws the object smaller than the sketch
    scale_count: int = 33  # Scales searched, spaced geometrically
    distance_cap_pixels: float = 30.0  # Chamfer distances are capped at this
    max_alignment_cost_pixels: float = 4.0  # A candidate whose best mean distance exceeds this does not align, provisional
    attach_distance_pixels: int = 8  # A revealed component this close to a stroke attaches to the sketch
    min_component_pixels: int = 30  # Smaller revealed components are not counted for attachment
    min_reveal_pixels: int = 150  # Fewer revealed pixels is not a usable reveal
    min_attached_share: float = 0.5  # Share of revealed component pixels that must attach
    min_lasso_area_pixels: int = 100  # Smaller loops are refused
    max_lasso_points: int = 1000  # The page simplifies longer paths
    dismiss_reach_pixels: int = 6  # A click this close to a revealed line dismisses it
    max_stroke_width_pixels: int = 11  # Thicker extracted marks, such as a clipboard clip or a filled area, are not strokes
    outline_width_pixels: int = 2  # A revealed area thicker than a line is shown as an outline this wide
    show_outlines: bool = False  # Show an image drawn over the sketch as its outlines instead of its own pixels
    propose_areas: bool = False  # Circle and reveal the hidden image's likeliest next part each time drawing pauses
    lines: LinePartParams = LinePartParams()  # Extraction of new lines


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateFit:
    """
    Scale and shift that place a candidate on the canvas, with the mean distance it leaves.
    """
    scale: float  # Candidate pixels are multiplied by this
    shift_x: float  # Then shifted by this many canvas pixels to the right
    shift_y: float  # And this many down
    cost_pixels: float  # Mean capped distance from the sketch's strokes to the placed candidate's lines

    def __post_init__(self) -> None:
        """
        Validate that the scale is positive, the shifts are finite, and the cost is at least 0.
        """
        values = (self.scale, self.shift_x, self.shift_y, self.cost_pixels)
        finite = all(isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) for value in values)
        require(finite and self.scale > 0 and self.cost_pixels >= 0, f"Candidate fit needs a scale > 0, finite shifts, and a cost >= 0, got {values}.")  # noqa: E501


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RevealedLines:
    """
    The candidate lines revealed inside a lasso, with their counts, attachment, and score.
    """
    mask: np.ndarray  # 255 on revealed candidate lines, 0 elsewhere, at the canvas size
    pixel_count: int  # Revealed pixels
    skeleton_pixels: int  # Pixels of the mask's one-pixel skeleton, 0 when nothing is revealed
    attached_share: float  # Share of the counted components' pixels that attach to the sketch
    score: float  # pixel_count times attached_share, or pixel_count alone when attachment is not required, which ranks reveals
    usable: bool  # Whether the pixel and attachment minimums are met


def check_lasso(points: Sequence[Sequence[int]], width: int, height: int, params: RevealParams) -> tuple[tuple[int, int], ...]:
    """
    Clamp a lasso path into the canvas and refuse one that is too long, malformed, or encloses too little area.

    Args:
        points (Sequence[Sequence[int]]): Lasso points as x and y canvas pixels.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.
        params (RevealParams): Lasso point and area limits.

    Returns:
        tuple[tuple[int, int], ...]: The clamped points without repeats or a repeated start.
    """
    # Refuse a path the page should have simplified, or one whose points are not pairs of ints.
    if not 3 <= len(points) <= params.max_lasso_points:
        raise InvalidLassoError(LASSO_MESSAGE)

    is_pair = [isinstance(point, Sequence) and not isinstance(point, str) and len(point) == 2 for point in points]
    if not all(is_pair) or not all(isinstance(value, int) and not isinstance(value, bool) for point in points for value in point):
        raise InvalidLassoError(LASSO_MESSAGE)

    # Clamp every point into the canvas, then drop repeated points and a point that repeats the start.
    clamped = [(min(max(x, 0), width - 1), min(max(y, 0), height - 1)) for x, y in points]
    kept = [point for index, point in enumerate(clamped) if index == 0 or point != clamped[index - 1]]
    if len(kept) > 1 and kept[-1] == kept[0]:
        kept.pop()

    # A loop needs three corners and enough area inside its outline to hold a part, which a straight path lacks.
    if len(kept) < 3:
        raise InvalidLassoError(LASSO_MESSAGE)

    outline = np.zeros((height, width), dtype=np.uint8)
    cv2.polylines(outline, [np.array(kept, dtype=np.int32)], True, 255, 1, lineType=cv2.LINE_8)
    if cv2.countNonZero(fill_lasso(kept, width, height) & ~outline) < params.min_lasso_area_pixels:
        raise InvalidLassoError(LASSO_MESSAGE)

    return tuple(kept)


def fill_lasso(points: Sequence[tuple[int, int]], width: int, height: int) -> np.ndarray:
    """
    Fill the lasso's outline into a mask of the canvas size.

    Args:
        points (Sequence[tuple[int, int]]): Lasso points as x and y canvas pixels.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.

    Returns:
        np.ndarray: Mask with 255 inside the lasso and 0 elsewhere.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255, lineType=cv2.LINE_8)
    return mask


def find_hidden_area(canvas_gray: np.ndarray, filled: np.ndarray | None) -> np.ndarray:
    """
    Return where the sketch's own strokes are unknown: hands, shadows, and areas the camera did not see.
    """
    # Hands, arms, dark shadows, and areas outside the camera's view, where the sketch's own strokes are unknown.
    return find_occluders(canvas_gray) | (filled > 0 if filled is not None else False)


def find_sketch_strokes(canvas_gray: np.ndarray, filled: np.ndarray | None) -> np.ndarray:
    """
    Extract the canvas strokes as the model input does, then remove hands and areas the camera did not see.

    Args:
        canvas_gray (np.ndarray): Paper canvas in grayscale.
        filled (np.ndarray | None): Mask of areas filled in because the camera did not see them, or None.

    Returns:
        np.ndarray: Stroke mask with 255 where drawn.
    """
    # Extract the strokes as the suggester's input was extracted, then remove hands and areas the camera did not see.
    payload = encode_grayscale_png(canvas_gray, "canvas.png", "Canvas cannot be encoded as PNG. Capture again and retry.")[1]
    strokes = decode_grayscale(extract_canvas_strokes(payload).payload) < STROKE_LEVEL
    return np.where(strokes & ~find_hidden_area(canvas_gray, filled), 255, 0).astype(np.uint8)


def find_thick_parts(mask: np.ndarray, params: RevealParams) -> np.ndarray:
    """
    Return the parts of a mask thicker than the widest stroke.
    """
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, make_ellipse(params.max_stroke_width_pixels // 2 + 1))


def keep_thin_strokes(strokes: np.ndarray, params: RevealParams) -> np.ndarray:
    """
    Drop the thick parts of marks, which mislead alignment, keeping the thin lines that touch them.
    """
    # Drop the thick parts of marks, which mislead alignment, keeping the thin lines that touch them.
    return cv2.bitwise_and(strokes, cv2.bitwise_not(cv2.dilate(find_thick_parts(strokes, params), make_ellipse(1))))


def decode_candidate(candidate: GeneratedCandidate) -> np.ndarray:
    """
    Decode a candidate's output in grayscale and crop it to the canvas, dropping the model's padding.

    Args:
        candidate (GeneratedCandidate): Candidate whose output to decode.

    Returns:
        np.ndarray: Grayscale output cropped to the canvas box.
    """
    # Decode the output in grayscale and crop it to the canvas, dropping the model's padding.
    payload = candidate.payloads[candidate.output.path]
    gray = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise CandidateGenerationError("Candidate output cannot be decoded as an image. Generate another candidate.")

    left, top, width, height = candidate.canvas_box
    return gray[top:top + height, left:left + width]


def trace_candidate(candidate: GeneratedCandidate) -> tuple[np.ndarray, ...]:
    """
    Trace the outlines of a candidate drawn over the sketch, in canvas pixels.

    Args:
        candidate (GeneratedCandidate): Candidate whose output keeps the strokes' layout.

    Returns:
        tuple[np.ndarray, ...]: The lines, each an Nx2 array of x, y points.
    """
    left, top, width, height = candidate.canvas_box
    image = cv2.imdecode(np.frombuffer(candidate.payloads[candidate.output.path], np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "A candidate's image was decoded when it was made."
    sketch = decode_grayscale(candidate.payloads[candidate.model_input.path])
    return trace_outlines(image[top:top + height, left:left + width], sketch)


def find_candidate_lines(candidate_gray: np.ndarray, params: LinePartParams) -> np.ndarray:
    """
    Find the candidate's line pixels, clearly darker than the local paper or dark outright.

    Args:
        candidate_gray (np.ndarray): Candidate output in grayscale.
        params (LinePartParams): Median size, contrast, and dark level.

    Returns:
        np.ndarray: Mask with 1 on lines and 0 elsewhere.
    """
    # Lines are pixels clearly darker than the local paper, or dark outright, as extract_new_lines finds them.
    median = cv2.medianBlur(candidate_gray, params.median_pixels)
    is_line = (median.astype(np.int16) - candidate_gray > params.line_contrast) | (candidate_gray < params.dark_level)
    return is_line.astype(np.uint8)


def fit_candidate(candidate_gray: np.ndarray, strokes: np.ndarray, params: RevealParams) -> CandidateFit | None:
    """
    Search the scale and shift that place the candidate's lines closest to the sketch's strokes.

    Args:
        candidate_gray (np.ndarray): Candidate output in grayscale, cropped to the canvas.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        params (RevealParams): Scale range, scale count, and distance cap.

    Returns:
        CandidateFit | None: The best fit, or None when the sketch has no strokes.
    """
    # With no strokes there is nothing to align the candidate to.
    rows, columns = np.nonzero(strokes)
    if rows.size == 0:
        return None

    # Match the strokes' box as a template against the capped distance to the candidate's lines at each scale.
    top, left = int(rows.min()), int(columns.min())
    template = (strokes[top:rows.max() + 1, left:columns.max() + 1] > 0).astype(np.float32)
    count = float(template.sum())
    lines = find_candidate_lines(candidate_gray, params.lines)
    cap = params.distance_cap_pixels
    pad = max(template.shape) + 2
    best = (math.inf, 1.0, 0, 0)
    for scale in np.geomspace(params.min_scale, params.max_scale, params.scale_count):
        scaled = cv2.resize(lines, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        distance = np.minimum(cv2.distanceTransform(1 - scaled, cv2.DIST_L2, 3), cap)
        distance = cv2.copyMakeBorder(distance, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=cap)
        costs = cv2.matchTemplate(distance, template, cv2.TM_CCORR) / count
        low, _, (x, y), _ = cv2.minMaxLoc(np.asarray(costs, dtype=np.float32))
        if low < best[0]:
            best = (low, float(scale), x - pad, y - pad)

    # Candidate pixel u lands on the canvas at scale * u - (x, y) + (left, top).
    cost, scale, x, y = best

    # Clamp float rounding below zero, which an exact match on a near-empty sketch can give.
    return CandidateFit(scale=scale, shift_x=float(left - x), shift_y=float(top - y), cost_pixels=max(float(cost), 0.0))


def fit_in_place(candidate_gray: np.ndarray, strokes: np.ndarray, params: RevealParams) -> CandidateFit:
    """
    Fit a candidate drawn over the sketch's own layout as it lies, measuring only how well it covers the strokes.

    Args:
        candidate_gray (np.ndarray): Candidate output in grayscale, cropped to the canvas.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        params (RevealParams): Line extraction and distance cap.

    Returns:
        CandidateFit: An identity fit with the mean capped distance from the strokes to the candidate's lines.
    """
    # A candidate drawn over the sketch's own layout lies on the canvas as it is, and its cost only reports how well its lines
    # cover the strokes, measured as the search measures it, with no strokes costing nothing.
    lines = find_candidate_lines(candidate_gray, params.lines)
    distance = np.minimum(cv2.distanceTransform(1 - lines, cv2.DIST_L2, 3), params.distance_cap_pixels)
    covered = distance[strokes > 0]
    return CandidateFit(scale=1.0, shift_x=0.0, shift_y=0.0, cost_pixels=float(covered.mean()) if covered.size else 0.0)


def fit_to_sketch(candidate_gray: np.ndarray, strokes: np.ndarray, params: RevealParams, *,
                  preserves_layout: bool) -> CandidateFit | None:
    """
    Fit a candidate in place when it keeps the strokes' layout, and by searching scale and shift otherwise.

    Args:
        candidate_gray (np.ndarray): Candidate output in grayscale, cropped to the canvas.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        params (RevealParams): Fit settings.
        preserves_layout (bool): Whether the candidate keeps the strokes' layout.

    Returns:
        CandidateFit | None: The fit, or None when a search finds no strokes to fit to.
    """
    # A candidate that keeps the strokes' layout needs no search over scale and shift.
    if preserves_layout:
        return fit_in_place(candidate_gray, strokes, params)

    return fit_candidate(candidate_gray, strokes, params)


def place_candidate(candidate_gray: np.ndarray, fit: CandidateFit, width: int, height: int) -> np.ndarray:
    """
    Scale and shift the candidate onto a white canvas of the given size by its fit.
    """
    matrix = np.array([[fit.scale, 0, fit.shift_x], [0, fit.scale, fit.shift_y]], dtype=np.float32)
    return cv2.warpAffine(candidate_gray, matrix, (width, height), flags=cv2.INTER_AREA, borderValue=255)


def measure_attached_share(revealed: np.ndarray, strokes: np.ndarray, params: RevealParams) -> float:
    """
    Measure the share of the revealed components' pixels that lie close to a sketch stroke.

    Args:
        revealed (np.ndarray): Revealed line mask.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        params (RevealParams): Minimum component size and attachment distance.

    Returns:
        float: Attached share from 0 to 1, or 0 when no component is large enough to count.
    """
    # Count the revealed components large enough to matter, and the pixels of those that come close to a stroke.
    distance = cv2.distanceTransform(np.where(strokes > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(revealed, connectivity=8)
    attached_pixels, component_pixels = 0, 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < params.min_component_pixels:
            continue

        component_pixels += area
        if distance[labels == label].min() <= params.attach_distance_pixels:
            attached_pixels += area

    return attached_pixels / component_pixels if component_pixels else 0.0


def score_revealed_mask(mask: np.ndarray, strokes: np.ndarray, params: RevealParams) -> RevealedLines:
    """
    Count and score revealed lines by their pixels that attach to the sketch, usable once both minimums are met.

    Args:
        mask (np.ndarray): Revealed lines, 255 where shown.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        params (RevealParams): Attachment and usability settings.

    Returns:
        RevealedLines: The mask with its counts, attachment, score, and whether it is usable.
    """
    pixel_count = cv2.countNonZero(mask)
    attached_share = measure_attached_share(mask, strokes, params)
    usable = pixel_count >= params.min_reveal_pixels and attached_share >= params.min_attached_share
    score = pixel_count * attached_share if params.min_attached_share > 0 else float(pixel_count)
    return RevealedLines(mask=mask, pixel_count=pixel_count, skeleton_pixels=count_skeleton_pixels(mask) if pixel_count else 0,
                         attached_share=attached_share, score=score, usable=usable)


def reveal_lines(placed_gray: np.ndarray, strokes: np.ndarray, lasso: np.ndarray, params: RevealParams) -> RevealedLines:
    """
    Reveal the placed candidate's new lines inside the lasso and score them.

    Args:
        placed_gray (np.ndarray): Candidate placed on the canvas in grayscale.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        lasso (np.ndarray): Filled lasso mask.
        params (RevealParams): Outline, speck, and usability settings.

    Returns:
        RevealedLines: The revealed mask with its counts, attachment, score, and whether it is usable.
    """
    # Show a new area thicker than a line, such as a dark tire, as its outline, so the piece reads as drawn lines.
    new_lines = extract_new_lines(placed_gray, strokes, params.lines)
    inside = cv2.erode(find_thick_parts(new_lines, params), make_ellipse(params.outline_width_pixels))
    outlined = cv2.bitwise_and(new_lines, cv2.bitwise_not(inside))

    # Keep the outlined lines inside the lasso, without specks, so the lasso's cut through an area adds no line.
    mask = drop_specks(cv2.bitwise_and(outlined, lasso), params.lines.min_speck_pixels)
    return score_revealed_mask(mask, strokes, params)


def rank_reveals(reveals: Sequence[RevealedLines | None], prompt_versions: Sequence[int]) -> list[int]:
    """
    Rank usable reveals by newer Prompt version, then higher score, then newer candidate.

    Args:
        reveals (Sequence[RevealedLines | None]): Reveals oldest candidate first, None for one that did not align or
            was already shown.
        prompt_versions (Sequence[int]): Prompt version of each reveal's candidate.

    Returns:
        list[int]: Indexes of the usable reveals, best first.
    """
    # Reveals come oldest candidate first, None for one that did not align or was already shown, with their candidates'
    # Prompt versions. The newer version goes first, then the higher score, and ties go to the newer candidate.
    usable = [
        (prompt_versions[index], reveal.score, index) for index, reveal in enumerate(reveals)
        if reveal is not None and reveal.usable
    ]
    return [index for _, _, index in sorted(usable, reverse=True)]


def propose_area(outlines: tuple[np.ndarray, ...], strokes: np.ndarray, blocked: np.ndarray,
                 params: RevealParams) -> tuple[tuple[int, int], ...] | None:
    """
    Loop around the part of a hidden image beside the sketch with the most line the sketch lacks, as a person would circle it.

    Args:
        outlines (tuple[np.ndarray, ...]): Lines traced from the hidden image, in canvas pixels.
        strokes (np.ndarray): Sketch strokes, 255 where drawn.
        blocked (np.ndarray): Mask that is nonzero where no part may be proposed, such as areas circled before.
        params (RevealParams): Lasso limits, the shortest usable reveal, and line extraction settings.

    Returns:
        tuple[tuple[int, int], ...] | None: The checked loop in canvas pixels, or None when no part is long enough.
    """
    # Look only near the sketch and away from blocked areas, since paper far from the drawing stays white.
    height, width = strokes.shape
    near = cv2.dilate(strokes, make_ellipse(PROPOSAL_REACH_PIXELS)) > 0
    area = np.where(near & (blocked == 0), 255, 0).astype(np.uint8)
    lines = draw_new_outlines(outlines, strokes, area, params.lines)

    # Group lines that lie close together into parts, and keep the part with the most line when it is enough to show.
    count, labels = cv2.connectedComponents(cv2.dilate(lines, make_ellipse(PROPOSAL_JOIN_PIXELS)))
    sizes = [int(np.count_nonzero(lines[labels == label])) for label in range(1, count)]
    if not sizes or max(sizes) < params.min_reveal_pixels:
        return None

    # Loop around the part with a margin, along its convex outline.
    part = np.where(labels == 1 + int(np.argmax(sizes)), lines, 0).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(cv2.dilate(part, make_ellipse(PROPOSAL_MARGIN_PIXELS))))[:, 0, :]
    return check_lasso([(int(x), int(y)) for x, y in hull], width, height, params)


def find_dismissed(masks: Mapping[int, np.ndarray], x: int, y: int, params: RevealParams) -> int | None:
    """
    Find the newest revealed piece within reach of a click.

    Args:
        masks (Mapping[int, np.ndarray]): Revealed masks by reveal number.
        x (int): Click column in canvas pixels.
        y (int): Click row in canvas pixels.
        params (RevealParams): Dismiss reach.

    Returns:
        int | None: The hit reveal's number, or None when the click hits no piece.
    """
    # Look at the newest piece first, hitting it when any of its pixels lies within reach of the click.
    reach = params.dismiss_reach_pixels
    top, left = max(0, y - reach), max(0, x - reach)
    for number in sorted(masks, reverse=True):
        rows, columns = np.nonzero(masks[number][top:max(0, y + reach + 1), left:max(0, x + reach + 1)])
        if rows.size and np.min((rows + top - y) ** 2 + (columns + left - x) ** 2) <= reach * reach:
            return number

    return None


def describe_reveal_params(params: RevealParams) -> dict[str, ControlValue]:
    """
    List the reveal method, its version, and every reveal and line extraction setting for the record.

    Args:
        params (RevealParams): Reveal settings to describe.

    Returns:
        dict[str, ControlValue]: Settings by name.
    """
    name, version = REVEAL_METHOD
    values = {field.name: getattr(params, field.name) for field in fields(params) if field.name != "lines"}
    outline_name, outline_version = OUTLINE_METHOD
    outlines = {"outline_method": outline_name, "outline_method_version": outline_version}
    proposal_name, proposal_version = PROPOSAL_METHOD
    proposals = {"proposal_method": proposal_name, "proposal_method_version": proposal_version} if params.propose_areas else {}
    return ({"reveal_method": name, "reveal_method_version": version} | values | outlines | proposals
            | list_extraction_settings(params.lines))

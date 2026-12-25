"""
Ink mask extraction, live sketch pose verification, and generated pencil image registration for image-capable guides.
"""

import cv2
import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from sketchloop.experiments.online_guides.loop import TRACK_SCALES, make_stroke_map, track_drawing
from sketchloop.experiments.online_guides.svg import GuideError, GuideReplyError
from sketchloop.follow import find_occluders


MAX_IMAGE_BYTES: Final = 32 * 1024 * 1024  # Largest generated artifact read into memory
REPEATED_STROKE_REACH_PIXELS: Final = 1.0  # Distance from sharp source ink removed without erasing nearby form contours
MIN_NEW_STROKE_PIXELS: Final = 12  # Smaller remnants do not make a usable suggestion
MIN_STROKE_COMPONENT_PIXELS: Final = 3  # Small connected contours kept after subtracting source strokes
MAX_ALIGNMENT_DISTANCE_PIXELS: Final = 5.0  # Largest accepted 95th-percentile source-to-generated stroke distance
MAX_ASPECT_RATIO_CHANGE: Final = 0.05  # Small native dimension rounding allowed before anchor verification
MAX_ANCHOR_DISTANCE_PIXELS: Final = 3.0  # Distance at which at least 80% of unchanged source anchors must agree
MAX_COMPLETION_DISTANCE_PIXELS: Final = 12.0  # Largest 95th-percentile residual allowed at unchanged placement
MAX_TRACKING_DISTANCE_PIXELS: Final = 2.5  # Largest source-ink distance for a new or retained live placement
RETAINED_TRACKING_PERCENTILE: Final = 60  # Source ink that must still fit a previously verified placement
IDENTITY_WARP: Final = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class InkMasks:
    """
    Ink and occluder masks extracted once from a shading-flattened canvas.
    """
    darkness: np.ndarray  # Local stroke darkness (0..255) relative to the 31x31 median paper estimate
    occluders: np.ndarray  # Boolean mask of hands, pens, or large dark occluders
    source_ink: np.ndarray  # Boolean mask of sharp pencil strokes outside occluders (>= 3 px components)
    paper_ink: np.ndarray  # Boolean mask of strokes and occluders kept clear of guide overlays


def is_plausible_warp(warp: np.ndarray, max_anisotropy: float) -> bool:
    """
    Tell whether an affine warp only zooms, shifts, and slightly turns or stretches, as a moved paper or camera does.
    """
    singular_values = np.linalg.svd(warp[:, :2], compute_uv=False)
    rotation_degrees = abs(float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))))
    return (float(np.linalg.det(warp[:, :2])) > 0 and 0.6 <= singular_values.min() and singular_values.max() <= 1.7
            and singular_values.max() / singular_values.min() <= max_anisotropy and rotation_degrees <= 10)


def filter_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """
    Return a boolean mask keeping only connected components with at least min_area pixels.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    kept = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(labels, kept)


def mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Return half-open (left, top, right, bottom) pixel bounds of nonzero mask pixels, or None when empty.
    """
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None

    return int(columns.min()), int(rows.min()), int(columns.max() + 1), int(rows.max() + 1)


def distance_to_mask(mask: np.ndarray) -> np.ndarray:
    """
    Return the L2 pixel distance from each pixel to the nearest True pixel in mask.
    """
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def extract_ink_masks(normalized: np.ndarray, *, original: np.ndarray | None = None) -> InkMasks:
    """
    Extract darkness, occluders, sharp source ink, and paper mask once from a shading-flattened canvas.

    Args:
        normalized (np.ndarray): Shading-flattened grayscale paper.
        original (np.ndarray | None, optional): Unflattened frame for hand detection. Defaults to None.

    Returns:
        InkMasks: Shared per-frame masks, with the original hand interior retained when available.
    """
    # Compute the 31x31 paper estimate and occluder mask once per frame so callers never repeat them.
    paper = cv2.medianBlur(normalized, 31).astype(np.int16)
    darkness = np.clip(paper - normalized.astype(np.int16), 0, 255).astype(np.uint8)

    # Filled white borders must not make the darker paper itself look like a hand.
    source = normalized if original is None else np.minimum(original, np.percentile(original, 80)).astype(np.uint8)
    occluders = find_occluders(source)

    # Flattening whitens a hand's interior, so detect it on the original frame and fill its enclosed interior.
    if original is not None and np.any(occluders):
        filled = occluders.astype(np.uint8)
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
        occluders = filled > 0
    raw_ink = darkness >= 12
    source_ink = filter_components(raw_ink & ~occluders, MIN_STROKE_COMPONENT_PIXELS)
    return InkMasks(darkness=darkness, occluders=occluders, source_ink=source_ink, paper_ink=raw_ink | occluders)


def find_source_ink(gray: np.ndarray) -> np.ndarray:
    """
    Mask sharp pencil strokes outside hands, keeping specks of at least 3 pixels.
    """
    return extract_ink_masks(gray).source_ink


def measure_stroke_distance(image: np.ndarray, source_ink: np.ndarray, percentile: float = 95) -> float:
    """
    Return the given percentile of the distances from the source strokes to the nearest strokes of an image.
    """
    distances = distance_to_mask(find_source_ink(image))
    return float(np.percentile(distances[source_ink], percentile))


def find_drawing_ink(canvas: np.ndarray, *, include_small_parts: bool = False,
                     source_ink: np.ndarray | None = None, original: np.ndarray | None = None) -> np.ndarray:
    """
    Mask the drawing's significant strokes, leaving out page edges, specks, and parts under 5% of the largest one.

    Args:
        canvas (np.ndarray): Shading-flattened grayscale paper.
        include_small_parts (bool, optional): Keep all parts of at least 12 pixels. Defaults to False.
        source_ink (np.ndarray | None, optional): Already extracted source mask. Defaults to None.
        original (np.ndarray | None, optional): Unflattened frame for occluders when extracting a mask. Defaults to None.

    Returns:
        np.ndarray: Boolean mask of drawing anchors outside occluders.
    """
    # Exclude page edges and specks from live tracking, retaining significant parts of the actual drawing.
    sharp_ink = source_ink if source_ink is not None else extract_ink_masks(canvas, original=original).source_ink
    count, labels, stats, _ = cv2.connectedComponentsWithStats(sharp_ink.astype(np.uint8))
    height, width = canvas.shape
    parts = []
    for index in range(1, count):
        left, top, part_width, part_height, area = stats[index]
        touches_edge = left <= 1 or top <= 1 or left + part_width >= width - 1 or top + part_height >= height - 1
        thin = max(part_width, part_height) >= 12 * max(1, min(part_width, part_height))
        if area >= 12 and not (touches_edge and thin):
            parts.append(index)
    if not parts:
        return np.zeros_like(canvas, dtype=bool)

    minimum_area = 12 if include_small_parts else max(stats[index, cv2.CC_STAT_AREA] for index in parts) * 0.05
    return np.isin(labels, [index for index in parts if stats[index, cv2.CC_STAT_AREA] >= minimum_area])


def measure_tracking_distance(reference: np.ndarray, current: np.ndarray, warp: np.ndarray,
                              percentile: float = 90, *, ignored: np.ndarray | None = None) -> float:
    """
    Return a source-to-current ink distance, or infinity when the pose or visible evidence is insufficient.

    Args:
        reference (np.ndarray): Source-frame drawing ink.
        current (np.ndarray): Current drawing ink.
        warp (np.ndarray): Affine source-to-current map.
        percentile (float, optional): Source-ink distance percentile. Defaults to 90.
        ignored (np.ndarray | None, optional): Current-frame occluders excluded from the evidence. Defaults to None.

    Returns:
        float: Distance in pixels at the requested percentile, or infinity for an unsupported pose.
    """
    # Reject distortion and partial off-page matches before checking the original drawing's ink against this frame.
    if not is_plausible_warp(warp, 1.12):
        return float("inf")

    determinant = float(np.linalg.det(warp[:, :2]))
    transformed = cv2.warpAffine(reference.astype(np.uint8), warp, current.shape[::-1], flags=cv2.INTER_NEAREST) > 0
    expected_pixels = np.count_nonzero(reference) * determinant
    if expected_pixels < 30 or np.count_nonzero(current) < 30 or np.count_nonzero(transformed) < expected_pixels * 0.85:
        return float("inf")

    # Hands are unavailable evidence, rather than evidence that the source strokes moved or disappeared.
    if ignored is not None:
        transformed &= ~ignored
        if np.count_nonzero(transformed) < 30:
            return float("inf")

    distances = distance_to_mask(current)
    return float(np.percentile(distances[transformed], percentile))


def find_sketch_placement(reference: np.ndarray, current: np.ndarray) -> np.ndarray | None:
    """
    Find the zoom and shift that put the placement frame's drawing ink on the current ink, or None without a verified one.
    """
    # Search source-ink matches across zoom levels without rewarding paper edges or penalizing added drawing.
    box = mask_bounds(reference)
    if box is None:
        return None

    left, top, right, bottom = box
    source = reference[top:bottom, left:right].astype(np.uint8)
    bounded = np.minimum(distance_to_mask(current), MAX_COMPLETION_DISTANCE_PIXELS)
    candidates = []
    for scale in TRACK_SCALES:
        template = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).astype(np.float32)
        if template.shape[0] > current.shape[0] or template.shape[1] > current.shape[1] or not np.any(template):
            continue

        scores = cv2.matchTemplate(bounded, template, cv2.TM_CCORR) / np.count_nonzero(template)
        for index in np.argsort(scores, axis=None)[:2]:
            row, column = np.unravel_index(index, scores.shape)
            warp = np.array([[scale, 0, column - scale * left], [0, scale, row - scale * top]], dtype=np.float32)
            candidates.append((float(scores[row, column]), warp))

    # A low search score alone never permits display. Verify the original drawing's visible sharp strokes.
    for _, warp in sorted(candidates, key=lambda candidate: candidate[0]):
        if measure_tracking_distance(reference, current, warp) <= MAX_TRACKING_DISTANCE_PIXELS:
            return warp

    return None


def track_sketch_ink(reference: np.ndarray, current: np.ndarray, previous: np.ndarray | None) -> np.ndarray | None:
    """
    Find a verified warp from the placement frame's drawing ink to the current ink, trying the last one first, or None.
    """
    # Empty or obscured drawings provide no safe placement.
    if np.count_nonzero(reference) < 30 or np.count_nonzero(current) < 30:
        return None

    # Keep a valid placement fixed instead of letting page edges or new drawing pull it away.
    for candidate in (previous, IDENTITY_WARP):
        if candidate is not None and measure_tracking_distance(reference, current, candidate) <= MAX_TRACKING_DISTANCE_PIXELS:
            return candidate

    # Source-only matching can recover a moved drawing even when unrelated contours dominate the full page.
    candidate = find_sketch_placement(reference, current)
    if candidate is not None:
        return candidate

    # Refine remaining small rotations only after removing page edges, and still require the sharp-ink check.
    maps = [cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 1.0) for ink in (reference, current)]
    candidate = track_drawing(maps[0], maps[1], previous)
    if candidate is not None and measure_tracking_distance(reference, current, candidate) <= MAX_TRACKING_DISTANCE_PIXELS:
        return candidate

    return None


def choose_completion_box(canvas: np.ndarray) -> tuple[int, int, int, int]:
    """
    Choose the close-up the image tool edits: the drawing with room around it, square when it fits, or the whole paper.
    """
    # Ignore thin page-edge artifacts and isolated specks when finding the actual drawing's working area.
    height, width = canvas.shape
    box = mask_bounds(find_drawing_ink(canvas))
    if box is None:
        return 0, 0, width, height

    # Leave space for the model to build form around the drawing's anchors.
    left, top, right, bottom = box
    padding = max(32, round(max(right - left, bottom - top) * 0.65))

    # Prefer a square edit target when it can hold the sketch with room, avoiding near-square generator rounding failures.
    span = max(right - left, bottom - top)
    side = min(span + 2 * padding, width, height)
    if side >= span + 64:
        left = max(0, min(width - side, (left + right - side) // 2))
        top = max(0, min(height - side, (top + bottom - side) // 2))
        return left, top, left + side, top + side

    return max(0, left - padding), max(0, top - padding), min(width, right + padding), min(height, bottom + padding)


def find_completion_translation(image: np.ndarray, source_ink: np.ndarray) -> np.ndarray | None:
    """
    Find a small shift that puts a generated image's strokes on the source strokes, or None without a verified one.
    """
    # Match only original anchors against generated ink, without penalizing substantial new geometry.
    box = mask_bounds(source_ink)
    if box is None:
        return None

    left, top, right, bottom = box
    distances = distance_to_mask(find_source_ink(image))
    anchors = source_ink[top:bottom, left:right]
    scores = cv2.matchTemplate(np.minimum(distances, MAX_COMPLETION_DISTANCE_PIXELS), anchors.astype(np.float32), cv2.TM_CCORR)
    reach = max(8, round(min(image.shape) * 0.15))
    start_x, start_y = max(0, left - reach), max(0, top - reach)
    window = scores[start_y:min(scores.shape[0], top + reach + 1), start_x:min(scores.shape[1], left + reach + 1)]

    # Verify the best local translations with the original p95 bound instead of shearing the generated design.
    for index in np.argsort(window, axis=None)[:32]:
        row, column = np.unravel_index(index, window.shape)
        match_x, match_y = int(column + start_x), int(row + start_y)
        matched = distances[match_y:match_y + bottom - top, match_x:match_x + right - left][anchors]
        if float(np.percentile(matched, 95)) <= MAX_ALIGNMENT_DISTANCE_PIXELS:
            return np.array([[1, 0, left - match_x], [0, 1, top - match_y]], dtype=np.float32)

    return None


def save_guide_bytes(path: Path, payload: bytes) -> None:
    """
    Save bytes the guide keeps, such as a generated image, creating the folder.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    except OSError:
        raise GuideError("Codex images could not be saved. Check the drawing folder's permissions and free space.") from None


def make_image_strokes(payload: bytes, canvas: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Align a generated pencil image to the paper and keep only its new strokes, as an alpha mask at the canvas size.

    Args:
        payload (bytes): The generated image's encoded bytes.
        canvas (np.ndarray): The grayscale paper area the image edited.

    Returns:
        tuple[np.ndarray, dict[str, Any]]: The new strokes' alpha mask and how the image was aligned.
    """
    # Composite transparent input onto white and normalize only the full page extent, preserving the native image separately.
    if not payload or canvas.ndim != 2 or canvas.dtype != np.uint8:
        raise GuideReplyError("Images need nonempty bytes and an 8-bit grayscale paper canvas.")

    try:
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        raise GuideReplyError("The generated image cannot be decoded.") from None

    if image is None or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise GuideReplyError("The generated image is not a readable 8-bit image.")

    native_size = [int(image.shape[1]), int(image.shape[0])]
    if image.ndim == 3:
        if image.shape[2] not in (3, 4):
            raise GuideReplyError("The generated image must be grayscale, RGB, or RGBA.")

        if image.shape[2] == 4:
            alpha = image[:, :, 3:4].astype(np.float32) / 255
            image = np.rint(image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = canvas.shape
    if abs((image.shape[1] / image.shape[0]) / (width / height) - 1) > MAX_ASPECT_RATIO_CHANGE:
        raise GuideReplyError("The image changed the page proportions. Keep the reference page extent.")

    normalized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    source_ink = find_source_ink(canvas)
    if np.count_nonzero(source_ink) < 30:
        raise GuideReplyError("The paper has too few visible strokes to align an image safely.")

    # Test the fixed anchors first, since a substantial completion can overwhelm whole-image correlation.
    identity = IDENTITY_WARP
    aligned, warp, distance = normalized, identity, measure_stroke_distance(normalized, source_ink)
    anchor_distance = measure_stroke_distance(normalized, source_ink, 80)
    fits_anchors = anchor_distance <= MAX_ANCHOR_DISTANCE_PIXELS and distance <= MAX_COMPLETION_DISTANCE_PIXELS
    if distance > MAX_ALIGNMENT_DISTANCE_PIXELS:
        translation = find_completion_translation(normalized, source_ink)
        warp = translation if translation is not None else identity

        # Retain a near-matching concept's geometry when only a minority of tentative source marks differs.
        if translation is None and not fits_anchors:
            warp = track_drawing(make_stroke_map(normalized), make_stroke_map(canvas), identity)
        if warp is None:
            raise GuideReplyError("The generated image cannot be aligned to the paper. Preserve the existing sketch as anchors.")

        if not is_plausible_warp(warp, 1.15):
            raise GuideReplyError("The image needs an implausible alignment. Keep the sketch's layout and scale.")

        aligned = cv2.warpAffine(normalized, warp, (width, height), borderValue=255)
        distance = measure_stroke_distance(aligned, source_ink)
        anchor_distance = measure_stroke_distance(aligned, source_ink, 80)
        if distance > MAX_ALIGNMENT_DISTANCE_PIXELS and not (np.array_equal(warp, identity) and fits_anchors):
            raise GuideReplyError("The image changed too many existing strokes. Keep the sketch's anchors in your completion.")

    # Suppress repeated source ink with a narrow distance mask, preserving pencil antialiasing and nearby new details.
    source_distance = distance_to_mask(source_ink)
    darkness = np.maximum(cv2.medianBlur(aligned, 31).astype(np.int16) - aligned.astype(np.int16), 0)
    strokes = np.clip(darkness * 2, 0, 255).astype(np.uint8)
    strokes[(source_distance <= REPEATED_STROKE_REACH_PIXELS) | (strokes < 24) | find_occluders(canvas)] = 0
    strokes[~filter_components(strokes > 0, MIN_STROKE_COMPONENT_PIXELS)] = 0
    if np.count_nonzero(strokes) < MIN_NEW_STROKE_PIXELS:
        raise GuideReplyError("No usable new pencil strokes remain after removing the existing sketch.")

    details = {
        "native_size": native_size,
        "canvas_size": [width, height],
        "resized": native_size != [width, height],
        "warp": warp.tolist(),
        "alignment_method": ("unchanged" if np.array_equal(warp, identity) else
                             "translated" if np.array_equal(warp[:, :2], identity[:, :2]) else "tracked"),
        "alignment_distance_p80_pixels": round(anchor_distance, 3),
        "alignment_distance_p95_pixels": round(distance, 3),
        "new_stroke_pixels": int(np.count_nonzero(strokes)),
        "repeated_stroke_reach_pixels": REPEATED_STROKE_REACH_PIXELS,
    }
    return strokes, details

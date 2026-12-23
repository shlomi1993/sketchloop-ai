"""
Sketch preprocessing that straightens, crops, normalizes, and resizes a photographed drawing.
"""

import cv2
import hashlib
import math
import numpy as np
import os
import threading

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, TypeAlias

from sketchloop.capture import InvalidSketchError
from sketchloop.domain import ColorMode, ControlValue, ImageRef, Rotation


# Generation conditioning treats pixels this much darker than the paper as strokes, and the crop keeps a margin around them.
STROKE_CONTRAST: Final = 64
CROP_MARGIN_RATIO: Final = 0.05
TARGET_LONG_SIDE_PIXELS: Final = 512

# A paper outline counts only if it covers this share of the image but does not fill it, which would mean no visible edge.
MIN_PAPER_AREA_RATIO: Final = 0.2
MAX_PAPER_AREA_RATIO: Final = 0.95

# Straight sides fitted to the paper count only if the paper fills this share of the shape they enclose, so a hand over the
# sheet does not count, and that shape holds this share of the bright region. Sides meeting at under 30 degrees do not count.
MIN_FITTED_FILL_RATIO: Final = 0.97
MIN_FITTED_REGION_RATIO: Final = 0.8
MIN_CORNER_SINE: Final = 0.5

# Bright areas joined to the paper by a neck narrower than twice this share of the paper's deepest inner distance are not paper.
PAPER_NECK_RATIO: Final = 0.1

# Pixel sizes tuned on a 640 px webcam frame, scaled with the image's long side.
REFERENCE_LONG_SIDE_PIXELS: Final = 640
OPENING_PIXELS: Final = 9
PAPER_ERODE_PIXELS: Final = 25
PAPER_BLUR_PIXELS: Final = 31
MIN_STROKE_AREA_PIXELS: Final = 20
STROKE_REACH_PIXELS: Final = 40
THICKEN_PIXELS: Final = 3
SIDE_TOLERANCE_PIXELS: Final = 2

# Pencil strokes are pixels this much darker than the surrounding paper.
LOCAL_STROKE_CONTRAST: Final = 12

# A partly visible sheet is straightened only when it tilts more than this, so a level sheet is left untouched.
MIN_TILT_DEGREES: Final = 1.0

# Outline points this close to the image border are where the frame cuts a sheet, not the sheet's own corners or edges.
FRAME_EDGE_PIXELS: Final = 3

# Bare file names of the paper-frame canvas and its strokes, placed by the caller.
CANVAS_FILE: Final = "canvas.png"
SHADING_LINE_PIXELS: Final = 21  # Lines up to this thick are closed over when the paper's lighting is estimated
SHADING_BLUR_SIGMA: Final = 2.0  # Light smoothing of the paper lighting, which keeps a shadow's edge sharp
SHADING_PAPER_LEVEL: Final = 250  # Gray level evenly lit paper is shown at
SHADING_WHITE_CUTOFF: Final = 228  # Flattened tones at least this light are paper and shown plain white
CANVAS_STROKES_FILE: Final = "strokes.png"
CANVAS_FILLED_FILE: Final = "canvas-filled.png"

# A held sheet moves only for a detection this far off, as a share of the frame's long side or in degrees of tilt, that
# lasts this many consecutive frames, about 2 s of the 0.5 s preview, so hands, shadows, and exposure do not move it.
SHEET_SHIFT_TOLERANCE_RATIO: Final = 0.02
SHEET_TILT_TOLERANCE_DEGREES: Final = 2.0
SHEET_TURN_DEGREES: Final = 5.0  # A sheet without visible corners tilted this much more than the held one was turned
SHEET_SWITCH_FRAMES: Final = 4

# Left, top, width, and height of the camera frame area the sheet is looked for in, as fractions of the turned frame, and
# how far past the frame's edge a sum of fractions may round, as from a browser's floating-point arithmetic.
FocusArea: TypeAlias = tuple[float, float, float, float]
FOCUS_AREA_TOLERANCE: Final = 1e-6

# The weights, out of 2**15, by which OpenCV's PNG decoder turns blue, green, and red into gray, so a frame converted here
# matches its PNG decoded in grayscale exactly.
GRAY_WEIGHTS: Final = (3737, 19234, 9797)
GRAY_SHIFT: Final = 15

# Rows each thread of a banded median blur takes, since OpenCV runs a large median on one thread.
MEDIAN_BAND_ROWS: Final = 160
MEDIAN_POOL: Final = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="median")

# OpenCV rotation codes by clockwise angle in degrees.
ROTATE_CODES: Final = {
    Rotation.DEG_000: None,
    Rotation.DEG_090: cv2.ROTATE_90_CLOCKWISE,
    Rotation.DEG_180: cv2.ROTATE_180,
    Rotation.DEG_270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class PreprocessingStep:
    """
    One applied preprocessing operation and the parameters it actually used.
    """
    name: str
    params: Mapping[str, ControlValue]

    def __post_init__(self) -> None:
        """
        Validate and normalize the preprocessing step fields.
        """
        # Copy into a read-only view so the recorded parameters cannot change after the fact.
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


@dataclass(frozen=True, slots=True, kw_only=True)
class PreprocessedSketch:
    """
    The processed sketch image, its PNG bytes, and the ordered steps that produced it.
    """
    image: ImageRef
    payload: bytes
    steps: tuple[PreprocessingStep, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class SheetGeometry:
    """
    Where the sheet lies in an upright frame: its corners, or its tilt and box when some corners were hidden.
    """
    frame_width: int  # Width of the upright frame the sheet was found in
    frame_height: int  # Height of the upright frame the sheet was found in
    rotation: int  # Clockwise degrees that turned the frame upright
    corners: tuple[tuple[float, float], ...] | None  # Sheet corners from the top left clockwise, or None when some were hidden
    tilt_degrees: float  # Clockwise tilt of the sheet, which is turned back only when its corners were hidden
    crop: tuple[int, int, int, int] | None  # Left, top, width, and height of the sheet in the turned frame, None with corners


@dataclass(frozen=True, slots=True, kw_only=True)
class PaperCanvas:
    """
    A rectified grayscale paper image with its filled-area mask and preprocessing steps.
    """
    image: ImageRef  # Grayscale paper frame at the canvas size, path "canvas.png" until the caller places it
    payload: bytes  # PNG bytes of the image
    steps: tuple[PreprocessingStep, ...]  # Ordered steps, with crop_to_focus_area and crop_to_paper only when used
    filled: ImageRef  # Mode L mask at the canvas size, 255 where the canvas was filled in rather than seen on the paper
    filled_payload: bytes  # PNG bytes of the filled mask
    geometry: SheetGeometry | None = None  # Sheet geometry the canvas was cut by, or None for a canvas not made from a frame
    pixels: np.ndarray | None = field(default=None, compare=False, repr=False)  # Decoded image, so readers skip the PNG


def odd_kernel_size(reference_pixels: int, scale: float) -> int:
    """
    Scale a pixel size tuned on the reference frame and round it to an odd kernel size of at least 1.
    """
    return max(1, round(reference_pixels * scale)) | 1


def threshold_bright(gray: np.ndarray) -> np.ndarray:
    """
    Separate light paper from a darker background with a blurred Otsu threshold, returning a mask that is 255 on bright pixels.
    """
    return cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def find_paper_corners(gray: np.ndarray, paper_mask: np.ndarray | None = None) -> np.ndarray | None:
    """
    Find the four corners of the largest light region when it is a convex quadrilateral of a plausible size.

    Args:
        gray (np.ndarray): Grayscale image.
        paper_mask (np.ndarray | None, optional): The image's paper mask at its own scale, if already found. Defaults to None.

    Returns:
        np.ndarray | None: The corners as a 4x2 float array, or None when the paper's corners are not all visible.
    """
    # Take the outline of the paper's bright region and check that it is a plausible paper size.
    height, width = gray.shape
    if paper_mask is None:
        paper_mask = find_paper_mask(gray, max(height, width) / REFERENCE_LONG_SIDE_PIXELS)
    contours = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    paper = max(contours, key=cv2.contourArea, default=None)
    area_ratio = 0.0 if paper is None else cv2.contourArea(paper) / (width * height)
    if paper is None or not MIN_PAPER_AREA_RATIO <= area_ratio <= MAX_PAPER_AREA_RATIO:
        return None

    # Simplify the outline and accept it only as a convex quadrilateral.
    corners: np.ndarray = cv2.approxPolyDP(paper, 0.02 * cv2.arcLength(paper, True), True)
    if len(corners) != 4 or not cv2.isContourConvex(corners):
        return None

    # A corner on the frame edge is where the frame cuts the sheet, not a paper corner.
    corners = corners.reshape(4, 2).astype(np.float32)
    if is_on_frame_edge(corners, width, height).any():
        return None

    return corners


def is_on_frame_edge(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Mark which points lie within a few pixels of the image border, where the frame cuts a sheet.
    """
    x, y = points[:, 0], points[:, 1]
    return (x <= FRAME_EDGE_PIXELS) | (y <= FRAME_EDGE_PIXELS) | (x >= width - 1 - FRAME_EDGE_PIXELS) | (y >= height - 1 - FRAME_EDGE_PIXELS)  # noqa: E501


def list_outline_edges(outline: np.ndarray) -> np.ndarray:
    """
    Return the edge vectors of a closed outline, from each point to the next.
    """
    points = outline.reshape(-1, 2).astype(np.float64)
    return np.roll(points, -1, axis=0) - points


def measure_tilt_degrees(edges: np.ndarray) -> float:
    """
    Measure how far edges turn clockwise from level, between -45 and 45 degrees, weighting longer edges more.

    Args:
        edges (np.ndarray): Edge vectors as an Nx2 array, such as the sides of a sheet.

    Returns:
        float: The tilt in degrees, positive when the sheet is turned clockwise in the image.
    """
    # Quadruple each edge angle so edges 90 degrees apart agree, then average them as unit vectors.
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    angles = 4 * np.arctan2(edges[:, 1], edges[:, 0])
    return float(np.degrees(np.arctan2((lengths * np.sin(angles)).sum(), (lengths * np.cos(angles)).sum()) / 4))


def is_valid_corner_quad(corners: np.ndarray, min_area: float = 1.0) -> bool:
    """
    Tell whether four ordered corners form a finite, non-crossed convex quadrilateral with at least min_area square pixels.
    """
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return False

    if len({(round(float(x), 3), round(float(y), 3)) for x, y in corners}) != 4:
        return False

    quad = corners.astype(np.float32)
    return bool(cv2.isContourConvex(quad)) and float(cv2.contourArea(quad)) >= min_area


def order_corners(points: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Order four corners clockwise from top-left while preserving cyclic boundary adjacency around their center.

    Args:
        points (np.ndarray): Four corner points as a 4x2 array.

    Returns:
        tuple[np.ndarray, float]: The ordered corners, and the sheet's tilt in degrees.
    """
    # Order cyclically clockwise in image coordinates first so asymmetric foreshortening can never cross edges.
    offsets = points.astype(np.float64) - points.mean(axis=0)
    cyclic = points[np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))].astype(np.float32)

    # Turn the cyclic corners level around their center and pick the cyclic shift aligned with +x (top/bottom) and +y (sides).
    tilt = measure_tilt_degrees(list_outline_edges(cyclic))
    radians = np.radians(tilt)
    cyclic_offsets = cyclic - cyclic.mean(axis=0)
    level = np.column_stack([cyclic_offsets[:, 0] * np.cos(radians) + cyclic_offsets[:, 1] * np.sin(radians),
                             -cyclic_offsets[:, 0] * np.sin(radians) + cyclic_offsets[:, 1] * np.cos(radians)])
    scores = []
    for shift in range(4):
        top_left, top_right, bottom_right, bottom_left = np.roll(level, -shift, axis=0)
        dx = float((top_right[0] - top_left[0]) + (bottom_right[0] - bottom_left[0]))
        dy = float((bottom_left[1] - top_left[1]) + (bottom_right[1] - top_right[1]))
        scores.append(dx + dy)
    start = int(np.argmax(scores))
    return np.roll(cyclic, -start, axis=0).astype(np.float32), tilt


def warp_by_corners(gray: np.ndarray, source: np.ndarray, tilt: float,
                    aspect_ratio: float | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]:
    """
    Warp the paper onto a rectangle, using known paper proportions when supplied.

    Args:
        gray (np.ndarray): Grayscale image.
        source (np.ndarray): Paper corners from the top left clockwise.
        tilt (float): Clockwise tilt of the sheet in degrees, recorded with the parameters.
        aspect_ratio (float | None, optional): Physical paper width divided by height, or None to use photographed edge
            lengths. Defaults to None.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]: The warped paper, the perspective transform, and the
            parameters used.
    """
    # Size the output by the longer of each pair of opposite edges, then warp the paper onto it.
    top_left, top_right, bottom_right, bottom_left = source
    out_width = round(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    out_height = round(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))

    # Camera foreshortening changes edge lengths, so restore known paper proportions before fitting the canvas.
    if aspect_ratio is not None:
        out_width = max(out_width, round(out_height * aspect_ratio))
        out_height = max(1, round(out_width / aspect_ratio))

    target = np.array([[0, 0], [out_width - 1, 0], [out_width - 1, out_height - 1], [0, out_height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(gray, transform, (out_width, out_height))
    corner_text = " ".join(f"{round(float(x))},{round(float(y))}" for x, y in source)
    params: dict[str, ControlValue] = {
        "corners_found": True,
        "corners": corner_text,
        "tilt_degrees": round(tilt, 1),
        "width": out_width,
        "height": out_height,
    }
    if aspect_ratio is not None:
        params["paper_aspect_ratio"] = aspect_ratio

    return warped, transform, params


def correct_perspective(gray: np.ndarray) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Warp the largest light four-cornered region (the paper) to a rectangle, or keep the image if none is found.

    Args:
        gray (np.ndarray): Grayscale image.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: The straightened image and the perspective parameters used.
    """
    height, width = gray.shape
    corners = find_paper_corners(gray)
    if corners is not None:
        ordered, tilt = order_corners(corners)
        if is_valid_corner_quad(ordered):
            warped, _, params = warp_by_corners(gray, ordered, tilt)
            return warped, params

    return gray, {"corners_found": False, "width": width, "height": height}


def cut_bright_necks(region: np.ndarray) -> np.ndarray:
    """
    Keep the widest part of a bright region, dropping areas joined to it by a neck, such as a lit laptop or reflection.

    Args:
        region (np.ndarray): Mask that is nonzero on one connected bright region.

    Returns:
        np.ndarray: Mask that is 1 on the kept part, or the region itself when no part is wide enough.
    """
    # Find how deep each pixel lies in the region, and keep the largest core deeper than a share of the deepest pixel.
    depth = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    radius = PAPER_NECK_RATIO * float(depth.max())
    count, labels, stats, _ = cv2.connectedComponentsWithStats((depth > radius).astype(np.uint8))
    if count < 2:
        return region

    # Grow the core back by the same distance within the region, which restores the paper but not the areas cut off.
    core = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    near_core = cv2.distanceTransform(np.where(core, 0, 1).astype(np.uint8), cv2.DIST_L2, 5) <= radius
    return (near_core & (region > 0)).astype(np.uint8)


def fit_sheet_sides(outline: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """
    Fit lines to the four longest straight sides of an outline, passing by any bumps between their straight pieces.

    Args:
        outline (np.ndarray): Every point of a closed outline.
        tolerance (float): Distance in pixels within which a point lies on a side.

    Returns:
        list[np.ndarray]: Up to four sides, each a unit direction followed by a point on the line.
    """
    # Every straight piece of the outline is a candidate for a side.
    starts = cv2.approxPolyDP(outline, tolerance, True).reshape(-1, 2).astype(np.float64)
    if len(starts) < 2:
        return []

    directions = list_outline_edges(starts)
    lengths = np.hypot(directions[:, 0], directions[:, 1])
    nonzero = lengths > 0
    if not np.any(nonzero):
        return []

    starts, directions = starts[nonzero], directions[nonzero] / lengths[nonzero, None]
    points = outline.reshape(-1, 2).astype(np.float64)
    sides = []

    # Take the piece whose line passes along the most outline points as a side, drop those points, and look for the next one.
    while len(sides) < 4 and len(points) > 1:
        offsets = points[None] - starts[:, None]
        distances = np.abs(offsets[..., 0] * directions[:, None, 1] - offsets[..., 1] * directions[:, None, 0])
        on_lines = distances <= tolerance
        on_side = on_lines[int(np.argmax(on_lines.sum(axis=1)))]
        if np.count_nonzero(on_side) < 2:
            break

        sides.append(cv2.fitLine(points[on_side].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel().astype(np.float64))
        points = points[~on_side]

    return sides


def cross_sheet_sides(sides: list[np.ndarray], center: np.ndarray) -> np.ndarray | None:
    """
    Cross each of four sides with the next one around the center, giving the shape they enclose.

    Args:
        sides (list[np.ndarray]): Four sides, each a unit direction followed by a point on the line.
        center (np.ndarray): A point between the sides.

    Returns:
        np.ndarray | None: The corners as a 4x2 float array, or None when two neighboring sides are nearly parallel.
    """
    # Order the sides by the direction in which each lies from the center.
    feet = [side[2:] + side[:2] * np.dot(center - side[2:], side[:2]) - center for side in sides]
    ordered = [sides[index] for index in np.argsort([np.arctan2(foot[1], foot[0]) for foot in feet])]
    corners = []

    for side, following in zip(ordered, ordered[1:] + ordered[:1]):
        sine = side[0] * following[1] - side[1] * following[0]
        if abs(sine) < MIN_CORNER_SINE:
            return None

        gap = following[2:] - side[2:]
        corners.append(side[2:] + side[:2] * (gap[0] * following[1] - gap[1] * following[0]) / sine)

    return np.array(corners, dtype=np.float32)


def cut_bright_bumps(paper_mask: np.ndarray) -> np.ndarray:
    """
    Drop bright bumps outside the sheet's four straight sides, such as a reflection on the table that touches its edge.

    Args:
        paper_mask (np.ndarray): Mask that is 255 on one filled bright region.

    Returns:
        np.ndarray: Mask that is 255 on the paper, or the mask itself when four sides do not enclose a sheet full of paper.
    """
    # Fit the sides to the region's outline, which a speck without an area does not have.
    outline = max(cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    moments = cv2.moments(outline)
    if moments["m00"] == 0:
        return paper_mask

    tolerance = SIDE_TOLERANCE_PIXELS * max(1.0, max(paper_mask.shape) / REFERENCE_LONG_SIDE_PIXELS)
    sides = fit_sheet_sides(outline, tolerance)
    center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    sheet = cross_sheet_sides(sides, center) if len(sides) == 4 else None
    if sheet is None or not cv2.isContourConvex(sheet):
        return paper_mask

    # Keep only what lies inside the sides, when that is full of paper and holds most of the region.
    inside = np.zeros_like(paper_mask)
    cv2.fillConvexPoly(inside, np.round(sheet).astype(np.int32), 255)
    inside &= paper_mask
    paper_area = np.count_nonzero(inside)
    is_full = paper_area >= MIN_FITTED_FILL_RATIO * cv2.contourArea(sheet)
    holds_region = paper_area >= MIN_FITTED_REGION_RATIO * np.count_nonzero(paper_mask)
    return inside if is_full and holds_region else paper_mask


def find_paper_mask(image: np.ndarray, scale: float) -> np.ndarray:
    """
    Fill the largest bright region without specks, which finds the paper even when an edge is outside the frame.

    Args:
        image (np.ndarray): Grayscale image.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        np.ndarray: Mask that is 255 inside the paper, or all zero when no bright region exists.
    """
    # Remove bright specks, then label the remaining bright regions.
    opening_size = odd_kernel_size(OPENING_PIXELS, scale)
    bright = cv2.morphologyEx(threshold_bright(image), cv2.MORPH_OPEN, np.ones((opening_size, opening_size), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    paper_mask = np.zeros_like(image)

    # Cut the largest region off from bright areas joined to it by a narrow neck, fill its outline so dark strokes on the
    # paper are not holes in it, then drop bright bumps on its sides.
    if count > 1:
        paper_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        paper = cut_bright_necks((labels == paper_label).astype(np.uint8))
        contours = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(paper_mask, contours, -1, 255, cv2.FILLED)
        paper_mask = cut_bright_bumps(paper_mask)

    return paper_mask


def measure_sheet_tilt(gray: np.ndarray, scale: float, tilt_from_hull: bool, paper_mask: np.ndarray | None = None) -> float:
    """
    Measure the sheet's tilt from its visible edges, skipping edges where the frame cuts it, and leave a level sheet.

    Args:
        gray (np.ndarray): Grayscale image.
        scale (float): Ratio of the image's long side to the reference long side.
        tilt_from_hull (bool): Measure from the outline's convex hull, so a hand reaching in from the frame edge
            cannot turn the sheet.
        paper_mask (np.ndarray | None, optional): The image's paper mask at this scale, if already found. Defaults to None.

    Returns:
        float: Clockwise tilt in degrees, 0 for no paper or a tilt below the minimum.
    """
    paper_mask = find_paper_mask(gray, scale) if paper_mask is None else paper_mask
    contours = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return 0.0

    # Measure the tilt from the paper's own edges, skipping edges where the frame cuts the sheet, and leave a level sheet.
    # The convex hull bridges a hand or arm reaching in from the frame edge, whose sides would otherwise read as the sheet's.
    height, width = gray.shape
    paper = max(contours, key=cv2.contourArea)
    paper = cv2.convexHull(paper) if tilt_from_hull else paper
    outline = cv2.approxPolyDP(paper, 0.004 * cv2.arcLength(paper, True), True).reshape(-1, 2).astype(np.float64)
    on_frame = is_on_frame_edge(outline, width, height)
    inner_edges = list_outline_edges(outline)[~(on_frame & np.roll(on_frame, -1))]
    tilt = measure_tilt_degrees(inner_edges) if len(inner_edges) else 0.0
    return tilt if abs(tilt) >= MIN_TILT_DEGREES else 0.0


def build_tilt_matrix(width: int, height: int, tilt: float) -> tuple[np.ndarray, int, int]:
    """
    Build the affine rotation matrix and enlarged canvas size that remove a clockwise tilt from a frame.

    Args:
        width (int): Upright frame width in pixels.
        height (int): Upright frame height in pixels.
        tilt (float): Clockwise tilt in degrees to remove.

    Returns:
        tuple[np.ndarray, int, int]: The 2x3 affine matrix and the enlarged width and height.
    """
    rotation = cv2.getRotationMatrix2D((width / 2, height / 2), tilt, 1.0)
    cos, sin = abs(rotation[0, 0]), abs(rotation[0, 1])
    new_width, new_height = round(width * cos + height * sin), round(width * sin + height * cos)
    rotation[:, 2] += [(new_width - width) / 2, (new_height - height) / 2]
    return rotation, new_width, new_height


def turn_by_tilt(gray: np.ndarray, tilt: float) -> np.ndarray:
    """
    Turn the image back by the tilt on a canvas large enough to keep every pixel, filling new corners dark.

    Args:
        gray (np.ndarray): Grayscale image.
        tilt (float): Clockwise tilt in degrees to remove.

    Returns:
        np.ndarray: The turned image, or the image itself for no tilt.
    """
    if tilt == 0.0:
        return gray

    # Turn back by the tilt on a canvas large enough for the turned image, filling new corners dark like a table.
    height, width = gray.shape
    rotation, new_width, new_height = build_tilt_matrix(width, height, tilt)
    return cv2.warpAffine(gray, rotation, (new_width, new_height), flags=cv2.INTER_LINEAR, borderValue=0)


def straighten_tilt(gray: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """
    Turn the image so the largest bright region's edges are level, for a tilted sheet whose corners are not all visible.

    Args:
        gray (np.ndarray): Grayscale image.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        tuple[np.ndarray, float]: The straightened image, enlarged to keep every pixel, and the tilt it removed in degrees.
    """
    tilt = measure_sheet_tilt(gray, scale, tilt_from_hull=False)
    return turn_by_tilt(gray, tilt), round(tilt, 1)


def whiten_outside_paper(flattened: np.ndarray, outline: np.ndarray,
                         scale: float) -> tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]:
    """
    Shrink the paper outline away from its edge and whiten everything outside it.

    Args:
        flattened (np.ndarray): Straightened grayscale image.
        outline (np.ndarray): Paper mask, 255 inside the paper.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]: The paper-only image, the shrunk paper mask, and the
            parameters used.
    """
    # Shrink the outline, also from the frame edge, so the paper's own edge is not mistaken for a stroke.
    erode_size = odd_kernel_size(PAPER_ERODE_PIXELS, scale)
    kernel = np.ones((erode_size, erode_size), np.uint8)
    paper_mask = cv2.erode(outline, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    paper_found = bool(paper_mask.any())
    if not paper_found:
        paper_mask = np.full_like(flattened, 255)

    # Whiten everything outside the paper.
    paper_only = np.where(paper_mask > 0, flattened, 255).astype(np.uint8)
    paper_share = round(np.count_nonzero(paper_mask) / paper_mask.size, 3)
    params: dict[str, ControlValue] = {"paper_found": paper_found, "erode_pixels": erode_size, "paper_share": paper_share}
    return paper_only, paper_mask, params


def isolate_paper(gray: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]:
    """
    Straighten the paper by its corners or, when some are hidden, by its edges, then whiten everything outside its outline.

    Args:
        gray (np.ndarray): Grayscale image.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]: The paper-only image, the paper mask, and the parameters used.
    """
    flattened, params = correct_perspective(gray)

    # Straighten a tilted sheet whose corners are not all visible, using its visible edges.
    if not params["corners_found"]:
        flattened, tilt = straighten_tilt(flattened, scale)
        params |= {"tilt_degrees": tilt, "width": flattened.shape[1], "height": flattened.shape[0]}

    paper_only, paper_mask, paper_params = whiten_outside_paper(flattened, find_paper_mask(flattened, scale), scale)
    return paper_only, paper_mask, params | paper_params


def is_within_reach(box: np.ndarray, anchor: np.ndarray, reach: int) -> bool:
    """
    Check whether a box, given as left, top, width, and height, comes within a distance of an anchor box.

    Args:
        box (np.ndarray): Box to check.
        anchor (np.ndarray): Box to measure from.
        reach (int): Allowed gap in pixels.

    Returns:
        bool: True when the box overlaps the anchor grown by the reach.
    """
    left, top, width, height = (int(value) for value in box)
    anchor_left, anchor_top, anchor_width, anchor_height = (int(value) for value in anchor)
    overlaps_horizontally = left < anchor_left + anchor_width + reach and left + width > anchor_left - reach
    overlaps_vertically = top < anchor_top + anchor_height + reach and top + height > anchor_top - reach
    return overlaps_horizontally and overlaps_vertically


def mark_darker_pixels(paper_only: np.ndarray, paper_mask: np.ndarray, blur_size: int) -> np.ndarray:
    """
    Mark paper pixels darker than the local paper brightness, which tolerates uneven light and faint pencil.
    """
    background = cv2.medianBlur(paper_only, blur_size)
    return ((background.astype(np.int16) - paper_only.astype(np.int16)) > LOCAL_STROKE_CONTRAST) & (paper_mask > 0)


def extract_strokes(paper_only: np.ndarray, paper_mask: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]:  # noqa: E501
    """
    Draw the strokes near the main drawing as black on white, or keep the paper image if none are found.

    Args:
        paper_only (np.ndarray): Grayscale image that is white outside the paper.
        paper_mask (np.ndarray): Paper mask, nonzero inside the paper.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]: The drawing, the stroke mask, and the parameters used.
    """
    blur_size = odd_kernel_size(PAPER_BLUR_PIXELS, scale)
    darker = mark_darker_pixels(paper_only, paper_mask, blur_size)

    # Drop specks smaller than the minimum stroke area.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(darker.astype(np.uint8))
    min_area = max(1, round(MIN_STROKE_AREA_PIXELS * scale * scale))
    reach = max(1, round(STROKE_REACH_PIXELS * scale))
    large = [label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= min_area]
    params: dict[str, ControlValue] = {
        "contrast": LOCAL_STROKE_CONTRAST,
        "blur_pixels": blur_size,
        "min_area_pixels": min_area,
        "reach_pixels": reach
    }
    if not large:
        return paper_only, np.zeros_like(paper_only), params | {"found": False}

    # Keep strokes near the largest one, which drops shadows and paper-edge arcs far from the drawing.
    main = max(large, key=lambda label: stats[label, cv2.CC_STAT_AREA])
    near = [label for label in large if is_within_reach(stats[label, :4], stats[main, :4], reach)]
    strokes = np.isin(labels, near).astype(np.uint8) * 255
    drawing = np.where(strokes > 0, 0, 255).astype(np.uint8)
    return drawing, strokes, params | {"found": True, "kept_strokes": len(near), "dropped_strokes": len(large) - len(near)}


def crop_to_drawing(drawing: np.ndarray, strokes: np.ndarray) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Crop the drawing to its strokes plus a small margin, or keep it whole if there are none.

    Args:
        drawing (np.ndarray): Grayscale drawing.
        strokes (np.ndarray): Stroke mask, nonzero on strokes.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: The cropped drawing and the crop parameters used.
    """
    stroke_points = cv2.findNonZero(strokes)
    height, width = drawing.shape
    if stroke_points is None:
        return drawing, {"found": False, "x": 0, "y": 0, "width": width, "height": height}

    # Grow the strokes' bounding box by the margin, clamped to the image.
    x, y, box_width, box_height = cv2.boundingRect(stroke_points)
    margin = round(CROP_MARGIN_RATIO * max(box_width, box_height))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(width, x + box_width + margin), min(height, y + box_height + margin)
    params: dict[str, ControlValue] = {
        "found": True,
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
        "margin_pixels": margin
    }
    return drawing[top:bottom, left:right], params


def decode_grayscale(payload: bytes) -> np.ndarray:
    """
    Decode an encoded image straight to grayscale, since strokes carry the drawing and color would only add noise.

    Args:
        payload (bytes): Encoded raw sketch image.

    Returns:
        np.ndarray: Grayscale image.
    """
    gray = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise InvalidSketchError("Sketch image cannot be decoded for preprocessing. Save it as PNG or JPEG and retry.")

    return gray


def convert_frame_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """
    Turn a BGR frame to gray exactly as encoding it as PNG and decoding that in grayscale would, without either step.

    Args:
        frame (np.ndarray): BGR uint8 frame.

    Returns:
        np.ndarray: The gray image, equal pixel for pixel to the decoded PNG.
    """
    # Weigh the channels in fixed point, as the PNG decoder does.
    blue, green, red = (frame[..., channel].astype(np.uint32) for channel in range(3))
    blue *= GRAY_WEIGHTS[0]
    blue += green * GRAY_WEIGHTS[1]
    blue += red * GRAY_WEIGHTS[2]
    return (blue >> GRAY_SHIFT).astype(np.uint8)


def read_grayscale(source: bytes | np.ndarray) -> np.ndarray:
    """
    Decode encoded image bytes to gray, or convert a BGR or gray frame already in memory, giving the same pixels either way.
    """
    if isinstance(source, bytes):
        return decode_grayscale(source)

    return source if source.ndim == 2 else convert_frame_to_grayscale(source)


def blur_median_in_bands(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    Median-blur an image in overlapping bands of rows on several threads, giving exactly OpenCV's single-call result.

    Args:
        image (np.ndarray): Gray uint8 image.
        kernel_size (int): Odd median kernel size.

    Returns:
        np.ndarray: The blurred image.
    """
    # Each band reads its kernel's reach of real rows beyond its edges, and the image's own edges replicate as in one call.
    height = image.shape[0]
    reach = kernel_size // 2
    blurred = np.empty_like(image)

    def blur_band(top: int) -> None:
        """
        Blur the band of rows that starts at the given row, reading its kernel's reach above and below.
        """
        bottom = min(top + MEDIAN_BAND_ROWS, height)
        low, high = max(top - reach, 0), min(bottom + reach, height)
        blurred[top:bottom] = cv2.medianBlur(image[low:high], kernel_size)[top - low:bottom - low]

    list(MEDIAN_POOL.map(blur_band, range(0, height, MEDIAN_BAND_ROWS)))
    return blurred


def rotate_image(gray: np.ndarray, rotation: int) -> np.ndarray:
    """
    Rotate an image clockwise by 0, 90, 180, or 270 degrees.
    """
    rotate_code = ROTATE_CODES[Rotation(rotation)]
    return gray if rotate_code is None else cv2.rotate(gray, rotate_code)


def thicken_strokes(drawing: np.ndarray, scale: float) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Thicken thin pencil lines by growing the dark pixels, returning the drawing and the kernel size used.
    """
    thicken_size = odd_kernel_size(THICKEN_PIXELS, scale)
    return cv2.erode(drawing, np.ones((thicken_size, thicken_size), np.uint8)), {"kernel_pixels": thicken_size}


def resize_long_side(image: np.ndarray) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Scale an image so its longer side is the target size, keeping the aspect ratio.

    Args:
        image (np.ndarray): Image to resize.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: The resized image and the size and interpolation used.
    """
    height, width = image.shape
    scale = TARGET_LONG_SIDE_PIXELS / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation, interpolation_name = (cv2.INTER_AREA, "area") if scale < 1 else (cv2.INTER_CUBIC, "cubic")
    resized = cv2.resize(image, size, interpolation=interpolation)
    return resized, {"width": size[0], "height": size[1], "interpolation": interpolation_name}


def encode_grayscale_png(image: np.ndarray, path: str, failure_message: str) -> tuple[ImageRef, bytes]:
    """
    Encode a grayscale image and build its image reference.

    Args:
        image (np.ndarray): Grayscale pixels to encode or resize.
        path (str): File or folder path.
        failure_message (str): Error message to report if encoding fails.

    Returns:
        tuple[ImageRef, bytes]: Image reference and encoded grayscale PNG bytes.
    """
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise InvalidSketchError(failure_message)

    payload = buffer.tobytes()
    height, width = image.shape
    image_ref = ImageRef(
        path=path,
        width=width,
        height=height,
        mode=ColorMode.L,
        media_type="image/png",
        sha256=hashlib.sha256(payload).hexdigest()
    )
    return image_ref, payload


def encode_processed_sketch(image: np.ndarray) -> tuple[ImageRef, bytes]:
    """
    Encode the processed sketch as PNG and describe it as `sketch.png` in the run folder.

    Args:
        image (np.ndarray): Processed grayscale sketch.

    Returns:
        tuple[ImageRef, bytes]: The image reference and the PNG bytes.
    """
    return encode_grayscale_png(image, "sketch.png", "Preprocessed sketch cannot be encoded as PNG. Retry with --raw.")


def preprocess_sketch(payload: bytes, rotation: int = Rotation.DEG_000) -> PreprocessedSketch:
    """
    Turn a raw sketch photo into upright, thickened black strokes on white, cropped and resized to 512 px.

    Args:
        payload (bytes): Encoded raw sketch image.
        rotation (int, optional): Clockwise rotation in degrees, one of 0, 90, 180, or 270. Defaults to 0.

    Returns:
        PreprocessedSketch: The processed image reference, PNG bytes, and applied steps.
    """
    if rotation not in ROTATE_CODES:
        raise ValueError(f"Rotation {rotation} is not supported. Use 0, 90, 180, or 270 degrees clockwise.")

    # Decode to grayscale and turn the photo upright before anything depends on orientation.
    gray = decode_grayscale(payload)
    rotated = rotate_image(gray, rotation)
    steps = [
        PreprocessingStep(name="grayscale", params={}),
        PreprocessingStep(name="rotate", params={"degrees_clockwise": rotation}),
    ]

    # Keep only the paper, then only the strokes that belong to the drawing.
    pixel_scale = max(rotated.shape) / REFERENCE_LONG_SIDE_PIXELS
    paper_only, paper_mask, paper_params = isolate_paper(rotated, pixel_scale)
    steps.append(PreprocessingStep(name="isolate_paper", params=paper_params))
    drawing, strokes, stroke_params = extract_strokes(paper_only, paper_mask, pixel_scale)
    steps.append(PreprocessingStep(name="extract_strokes", params=stroke_params))

    # Crop to the strokes, thicken them, and scale to the target size.
    cropped, crop_params = crop_to_drawing(drawing, strokes)
    steps.append(PreprocessingStep(name="crop_to_drawing", params=crop_params))
    thickened, thicken_params = thicken_strokes(cropped, pixel_scale)
    steps.append(PreprocessingStep(name="thicken_strokes", params=thicken_params))
    resized, resize_params = resize_long_side(thickened)
    steps.append(PreprocessingStep(name="resize", params=resize_params))

    image, processed = encode_processed_sketch(resized)
    return PreprocessedSketch(image=image, payload=processed, steps=tuple(steps))


def preprocess_minimally(payload: bytes, rotation: int = Rotation.DEG_000) -> PreprocessedSketch:
    """
    Turn an already clean drawing upright, in grayscale, and resized to 512 px, without finding the paper or cropping.

    Args:
        payload (bytes): Encoded raw sketch image.
        rotation (int, optional): Clockwise rotation in degrees, one of 0, 90, 180, or 270. Defaults to 0.

    Returns:
        PreprocessedSketch: The processed image reference, PNG bytes, and applied steps.
    """
    if rotation not in ROTATE_CODES:
        raise ValueError(f"Rotation {rotation} is not supported. Use 0, 90, 180, or 270 degrees clockwise.")

    resized, resize_params = resize_long_side(rotate_image(decode_grayscale(payload), rotation))
    steps = (
        PreprocessingStep(name="grayscale", params={}),
        PreprocessingStep(name="rotate", params={"degrees_clockwise": rotation}),
        PreprocessingStep(name="resize", params=resize_params),
    )
    image, processed = encode_processed_sketch(resized)
    return PreprocessedSketch(image=image, payload=processed, steps=steps)


def find_skeleton(mask: np.ndarray) -> np.ndarray:
    """
    Compute a morphological skeleton by repeatedly eroding the stroke mask.

    Args:
        mask (np.ndarray): Binary image mask.

    Returns:
        np.ndarray: Binary morphological skeleton of the input mask.
    """
    # Peel the mask with repeated erosions, keeping what each opening removes, which is OpenCV's morphological skeleton.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    remaining = mask.copy()
    skeleton = np.zeros_like(mask)
    while cv2.countNonZero(remaining):
        eroded = cv2.erode(remaining, kernel)

        # Erosion treats the image border as foreground, so a mask filling the whole image never shrinks. Thin it inside a
        # background frame instead, which leaves every other mask's skeleton unchanged.
        if cv2.countNonZero(eroded) == cv2.countNonZero(remaining):
            framed = cv2.copyMakeBorder(remaining, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            return skeleton | find_skeleton(framed)[1:-1, 1:-1]

        skeleton |= cv2.subtract(remaining, cv2.dilate(eroded, kernel))
        remaining = eroded

    return skeleton


def fill_outside_paper(paper_only: np.ndarray, paper_mask: np.ndarray, blur_size: int) -> np.ndarray:
    """
    Fill pixels outside the detected paper with nearby paper intensity.

    Args:
        paper_only (np.ndarray): Image with nonpaper regions masked.
        paper_mask (np.ndarray): Mask identifying the physical paper.
        blur_size (int): Blur window size in pixels.

    Returns:
        np.ndarray: Image with outside pixels replaced by estimated paper intensity.
    """
    outside = paper_mask == 0
    if not outside.any() or outside.all():
        return paper_only

    # Copy each outside pixel from its nearest paper pixel, which OpenCV numbers in raster order.
    _, nearest = cv2.distanceTransformWithLabels(outside.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    extended = paper_only[~outside][nearest - 1]

    # Smooth the copies with the median, so a stroke touching the paper's edge is not drawn out across the border.
    return np.where(outside, blur_median_in_bands(extended, blur_size), paper_only).astype(np.uint8)


def crop_to_paper(paper_only: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Crop to the sheet's box and record the crop.

    Args:
        paper_only (np.ndarray): Image with nonpaper regions masked.
        box (tuple[int, int, int, int]): Left, top, width, and height of the sheet.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: Cropped pixels and recorded crop rectangle.
    """
    left, top, width, height = box
    params: dict[str, ControlValue] = {"x": left, "y": top, "width": width, "height": height}
    return paper_only[top:top + height, left:left + width], params


def fit_to_canvas(image: np.ndarray, width: int, height: int, fill: int) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Scale the sheet into the canvas without stretching it, centered, with the fill value around it.

    Args:
        image (np.ndarray): Grayscale sheet.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.
        fill (int): Gray level around the fitted sheet.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: The canvas and the parameters used.
    """
    source_height, source_width = image.shape
    scale = min(width / source_width, height / source_height)
    fitted_width, fitted_height = max(1, round(source_width * scale)), max(1, round(source_height * scale))
    canvas = np.full((height, width), fill, dtype=np.uint8)
    left, top = (width - fitted_width) // 2, (height - fitted_height) // 2
    canvas[top:top + fitted_height, left:left + fitted_width] = cv2.resize(image, (fitted_width, fitted_height),
                                                                         interpolation=cv2.INTER_AREA)
    params: dict[str, ControlValue] = {
        "source_width": source_width,
        "source_height": source_height,
        "width": width,
        "height": height,
        "fitted_box": f"{left},{top},{fitted_width},{fitted_height}",
        "interpolation": "area",
    }
    return canvas, params


def list_sheet_points(geometry: SheetGeometry) -> np.ndarray:
    """
    List the sheet's corners, or its box's top left and bottom right corners when it has none.

    Args:
        geometry (SheetGeometry): Sheet to describe.

    Returns:
        np.ndarray: Points as x and y pixels.
    """
    # The sheet's corners, or its box's top left and bottom right corners.
    if geometry.corners is not None:
        return np.array(geometry.corners, dtype=np.float64)

    assert geometry.crop is not None, "A sheet without corners has its box."
    left, top, width, height = geometry.crop
    return np.array([(left, top), (left + width, top + height)], dtype=np.float64)


def describe_frame(geometry: SheetGeometry) -> tuple[int, int, int]:
    """
    Return the frame width, height, and rotation a sheet was found in.
    """
    return geometry.frame_width, geometry.frame_height, geometry.rotation


def is_same_frame(held: SheetGeometry, detected: SheetGeometry) -> bool:
    """
    Return whether two sheets were found in frames of the same size and rotation.
    """
    return describe_frame(held) == describe_frame(detected)


def is_same_sheet(held: SheetGeometry, detected: SheetGeometry) -> bool:
    """
    Decide whether a detection is the held sheet: the same frame and kind, with tilt and points within tolerance.

    Args:
        held (SheetGeometry): Sheet held so far.
        detected (SheetGeometry): Sheet found in the new frame.

    Returns:
        bool: Whether the detection matches the held sheet.
    """
    # The same frame and kind of sheet, with the tilt and every corner or box corner within the tolerances.
    if not is_same_frame(held, detected) or (held.corners is None) != (detected.corners is None):
        return False

    if abs(held.tilt_degrees - detected.tilt_degrees) > SHEET_TILT_TOLERANCE_DEGREES:
        return False

    shift_pixels = SHEET_SHIFT_TOLERANCE_RATIO * max(held.frame_width, held.frame_height)
    return float(np.abs(list_sheet_points(held) - list_sheet_points(detected)).max()) <= shift_pixels


class SheetStabilizer:
    """
    Hold one sheet position across frames, so a still setup gives a still canvas until the sheet really moves.
    """
    def __init__(self) -> None:
        """
        Start with no held sheet and no move in progress.
        """
        self._lock = threading.Lock()
        self._held: SheetGeometry | None = None  # Sheet every canvas is cut by until a lasting move
        self._moved: SheetGeometry | None = None  # Latest of the consecutive detections away from the held sheet
        self._moved_frames = 0  # Number of consecutive detections the move has lasted
        self.resets = 0  # Times the held sheet was forgotten, so a canvas cut before a reset is not reused after it

    def reset(self) -> None:
        """
        Forget the held sheet and any move in progress.
        """
        with self._lock:
            self._held, self._moved, self._moved_frames = None, None, 0
            self.resets += 1

    def _adopt(self, detected: SheetGeometry) -> SheetGeometry:
        """
        Hold the detected sheet, forget any move in progress, and return it.
        """
        self._held, self._moved, self._moved_frames = detected, None, 0
        return detected

    def hold(self, detected: SheetGeometry) -> SheetGeometry:
        """
        Return the sheet to cut the canvas by, keeping the held one until a detection away from it lasts several frames.

        Args:
            detected (SheetGeometry): Sheet found in the new frame.

        Returns:
            SheetGeometry: The held sheet, or the detection once adopted.
        """
        with self._lock:
            # Adopt the first sheet at once, and one found in a frame of another size or rotation.
            held = self._held
            if held is None or not is_same_frame(held, detected):
                return self._adopt(detected)

            # Keep the held sheet for a close detection, or for one without the corners the held sheet has but at about its
            # tilt, as when a hand covers a corner, and forget any move in progress. A turned sheet counts as a move.
            covered = held.corners is not None and detected.corners is None and \
                abs(held.tilt_degrees - detected.tilt_degrees) <= SHEET_TURN_DEGREES
            if is_same_sheet(held, detected) or covered:
                self._moved, self._moved_frames = None, 0
                return held

            # Count consecutive detections of one move without averaging them, and adopt the latest once the move lasts.
            continues = self._moved is not None and is_same_sheet(self._moved, detected)
            self._moved, self._moved_frames = detected, self._moved_frames + 1 if continues else 1
            return self._adopt(detected) if self._moved_frames >= SHEET_SWITCH_FRAMES else held


def find_sheet_geometry(rotated: np.ndarray, rotation: int,
                        scale: float) -> tuple[SheetGeometry, tuple[np.ndarray, np.ndarray] | None]:
    """
    Find the sheet by its corners, or else level it by its outline's convex hull and box it by its shrunk outline.

    Args:
        rotated (np.ndarray): Upright grayscale frame.
        rotation (int): Clockwise degrees that turned the frame upright.
        scale (float): Ratio of the image's long side to the reference long side.

    Returns:
        tuple[SheetGeometry, tuple[np.ndarray, np.ndarray] | None]: The sheet, and the turned frame with its paper
            outline for reuse when the sheet has no corners.
    """
    # Find the paper mask once, since the corners, the tilt, and an untilted outline all read the same mask. The corners use
    # the image's own scale, which differs from the frame's only inside a focus area.
    height, width = rotated.shape
    same_scale = max(height, width) / REFERENCE_LONG_SIDE_PIXELS == scale
    paper_mask = find_paper_mask(rotated, scale) if same_scale else None
    corners = find_paper_corners(rotated, paper_mask)
    if corners is not None:
        ordered, tilt = order_corners(corners)
        if is_valid_corner_quad(ordered):
            points = tuple((float(x), float(y)) for x, y in ordered)
            geometry = SheetGeometry(frame_width=width, frame_height=height, rotation=rotation, corners=points,
                                     tilt_degrees=tilt, crop=None)
            return geometry, None

    # Otherwise level the sheet by its outline's convex hull, so a hand reaching in from the frame edge cannot turn it, and
    # box it by its shrunk outline, returning the turned frame and outline for reuse.
    paper_mask = find_paper_mask(rotated, scale) if paper_mask is None else paper_mask
    tilt = measure_sheet_tilt(rotated, scale, tilt_from_hull=True, paper_mask=paper_mask)
    turned = turn_by_tilt(rotated, tilt)
    outline = paper_mask if turned is rotated else find_paper_mask(turned, scale)
    box_left, box_top, box_width, box_height = cv2.boundingRect(whiten_outside_paper(turned, outline, scale)[1])
    geometry = SheetGeometry(frame_width=width, frame_height=height, rotation=rotation, corners=None, tilt_degrees=tilt,
                             crop=(box_left, box_top, box_width, box_height))
    return geometry, (turned, outline)


def place_sheet(rotated: np.ndarray, geometry: SheetGeometry, detected: SheetGeometry,
                detected_sheet: tuple[np.ndarray, np.ndarray] | None,
                scale: float, aspect_ratio: float) -> tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]:
    """
    Straighten the frame by the sheet to cut by, warping by corners or turning by tilt, with the paper outline.

    Args:
        rotated (np.ndarray): Upright grayscale frame.
        geometry (SheetGeometry): Sheet to cut the canvas by, held or detected.
        detected (SheetGeometry): Sheet found in this frame.
        detected_sheet (tuple[np.ndarray, np.ndarray] | None): This frame's turned frame and outline, or None.
        scale (float): Ratio of the image's long side to the reference long side.
        aspect_ratio (float): Physical paper width divided by height, approximated by the configured canvas proportions.

    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, ControlValue]]: The straightened frame, its paper outline, and the
            parameters used.
    """
    # Warp a sheet with corners by them and keep it whole, unless this frame's own corners were hidden, as by a hand over
    # one, when the frame's own paper outline marks what it did not see.
    if geometry.corners is not None:
        corners = np.array(geometry.corners, dtype=np.float32)
        flattened, transform, params = warp_by_corners(rotated, corners, geometry.tilt_degrees, aspect_ratio)
        whole_sheet = detected.corners is not None
        outline = np.full_like(flattened, 255)
        if not whole_sheet:
            size = (flattened.shape[1], flattened.shape[0])
            outline = cv2.warpPerspective(find_paper_mask(rotated, scale), transform, size, flags=cv2.INTER_NEAREST)

        return flattened, outline, params | {"whole_warped_sheet": whole_sheet, "paper_aspect_ratio_source": "canvas"}

    # Turn a sheet without corners by its tilt, reusing this frame's own turned frame and outline when the tilt matches.
    if detected_sheet is not None and detected.tilt_degrees == geometry.tilt_degrees:
        turned, outline = detected_sheet
    else:
        turned = turn_by_tilt(rotated, geometry.tilt_degrees)
        outline = find_paper_mask(turned, scale)
    params: dict[str, ControlValue] = {
        "corners_found": False,
        "tilt_degrees": round(geometry.tilt_degrees, 1),
        "width": turned.shape[1],
        "height": turned.shape[0],
        "tilt_outline": "convex_hull",
        "whole_warped_sheet": False,
    }
    return turned, outline, params


def flatten_shading(gray: np.ndarray) -> np.ndarray:
    """
    Even out lighting for display, so shadows and uneven light turn white while pencil lines keep their darkness.

    Args:
        gray (np.ndarray): Grayscale image.

    Returns:
        np.ndarray: The image with the lit paper divided out and near-paper tones turned white.
    """
    # Estimate the lit paper by closing over the pencil lines, which keeps a shadow's edge sharp, and divide by it, which cancels
    # the shadow on both sides of its edge.
    lines = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SHADING_LINE_PIXELS, SHADING_LINE_PIXELS))
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, lines), (0, 0), SHADING_BLUR_SIGMA)
    flattened = np.clip(gray.astype(np.float32) / np.maximum(paper, 1) * SHADING_PAPER_LEVEL, 0, 255)

    # Turn near-paper tones fully white, which removes the faint grain the division leaves and that shimmers between frames.
    return np.where(flattened >= SHADING_WHITE_CUTOFF, SHADING_PAPER_LEVEL, flattened).astype(np.uint8)


def find_focus_area_problem(values: Sequence[object]) -> str | None:
    """
    Say what is wrong with a focus area, or return None when it is four fractions that fit in the frame.

    Args:
        values (Sequence[object]): Left, top, width, and height as fractions of the turned frame.

    Returns:
        str | None: The problem, worded to follow the setting's name, or None when the area is valid.
    """
    # Four finite numbers, where a TOML or JSON boolean is not a number.
    numbers = [value for value in values if isinstance(value, int | float) and not isinstance(value, bool)]
    if len(values) != 4 or len(numbers) != 4 or not all(math.isfinite(number) for number in numbers):
        return "must be four numbers x, y, width, and height"

    # A start inside the frame, a size above 0, and an end at the frame's edge at most.
    x, y, width, height = numbers
    if not (0 <= x < 1 and 0 <= y < 1 and width > 0 and height > 0):
        return "must have x and y from 0 to below 1, and width and height above 0"

    if x + width > 1 + FOCUS_AREA_TOLERANCE or y + height > 1 + FOCUS_AREA_TOLERANCE:
        return "must fit in the frame, with x + width and y + height at most 1"

    return None


def crop_to_focus_area(rotated: np.ndarray, focus_area: FocusArea) -> tuple[np.ndarray, dict[str, ControlValue]]:
    """
    Cut the turned frame down to the focus area, keeping at least one pixel each way.

    Args:
        rotated (np.ndarray): Upright grayscale frame.
        focus_area (FocusArea): Left, top, width, and height as fractions of the frame.

    Returns:
        tuple[np.ndarray, dict[str, ControlValue]]: The cropped frame, and its box in frame pixels with the frame's size.
    """
    frame_height, frame_width = rotated.shape
    x, y, width, height = focus_area
    left, top = min(round(x * frame_width), frame_width - 1), min(round(y * frame_height), frame_height - 1)
    right = min(max(round((x + width) * frame_width), left + 1), frame_width)
    bottom = min(max(round((y + height) * frame_height), top + 1), frame_height)
    params: dict[str, ControlValue] = {
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
        "frame_width": frame_width,
        "frame_height": frame_height,
    }
    return rotated[top:bottom, left:right], params


def make_paper_canvas(payload: bytes | np.ndarray, rotation: int, width: int, height: int,
                      stabilizer: SheetStabilizer | None = None, focus_area: FocusArea | None = None) -> PaperCanvas:
    """
    Straighten and resize the physical sheet into a fixed grayscale canvas.

    Args:
        payload (bytes | np.ndarray): Encoded image bytes, or a BGR frame, which gives the same canvas as its PNG.
        rotation (int): Clockwise rotation in degrees.
        width (int): Canvas width in pixels. Together with height, approximates the physical paper's aspect ratio.
        height (int): Canvas height in pixels. Together with width, approximates the physical paper's aspect ratio.
        stabilizer (SheetStabilizer | None, optional): Holds the sheet the canvas is cut by across frames, or None
            to cut by this frame's own sheet. Defaults to None.
        focus_area (FocusArea | None, optional): Area of the turned frame to look for the sheet in, or None for the
            whole frame. Defaults to None.

    Returns:
        PaperCanvas: Rectified canvas, filled-area mask, preprocessing metadata, and the sheet used.
    """
    if rotation not in ROTATE_CODES:
        raise ValueError(f"Rotation {rotation} is not supported. Use 0, 90, 180, or 270 degrees clockwise.")

    if width < 1 or height < 1:
        raise ValueError(f"Canvas size {width}x{height} is not supported. Use positive sides, such as 512x360.")

    # Decode to grayscale and turn the photo upright, as for generation.
    rotated = rotate_image(read_grayscale(payload), rotation)
    steps = [
        PreprocessingStep(name="grayscale", params={}),
        PreprocessingStep(name="rotate", params={"degrees_clockwise": rotation}),
    ]

    # Look for the sheet only inside the focus area, keeping the whole frame's pixel scale, since the camera's resolution
    # sets how thick strokes and edges are.
    pixel_scale = max(rotated.shape) / REFERENCE_LONG_SIDE_PIXELS
    if focus_area is not None:
        rotated, focus_params = crop_to_focus_area(rotated, focus_area)
        steps.append(PreprocessingStep(name="crop_to_focus_area", params=focus_params))

    # Find this frame's sheet, then cut the canvas by the stabilizer's held sheet when one is given, so a still setup gives a
    # still canvas while hands, shadows, and exposure move the frame's own detection.
    detected, detected_sheet = find_sheet_geometry(rotated, rotation, pixel_scale)
    geometry = stabilizer.hold(detected) if stabilizer is not None else detected
    flattened, outline, sheet_params = place_sheet(rotated, geometry, detected, detected_sheet, pixel_scale, width / height)
    paper_only, paper_mask, paper_params = whiten_outside_paper(flattened, outline, pixel_scale)

    # Fill outside the sheet with the paper's own level, since a white border makes the paper beside it look like strokes.
    # The filled area, such as a hand reaching in from the frame edge, is kept as a mask, so it is known to be unseen.
    blur_size = odd_kernel_size(PAPER_BLUR_PIXELS, pixel_scale)
    filled = np.where(paper_mask == 0, 255, 0).astype(np.uint8)
    paper_only = fill_outside_paper(paper_only, paper_mask, blur_size)
    fill_params = {"outside_fill": "nearest_paper", "outside_blur_pixels": blur_size}
    sheet_source = {"sheet_geometry": "detected" if geometry is detected else "held"}
    steps.append(PreprocessingStep(name="isolate_paper", params=sheet_params | paper_params | fill_params | sheet_source))

    # Without corners the sheet is not warped, so cut it out by the sheet's box instead.
    if geometry.crop is not None:
        paper_only, crop_params = crop_to_paper(paper_only, geometry.crop)
        left, top = crop_params["x"], crop_params["y"]
        filled = filled[top:top + paper_only.shape[0], left:left + paper_only.shape[1]]
        steps.append(PreprocessingStep(name="crop_to_paper", params=crop_params))

    # Fit the sheet into the fixed canvas without stretching it, so the drawing keeps its proportions, with the paper's own
    # level around it, so the border reads as neither a stroke nor a shadow.
    paper_level = int(np.median(paper_only))
    resized, resize_params = fit_to_canvas(paper_only, width, height, paper_level)
    steps.append(PreprocessingStep(name="fit_to_canvas", params=resize_params))
    image, canvas_payload = encode_grayscale_png(resized, CANVAS_FILE, "Paper canvas cannot be encoded as PNG. Capture again.")

    # A canvas pixel that is even partly filled is marked, since part of it was not seen.
    # The border around the fitted sheet was not seen either, so it is marked filled too.
    filled_canvas = np.where(fit_to_canvas(filled, width, height, 255)[0] > 0, 255, 0).astype(np.uint8)
    message = "Paper canvas mask cannot be encoded as PNG. Capture again."
    filled_image, filled_payload = encode_grayscale_png(filled_canvas, CANVAS_FILLED_FILE, message)
    return PaperCanvas(image=image, payload=canvas_payload, steps=tuple(steps), filled=filled_image,
                       filled_payload=filled_payload, geometry=geometry, pixels=resized)


def extract_canvas_strokes(canvas_payload: bytes) -> PreprocessedSketch:
    """
    Extract clean strokes from an already rectified grayscale paper canvas.

    Args:
        canvas_payload (bytes): Encoded grayscale canvas bytes.

    Returns:
        PreprocessedSketch: Encoded stroke image and extraction metadata.
    """
    gray = decode_grayscale(canvas_payload)
    pixel_scale = max(gray.shape) / REFERENCE_LONG_SIDE_PIXELS

    # Mark pixels darker than the local paper anywhere on the canvas, which has the paper's level outside the sheet.
    blur_size = odd_kernel_size(PAPER_BLUR_PIXELS, pixel_scale)
    darker = mark_darker_pixels(gray, np.full_like(gray, 255), blur_size)

    # Drop specks, but keep every stroke however far from the others, since a new part may start anywhere.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(darker.astype(np.uint8))
    min_area = max(1, round(MIN_STROKE_AREA_PIXELS * pixel_scale * pixel_scale))
    kept = [label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= min_area]
    drawing = np.where(np.isin(labels, kept), 0, 255).astype(np.uint8)
    mark_params: dict[str, ControlValue] = {
        "contrast": LOCAL_STROKE_CONTRAST,
        "blur_pixels": blur_size,
        "min_area_pixels": min_area,
        "kept_strokes": len(kept),
    }

    # Thicken the strokes as for generation, then encode them as the suggester's input.
    thickened, thicken_params = thicken_strokes(drawing, pixel_scale)
    steps = (PreprocessingStep(name="mark_strokes", params=mark_params),
             PreprocessingStep(name="thicken_strokes", params=thicken_params))
    message = "Canvas strokes cannot be encoded as PNG. Capture again and retry."
    image, strokes_payload = encode_grayscale_png(thickened, CANVAS_STROKES_FILE, message)
    return PreprocessedSketch(image=image, payload=strokes_payload, steps=steps)


class Preprocessor(ABC):
    """
    Prepares a raw sketch for generation and records each applied step with the parameters it used.
    """

    @abstractmethod
    def preprocess(self, payload: bytes, rotation: int) -> PreprocessedSketch:
        """
        Turn a raw sketch into the generation sketch, raising when it cannot apply the rotation.

        Args:
            payload (bytes): Encoded raw sketch image.
            rotation (int): Clockwise rotation in degrees, one of 0, 90, 180, or 270.

        Returns:
            PreprocessedSketch: The processed image with a relative path, its bytes, and the ordered steps.
        """
        ...


class StrokePreprocessor(Preprocessor):
    """
    Default preprocessor that straightens the paper, isolates the strokes, and crops and resizes them.
    """

    def preprocess(self, payload: bytes, rotation: int) -> PreprocessedSketch:
        """
        Preprocess the sketch with preprocess_sketch.
        """
        return preprocess_sketch(payload, rotation)


class MinimalPreprocessor(Preprocessor):
    """
    Preprocessor for clean drawings, such as scans or digital uploads, that only converts, rotates, and resizes.
    """

    def preprocess(self, payload: bytes, rotation: int) -> PreprocessedSketch:
        """
        Preprocess the sketch with preprocess_minimally.
        """
        return preprocess_minimally(payload, rotation)

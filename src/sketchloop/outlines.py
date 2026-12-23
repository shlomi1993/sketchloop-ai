"""
Smooth outlines traced from a hidden image, shown as thin lines to draw over instead of the image itself.
"""

import cv2
import numpy as np

from typing import Final

from sketchloop.line_parts import LinePartParams, make_ellipse
from sketchloop.preprocessing import find_skeleton


OUTLINE_METHOD: Final = ("traced-outlines", "2")  # Name and version recorded with a drawing that shows outlines

# Finding the image's edges. Sizes are in pixels of a sketch this long, and a smaller sketch is enlarged to it at most so much.
REFERENCE_SKETCH_PIXELS: Final = 400
MAX_ENLARGEMENT: Final = 3.0
PAPER_LEVEL: Final = 235  # Pixels at least this light in every channel are the white surroundings
SMOOTHING_ROUNDS: Final = 5  # Edge-preserving smoothing passes that take the texture away
EDGE_LEVELS: Final = (90, 220)  # Weak and strong edge levels
EDGE_JOIN_PIXELS: Final = 5  # The two sides of a line this thin are traced as one

# Level lines in the lowest part of the object, at least this share of its width long, are ground or a shadow.
GROUND_HEIGHT_SHARE: Final = 0.2
GROUND_LENGTH_SHARE: Final = 0.15
GROUND_MAX_SLOPE: Final = 0.12
GROUND_BAND_PIXELS: Final = 7

# Joining traced pieces into strokes and choosing which to show.
MIN_PIECE_POINTS: Final = 6
JOIN_GAP_PIXELS: Final = 12
JOIN_MIN_COSINE: Final = 0.7  # Pieces join only when one continues the other within about 45 degrees
SMOOTHING_REACH_POINTS: Final = 7
MIN_OUTLINE_POINTS: Final = 24
MAX_OUTLINES: Final = 8  # Most outlines shown in one lasso, the longest first
OUTLINE_WIDTH_PIXELS: Final = 2
NEIGHBORS: Final = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))  # Straight steps first
RING: Final = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))  # The eight neighbors in turn around a pixel


def erase_ground_lines(edges: np.ndarray, is_object: np.ndarray) -> None:
    """
    Erase long level lines at the object's foot, in place, since they are the ground or a shadow rather than the object.
    """
    rows, columns = np.where(is_object)
    if not rows.size:
        return

    foot = rows.max() - GROUND_HEIGHT_SHARE * (rows.max() - rows.min())
    min_length = max(20, round(GROUND_LENGTH_SHARE * (columns.max() - columns.min())))
    grown = cv2.dilate(edges, make_ellipse(3))
    segments = cv2.HoughLinesP(grown, 1, np.pi / 180, min_length, minLineLength=min_length, maxLineGap=6)
    for left, start, right, end in [] if segments is None else segments.reshape(-1, 4).tolist():
        if min(start, end) > foot and abs(end - start) < GROUND_MAX_SLOPE * abs(right - left):
            cv2.line(edges, (int(left), int(start)), (int(right), int(end)), 0, GROUND_BAND_PIXELS)


def find_edge_lines(image: np.ndarray) -> np.ndarray:
    """
    Find the object's strong edges as one-pixel lines, without its texture or the ground.

    Args:
        image (np.ndarray): Image in color, holding part of the object.

    Returns:
        np.ndarray: Mask with 1 on the lines.
    """
    smooth = image
    for _ in range(SMOOTHING_ROUNDS):
        smooth = cv2.bilateralFilter(smooth, 11, 45, 9)

    edges = np.max([cv2.Canny(channel, *EDGE_LEVELS, L2gradient=True) for channel in cv2.split(smooth)], axis=0)
    erase_ground_lines(edges, image.min(axis=2) < PAPER_LEVEL)
    return (find_skeleton(cv2.dilate(edges, make_ellipse(EDGE_JOIN_PIXELS))) > 0).astype(np.uint8)


def count_branches(lines: np.ndarray) -> np.ndarray:
    """
    Count the separate runs of line pixels around each pixel, which is 1 at a line's end, 2 along it, and 3 or more at a junction.

    Args:
        lines (np.ndarray): Mask with 1 on the lines.

    Returns:
        np.ndarray: The count of each pixel, in plain integer arithmetic so every system gives the same counts.
    """
    # Walk the eight neighbors around each pixel and count each step from background onto a line.
    padded = np.pad(lines > 0, 1)
    height, width = lines.shape
    ring = [padded[1 + y:1 + y + height, 1 + x:1 + x + width] for x, y in RING]
    steps = ((~ring[index] & ring[(index + 1) % len(ring)]).astype(np.int32) for index in range(len(ring)))
    return sum(steps, np.zeros((height, width), np.int32))


def trace_pieces(lines: np.ndarray) -> list[np.ndarray]:
    """
    Cut one-pixel lines at their junctions, and follow each piece from an end.

    Args:
        lines (np.ndarray): Mask with 1 on the lines.

    Returns:
        list[np.ndarray]: The pieces, each an Nx2 array of x, y points in order.
    """
    # A line pixel where three or more branches meet is a junction, which is cut out with its surroundings.
    square = np.ones((3, 3), np.uint8)
    junctions = ((lines > 0) & (count_branches(lines) > 2)).astype(np.uint8)
    lines = np.where(cv2.dilate(junctions, square) > 0, 0, lines).astype(np.uint8)

    # Start at the line ends, then at any point of what is left, which is closed loops.
    rows, columns = np.nonzero(lines)
    order = np.argsort(count_branches(lines)[rows, columns] > 1, kind="stable")
    left = set(zip(columns.tolist(), rows.tolist(), strict=True))
    pieces = []
    for start in zip(columns[order].tolist(), rows[order].tolist(), strict=True):
        if start not in left:
            continue

        piece, point = [], start
        while point is not None:
            left.discard(point)
            piece.append(point)
            steps = ((point[0] + x, point[1] + y) for x, y in NEIGHBORS)
            point = next((step for step in steps if step in left), None)
        if len(piece) >= MIN_PIECE_POINTS:
            pieces.append(np.array(piece, dtype=np.float64))

    return pieces


def pair_piece_ends(pieces: list[np.ndarray]) -> dict[int, int]:
    """
    Pair the ends that meet and continue each other, the nearest first, numbering piece i's start 2i and its end 2i + 1.
    """
    # Each end has a point and the direction in which the piece runs out of it.
    points = np.array([point for piece in pieces for point in (piece[0], piece[-1])])
    reach = MIN_PIECE_POINTS - 1
    runs = np.array([run for piece in pieces for run in (piece[0] - piece[reach], piece[-1] - piece[-1 - reach])])
    runs /= np.maximum(np.hypot(runs[:, 0], runs[:, 1]), 1e-6)[:, None]
    gaps = np.hypot(*(points[:, None] - points[None]).transpose(2, 0, 1))

    # An end continues another when their pieces run toward each other.
    first, second = np.nonzero(np.triu((gaps <= JOIN_GAP_PIXELS) & (runs @ runs.T < -JOIN_MIN_COSINE), k=1))
    pairs: dict[int, int] = {}
    for index in np.argsort(gaps[first, second], kind="stable"):
        one, other = int(first[index]), int(second[index])
        if one // 2 != other // 2 and one not in pairs and other not in pairs:
            pairs[one], pairs[other] = other, one

    return pairs


def join_pieces(pieces: list[np.ndarray]) -> list[np.ndarray]:
    """
    Join the pieces whose ends continue each other into longer lines.
    """
    if not pieces:
        return []

    # Follow each chain from a piece with a free end, then from any piece of what is left, which is closed chains.
    pairs = pair_piece_ends(pieces)
    ends = sorted(range(2 * len(pieces)), key=lambda end: end in pairs)
    joined, used = [], set()
    for entry in ends:
        chain = []
        while entry is not None and entry // 2 not in used:
            used.add(entry // 2)
            piece = pieces[entry // 2]
            chain.append(piece if entry % 2 == 0 else piece[::-1])
            entry = pairs.get(entry ^ 1)
        if chain:
            joined.append(np.vstack(chain))

    return joined


def smooth_line(points: np.ndarray) -> np.ndarray:
    """
    Smooth a line along its length, keeping its ends in place.
    """
    reach = min(SMOOTHING_REACH_POINTS, len(points) // 4)
    if reach < 1:
        return points

    # Mirror the line beyond its ends, so smoothing does not shorten it.
    padded = np.vstack([2 * points[0] - points[reach:0:-1], points, 2 * points[-1] - points[-2:-reach - 2:-1]])
    weights = np.hanning(2 * reach + 3)[1:-1]
    return np.column_stack([np.convolve(padded[:, axis], weights / weights.sum(), "valid") for axis in (0, 1)])


def trace_outlines(image: np.ndarray, sketch: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Trace a hidden image's outlines as smooth lines, with a small drawing enlarged first so its parts are not lost.

    Args:
        image (np.ndarray): Hidden image in color, on a white background.
        sketch (np.ndarray): Sketch the image was made from, black on white, at any size.

    Returns:
        tuple[np.ndarray, ...]: The lines, each an Nx2 array of x, y points in the image's pixels.
    """
    # Work on the object alone, with a margin so its outline is not cut.
    rows, columns = np.where(image.min(axis=2) < PAPER_LEVEL)
    drawn_rows, drawn_columns = np.where(sketch < 128)
    if not len(rows) or not len(drawn_rows):
        return ()

    margin = JOIN_GAP_PIXELS
    top, left = max(0, rows.min() - margin), max(0, columns.min() - margin)
    part = image[top:rows.max() + margin + 1, left:columns.max() + margin + 1]

    # Enlarge the image by as much as the sketch falls short of the reference, measured at the image's own size.
    sketch_side = max(np.ptp(drawn_rows), np.ptp(drawn_columns)) * max(image.shape) / max(sketch.shape)
    scale = float(np.clip(REFERENCE_SKETCH_PIXELS / max(sketch_side, 1), 1, MAX_ENLARGEMENT))
    enlarged = part if scale == 1 else cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lines = [smooth_line(line) for line in join_pieces(trace_pieces(find_edge_lines(enlarged)))]
    return tuple((line + 0.5) / scale - 0.5 + np.array((left, top)) for line in lines if len(line) >= MIN_OUTLINE_POINTS)


def keep_new_runs(line: np.ndarray, hidden: np.ndarray, bridge_pixels: float) -> list[np.ndarray]:
    """
    Cut away the parts of a line that run along hidden pixels, keeping short crossings so a new shape stays whole.

    Args:
        line (np.ndarray): Line as an Nx2 array of x, y points.
        hidden (np.ndarray): Mask that is true where the line must not show.
        bridge_pixels (float): Longest crossing that is kept.

    Returns:
        list[np.ndarray]: The parts to show.
    """
    height, width = hidden.shape
    columns, rows = np.clip(np.round(line).astype(int), 0, (width - 1, height - 1)).T
    is_new = ~hidden[rows, columns]
    distance = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])

    # Split the line where it enters or leaves the hidden pixels, and keep a short crossing between two new parts.
    cuts = [0, *(np.flatnonzero(np.diff(is_new)) + 1), len(line)]
    for start, end in zip(cuts[1:-2], cuts[2:-1], strict=True):
        if not is_new[start] and distance[end] - distance[start] <= bridge_pixels:
            is_new[start:end] = True
    cuts = [0, *(np.flatnonzero(np.diff(is_new)) + 1), len(line)]
    return [line[start:end] for start, end in zip(cuts[:-1], cuts[1:], strict=True) if is_new[start] and end - start > 1]


def draw_new_outlines(outlines: tuple[np.ndarray, ...], strokes: np.ndarray, area: np.ndarray,
                      params: LinePartParams) -> np.ndarray:
    """
    Draw the longest outlines inside an area that the sketch does not have yet.

    Args:
        outlines (tuple[np.ndarray, ...]): Lines traced from a hidden image, in canvas pixels.
        strokes (np.ndarray): Sketch strokes, nonzero where drawn.
        area (np.ndarray): Mask that is nonzero where lines may show.
        params (LinePartParams): How close to a stroke a line repeats it, and the shortest line worth showing.

    Returns:
        np.ndarray: Mask that is 255 on the drawn lines.
    """
    # Lines along the sketch's own strokes repeat them, and lines outside the area are not asked for.
    near_strokes = cv2.dilate(strokes, make_ellipse(params.existing_stroke_kernel_pixels)) > 0
    parts = [part for line in outlines for part in keep_new_runs(line, near_strokes, params.existing_stroke_kernel_pixels)]
    parts = [run for part in parts for run in keep_new_runs(part, area == 0, 0)]
    lengths = [float(np.hypot(*np.diff(part, axis=0).T).sum()) for part in parts]
    longest = sorted((index for index, length in enumerate(lengths) if length >= params.min_speck_pixels / 2),
                     key=lambda index: lengths[index], reverse=True)[:MAX_OUTLINES]

    # Draw them thin, inside the area only.
    mask = np.zeros(strokes.shape, dtype=np.uint8)
    for index in longest:
        cv2.polylines(mask, [np.round(parts[index]).astype(np.int32)], False, 255, OUTLINE_WIDTH_PIXELS)
    return cv2.bitwise_and(mask, np.where(area > 0, 255, 0).astype(np.uint8))

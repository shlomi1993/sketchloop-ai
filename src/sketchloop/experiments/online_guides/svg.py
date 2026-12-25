"""
SVG path sampling, guide reply parsing, overlay rendering, and hit-testing shared by online guides.
"""

import cv2
import json
import math
import numpy as np
import re

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from sketchloop.domain import SketchLoopError


SUGGESTION_COLORS: Final = ((228, 87, 46), (46, 134, 222), (23, 163, 74), (168, 85, 247))  # RGB, cycled by suggestion
HIT_REACH_PIXELS: Final = 8  # How far from a suggestion's strokes a right click still hits it
CURVE_STEPS: Final = 16  # Points a curve segment of a path is drawn with
ELLIPSE_STEPS: Final = 48  # Points an ellipse is drawn with
MAX_SHAPES: Final = 40  # Most shapes kept from one suggestion
MAX_COORDINATE_PIXELS: Final = 100_000.0  # Largest number a shape may hold, far beyond any canvas
STROKE_PIXELS: Final = 2  # Width of a suggestion's strokes on the sketch view
PATH_TOKEN: Final = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
PATH_ARGUMENTS: Final = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}

Point = tuple[float, float]
Warp = np.ndarray  # 2x3 affine float32 map from a turn's frame to the newest frame


class GuideError(SketchLoopError):
    """
    A guide turn failed, such as a process that ended, a timeout, or an error reply.
    """


class GuideReplyError(SketchLoopError):
    """
    The guide's reply was not the JSON object the guide asks for.
    """


class GuideSketching(StrEnum):
    """
    What the guide judged the person to be doing.
    """
    DRAWING = "drawing"  # Strokes grow or a hand works on the paper
    PAUSING = "pausing"  # Nothing changes, the person is near
    AWAY = "away"  # Nothing to draw on yet, or the person left


@dataclass(frozen=True, slots=True, kw_only=True)
class GuideShape:
    """
    One stroke of a suggestion as an open or closed line of canvas pixels, curves already sampled.
    """
    polyline: tuple[tuple[int, int], ...]  # Points along the stroke

    def to_json(self) -> dict[str, object]:
        """
        Return the stroke as the log keeps it.
        """
        return {"polyline": [list(point) for point in self.polyline]}


@dataclass(frozen=True, slots=True, kw_only=True)
class GuideSuggestion:
    """
    A suggestion the guide showed: its strokes, its name, its color, and the turn whose frame it was placed in.
    """
    id: str  # The guide's ID for it, unique in the drawing
    label: str  # Short name for the log and the guide's list of suggestions on screen, never shown to the person
    shapes: tuple[GuideShape, ...]  # Strokes in the pixels of the frame it was placed in
    color: tuple[int, int, int] = SUGGESTION_COLORS[0]  # RGB color on the sketch view
    turn: int = 0  # Turn whose frame the strokes were placed in, which tracking maps to the newest frame
    shown_at: float = 0.0  # Guide seconds when it appeared
    raster: np.ndarray | None = None  # Canvas-sized alpha mask of generated pencil strokes, or None for vectors
    image: str | None = None  # Generated image reference, kept apart from the vector strokes
    region: tuple[tuple[int, int], ...] | None = None  # Source-frame polygon limiting this suggestion to one part


@dataclass(frozen=True, slots=True, kw_only=True)
class GuideReply:
    """
    One reply of the guide's, read and checked.
    """
    sketching: GuideSketching  # What the guide judged the person to be doing
    note: str  # The guide's sentence for the log
    remove: tuple[tuple[str, str], ...]  # IDs to remove with their reasons
    show: tuple[GuideSuggestion, ...]  # New suggestions
    refused: tuple[str, ...] = ()  # Image refusals to explain to the guide in its next turn


def read_number(value: str | float) -> float:
    """
    Read one number of a reply's shape, refusing one that is not finite or lies far beyond any canvas.
    """
    number = float(value)
    if not abs(number) <= MAX_COORDINATE_PIXELS:
        raise ValueError(f"shape numbers must be finite and at most {MAX_COORDINATE_PIXELS:g}, got {value!r}")

    return number


def sample_bezier(controls: Sequence[Point]) -> list[Point]:
    """
    Return points along a quadratic or cubic Bezier curve after its start, ending at its last control point.
    """
    points = np.array(controls, dtype=np.float64)
    degree = len(points) - 1
    sampled = []
    for step in range(1, CURVE_STEPS + 1):
        t = step / CURVE_STEPS
        weights = [math.comb(degree, index) * (1 - t) ** (degree - index) * t ** index for index in range(degree + 1)]
        x, y = (np.array(weights)[:, None] * points).sum(axis=0)
        sampled.append((float(x), float(y)))
    return sampled


def sample_arc(start: Point, radii: Point, rotation_degrees: float, large_arc: bool, sweep: bool, end: Point) -> list[Point]:
    """
    Return points along an SVG elliptical arc after its start, by the SVG specification's center conversion.

    Args:
        start (Point): Where the arc starts.
        radii (Point): The ellipse's x and y radii, grown when too small to reach the end.
        rotation_degrees (float): The ellipse's rotation.
        large_arc (bool): Whether to take the arc longer than half the ellipse.
        sweep (bool): Whether the arc turns clockwise on screen.
        end (Point): Where the arc ends.

    Returns:
        list[Point]: Points along the arc, ending at its end.
    """
    radius_x, radius_y = abs(radii[0]), abs(radii[1])
    if radius_x == 0 or radius_y == 0 or start == end:
        return [end]

    # Move to the ellipse's own axes, grow radii that cannot reach, and find the center.
    phi = math.radians(rotation_degrees)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    half_x, half_y = (start[0] - end[0]) / 2, (start[1] - end[1]) / 2
    x1, y1 = cos_phi * half_x + sin_phi * half_y, -sin_phi * half_x + cos_phi * half_y
    reach = x1 ** 2 / radius_x ** 2 + y1 ** 2 / radius_y ** 2
    if reach > 1:
        radius_x, radius_y = radius_x * math.sqrt(reach), radius_y * math.sqrt(reach)
    numerator = radius_x ** 2 * radius_y ** 2 - radius_x ** 2 * y1 ** 2 - radius_y ** 2 * x1 ** 2
    denominator = radius_x ** 2 * y1 ** 2 + radius_y ** 2 * x1 ** 2
    factor = math.sqrt(max(numerator, 0) / denominator) * (-1 if large_arc == sweep else 1)
    center_x1, center_y1 = factor * radius_x * y1 / radius_y, -factor * radius_y * x1 / radius_x
    center_x = cos_phi * center_x1 - sin_phi * center_y1 + (start[0] + end[0]) / 2
    center_y = sin_phi * center_x1 + cos_phi * center_y1 + (start[1] + end[1]) / 2

    # Sweep from the start angle to the end angle in the asked direction.
    theta = math.atan2((y1 - center_y1) / radius_y, (x1 - center_x1) / radius_x)
    end_theta = math.atan2((-y1 - center_y1) / radius_y, (-x1 - center_x1) / radius_x)
    delta = end_theta - theta
    if sweep and delta < 0:
        delta += 2 * math.pi
    elif not sweep and delta > 0:
        delta -= 2 * math.pi
    steps = max(4, math.ceil(abs(delta) / (2 * math.pi) * ELLIPSE_STEPS))
    angles = [theta + delta * step / steps for step in range(1, steps + 1)]
    return [(center_x + radius_x * math.cos(angle) * cos_phi - radius_y * math.sin(angle) * sin_phi,
             center_y + radius_x * math.cos(angle) * sin_phi + radius_y * math.sin(angle) * cos_phi) for angle in angles]


def sample_svg_path(data: str) -> list[list[Point]]:
    """
    Turn SVG path data into lines of points, one per subpath, with curves and arcs sampled.

    Args:
        data (str): Path data with the commands M, L, H, V, C, S, Q, T, A, and Z, absolute or relative.

    Returns:
        list[list[Point]]: Each subpath's points.
    """
    tokens = PATH_TOKEN.findall(data)
    subpaths: list[list[Point]] = []
    position = start = (0.0, 0.0)
    command, previous, last_control = "", "", None
    index = 0
    while index < len(tokens):
        # A letter sets the command, and numbers after it repeat it, as a moveto's extra pairs draw lines.
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command in "Zz":
                if subpaths and subpaths[-1]:
                    subpaths[-1].append(start)
                position, previous, last_control = start, "Z", None
            continue

        if not command or command in "Zz":
            raise ValueError("path data starts with a number")

        upper, relative = command.upper(), command.islower()
        count = PATH_ARGUMENTS[upper]
        arguments = [read_number(token) for token in tokens[index:index + count]]
        if len(arguments) < count or any(token.isalpha() for token in tokens[index:index + count]):
            raise ValueError(f"{command} needs {count} numbers")

        index += count
        base_x, base_y = position if relative else (0.0, 0.0)

        def absolute(x: float, y: float) -> Point:
            """
            Return a point of the current command in absolute coordinates.
            """
            return x + base_x, y + base_y

        # Each command adds its points and moves the pen, keeping the control point smooth curves mirror.
        control, points = None, []
        if upper == "M":
            position = start = absolute(*arguments)
            subpaths.append([position])
            command = "l" if relative else "L"
        elif upper in "LHV":
            x = arguments[0] + base_x if upper in "LH" else position[0]
            y = (arguments[1] if upper == "L" else arguments[0]) + base_y if upper in "LV" else position[1]
            position = (x, y)
            points = [position]
        elif upper in "CS":
            first = absolute(*arguments[0:2]) if upper == "C" else (
                (2 * position[0] - last_control[0], 2 * position[1] - last_control[1]) if previous in "CS" and last_control
                else position)
            second = absolute(*arguments[-4:-2])
            end = absolute(*arguments[-2:])
            points, control, position = sample_bezier([position, first, second, end]), second, end
        elif upper in "QT":
            mirrored = (2 * position[0] - last_control[0], 2 * position[1] - last_control[1]) if (
                previous in "QT" and last_control) else position
            middle = absolute(*arguments[0:2]) if upper == "Q" else mirrored
            end = absolute(*arguments[-2:])
            points, control, position = sample_bezier([position, middle, end]), middle, end
        else:
            end = absolute(*arguments[5:7])
            points = sample_arc(position, (arguments[0], arguments[1]), arguments[2], bool(arguments[3]), bool(arguments[4]),
                                end)
            position = end
        if upper != "M":
            if not subpaths:
                subpaths.append([(0.0, 0.0)])
            subpaths[-1].extend(points)
        previous, last_control = upper, control
    return subpaths


def sample_ellipse(center_x: float, center_y: float, radius_x: float, radius_y: float) -> list[Point]:
    """
    Return points around an ellipse, closed.
    """
    return [(center_x + radius_x * math.cos(2 * math.pi * step / ELLIPSE_STEPS),
             center_y + radius_y * math.sin(2 * math.pi * step / ELLIPSE_STEPS)) for step in range(ELLIPSE_STEPS + 1)]


def clip_line(points: Sequence[Point], width: int, height: int) -> GuideShape | None:
    """
    Round a line's points to canvas pixels clipped to the canvas, or None when it has fewer than two points.
    """
    clipped = tuple((min(max(round(x), 0), width - 1), min(max(round(y), 0), height - 1)) for x, y in points)
    return GuideShape(polyline=clipped) if len(clipped) >= 2 else None


def read_shape(shape: object, width: int, height: int) -> list[GuideShape]:
    """
    Read one shape of a reply, a path, a line, or an ellipse, as lines clipped to the canvas, or none when it is invalid.

    Args:
        shape (object): The shape as parsed from JSON.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.

    Returns:
        list[GuideShape]: The shape's lines, empty when it cannot be drawn.
    """
    # A path may hold several subpaths, a line needs two points, and an ellipse two positive radii.
    try:
        if isinstance(shape, dict) and "path" in shape:
            lines = sample_svg_path(str(shape["path"]))
        elif isinstance(shape, dict) and "polyline" in shape:
            lines = [[(read_number(x), read_number(y)) for x, y in shape["polyline"]]]
        elif isinstance(shape, dict) and "ellipse" in shape:
            center_x, center_y, radius_x, radius_y = (read_number(number) for number in shape["ellipse"])
            lines = [sample_ellipse(center_x, center_y, abs(radius_x), abs(radius_y))] if radius_x and radius_y else []
        else:
            lines = []
    except (TypeError, ValueError, ArithmeticError):
        return []

    finite = [line for line in lines if all(math.isfinite(x) and math.isfinite(y) for x, y in line)]
    return [clipped for clipped in (clip_line(line, width, height) for line in finite) if clipped is not None]


def read_region(box: object, width: int, height: int) -> tuple[tuple[int, int], ...]:
    """
    Validate a model's local part box and return its four corners.

    Args:
        box (object): Inclusive left, top, right, and bottom pixel coordinates from the reply.
        width (int): Paper width in pixels.
        height (int): Paper height in pixels.

    Returns:
        tuple[tuple[int, int], ...]: The part's polygon in source-frame paper pixels.
    """
    if not isinstance(box, list) or len(box) != 4 or any(isinstance(value, bool) for value in box):
        raise ValueError("region must be [left, top, right, bottom]")

    left, top, right, bottom = (round(read_number(value)) for value in box)
    if not (0 <= left < right < width and 0 <= top < bottom < height):
        raise ValueError("region must enclose a part inside the paper")

    return ((left, top), (right, top), (right, bottom), (left, bottom))


def parse_guide_reply(text: str, width: int, height: int,
                      read_image: Callable[[str], np.ndarray] | None = None) -> GuideReply:
    """
    Read the guide's reply, clipping strokes to the canvas and skipping shapes and suggestions that cannot be drawn.

    Args:
        text (str): The reply, a JSON object possibly with text around it.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.
        read_image (Callable[[str], np.ndarray] | None, optional): Turns a suggestion's image reference into a canvas-sized
            alpha mask, raising GuideReplyError to refuse it, or None to ignore images. Defaults to None.

    Returns:
        GuideReply: The reply's judgment, note, removals, and new suggestions.
    """
    # Read the outermost object, since a reply may wrap it in a sentence or a code fence.
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 else None
    except json.JSONDecodeError as error:
        raise GuideReplyError(f"The reply is not valid JSON: {error.msg}.") from None

    if not isinstance(data, dict):
        raise GuideReplyError("The reply has no JSON object.")

    # Malformed action containers fail as a reply, so the worker reports them rather than leaving a turn hanging.
    for key in ("remove", "show"):
        if data.get(key) is not None and not isinstance(data[key], list):
            raise GuideReplyError(f"{key} must be a list.")

    if data.get("sketching") not in list(GuideSketching):
        raise GuideReplyError(f"sketching must be drawing, pausing, or away, got {data.get('sketching')!r}.")

    sketching = GuideSketching(data["sketching"])

    # Keep removals with an ID, and suggestions with an ID and at least one drawable shape.
    remove = tuple((str(item["id"]), str(item.get("reason", "outdated"))) for item in data.get("remove") or ()
                   if isinstance(item, dict) and "id" in item)
    show, refused = [], []
    for item in data.get("show") or ():
        if not isinstance(item, dict) or "id" not in item:
            continue

        try:
            region = read_region(item["region"], width, height) if item.get("region") is not None else None
        except (TypeError, ValueError):
            refused.append(f"The app refused {item['id']}: region must enclose a part inside the paper.")
            continue

        raw_shapes = item.get("shapes") or []
        if not isinstance(raw_shapes, list):
            raise GuideReplyError("Suggestion shapes must be a list.")

        shapes = tuple(line for raw in raw_shapes[:MAX_SHAPES] for line in read_shape(raw, width, height))
        raster, image = None, item.get("image")

        # Only an injected image reader may resolve an image reference, and a refusal reaches the next turn.
        if image is not None and read_image is not None:
            if not isinstance(image, str):
                refused.append(f"The app refused {item['id']}: image must name one generated image.")
                continue

            try:
                raster = read_image(image)
            except GuideReplyError as error:
                refused.append(f"The app refused {item['id']}: {error}")
                continue

        if shapes or raster is not None:
            show.append(GuideSuggestion(id=str(item["id"]), label=str(item.get("label", "")), shapes=shapes,
                                        raster=raster, image=image if raster is not None else None, region=region))
    return GuideReply(sketching=sketching, note=str(data.get("note", "")), remove=remove, show=tuple(show),
                      refused=tuple(refused))


def warp_shapes(shapes: Sequence[GuideShape], warp: Warp | None) -> tuple[GuideShape, ...]:
    """
    Map strokes through an affine warp, rounding to pixels, or return them as they are without one.
    """
    if warp is None:
        return tuple(shapes)

    mapped = []
    for shape in shapes:
        points = np.array(shape.polyline, dtype=np.float64) @ warp[:, :2].T.astype(np.float64) + warp[:, 2]
        mapped.append(GuideShape(polyline=tuple((round(x), round(y)) for x, y in points)))
    return tuple(mapped)


def warp_region(region: tuple[tuple[int, int], ...] | None, warp: Warp | None) -> tuple[tuple[int, int], ...] | None:
    """
    Move a part polygon through the same affine map as its strokes, leaving an absent region or map unchanged.
    """
    if region is None or warp is None:
        return region

    points = np.array(region, dtype=np.float64) @ warp[:, :2].T + warp[:, 2]
    return tuple((round(x), round(y)) for x, y in points)


def draw_shapes(image: np.ndarray, shapes: Sequence[GuideShape], color: tuple[int, ...], thickness: int) -> None:
    """
    Draw a suggestion's strokes on an image in place.
    """
    lines = [np.array(shape.polyline, np.int32) for shape in shapes]
    cv2.polylines(image, lines, False, color, thickness, cv2.LINE_AA)


def find_strokes_box(shapes: Sequence[GuideShape]) -> tuple[int, int, int, int]:
    """
    Return the left, top, right, and bottom edges around a suggestion's strokes.
    """
    points = [point for shape in shapes for point in shape.polyline]
    return min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)


def draw_guide_overlay(suggestions: Sequence[GuideSuggestion], width: int, height: int) -> np.ndarray | None:
    """
    Draw the suggestions' strokes in their colors as an RGBA overlay at the canvas size, or return None without any.
    """
    if not suggestions:
        return None

    overlay = np.zeros((height, width, 4), np.uint8)
    for suggestion in suggestions:
        # Tint generated strokes with their assigned suggestion color, preserving pencil coverage.
        if suggestion.raster is not None:
            alpha = suggestion.raster.astype(np.float32)[:, :, None] / 255
            previous = overlay[:, :, 3:4].astype(np.float32) / 255
            combined = alpha + previous * (1 - alpha)
            colors = np.array(suggestion.color) * alpha + overlay[:, :, :3] * previous * (1 - alpha)
            overlay[:, :, :3] = np.rint(colors / np.maximum(combined, 1e-6)).astype(np.uint8)
            overlay[:, :, 3:4] = np.rint(combined * 255).astype(np.uint8)
        draw_shapes(overlay, suggestion.shapes, (*suggestion.color, 255), STROKE_PIXELS)
    return overlay


def find_suggestion_at(suggestions: Sequence[GuideSuggestion], x: int, y: int, width: int, height: int) -> str | None:
    """
    Return the ID of the newest suggestion whose strokes pass within reach of a point, or None.

    Args:
        suggestions (Sequence[GuideSuggestion]): Suggestions on screen, oldest first.
        x (int): Column in canvas pixels.
        y (int): Row in canvas pixels.
        width (int): Canvas width in pixels.
        height (int): Canvas height in pixels.

    Returns:
        str | None: The hit suggestion's ID, or None.
    """
    if not (0 <= x < width and 0 <= y < height):
        return None

    # Test the newest first, since it is drawn on top.
    for suggestion in reversed(suggestions):
        mask = np.zeros((height, width), np.uint8)
        if suggestion.raster is not None:
            reach = 2 * HIT_REACH_PIXELS + 1
            mask = cv2.dilate((suggestion.raster > 20).astype(np.uint8), np.ones((reach, reach), np.uint8))
        draw_shapes(mask, suggestion.shapes, (255,), STROKE_PIXELS + 2 * HIT_REACH_PIXELS)
        if mask[y, x]:
            return suggestion.id

    return None


def add_coordinate_grid(gray: np.ndarray) -> np.ndarray:
    """
    Return a BGR copy of the canvas with a faint blue grid labeled in pixels every 50 px.
    """
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    height, width = gray.shape
    grid = image.copy()
    for x in range(0, width, 50):
        cv2.line(grid, (x, 0), (x, height), (235, 200, 160), 1)
        cv2.putText(grid, str(x), (x + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 120, 60), 1)
    for y in range(50, height, 50):
        cv2.line(grid, (0, y), (width, y), (235, 200, 160), 1)
        cv2.putText(grid, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 120, 60), 1)
    return cv2.addWeighted(grid, 0.6, image, 0.4, 0)


def describe_place(shapes: Sequence[GuideShape], raster: np.ndarray | None = None) -> str:
    """
    Say where a suggestion's strokes are now, as the box around them in canvas pixels.
    """
    boxes = [find_strokes_box(shapes)] if shapes else []
    if raster is not None:
        rows, columns = np.nonzero(raster)
        if rows.size:
            boxes.append((int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())))
    if not boxes:
        return "outside the canvas"

    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, bottom = max(box[2] for box in boxes), max(box[3] for box in boxes)
    return f"x {left}-{right}, y {top}-{bottom}"

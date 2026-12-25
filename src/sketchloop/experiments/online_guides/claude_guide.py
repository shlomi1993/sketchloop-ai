"""
Experimental guide in which a Claude Code session watches the paper and decides alone when and what to suggest.
"""

import base64
import cv2
import json
import math
import numpy as np
import os
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import threading
import time

from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import IO, Any, ClassVar, Final, Protocol

from sketchloop.domain import SketchLoopError
from sketchloop.experiments.stores import write_json_atomic
from sketchloop.follow import find_occluders, make_darkness_map
from sketchloop.guide import Guide, GuideFactory, GuideModel, GuideStatus
from sketchloop.preprocessing import PaperCanvas, decode_grayscale, flatten_shading
from sketchloop.settings import DebugSettings


CLAUDE_WARNING: Final = "Caution: Claude guides AI drawings. Each frame is sent to Anthropic."
CLAUDE_COMMAND: Final = "claude"  # Claude Code's command on the PATH
CLAUDE_BUNDLED_COMMANDS: Final = ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"  # Under home
CLAUDE_MODEL: Final = "opus"  # Model alias used unless debug.guide_model names another
CLAUDE_MODELS: Final = (
    GuideModel(name="opus", label="Opus", note="Best suggestions in our trial."),
    GuideModel(name="sonnet", label="Sonnet", note="Faster in our trial, with less precise strokes."),
    GuideModel(name="haiku", label="Haiku", note="Sparser suggestions in our trial."),
    GuideModel(name="fable", label="Fable"),
)
GUIDE_PROMPT_VERSION: Final = "claude-guide-v2"
GUIDE_PROMPT: Final = """You are a product design coach. A person with little drawing experience sketches a product on
paper under a camera, and you guide them, turn by turn, toward a sketch a product designer would be proud of.

Each message brings the current view of the paper, flattened to a rectangle with its lighting evened out, usually with
a faint blue grid labeled in pixels every 50 px, and what happened on the page since your last turn. Thin gray lines
are pencil strokes. A hand or pen may show over the paper as a large dark shape.

What a good suggestion is:
- A next step the person could not easily think of alone, that raises the sketch toward a product-level design: a
  well-proportioned part, a considered form, a real detail, or a drawing technique such as a construction line,
  a perspective guide, a contour or section line, or a line weight that gives the form volume.
- Drawn the way a skilled designer sketches it in pencil, not as a single bare line: give a part its thickness with
  two edges, round its corners and joints, follow the drawing's perspective and scale, and use curves. Most suggestions
  need 3 to 12 strokes.
- Fitting the person's own design and their prompts. Guide their design; never replace it or redraw what exists, and
  never suggest a whole object.
- Strokes only: the person sees no words, so the drawing itself must show the idea. Give each suggestion a short
  label, such as "curved armrest", which only you and the log see.

How to behave:
- Judge from the strokes and any hand whether the person is drawing now, pausing, or away.
- While they draw, show nothing new. When they pause, suggest on your own. When they press Suggest, suggest at once.
- Keep at most {max_suggestions} suggestions on screen, and leave each one up long enough to be tried.
- The app keeps every suggestion attached to the drawing when the paper or camera moves, and tells you where each one
  is now. Never remove or redraw a suggestion because the view moved.
- Remove a suggestion once the person drew it (followed), once they kept drawing elsewhere for a while without it
  (ignored), or once their drawing changed so it no longer fits (outdated). A right click by the person also hides one,
  which a page event tells you.
- Place every stroke exactly in the image's pixel coordinates, attached to the drawing where it belongs. Measure with
  the grid labels.

Reply with one JSON object and nothing else:
{{"sketching": "drawing" | "pausing" | "away",
 "note": "<one short sentence for the log about what you saw>",
 "remove": [{{"id": "<id>", "reason": "followed" | "ignored" | "outdated"}}],
 "show": [{{"id": "<new id such as s1>", "label": "<label>",
           "shapes": [{{"path": "<SVG path data, such as M 10 20 C 30 5 50 5 70 20>"}}
                      | {{"polyline": [[x, y], ...]}} | {{"ellipse": [cx, cy, rx, ry]}}]}}]}}
Paths take the commands M, L, H, V, C, S, Q, T, A, and Z, in absolute or relative form.
Leave "remove" and "show" empty to wait."""
SUGGESTION_COLORS: Final = ((228, 87, 46), (46, 134, 222), (23, 163, 74), (168, 85, 247))  # RGB, cycled by suggestion
COMPARE_SIZE: Final = (128, 90)  # Size frames are shrunk to before telling whether the view changed since the last turn
CHANGE_LEVELS: Final = 12  # Gray levels a shrunk pixel must change by to count as changed
CHANGE_PIXELS: Final = 20  # Changed shrunk pixels that make a frame worth a turn
TURN_TIMEOUT_SECONDS: Final = 120.0  # Longest wait for one reply before the process is stopped
EXIT_WAIT_SECONDS: Final = 5.0  # Longest wait for an ended process to report its exit code
FAILURES_BEFORE_STOP: Final = 3  # Failed turns in a row after which the guide stops
CARRIED_NOTES: Final = 8  # Latest notes a new session is told, so it continues the drawing
HIT_REACH_PIXELS: Final = 8  # How far from a suggestion's strokes a right click still hits it
PAUSE_CHECK_SECONDS: Final = 3.0  # After a turn that saw drawing, the next one comes this soon even without a change
MIN_SHOWN_SECONDS: Final = 10.0  # A suggestion stays at least this long unless drawn or hidden by the person
CURVE_STEPS: Final = 16  # Points a curve segment of a path is drawn with
ELLIPSE_STEPS: Final = 48  # Points an ellipse is drawn with
MAX_SHAPES: Final = 40  # Most shapes kept from one suggestion
MAX_COORDINATE_PIXELS: Final = 100_000.0  # Largest number a shape may hold, far beyond any canvas
STROKE_PIXELS: Final = 2  # Width of a suggestion's strokes on the sketch view
WAIT_STEP_SECONDS: Final = 0.25  # How often the guide checks whether a turn is due
TRACK_INTERVAL_SECONDS: Final = 0.4  # How often the drawing is tracked in the newest frame
TRACK_SCALES: Final = tuple(float(scale) for scale in np.geomspace(0.6, 1.7, 31))  # Zooms tried when the drawing is lost
TRACK_BLUR_SIGMA: Final = 3.0  # Blur of the stroke maps, which widens the reach of the alignment
TRACK_DARKNESS_CEILING: Final = 40.0  # Darkness at which a stroke map is full
TRACK_MIN_CORRELATION: Final = 0.6  # Weaker alignments are ignored, keeping the last good one
TRACK_ITERATIONS: Final = 60
REMOVAL_REASONS: Final = ("followed", "ignored", "outdated")
STOPPED_PROBLEM: Final = "{name} stopped after failing {count} turns in a row: {error}"

# Page events the guide is told in its next turn, which a subclass may also react to.
SUGGEST_EVENT: Final = "The person pressed Suggest."
GUIDANCE_EVENT: Final = "The person edited the Guidance prompt."
RESET_EVENT: Final = "The person pressed Reset Suggestions, which cleared every suggestion."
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
    # A path may hold several subpaths, a line needs two points, and an ellipse two positive radii. Numbers that are not
    # finite or that break the curve arithmetic make the shape undrawable.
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
                                        raster=raster, image=image if raster is not None else None))
    return GuideReply(sketching=sketching, note=str(data.get("note", "")), remove=remove, show=tuple(show),
                       refused=tuple(refused))


def make_stroke_map(gray: np.ndarray) -> np.ndarray:
    """
    Map a canvas's pencil strokes from 0 to 1, blurred, with hands left out, which tracking aligns.
    """
    darkness = make_darkness_map(gray)
    darkness[find_occluders(gray)] = 0
    strokes = np.clip(darkness, 0, TRACK_DARKNESS_CEILING) / TRACK_DARKNESS_CEILING
    return cv2.GaussianBlur(strokes.astype(np.float32), (0, 0), TRACK_BLUR_SIGMA)


def refine_warp(reference: np.ndarray, current: np.ndarray, start: Warp) -> tuple[Warp | None, float]:
    """
    Refine an affine warp from the reference strokes to the current ones with ECC, or return None and 0 when it fails.
    """
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, TRACK_ITERATIONS, 1e-5)
    try:
        correlation, warp = cv2.findTransformECC(reference, current, start.astype(np.float32).copy(), cv2.MOTION_AFFINE,
                                                 criteria, None, 5)  # pyright: ignore[reportCallIssue, reportArgumentType]
    except cv2.error:
        return None, 0.0

    return (warp, float(correlation)) if math.isfinite(correlation) and np.isfinite(warp).all() else (None, 0.0)


def search_warp(reference: np.ndarray, current: np.ndarray) -> Warp:
    """
    Find the zoom and shift that best match the reference strokes to the current ones, by phase correlation at half size.
    """
    small_reference, small_current = (cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                                      for image in (reference, current))
    height, width = small_reference.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    best = (-1.0, 1.0, 0.0, 0.0)
    for scale in TRACK_SCALES:
        scaled = cv2.warpAffine(small_reference, np.array([[scale, 0, 0], [0, scale, 0]], dtype=np.float32), (width, height))
        (shift_x, shift_y), response = cv2.phaseCorrelate(scaled, small_current, window)
        if response > best[0]:
            best = (response, scale, shift_x, shift_y)
    _, scale, shift_x, shift_y = best
    return np.array([[scale, 0, 2 * shift_x], [0, scale, 2 * shift_y]], dtype=np.float32)


def track_drawing(reference: np.ndarray, current: np.ndarray, previous: Warp | None) -> Warp | None:
    """
    Find the affine warp that maps the reference frame's drawing onto the current frame's, or None when it is lost.

    Args:
        reference (np.ndarray): Stroke map of the frame a suggestion was placed in.
        current (np.ndarray): Stroke map of the newest frame.
        previous (Warp | None): The last good warp, tried first, or None.

    Returns:
        Warp | None: The warp, or None when no alignment reaches TRACK_MIN_CORRELATION.
    """
    # Small moves refine the last warp, and a lost drawing is found again by searching zoom and shift.
    if previous is not None:
        warp, correlation = refine_warp(reference, current, previous)
        if warp is not None and correlation >= TRACK_MIN_CORRELATION:
            return warp

    warp, correlation = refine_warp(reference, current, search_warp(reference, current))
    return warp if warp is not None and correlation >= TRACK_MIN_CORRELATION else None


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


def shrink_frame(gray: np.ndarray) -> np.ndarray:
    """
    Shrink a flattened canvas for telling whether the view changed, which evens out sensor noise.
    """
    return cv2.resize(gray, COMPARE_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def has_view_changed(before: np.ndarray | None, after: np.ndarray) -> bool:
    """
    Tell whether a shrunk frame differs from the one sent last, by strokes or a hand.
    """
    return before is None or int(np.count_nonzero(np.abs(after - before) > CHANGE_LEVELS)) >= CHANGE_PIXELS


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


def split_command(text: str) -> list[str]:
    """
    Split a command line into its parts, keeping a Windows path's backslashes and dropping the quotes around a part.
    """
    if os.name != "nt":
        return shlex.split(text)

    return [part.strip('"') for part in shlex.split(text, posix=False)]


def find_claude_command(configured: str | None) -> str | None:
    """
    Find the configured command, or else claude on the PATH or the newest one bundled with the VS Code extension.
    """
    if configured:
        return shutil.which(configured)

    bundled = list(Path.home().glob(CLAUDE_BUNDLED_COMMANDS))
    return shutil.which(CLAUDE_COMMAND) or (str(max(bundled, key=lambda path: path.stat().st_mtime)) if bundled else None)


class GuideProcess(Protocol):
    """
    One CLI session that takes the guide's turns, as ClaudeProcess does with Claude Code.
    """
    def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
        """
        Send one turn's images and text, and return the turn's result with the reply text under "result".
        """
        ...

    def kill(self) -> None:
        """
        End a running turn at once.
        """
        ...

    def close(self) -> None:
        """
        End the session and delete what it kept.
        """
        ...


# Starts a session from the command, the model, the system prompt, and the error log file, or None for no log.
ProcessFactory = Callable[[Sequence[str], str, str, Path | None], GuideProcess]


class ClaudeProcess:
    """
    One headless Claude Code process that takes turns as streamed JSON, in an empty folder with no tools.
    """
    def __init__(self, command: Sequence[str], model: str, system_prompt: str, error_log: Path | None) -> None:
        """
        Start the process.

        Args:
            command (Sequence[str]): The claude command and any arguments before the session's options.
            model (str): Model name or alias the CLI accepts, such as opus.
            system_prompt (str): The guide's instructions, which replace Claude Code's own.
            error_log (Path | None): File that keeps the process's error output, or None to drop it.
        """
        self._folder = tempfile.mkdtemp(prefix="sketchloop-guide-")
        arguments = [*command, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                     "--model", model, "--tools", "", "--system-prompt", system_prompt, "--setting-sources", "",
                     "--strict-mcp-config"]
        self._error_file: IO[bytes] | None = None
        if error_log is not None:
            error_log.parent.mkdir(parents=True, exist_ok=True)
            self._error_file = error_log.open("ab")
        try:
            self._process = subprocess.Popen(arguments, cwd=self._folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self._error_file or subprocess.DEVNULL, text=True, bufsize=1)
        except OSError as error:
            self.close()
            raise GuideError(f"The claude command could not start: {error.strerror or error}.") from None

    def _wait_for_exit(self) -> bool:
        """
        Give an ending process a moment to report its exit code, and say whether it has ended.
        """
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=EXIT_WAIT_SECONDS)
        return self._process.poll() is not None

    def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
        """
        Send one user message and wait for the turn's result, stopping the process when it takes too long.

        Args:
            content (list[dict[str, object]]): The message's content blocks, images and text.
            timeout_seconds (float): Longest wait for the result.

        Returns:
            dict[str, object]: The CLI's result event, with the reply text, timings, and usage.
        """
        # Send the message, then read events until the turn's result, with a timer that ends a hung process.
        message = {"type": "user", "message": {"role": "user", "content": content}}
        watchdog = threading.Timer(timeout_seconds, self._process.kill)
        watchdog.start()
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None, "The CLI was started with pipes."
        try:
            stdin.write(json.dumps(message) + "\n")
            stdin.flush()
            for line in stdout:
                event = json.loads(line) if line.strip().startswith("{") else {}
                if event.get("type") == "result":
                    if event.get("is_error"):
                        raise GuideError(f"Claude answered with an error: {str(event.get('result', ''))[:200]}")

                    return event
        except (OSError, ValueError) as error:
            # A process that already ended breaks the pipe, as on Windows, and its exit code below says more than the error.
            if not isinstance(error, OSError) or not self._wait_for_exit():
                raise GuideError(f"The claude process failed: {error}.") from None
        finally:
            watchdog.cancel()

        # The output closes as the process exits, so give it a moment to report its exit code.
        self._wait_for_exit()
        raise GuideError(f"The claude process ended with exit code {self._process.poll()}. Check that Claude Code is logged in.")

    def kill(self) -> None:
        """
        End the process at once, which ends a turn waiting for its reply.
        """
        if self._process.poll() is None:
            self._process.kill()

    def close(self) -> None:
        """
        Stop the process and delete its empty folder.
        """
        process = getattr(self, "_process", None)
        if process is not None:
            # Close the input even after the process ended, since its unsent text would otherwise fail when collected.
            with suppress(OSError):
                process.stdin.close()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)
            if process.poll() is None:
                process.kill()
        if self._error_file is not None:
            self._error_file.close()
        shutil.rmtree(self._folder, ignore_errors=True)



class ClaudeGuide(Guide):
    """
    Runs one drawing's turns with Claude on its own thread, sending the newest canvas when it changed, after a page event,
    or after a quiet while, and tracks the drawing on another thread so suggestions stay on it when the view moves.
    """
    key = "claude"
    warning = CLAUDE_WARNING
    name: ClassVar[str] = "Claude"  # Provider name in terminal messages and thread names
    default_model: ClassVar[str] = CLAUDE_MODEL  # Model used unless debug.guide_model names another
    prompt_template: str = GUIDE_PROMPT  # Instructions shared with the turn transport
    prompt_version: str = GUIDE_PROMPT_VERSION  # Recorded instruction template identity
    timeout_seconds: float = TURN_TIMEOUT_SECONDS  # Longest wait for a turn
    plain_reference: bool = False  # Include an ungridded paper image for image-generation transports

    def __init__(self, command: Sequence[str], *, model: str, initial_prompt: str, canvas_size: tuple[int, int],
                 folder: Path | None, idle_seconds: float = 15.0, min_turn_seconds: float = 2.0, max_suggestions: int = 3,
                 grid: bool = True, turns_per_session: int = 80, clock: Callable[[], float] = time.monotonic,
                 start_process: ProcessFactory = ClaudeProcess) -> None:
        """
        Set up the guide without starting Claude, which the first turn does.

        Args:
            command (Sequence[str]): The claude command and any arguments before the session's options.
            model (str): Model name or alias the CLI accepts.
            initial_prompt (str): The drawing's Initial prompt.
            canvas_size (tuple[int, int]): Canvas width and height in pixels.
            folder (Path | None): Drawing folder the guide's log and sent frames go to, or None to keep none.
            idle_seconds (float, optional): Quiet seconds after which an unchanged view is sent again. Defaults to 15.0.
            min_turn_seconds (float, optional): Fewest seconds between turns, except after a page event. Defaults to 2.0.
            max_suggestions (int, optional): Most suggestions on screen at once. Defaults to 3.
            grid (bool, optional): Draw the labeled coordinate grid on the frames sent. Defaults to True.
            turns_per_session (int, optional): Turns after which a fresh session continues the drawing. Defaults to 80.
            clock (Callable[[], float], optional): Monotonic clock in seconds. Defaults to time.monotonic.
            start_process (ProcessFactory, optional): Starts a Claude process. Defaults to ClaudeProcess.
        """
        self._command, self._model, self._initial_prompt = tuple(command), model, initial_prompt
        self._width, self._height = canvas_size
        self._folder = folder
        self._idle_seconds, self._min_turn_seconds = idle_seconds, min_turn_seconds
        self._max_suggestions, self._grid, self._turns_per_session = max_suggestions, grid, turns_per_session
        self._clock, self._start_process = clock, start_process
        self._prompt = self.prompt_template.format(max_suggestions=max_suggestions)
        self._condition = threading.Condition()
        self._started_at = clock()
        self._newest: np.ndarray | None = None  # Newest canvas in grayscale
        self._newest_version = 0  # Counts canvases observed, so tracking and turns see when a new one arrived
        self._newest_flattened: tuple[int, np.ndarray] | None = None  # Version and shading-flattened newest canvas
        self._newest_shrunk: tuple[int, np.ndarray] | None = None  # Version and shrunk flattened copy of the newest canvas
        self._sent: np.ndarray | None = None  # Shrunk flattened copy of the canvas sent last
        self._events: list[str] = []  # Wake-triggering page events since the last turn
        self._feedback: list[str] = []  # Non-waking app notes (held/refused reasons) delivered on the next due turn
        self._suggestions: dict[str, GuideSuggestion] = {}  # Suggestions on screen as placed, oldest first
        self._reference_maps: dict[int, np.ndarray] = {}  # Stroke map of each turn's frame that suggestions were placed in
        self._warps: dict[int, Warp] = {}  # Tracked warp from each such turn's frame to the newest frame
        self._guidance = ""  # Latest Guidance prompt
        self._paused = False
        self._closed = False
        self._stopped = False
        self._thinking_since: float | None = None
        self._last_turn_at: float | None = None
        self._turn_seconds: deque[float] = deque(maxlen=10)
        self._sketching: GuideSketching | None = None
        self._problem: str | None = None
        self._failures = 0
        self._notes: deque[str] = deque(maxlen=CARRIED_NOTES)
        self._process: GuideProcess | None = None
        self._session_turns = 0
        self._color_index = 0
        self._log: dict[str, Any] = {"prompt_version": self.prompt_version, "model": model,
                                        "command": Path(self._command[0]).name, "initial_prompt": initial_prompt,
                                        "grid": grid, "turns": [], "suggestions": {}}
        self._thread = threading.Thread(target=self._run, name=f"{self.name.lower()}-guide", daemon=True)
        self._tracker = threading.Thread(target=self._track, name=f"{self.name.lower()}-guide-tracking", daemon=True)

    @classmethod
    def _find_command(cls, configured: str | None) -> str | None:
        """
        Find the CLI the guide runs, or None when it is not installed.
        """
        return find_claude_command(configured)

    @classmethod
    def list_models(cls) -> tuple[GuideModel, ...]:
        """
        Return the aliases Claude Code accepts, which always mean the newest model of each kind.
        """
        return CLAUDE_MODELS

    @classmethod
    def prepare(cls, settings: DebugSettings) -> GuideFactory:
        """
        Find the guide's command, and return what makes one guide per drawing with the configured model and pacing.

        Args:
            settings (DebugSettings): Debug settings with the guide's command, model, and pacing.

        Returns:
            GuideFactory: Makes a guide from a drawing's Initial prompt, canvas size, and folder.
        """
        # A configured command may carry arguments after the executable, which must be found now, not at the first turn.
        configured = split_command(settings.guide_command or "")
        executable = cls._find_command(configured[0] if configured else None)
        if executable is None:
            raise GuideError(f"The {cls.name} command was not found. Install its CLI or set debug.guide_command.")

        command, model = [executable, *configured[1:]], settings.guide_model or cls.default_model

        def make_guide(initial_prompt: str, canvas_size: tuple[int, int], folder: Path | None) -> Guide:
            """
            Make one drawing's guide with the configured command, model, and pacing.
            """
            return cls(command, model=model, initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,
                       idle_seconds=settings.guide_idle_seconds, min_turn_seconds=settings.guide_min_turn_seconds,
                       max_suggestions=settings.guide_max_suggestions, grid=settings.guide_grid)

        return make_guide

    def _seconds(self) -> float:
        """
        Return the seconds since the guide started.
        """
        return self._clock() - self._started_at

    def start_thread(self) -> None:
        """
        Start taking turns and tracking the drawing, each on its own thread.
        """
        self._thread.start()
        self._tracker.start()

    def _record_canvas(self, gray: np.ndarray, flattened: np.ndarray | None = None) -> None:
        """
        Store the newest grayscale canvas and optional flattened copy with the lock held, waking waiters.
        """
        self._newest = gray
        self._newest_version += 1
        if flattened is not None:
            self._newest_flattened = (self._newest_version, flattened)
        self._condition.notify_all()

    def observe(self, canvas: PaperCanvas) -> None:
        """
        Keep the newest canvas, which tracking follows and the next turn sends when the view changed.
        """
        gray = canvas.pixels if canvas.pixels is not None else decode_grayscale(canvas.payload)
        with self._condition:
            self._record_canvas(gray)

    def _add_event(self, event: str, *, by_person: bool = False) -> None:
        """
        Queue an event for the next turn and wake the guide, by_person telling a page action from the app's own note.
        """
        with self._condition:
            self._events.append(event)
            self._condition.notify_all()

    def request_suggestion(self) -> None:
        """
        Ask Claude for a suggestion at once, as the person pressed Suggest.
        """
        self._add_event(SUGGEST_EVENT, by_person=True)

    def set_guidance(self, guidance: str) -> None:
        """
        Keep the edited Guidance prompt and tell Claude in the next turn.
        """
        with self._condition:
            self._guidance = guidance
        self._add_event(GUIDANCE_EVENT, by_person=True)

    def _place(self, suggestion: GuideSuggestion) -> GuideSuggestion:
        """
        Return the suggestion with its strokes moved onto the drawing in the newest frame, with the lock held.
        """
        warp = self._warps.get(suggestion.turn)
        raster = suggestion.raster
        if raster is not None and warp is not None:
            raster = cv2.warpAffine(raster, warp, (self._width, self._height), borderValue=0)
        return replace(suggestion, shapes=warp_shapes(suggestion.shapes, warp), raster=raster)

    def _end_suggestion(self, suggestion_id: str, reason: str, by: str) -> None:
        """
        Take a suggestion off the screen, log when, why, and by whom, and forget frames no suggestion uses, with the lock held.
        """
        self._suggestions.pop(suggestion_id, None)
        logged = self._log["suggestions"].get(suggestion_id)
        if logged is not None and logged.get("removed_at_seconds") is None:
            logged.update(removed_at_seconds=round(self._seconds(), 2), removed_reason=reason, removed_by=by)
        used = {suggestion.turn for suggestion in self._suggestions.values()}
        for turn in [turn for turn in self._reference_maps if turn not in used]:
            self._reference_maps.pop(turn)
            self._warps.pop(turn, None)

    def dismiss_at(self, x: int, y: int) -> str | None:
        """
        Hide the suggestion under a right click and tell Claude in the next turn.

        Args:
            x (int): Click column in canvas pixels.
            y (int): Click row in canvas pixels.

        Returns:
            str | None: The hidden suggestion's ID, or None when the click hit none.
        """
        with self._condition:
            placed = [self._place(suggestion) for suggestion in self._suggestions.values()]
            hit = find_suggestion_at(placed, x, y, self._width, self._height)
            if hit is None:
                return None

            label = self._suggestions[hit].label
            self._end_suggestion(hit, "dismissed", "person")
        self._add_event(f"The person hid {hit} ({label}) with a right click.", by_person=True)
        return hit

    def reset(self) -> None:
        """
        Clear every suggestion, as the person pressed Reset Suggestions, and tell Claude in the next turn.
        """
        with self._condition:
            for suggestion_id in list(self._suggestions):
                self._end_suggestion(suggestion_id, "reset", "person")
        self._add_event(RESET_EVENT, by_person=True)

    def set_paused(self, paused: bool) -> None:
        """
        Stop or resume sending turns, keeping the suggestions on screen.
        """
        with self._condition:
            self._paused = paused
            self._condition.notify_all()

    def list_suggestions(self) -> tuple[GuideSuggestion, ...]:
        """
        Return the suggestions on screen, oldest first, with their strokes on the drawing in the newest frame.
        """
        with self._condition:
            return tuple(self._place(suggestion) for suggestion in self._suggestions.values())

    def draw_overlay(self, canvas: PaperCanvas | None = None) -> np.ndarray | None:
        """
        Return the RGBA overlay of the suggestions on screen, or None without one.
        """
        # Run observation outside the lock so frame preprocessing and motion tracking never stall other callers.
        if canvas is not None:
            self.observe(canvas)
        return draw_guide_overlay(self.list_suggestions(), self._width, self._height)

    def show_latest_turn(self) -> tuple[np.ndarray | None, int]:
        """
        Return the newest canvas as Claude sees it, flattened, in RGB with the suggestions on screen, and the turn count.
        """
        with self._condition:
            gray, turns = self._newest, len(self._log["turns"])
            flattened = (self._newest_flattened[1]
                         if self._newest_flattened is not None and self._newest_flattened[0] == self._newest_version
                         else None)
            overlay = self.draw_overlay() if gray is not None and turns else None
        if gray is None or not turns:
            return None, 0

        image = cv2.cvtColor(flattened if flattened is not None else flatten_shading(gray), cv2.COLOR_GRAY2RGB)
        if overlay is not None:
            alpha = overlay[:, :, 3:4].astype(np.float32) / 255
            image = np.rint(image * (1 - alpha) + overlay[:, :, :3] * alpha).astype(np.uint8)
        return image, turns

    def describe(self) -> GuideStatus:
        """
        Report the guide's state for the page.
        """
        with self._condition:
            thinking = self._clock() - self._thinking_since if self._thinking_since is not None else None
            typical = statistics.median(self._turn_seconds) if self._turn_seconds else None
            return GuideStatus(thinking_seconds=thinking, typical_turn_seconds=typical,
                               sketching=self._sketching == GuideSketching.DRAWING, shown=len(self._suggestions),
                               max_suggestions=self._max_suggestions, turns=len(self._log["turns"]), problem=self._problem,
                               stopped=self._stopped)

    def _shrink_newest(self) -> np.ndarray:
        """
        Return the newest canvas flattened and shrunk, made once per canvas, with the lock held.
        """
        assert self._newest is not None, "A turn is due only after a canvas arrived."
        if self._newest_shrunk is None or self._newest_shrunk[0] != self._newest_version:
            flattened = (self._newest_flattened[1]
                         if self._newest_flattened is not None and self._newest_flattened[0] == self._newest_version
                         else flatten_shading(self._newest))
            self._newest_shrunk = (self._newest_version, shrink_frame(flattened))
        return self._newest_shrunk[1]

    def _is_turn_due(self, now: float) -> bool:
        """
        Tell whether to send a turn now, with the lock held: after a page event, on a changed view, soon after a turn that
        saw drawing, or after a quiet while.
        """
        if self._paused or self._stopped or self._newest is None:
            return False

        if self._events or self._last_turn_at is None:
            return True

        since_last = now - self._last_turn_at
        if since_last < self._min_turn_seconds:
            return False

        # A turn that saw drawing is followed up soon, so a pause is noticed even when nothing changes after it.
        quiet_seconds = PAUSE_CHECK_SECONDS if self._sketching == GuideSketching.DRAWING else self._idle_seconds
        return since_last >= quiet_seconds or has_view_changed(self._sent, self._shrink_newest())

    def _wait_for_turn(self) -> tuple[np.ndarray, list[str], list[GuideSuggestion], str] | None:
        """
        Wait until a turn is due and take what it sends, or return None once the guide closes.
        """
        with self._condition:
            while not self._closed and not self._is_turn_due(self._clock()):
                self._condition.wait(WAIT_STEP_SECONDS)
            if self._closed:
                return None

            events = [*self._feedback, *self._events]
            self._feedback, self._events = [], []
            self._thinking_since = self._clock()
            placed = [self._place(suggestion) for suggestion in self._suggestions.values()]
            assert self._newest is not None, "A turn is due only after a canvas arrived."
            return self._newest, events, placed, self._guidance

    def _describe_suggestion_place(self, suggestion: GuideSuggestion) -> str:
        """
        Describe where one placed suggestion sits on the canvas for the next turn's text.
        """
        return describe_place(suggestion.shapes, suggestion.raster)

    def _describe_turn(self, events: Sequence[str], suggestions: Sequence[GuideSuggestion], guidance: str,
                       carried_notes: Sequence[str]) -> str:
        """
        Write the text of one turn's message, with where each suggestion is now.
        """
        seconds = self._seconds()
        since = "no turn yet" if self._last_turn_at is None else f"{seconds - (self._last_turn_at - self._started_at):.0f} s"
        on_screen = "; ".join(f"{suggestion.id} ({suggestion.label}) at "
                              f"{self._describe_suggestion_place(suggestion)}, shown "
                              f"{seconds - suggestion.shown_at:.0f} s ago" for suggestion in suggestions) or "none"
        lines = [f"Time: {seconds:.0f} s since the drawing started, {since} since your last turn.",
                 f"Canvas: {self._width} x {self._height} pixels.",
                 f"Initial prompt: {self._initial_prompt}", f"Guidance prompt: {guidance or 'none'}",
                 f"Suggestions on screen: {on_screen}", f"Page events: {' '.join(events) or 'none'}"]
        if carried_notes:
            lines.insert(0, "You guided this drawing in an earlier session. Your latest notes, oldest first: "
                         + " | ".join(carried_notes))
        return "\n".join(lines)

    def _ask(self, image: np.ndarray, text: str) -> dict[str, object]:
        """
        Send one turn, starting a session first, or a fresh one once this one took its share of turns.
        """
        # Check closure before and after constructing a process so close() never misses a session starting in parallel.
        with self._condition:
            if self._closed:
                raise GuideError(f"The {self.name} guide is closed.")

            if self._process is not None and self._session_turns >= self._turns_per_session:
                old_process = self._process
                self._process = None
            else:
                old_process = None
            process = self._process
        if old_process is not None:
            old_process.close()
        if process is None:
            error_log = self._folder / "guide" / f"{self.name.lower()}-errors.log" if self._folder is not None else None
            created = self._start_process(self._command, self._model, self._prompt, error_log)
            with self._condition:
                if self._closed:
                    process = None
                else:
                    self._process = created
                    self._session_turns = 0
                    process = created
            if process is None:
                created.close()
                raise GuideError(f"The {self.name} guide is closed.")

        # Send the flattened canvas as PNG, with the grid when asked, and the turn's text.
        sent = add_coordinate_grid(image) if self._grid else image
        encoded = base64.b64encode(cv2.imencode(".png", sent)[1].tobytes()).decode("ascii")
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}},
                   {"type": "text", "text": text}]
        if self.plain_reference:
            encoded = base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode("ascii")
            content.insert(1, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}})
        with self._condition:
            if self._closed:
                raise GuideError(f"The {self.name} guide is closed.")

            self._session_turns += 1
        return process.ask(content, self.timeout_seconds)

    def _apply_reply(self, reply: GuideReply, turn: int, reference_map: np.ndarray | None,
                     allow_early_removal: frozenset[str] = frozenset()) -> list[str]:
        """
        Apply a reply's removals and new suggestions with the lock held, keeping young suggestions and holding new ones
        while the person draws, and return what was held back.

        Args:
            reply (GuideReply): The reply.
            turn (int): The turn's number, whose frame new suggestions are placed in.
            reference_map (np.ndarray | None): Stroke map of the turn's frame, None when the reply shows nothing.
            allow_early_removal (frozenset[str], optional): Suggestion IDs permitted to leave before the minimum display time.

        Returns:
            list[str]: One sentence per action held back, for Claude's next turn.
        """
        self._sketching = reply.sketching
        now = self._seconds()
        held = list(reply.refused)

        # A suggestion leaves early only when drawn or explicitly replaced by a refinement, so it never flickers.
        for suggestion_id, reason in reply.remove:
            suggestion = self._suggestions.get(suggestion_id)
            if suggestion is None:
                continue

            reason = reason if reason in REMOVAL_REASONS else "outdated"
            age = now - suggestion.shown_at
            if reason != "followed" and suggestion_id not in allow_early_removal and age < MIN_SHOWN_SECONDS:
                held.append(f"The app kept {suggestion_id}, since a suggestion stays {MIN_SHOWN_SECONDS:.0f} s unless drawn.")
                continue

            self._end_suggestion(suggestion_id, reason, self.name.lower())

        # New suggestions wait while the person draws, and a reused ID gets a suffix to keep its own log entry.
        if reply.show and reply.sketching == GuideSketching.DRAWING:
            held.append("The app held your new suggestions, since you judged the person to be drawing.")
            return held

        for suggestion in reply.show:
            if len(self._suggestions) >= self._max_suggestions:
                held.append(f"The app dropped {suggestion.id}, since {self._max_suggestions} suggestions are on screen.")
                continue

            suggestion_id = suggestion.id
            while suggestion_id in self._log["suggestions"]:
                suggestion_id += "+"
            color = SUGGESTION_COLORS[self._color_index % len(SUGGESTION_COLORS)]
            self._color_index += 1
            self._suggestions[suggestion_id] = replace(suggestion, id=suggestion_id, color=color, turn=turn, shown_at=now)
            if reference_map is not None:
                self._reference_maps[turn] = reference_map
            self._log["suggestions"][suggestion_id] = {
                "label": suggestion.label,
                "turn": turn,
                "shapes": [shape.to_json() for shape in suggestion.shapes],
                "color": list(color),
                "shown_at_seconds": round(now, 2),
                "removed_at_seconds": None,
            }
            if suggestion.image is not None:
                self._log["suggestions"][suggestion_id]["image"] = suggestion.image
        return held

    def _write_log_file(self) -> None:
        """
        Write guide.json atomically in the drawing folder, warning in the terminal when saving fails.
        """
        if self._folder is None:
            return

        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            with self._condition:
                write_json_atomic(self._folder / "guide.json", self._log)
        except OSError as error:
            print(f"{self.name} guide: the log could not be saved: {error.strerror or error}.", flush=True)

    def _save_log(self, number: int, image: np.ndarray) -> None:
        """
        Save the frame Claude saw and the whole log in the drawing folder, warning in the terminal when that fails.
        """
        if self._folder is None:
            return

        try:
            frames = self._folder / "guide"
            frames.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(frames / f"frame-{number:04d}.png"), image)
        except OSError as error:
            print(f"{self.name} guide: the frame could not be saved: {error.strerror or error}.", flush=True)
        self._write_log_file()

    def _make_reference_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map a frame's drawing for tracking, which a subclass may replace.
        """
        return make_stroke_map(gray)

    def _make_tracking_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Map the newest frame's drawing for background tracking, defaulting to the reference map.
        """
        return self._make_reference_map(gray)

    def _track_reference(self, reference: np.ndarray, current: np.ndarray, previous: Warp | None) -> Warp | None:
        """
        Find the warp from a placement frame's map to the newest one, or None when the drawing is lost.
        """
        return track_drawing(reference, current, previous)

    def _read_reply(self, result: dict[str, object], gray: np.ndarray, number: int) -> GuideReply:
        """
        Read a turn's reply from its result, given the flattened frame sent and the turn's number.
        """
        return parse_guide_reply(str(result.get("result", "")), self._width, self._height)

    def _extend_turn_log(self, entry: dict[str, object], result: dict[str, object]) -> None:
        """
        Add Claude CLI latency and cost fields to a turn's log entry, with the lock held.
        """
        entry["api_milliseconds"] = result.get("duration_api_ms")
        entry["session_cost_usd"] = result.get("total_cost_usd")

    def _take_turn(self, gray: np.ndarray, events: list[str], suggestions: list[GuideSuggestion], guidance: str) -> None:
        """
        Send one turn, apply its reply, and log it, counting a failure toward stopping.
        """
        number = len(self._log["turns"]) + 1
        rotating = self._process is not None and self._session_turns >= self._turns_per_session
        carried = list(self._notes) if (self._process is None or rotating) and self._notes else []
        text = self._describe_turn(events, suggestions, guidance, carried)
        flattened = flatten_shading(gray)
        started = self._clock()
        result: dict[str, object] = {}
        reply: GuideReply | None = None
        error: str | None = None

        # A failed call counts toward stopping, and a reply that cannot be read is explained in the next turn. Any other
        # error fails only this turn too, so the guide never stays thinking after its loop has ended.
        try:
            result = self._ask(flattened, text)
            reply = self._read_reply(result, flattened, number)
        except GuideReplyError as failure:
            error = str(failure)
            self._add_event(f"Your previous reply was refused: {failure} Reply with the JSON object only.")
        except Exception as failure:
            error = str(failure) if isinstance(failure, GuideError) else f"Unexpected {type(failure).__name__}: {failure}"
            if self._process is not None:
                self._process.close()
                self._process = None

        # Map the turn's strokes for tracking only when it shows something, since that takes a moment.
        reference_map = self._make_reference_map(gray) if reply is not None and reply.show else None

        # Apply the reply and log the turn under the lock, so the page never sees half a turn.
        latency = self._clock() - started
        held: list[str] = []
        with self._condition:
            if reply is not None:
                held = self._apply_reply(reply, number, reference_map)
                self._feedback.extend(held)
                self._notes.append(reply.note)
                self._failures, self._problem = 0, None
            else:
                self._failures += 1
                self._problem = error
                if self._failures >= FAILURES_BEFORE_STOP:
                    self._stopped = True
                    self._problem = STOPPED_PROBLEM.format(name=self.name, count=self._failures, error=error)
            self._turn_seconds.append(latency)
            self._thinking_since, self._last_turn_at = None, self._clock()
            self._sent = shrink_frame(flattened)
            entry = {"turn": number, "seconds": round(started - self._started_at, 2), "text": text,
                     "frame": f"guide/frame-{number:04d}.png", "reply": result.get("result"), "error": error, "held": held,
                     "latency_seconds": round(latency, 2), "on_screen": list(self._suggestions)}
            self._extend_turn_log(entry, result)
            self._log["turns"].append(entry)
        self._save_log(number, flattened)
        self._report(number, latency, reply, error, held)

    def _report(self, number: int, latency: float, reply: GuideReply | None, error: str | None, held: Sequence[str]) -> None:
        """
        Print one terminal line per turn, so the experimenter can follow Claude.
        """
        if reply is None:
            print(f"{self.name} guide turn {number} ({latency:.1f} s) failed: {error}", flush=True)
            return

        shown = ", ".join(f"{suggestion.id} {suggestion.label}" for suggestion in reply.show)
        removed = ", ".join(f"{suggestion_id} {reason}" for suggestion_id, reason in reply.remove)
        changes = "".join(part for part in (f" +[{shown}]" if shown else "", f" -[{removed}]" if removed else ""))
        kept = f" (held: {' '.join(held)})" if held else ""
        print(f"{self.name} guide turn {number} ({latency:.1f} s) {reply.sketching}{changes}: {reply.note}{kept}", flush=True)

    def _run(self) -> None:
        """
        Take turns until the guide closes, then stop Claude.
        """
        try:
            while (turn := self._wait_for_turn()) is not None:
                self._take_turn(*turn)
        finally:
            if self._process is not None:
                self._process.close()
                self._process = None

    def _track(self) -> None:
        """
        Follow the drawing in each new frame while suggestions are on screen, at most every TRACK_INTERVAL_SECONDS, keeping
        the last good warp of each placement frame when the drawing is lost.
        """
        tracked_version = 0
        while True:
            with self._condition:
                self._condition.wait(TRACK_INTERVAL_SECONDS)
                if self._closed:
                    return

                if self._newest_version == tracked_version or not self._reference_maps:
                    continue

                gray, tracked_version = self._newest, self._newest_version
                references, warps = dict(self._reference_maps), dict(self._warps)

            # Align outside the lock, so turns and the page never wait for it.
            assert gray is not None, "A suggestion's reference map exists only after a canvas arrived."
            current = self._make_tracking_map(gray)
            found = {turn: self._track_reference(reference, current,
                                                 warps.get(turn, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)))
                     for turn, reference in references.items()}
            with self._condition:
                kept = {turn: warp for turn, warp in found.items() if warp is not None and turn in self._reference_maps}
                self._warps.update(kept)

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the guide's turn and tracking threads have ended, returning whether both stopped.
        """
        deadline = None if timeout_seconds is None else time.monotonic() + max(0.0, timeout_seconds)
        for thread in (self._thread, self._tracker):
            if thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                thread.join(remaining)
        return not (self._thread.is_alive() or self._tracker.is_alive())

    def close(self, wait_seconds: float = 10.0) -> None:
        """
        Stop taking turns and tracking, wait briefly for a running turn, stop Claude, and flush final guide.json updates.
        """
        with self._condition:
            self._closed = True
            process = self._process
            self._condition.notify_all()

        # A turn waiting for its reply ends when its process does, so the thread notices the close at once.
        if process is not None:
            process.kill()
        self.wait_until_stopped(wait_seconds)
        with self._condition:
            has_records = bool(self._log["turns"] or self._log["suggestions"] or self._log.get("tracking"))
        if has_records:
            self._write_log_file()


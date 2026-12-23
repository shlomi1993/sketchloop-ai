"""
Palm detection in color webcam frames, which tells a hand on the sheet from a shadow for the sketching light.
"""

import cv2
import math
import numpy as np
import threading
import time

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sketchloop.backends.diffusers import ModelSource
from sketchloop.domain import SketchLoopError
from sketchloop.preprocessing import FocusArea, SheetGeometry, build_tilt_matrix, crop_to_focus_area, rotate_image


# MediaPipe's palm detector as the OpenCV model zoo publishes it in ONNX (Apache 2.0), with only the model and its license.
PALM_MODEL_FILE: Final = "palm_detection_mediapipe_2023feb.onnx"
PALM_MODEL: Final = ModelSource(
    folder="palm-detection-mediapipe",
    repo_id="opencv/palm_detection_mediapipe",
    revision="233e619dcea1759bf6de707b9b904fe30881ea55",
    allow_patterns=(PALM_MODEL_FILE, "LICENSE"),
)
PALM_INPUT_PIXELS: Final = 192  # Side of the square image the model reads
PALM_ANCHOR_LAYERS: Final = ((8, 2), (16, 6))  # Stride in input pixels and anchors per cell of the model's two output grids
PALM_SCORE_THRESHOLD: Final = 0.5  # Hands drawing on a webcam's sheet scored mostly 0.6 to 0.97, shadows on it below 0.45
STILL_PALM_REACH: Final = 0.03  # Share of the frame's long side within which two palms are at the same spot
STILL_PALM_SECONDS: Final = 4.0  # A palm also found at its spot this long before is still, as no drawing hand is
STILL_PALM_MEMORY_SECONDS: Final = 30.0  # How long a found palm is remembered


@dataclass(frozen=True, slots=True)
class Palm:
    """
    A palm found in a frame.
    """
    center: tuple[float, float]  # Center of the palm's box in frame pixels, x then y
    score: float  # Model confidence from 0 to 1


class HandDetector(ABC):
    """
    Finds palms in a color frame.
    """

    @abstractmethod
    def find_palms(self, frame: np.ndarray) -> tuple[Palm, ...]:
        """
        Find the palms in a BGR frame.

        Args:
            frame (np.ndarray): Upright BGR frame.

        Returns:
            tuple[Palm, ...]: Palms the detector is confident of, in no particular order.
        """


class StillPalmFilter(HandDetector):
    """
    Drops palms found at the same spot as a palm seconds before, such as a hand-like shape on the table, since a drawing hand
    moves.
    """

    def __init__(self, detector: HandDetector, clock: Callable[[], float] = time.monotonic) -> None:
        """
        Wrap a palm detector, remembering the palms it finds by the given clock.

        Args:
            detector (HandDetector): Detector whose palms are filtered.
            clock (Callable[[], float], optional): Seconds clock. Defaults to time.monotonic.

        Returns:
            None: No return value.
        """
        self._detector = detector
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: deque[tuple[float, tuple[float, float]]] = deque()  # Time and center of each palm found, oldest first

    def find_palms(self, frame: np.ndarray) -> tuple[Palm, ...]:
        """
        Find the palms in a BGR frame, leaving out any also found at its spot from STILL_PALM_SECONDS before.

        Args:
            frame (np.ndarray): Upright BGR frame.

        Returns:
            tuple[Palm, ...]: The detector's palms that moved.
        """
        palms = self._detector.find_palms(frame)
        reach_pixels = STILL_PALM_REACH * max(frame.shape[:2])
        with self._lock:
            # Forget palms older than the memory, then keep each palm with no palm at its spot long enough ago.
            now = self._clock()
            while self._seen and now - self._seen[0][0] > STILL_PALM_MEMORY_SECONDS:
                self._seen.popleft()
            earlier = [center for seen_at, center in self._seen if now - seen_at >= STILL_PALM_SECONDS]
            moving = tuple(palm for palm in palms
                           if all(math.dist(palm.center, center) > reach_pixels for center in earlier))
            self._seen.extend((now, palm.center) for palm in palms)

        return moving


def make_palm_anchors() -> np.ndarray:
    """
    Lay out the model's anchor centers as fractions of its input, row by row in each grid, as MediaPipe's palm model does.
    """
    anchors = []
    for stride, count in PALM_ANCHOR_LAYERS:
        cells = PALM_INPUT_PIXELS // stride
        for row in range(cells):
            for column in range(cells):
                anchors += [((column + 0.5) / cells, (row + 0.5) / cells)] * count
    return np.array(anchors, dtype=np.float32)


def letterbox_frame(frame: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """
    Shrink a BGR frame into the model's black square input, keeping its proportions.

    Args:
        frame (np.ndarray): BGR frame.

    Returns:
        tuple[np.ndarray, float, tuple[int, int]]: The RGB input in 0 to 1 with a batch axis, the scale from frame to input
            pixels, and the left and top padding in input pixels.
    """
    height, width = frame.shape[:2]
    scale = PALM_INPUT_PIXELS / max(height, width)
    resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    left, top = (PALM_INPUT_PIXELS - resized_width) // 2, (PALM_INPUT_PIXELS - resized_height) // 2
    square = cv2.copyMakeBorder(resized, top, PALM_INPUT_PIXELS - resized_height - top, left,
                                PALM_INPUT_PIXELS - resized_width - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0, scale, (left, top)


def decode_palms(box_deltas: np.ndarray, logits: np.ndarray, anchors: np.ndarray, scale: float, padding: tuple[int, int],
                 threshold: float = PALM_SCORE_THRESHOLD) -> tuple[Palm, ...]:
    """
    Turn the model's outputs into the palms that reach the threshold, in frame pixels.

    Args:
        box_deltas (np.ndarray): Per anchor, the box center's offset in input pixels, then its size and landmarks.
        logits (np.ndarray): Per anchor, the palm logit.
        anchors (np.ndarray): Anchor centers as fractions of the input.
        scale (float): Scale from frame to input pixels.
        padding (tuple[int, int]): Left and top padding in input pixels.
        threshold (float, optional): Lowest score kept. Defaults to PALM_SCORE_THRESHOLD.

    Returns:
        tuple[Palm, ...]: The palms, one per anchor that reached the threshold.
    """
    scores = 1 / (1 + np.exp(-logits.astype(np.float64)))
    kept = np.flatnonzero(scores >= threshold)
    centers = (box_deltas[kept, :2] + anchors[kept] * PALM_INPUT_PIXELS - padding) / scale
    return tuple(Palm(center=(float(x), float(y)), score=float(scores[index])) for (x, y), index in zip(centers, kept))


class PalmDetector(HandDetector):
    """
    MediaPipe's palm detector run on the CPU through OpenCV.
    """

    def __init__(self, models_dir: Path, threshold: float = PALM_SCORE_THRESHOLD) -> None:
        """
        Load the palm model from the models folder.

        Args:
            models_dir (Path): Folder the downloaded models are in.
            threshold (float, optional): Lowest score of a palm. Defaults to PALM_SCORE_THRESHOLD.

        Returns:
            None: No return value.
        """
        model_path = models_dir / PALM_MODEL.folder / PALM_MODEL_FILE
        if not model_path.is_file():
            raise SketchLoopError("The palm detector is not downloaded. Run scripts/download_models.py --models palm.")

        self._net = cv2.dnn.readNet(str(model_path))
        self._anchors = make_palm_anchors()
        self._threshold = threshold

    def find_palms(self, frame: np.ndarray) -> tuple[Palm, ...]:
        """
        Find the palms in a BGR frame.

        Args:
            frame (np.ndarray): Upright BGR frame.

        Returns:
            tuple[Palm, ...]: Palms that reach the threshold.
        """
        # The outputs are told apart by their width, since the boxes carry landmarks and the scores one logit each.
        model_input, scale, padding = letterbox_frame(frame)
        self._net.setInput(model_input)
        outputs = sorted(self._net.forward(self._net.getUnconnectedOutLayersNames()), key=lambda output: output.shape[-1])
        logits, box_deltas = outputs[0][0, :, 0], outputs[-1][0]
        return decode_palms(box_deltas, logits, self._anchors, scale, padding, self._threshold)


def is_on_sheet(point: tuple[float, float], geometry: SheetGeometry) -> bool:
    """
    Tell whether a point of the upright frame lies on the sheet, by its corners or else by its box.
    """
    if geometry.corners is not None:
        return cv2.pointPolygonTest(np.array(geometry.corners, dtype=np.float32), point, False) >= 0

    # A cornerless tilted sheet stores its crop in the tilt-straightened frame, so map the upright point into it.
    x, y = point
    if geometry.crop is not None and geometry.tilt_degrees != 0.0:
        matrix, _, _ = build_tilt_matrix(geometry.frame_width, geometry.frame_height, geometry.tilt_degrees)
        x = float(matrix[0, 0] * point[0] + matrix[0, 1] * point[1] + matrix[0, 2])
        y = float(matrix[1, 0] * point[0] + matrix[1, 1] * point[1] + matrix[1, 2])
    left, top, width, height = geometry.crop or (0, 0, geometry.frame_width, geometry.frame_height)
    return left <= x <= left + width and top <= y <= top + height


def find_hand_on_sheet(detector: HandDetector, frame: np.ndarray, rotation: int, focus_area: FocusArea | None,
                       geometry: SheetGeometry) -> bool:
    """
    Tell whether a palm lies on the sheet, in a camera frame turned and cut as its paper canvas was.

    Args:
        detector (HandDetector): Palm detector.
        frame (np.ndarray): BGR camera frame as received.
        rotation (int): Clockwise degrees that turn the frame upright.
        focus_area (FocusArea | None): Area of the turned frame the sheet was looked for in, or None for all of it.
        geometry (SheetGeometry): Sheet the frame's canvas was cut by.

    Returns:
        bool: Whether any palm's center lies on the sheet.
    """
    # Turn and cut the frame as the canvas was, so the palms share the sheet's coordinates.
    upright = rotate_image(frame, rotation)
    if focus_area is not None:
        _, box = crop_to_focus_area(upright[:, :, 0], focus_area)
        left, top, width, height = (int(box[key]) for key in ("x", "y", "width", "height"))
        upright = upright[top:top + height, left:left + width]
    return any(is_on_sheet(palm.center, geometry) for palm in detector.find_palms(upright))

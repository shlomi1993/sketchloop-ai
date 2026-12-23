"""
Frames from the page and the sheet they show: the frame record, its encoding, and the holder of the newest frame and sheet.
"""

import numpy as np
import threading
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sketchloop.candidates.runner import LiveFrame
from sketchloop.capture import CapturedSketch, InvalidSketchError, encode_frame, encode_frame_jpeg, load_sketch_file
from sketchloop.domain import ImageRef, Rotation, SketchLoopError, SketchSource
from sketchloop.preprocessing import FocusArea, PaperCanvas, SheetStabilizer, make_paper_canvas


NO_FRAME_MESSAGE: Final = "No sketch yet. Start the webcam or upload a PNG or JPEG, then try again."


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FrameInput:
    """
    A sketch as the page sent it, with where it came from, how far to turn it, and how old a webcam frame was.
    """
    sketch: Path | np.ndarray  # Webcam frame in OpenCV channel order, or the uploaded file
    source: SketchSource  # Where it came from
    rotation: int  # Degrees to turn it clockwise
    frame_age_seconds: float | None = None  # Age of a streamed webcam frame when it arrived, None for other sources


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReceivedFrame:
    """
    The newest frame the controller received, kept as a deferred piece's baseline.
    """
    frame: FrameInput  # The frame as the page sent it
    arrived_seconds: float  # time.monotonic() when the controller received it


def encode_browser_frame(frame: np.ndarray, jpeg_quality: int | None) -> tuple[ImageRef, bytes]:
    """
    Encode a camera frame as PNG, or as JPEG at the given quality.
    """
    return encode_frame(frame) if jpeg_quality is None else encode_frame_jpeg(frame, jpeg_quality)


def capture_browser_sketch(sketch: Path | np.ndarray, jpeg_quality: int | None = None) -> CapturedSketch:
    """
    Load an uploaded file, or encode a camera frame in OpenCV channel order, and time it as the capture stage.

    Args:
        sketch (Path | np.ndarray): Uploaded sketch file, or a webcam frame from the browser.
        jpeg_quality (int | None, optional): JPEG quality for a camera frame, or None for PNG. Defaults to None.

    Returns:
        CapturedSketch: The raw sketch, its bytes, and how long loading or encoding took.
    """
    started = time.perf_counter()
    is_frame = isinstance(sketch, np.ndarray)
    image, payload = encode_browser_frame(sketch, jpeg_quality) if is_frame else load_sketch_file(sketch)
    return CapturedSketch(image=image, payload=payload, capture_seconds=time.perf_counter() - started)


def name_sheet_source(sketch: Path | np.ndarray) -> str:
    """
    Name the sheet's source: the webcam for frames, or the file path for an upload.
    """
    # Webcam frames share one camera view, while each uploaded file is its own photo.
    return SketchSource.WEBCAM if isinstance(sketch, np.ndarray) else str(sketch)


class FrameHolder:
    """
    Holds what the page's frames share: the sheet held between them, the newest frame, and the latest frame's canvas.
    """

    def __init__(self) -> None:
        """
        Start with no held sheet, no newest frame, and no canvas.
        """
        self.stabilizer = SheetStabilizer()  # Holds the sheet every canvas is cut by while the setup stays still
        self._setup: tuple[str, int, tuple[int, int]] | None = None  # Source, rotation, and canvas size of the held sheet
        self._newest: ReceivedFrame | None = None  # Newest frame of the open drawing, a deferred piece's baseline
        self._canvas_lock = threading.Lock()  # One canvas is made at a time, so a frame's second reader waits and reuses it
        self._latest_canvas: tuple[Path | np.ndarray, tuple[object, ...], PaperCanvas] | None = None  # Frame, settings, canvas

    def forget_sheet(self) -> None:
        """
        Forget the held sheet, so the next canvas finds it anew.
        """
        self.stabilizer.reset()

    def follow_setup(self, sketch: Path | np.ndarray, rotation: int, canvas_size: tuple[int, int]) -> None:
        """
        Forget the held sheet when the source, rotation, or canvas size changes, since the sheet then moves in the frame.

        Args:
            sketch (Path | np.ndarray): Webcam frame or uploaded file.
            rotation (int): Degrees to turn the sketch clockwise.
            canvas_size (tuple[int, int]): Canvas width and height.
        """
        setup = (name_sheet_source(sketch), rotation, canvas_size)
        if setup != self._setup:
            self._setup = setup
            self.stabilizer.reset()

    def check(self, frame: FrameInput | None, canvas_size: tuple[int, int]) -> FrameInput:
        """
        Refuse a missing frame, a rotation preprocessing cannot apply, and a misplaced age, then follow the frame's setup.

        Args:
            frame (FrameInput | None): The sketch with its source, turn, and age, or None when the page has none.
            canvas_size (tuple[int, int]): Canvas width and height of the open drawing.

        Returns:
            FrameInput: The checked frame.
        """
        if frame is None:
            raise InvalidSketchError(NO_FRAME_MESSAGE)

        if frame.rotation not in list(Rotation):
            raise SketchLoopError(f"Rotation must be one of 0, 90, 180, or 270, got {frame.rotation}.")

        if frame.frame_age_seconds is not None and frame.source != SketchSource.WEBCAM:
            raise SketchLoopError(f"Only a streamed webcam frame has a frame age, got source {frame.source}. Pass no frame age.")

        self.follow_setup(frame.sketch, frame.rotation, canvas_size)
        return frame

    def remember(self, frame: FrameInput) -> None:
        """
        Keep the frame as the newest one, with the time it arrived.
        """
        self._newest = ReceivedFrame(frame=frame, arrived_seconds=time.monotonic())

    def forget_newest(self) -> None:
        """
        Forget the newest frame, as a new drawing starts without one.
        """
        self._newest = None

    @property
    def newest(self) -> FrameInput | None:
        """
        The newest frame as the page sent it, or None before any arrived in this drawing.
        """
        return None if self._newest is None else self._newest.frame

    def take_newest_with_input(self) -> tuple[FrameInput, LiveFrame] | None:
        """
        Snapshot the newest frame once and return both the raw FrameInput and its PNG-encoded LiveFrame.
        """
        newest = self._newest
        if newest is None:
            return None

        frame, age = newest.frame, newest.frame.frame_age_seconds
        age = age + time.monotonic() - newest.arrived_seconds if age is not None else None
        live = LiveFrame(captured=capture_browser_sketch(frame.sketch), source=frame.source, rotation=frame.rotation,
                         frame_age_seconds=age)
        return frame, live

    def take_newest(self) -> LiveFrame | None:
        """
        Encode the newest frame as PNG, as a lasso's frame is, aging a webcam frame by the time since it arrived.

        Returns:
            LiveFrame | None: The newest frame, or None before any arrived in this drawing.
        """
        snapshot = self.take_newest_with_input()
        return None if snapshot is None else snapshot[1]

    def make_canvas(self, sketch: Path | np.ndarray, rotation: int, canvas_size: tuple[int, int],
                    focus_area: FocusArea | None) -> PaperCanvas:
        """
        Make the frame's paper canvas once, so the preview and a lasso on the same frame share it and hold the sheet once.

        Args:
            sketch (Path | np.ndarray): Webcam frame or uploaded file.
            rotation (int): Degrees to turn the sketch clockwise.
            canvas_size (tuple[int, int]): Canvas width and height.
            focus_area (FocusArea | None): Area of the turned frame to look for the sheet in, or None for all of it.

        Returns:
            PaperCanvas: The frame's canvas, made now or earlier for the same frame and settings.
        """
        # A webcam frame is a new array each time, so the same array is the same frame, while an upload is named by its path.
        with self._canvas_lock:
            settings = (rotation, canvas_size, focus_area, self.stabilizer.resets)
            latest = self._latest_canvas
            same_frame = latest is not None and (latest[0] is sketch or isinstance(sketch, Path) and latest[0] == sketch)
            if latest is not None and same_frame and latest[1] == settings:
                return latest[2]

            # A BGR frame is read in memory, which gives the canvas its PNG would, and anything else goes through its bytes.
            if isinstance(sketch, np.ndarray):
                is_bgr_frame = sketch.dtype == np.uint8 and sketch.ndim == 3 and sketch.shape[2] == 3
                source = sketch if is_bgr_frame else encode_frame(sketch)[1]
            else:
                source = load_sketch_file(sketch)[1]
            canvas = make_paper_canvas(source, rotation, *canvas_size, stabilizer=self.stabilizer, focus_area=focus_area)
            self._latest_canvas = (sketch, settings, canvas)
            return canvas

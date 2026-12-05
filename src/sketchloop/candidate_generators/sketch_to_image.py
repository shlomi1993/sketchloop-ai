"""
Hidden candidates that are full SD images, made by the page's own image backend from the sketch and the prompts.
"""

import cv2
import hashlib
import numpy as np
import threading
import time

from typing import Final

from sketchloop.candidates import (MODEL_INPUT_FILE, OUTPUT_FILE, CandidateGenerationError, CandidateGenerator,
                                   CandidateRequest, GeneratedCandidate, decode_strokes, encode_png)
from sketchloop.domain import (BackendIdentity, ColorMode, EffectiveSettings, GenerationRequest, Guidance, ImageRef,
                               Unavailable)
from sketchloop.generation import Generator
from sketchloop.preprocessing import CROP_MARGIN_RATIO, TARGET_LONG_SIDE_PIXELS


PROMPT_TEMPLATE: Final = "sketch-image-v3"  # Name recorded with every candidate, bumped when the prompt or framing changes
LATENT_GRID: Final = 8  # Model input sides are multiples of this
MIN_MODEL_SIDE: Final = 64  # Shortest model input side, for a long thin drawing
INK_LEVEL: Final = 128  # Stroke pixels are darker than this
WARM_UP_STEPS: Final = 2  # Sampling steps of the start-up image, enough to set up every kernel the real images use


def find_sketch_crop(strokes: np.ndarray) -> tuple[int, int, int, int]:
    """
    Choose the canvas box to generate from as the Generate path did: the strokes' own box with a small margin.

    Args:
        strokes (np.ndarray): Strokes in grayscale, dark on white.

    Returns:
        tuple[int, int, int, int]: Left, top, width, and height of the box, the whole canvas when it has no strokes.
    """
    height, width = strokes.shape
    rows, columns = np.nonzero(strokes < INK_LEVEL)
    if rows.size == 0:
        return 0, 0, width, height

    # Grow the strokes' box by the margin on each side, within the canvas.
    margin_x = round((columns.max() - columns.min() + 1) * CROP_MARGIN_RATIO)
    margin_y = round((rows.max() - rows.min() + 1) * CROP_MARGIN_RATIO)
    left, top = max(int(columns.min()) - margin_x, 0), max(int(rows.min()) - margin_y, 0)
    right, bottom = min(int(columns.max()) + margin_x + 1, width), min(int(rows.max()) + margin_y + 1, height)
    return left, top, right - left, bottom - top


def size_model_input(crop_width: int, crop_height: int) -> tuple[int, int]:
    """
    Scale the crop so its longer side is the Generate path's 512 pixels, each side a multiple of the latent grid.
    """
    scale = TARGET_LONG_SIDE_PIXELS / max(crop_width, crop_height)
    return (max(MIN_MODEL_SIDE, round(crop_width * scale / LATENT_GRID) * LATENT_GRID),
            max(MIN_MODEL_SIDE, round(crop_height * scale / LATENT_GRID) * LATENT_GRID))


def build_image_prompt(initial_prompt: str, guidance_prompt: str) -> str:
    """
    Join the Initial prompt and the Guidance prompt, or use the Initial prompt alone when the guidance is empty.
    """
    # The Initial prompt names the object, and the Guidance adds the part the person asked for.
    return f"{initial_prompt.strip()}, {guidance_prompt.strip()}" if guidance_prompt.strip() else initial_prompt.strip()


class SketchToImageCandidateGenerator(CandidateGenerator):
    """
    Generate each hidden candidate as one image from the image backend, which keeps the sketch's layout through ControlNet.
    """

    def __init__(self, generator: Generator) -> None:
        """
        Wrap the page's image backend, generating one image at a time.
        """
        self._generator = generator
        self._lock = threading.Lock()  # One image at a time, since a reset can briefly leave two runners asking

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the image backend's identity with its adapter, models, and local revisions.
        """
        # The image backend names its adapter and models, with their local revisions.
        return self._generator._identify_backend()

    def describe(self) -> str:
        """
        Describe the hidden images with the image backend's own description.
        """
        return f"Hidden images from the page's image backend. {self._generator.describe()}"

    def start(self) -> None:
        """
        Load the image model at server start and make one short throwaway image, so the first hidden image waits for neither.
        """
        # A blank square at the model's full side, with few steps where the backend takes a step count.
        blank = np.full((TARGET_LONG_SIDE_PIXELS, TARGET_LONG_SIDE_PIXELS), 255, dtype=np.uint8)
        sketch_ref, payload = encode_png(blank, MODEL_INPUT_FILE)
        takes_steps = any(spec.name == "steps" for spec in self._generator.capabilities.controls)
        guidance = Guidance(prompt="a pencil sketch", controls={"steps": WARM_UP_STEPS} if takes_steps else {})
        with self._lock:
            self._generator.generate(GenerationRequest(sketch=sketch_ref, guidance=guidance, seed=0), payload)

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Generate one image from the zoomed strokes and the prompts, then place it over the sketch on a white canvas.

        Args:
            request (CandidateRequest): Strokes reference, prompts, and seed.
            strokes_payload (bytes): Encoded stroke image bytes matching the request.

        Returns:
            GeneratedCandidate: The image as a layout-preserving candidate with the backend's settings.
        """
        # Send the sketch's strokes and the prompts to the image backend as one Generate press would.
        # Zoom onto the strokes, as the Generate path's preprocessing cropped to the drawing, so the image follows the sketch.
        strokes = decode_strokes(request, strokes_payload)
        left, top, crop_width, crop_height = find_sketch_crop(strokes)
        zoomed = cv2.resize(strokes[top:top + crop_height, left:left + crop_width], size_model_input(crop_width, crop_height),
                            interpolation=cv2.INTER_CUBIC)
        input_ref, input_payload = encode_png(zoomed, MODEL_INPUT_FILE)
        prompt = build_image_prompt(request.prompt, request.guidance)
        generation_request = GenerationRequest(sketch=input_ref, guidance=Guidance(prompt=prompt), seed=request.seed)
        started = time.perf_counter()
        try:
            with self._lock:
                output = self._generator.generate(generation_request, input_payload)
        except Exception as error:
            raise CandidateGenerationError(f"The image backend failed: {error}") from error

        seconds = time.perf_counter() - started

        # Keep the one image, which must cover the canvas exactly so it lies over the sketch.
        candidate = output.result.candidates[0]
        image = cv2.imdecode(np.frombuffer(output.payloads[candidate.image.path], np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != zoomed.shape:
            raise CandidateGenerationError("The image backend returned an image of another size than its input. Retry.")

        # Shrink the image back onto the strokes' place on the canvas, white around it, so it lies over the sketch.
        rgb = np.full((*strokes.shape, 3), 255, dtype=np.uint8)
        shrunk = cv2.resize(image, (crop_width, crop_height), interpolation=cv2.INTER_AREA)
        rgb[top:top + crop_height, left:left + crop_width] = shrunk

        output_payload = cv2.imencode(".png", rgb)[1].tobytes()
        output_ref = ImageRef(path=OUTPUT_FILE, width=rgb.shape[1], height=rgb.shape[0], mode=ColorMode.RGB,
                              media_type="image/png", sha256=hashlib.sha256(output_payload).hexdigest())

        # Record the backend's own settings, plus the names every candidate record needs.
        controls = dict(output.result.effective.controls)
        controls |= {"instruction_template": PROMPT_TEMPLATE, "width": rgb.shape[1], "height": rgb.shape[0],
                     "preserves_layout": True, "crop_box": f"{left},{top},{crop_width},{crop_height}"}
        controls.setdefault("steps", controls.get("num_inference_steps", Unavailable(reason="not reported by the backend")))
        controls.setdefault("guidance", controls.get("guidance_scale", Unavailable(reason="not reported by the backend")))
        effective = EffectiveSettings(prompt=prompt, negative_prompt=output.result.effective.negative_prompt, controls=controls)
        return GeneratedCandidate(generator=output.result.backend, effective=effective, seed=request.seed, model_input=input_ref,
                                  output=output_ref, canvas_box=(0, 0, rgb.shape[1], rgb.shape[0]),
                                  timings_seconds={"generation": seconds},
                                  peak_memory_bytes=Unavailable(reason="the image backend does not report it"),
                                  payloads={MODEL_INPUT_FILE: input_payload, OUTPUT_FILE: output_payload}, preserves_layout=True)

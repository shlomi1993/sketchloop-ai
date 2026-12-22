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
from sketchloop.pausing import GenerationCancelled, count_held_seconds
from sketchloop.preprocessing import TARGET_LONG_SIDE_PIXELS


PROMPT_TEMPLATE: Final = "sketch-image-v6"  # Name recorded with every candidate, bumped when the prompt or framing changes
OBJECT_STYLE: Final = "a single complete object, product design rendering, isolated on a plain white background"
OBJECT_NEGATIVE_PROMPT: Final = ("shadow, cast shadow, reflection, water, sea, road, ground, room, interior, floor, wall, "
                                 "carpet, window, scenery, landscape, sky, background, people, multiple objects")

# Looser than the backend's defaults, so the model completes and adds parts beyond the strokes while keeping their place.
# A trial on a chair sketch kept the chair on the strokes at these values, and a scale of 0.6 moved and resized it.
# White surroundings keep the room, floor, and shadows out, which the prompt alone did not on any study object.
SKETCH_CONTROLS: Final = {"conditioning_scale": 0.7, "control_end": 0.8, "white_surroundings": True}

LATENT_GRID: Final = 8  # Model input sides are multiples of this
MIN_MODEL_SIDE: Final = 64  # Shortest model input side, for a long thin drawing
WARM_UP_STEPS: Final = 2  # Sampling steps of the start-up image, enough to set up every kernel the real images use


def size_model_input(width: int, height: int) -> tuple[int, int]:
    """
    Scale the paper so its longer side is the model's 512 pixels, each side a multiple of the latent grid.
    """
    scale = TARGET_LONG_SIDE_PIXELS / max(width, height)
    return (max(MIN_MODEL_SIDE, round(width * scale / LATENT_GRID) * LATENT_GRID),
            max(MIN_MODEL_SIDE, round(height * scale / LATENT_GRID) * LATENT_GRID))


def build_image_prompt(initial_prompt: str, guidance_prompt: str) -> str:
    """
    Join the Initial prompt and any Guidance prompt, then ask for the object alone, so the image improves the object
    rather than drawing a room or a landscape around it.
    """
    # The Initial prompt names the object, and the Guidance adds the part the person asked for.
    subject = f"{initial_prompt.strip()}, {guidance_prompt.strip()}" if guidance_prompt.strip() else initial_prompt.strip()
    return f"{subject}, {OBJECT_STYLE}"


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
        self._started = False  # Whether the start warm-up already ran since creation or close

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the image backend's identity with its adapter, models, and local revisions.
        """
        return self._generator.identity

    def describe(self) -> str:
        """
        Describe the hidden images with the image backend's own description.
        """
        return f"Hidden images from the page's image backend. {self._generator.describe()}"

    def start(self) -> None:
        """
        Load the image model at server start and make one short throwaway image, so the first hidden image waits for neither.
        """
        # Warm up once per start/close cycle so repeated start calls never run throwaway generations.
        with self._lock:
            if self._started:
                return

            blank = np.full((TARGET_LONG_SIDE_PIXELS, TARGET_LONG_SIDE_PIXELS), 255, dtype=np.uint8)
            sketch_ref, payload = encode_png(blank, MODEL_INPUT_FILE)
            takes_steps = any(spec.name == "steps" for spec in self._generator.capabilities.controls)
            guidance = Guidance(prompt="a pencil sketch", controls={"steps": WARM_UP_STEPS} if takes_steps else {})
            self._generator.generate(GenerationRequest(sketch=sketch_ref, guidance=guidance, seed=0), payload)
            self._started = True

    def close(self) -> None:
        """
        Release the image backend's model once it has finished loading or making an image.
        """
        with self._lock:
            self._started = False
            self._generator.close()

    def _build_guidance(self, prompt: str) -> Guidance:
        """
        Ask the backend for the object alone, with the negative prompt and looser sketch controls where it takes them.

        Args:
            prompt (str): Joined prompt for the image.

        Returns:
            Guidance: The prompt with the backend's supported negative prompt and controls.
        """
        capabilities = self._generator.capabilities
        names = {spec.name for spec in capabilities.controls}
        controls = {name: value for name, value in SKETCH_CONTROLS.items() if name in names}
        negative_prompt = OBJECT_NEGATIVE_PROMPT if capabilities.supports_negative_prompt else None
        return Guidance(prompt=prompt, negative_prompt=negative_prompt, controls=controls)

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Generate one image of the whole paper from the strokes and the prompts, so it continues beyond the drawing too.

        Args:
            request (CandidateRequest): Strokes reference, prompts, and seed.
            strokes_payload (bytes): Encoded stroke image bytes matching the request.

        Returns:
            GeneratedCandidate: The image as a layout-preserving candidate with the backend's settings.
        """
        # Send the whole paper's strokes at the model's size and the prompts to the image backend, so every image covers the
        # same paper and a lasso anywhere on it, beside the drawing too, has content.
        strokes = decode_strokes(request, strokes_payload)
        height, width = strokes.shape
        model_input = cv2.resize(strokes, size_model_input(width, height), interpolation=cv2.INTER_AREA)
        input_ref, input_payload = encode_png(model_input, MODEL_INPUT_FILE)
        prompt = build_image_prompt(request.prompt, request.guidance)
        generation_request = GenerationRequest(sketch=input_ref, guidance=self._build_guidance(prompt), seed=request.seed)
        # Time the generation without any pause it waited through, so a paused image records only its work.
        started, held_before = time.perf_counter(), count_held_seconds()
        try:
            with self._lock:
                output = self._generator.generate(generation_request, input_payload)
        except GenerationCancelled:
            raise
        except Exception as error:
            raise CandidateGenerationError(f"The image backend failed: {error}") from error

        seconds = time.perf_counter() - started - (count_held_seconds() - held_before)

        # Keep the one image, which must cover the canvas exactly so it lies over the sketch.
        candidate = output.result.candidates[0]
        image = cv2.imdecode(np.frombuffer(output.payloads[candidate.image.path], np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != model_input.shape:
            raise CandidateGenerationError("The image backend returned an image of another size than its input. Retry.")

        # Scale the image back to the paper's size, so it lies over the sketch.
        rgb = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

        output_payload = cv2.imencode(".png", rgb)[1].tobytes()
        output_ref = ImageRef(path=OUTPUT_FILE, width=rgb.shape[1], height=rgb.shape[0], mode=ColorMode.RGB,
                              media_type="image/png", sha256=hashlib.sha256(output_payload).hexdigest())

        # Record the backend's own settings, plus the names every candidate record needs.
        controls = dict(output.result.effective.controls)
        controls |= {"instruction_template": PROMPT_TEMPLATE, "width": rgb.shape[1], "height": rgb.shape[0],
                     "preserves_layout": True}
        controls.setdefault("steps", controls.get("num_inference_steps", Unavailable(reason="not reported by the backend")))
        controls.setdefault("guidance", controls.get("guidance_scale", Unavailable(reason="not reported by the backend")))
        effective = EffectiveSettings(prompt=prompt, negative_prompt=output.result.effective.negative_prompt, controls=controls)
        return GeneratedCandidate(generator=output.result.backend, effective=effective, seed=request.seed, model_input=input_ref,
                                  output=output_ref, canvas_box=(0, 0, rgb.shape[1], rgb.shape[0]),
                                  timings_seconds={"generation": seconds},
                                  peak_memory_bytes=Unavailable(reason="the image backend does not report it"),
                                  payloads={MODEL_INPUT_FILE: input_payload, OUTPUT_FILE: output_payload}, preserves_layout=True)

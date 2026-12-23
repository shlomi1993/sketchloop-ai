"""
Deterministic fake candidate generator, labeled as fake, that redraws the strokes at a known scale and shift for tests.
"""

import cv2
import numpy as np
import threading
import time

from typing import Final

from sketchloop.candidates import (MODEL_INPUT_FILE, OUTPUT_FILE, CandidateGenerationError, CandidateGenerator,
                                   CandidateRequest, GeneratedCandidate, decode_strokes, encode_png)
from sketchloop.domain import BackendIdentity, EffectiveSettings, ExecutionKind, Unavailable


ADAPTER_NAME: Final = "sketchloop.fake-candidates"  # Saved with every candidate, so never rename it
DARK_LEVEL: Final = 128  # Pixels darker than this count as strokes
MAX_SHIFT_PIXELS: Final = 40
RING_RADIUS_SHARE: Final = 0.1  # Ring radius as a share of the canvas's shorter side
SHAPE_THICKNESS_PIXELS: Final = 3
INSTRUCTION_TEMPLATE: Final = "continuation-v2"  # Name recorded with every candidate, bumped when the wording changes
NEUTRAL_SUBJECT: Final = "this partial sketch"
NEUTRAL_PART: Final = "one small plausible next part"  # What to add when the Guidance prompt is empty
INSTRUCTION_RULES: Final = "Keep existing lines and viewpoint. Black outlines on white. Add only a small continuation."
PAD_GRID_PIXELS: Final = 64  # The fake pads its output up to this, as some models need


def build_instruction(initial_prompt: str, guidance_prompt: str = "") -> str:
    """
    Build the instruction naming the Initial prompt as the subject and the Guidance prompt as the part to add.

    Args:
        initial_prompt (str): Initial prompt naming what is drawn, possibly empty.
        guidance_prompt (str, optional): Guidance prompt naming the part to add, possibly empty. Defaults to "".

    Returns:
        str: The instruction sent to the model.
    """
    # The trial's baseline instruction, naming the Initial prompt as the subject and the guidance as the part to add.
    subject = f"{NEUTRAL_SUBJECT} of {initial_prompt.strip()}" if initial_prompt.strip() else NEUTRAL_SUBJECT
    return f"Add {guidance_prompt.strip() or NEUTRAL_PART} to {subject}. {INSTRUCTION_RULES}"


def pad_to_grid(side: int) -> int:
    """
    Round a side length up to the next multiple of the padding grid.
    """
    return -(-side // PAD_GRID_PIXELS) * PAD_GRID_PIXELS


def describe_fake_transform(seed: int) -> tuple[float, int, int]:
    """
    Derive the fake's scale and shifts from the seed: a scale from 0.8 to 1.0 and shifts from -40 to 40 pixels.

    Args:
        seed (int): Request seed.

    Returns:
        tuple[float, int, int]: Scale, right shift, and down shift in pixels.
    """
    # Scale from 0.8 to 1.0 in steps of 0.05, and shifts from -40 to 40 px, all fixed by the seed.
    scale = round(0.8 + 0.05 * (seed % 5), 2)
    span = 2 * MAX_SHIFT_PIXELS + 1
    return scale, (seed * 37) % span - MAX_SHIFT_PIXELS, (seed * 53) % span - MAX_SHIFT_PIXELS


def draw_shapes(image: np.ndarray) -> None:
    """
    Draw a ring below the strokes' box and a line leaving its right side, or both at the centre of a blank image.

    Args:
        image (np.ndarray): Grayscale image to draw on in place.

    Returns:
        None: No return value.
    """
    # Draw a ring hanging below the strokes' box and a line leaving its right side, or both at the centre of a blank image.
    height, width = image.shape
    radius = max(4, round(min(width, height) * RING_RADIUS_SHARE))
    dark = (image < DARK_LEVEL).astype(np.uint8)
    left, top, box_width, box_height = cv2.boundingRect(dark) if cv2.countNonZero(dark) else (width // 2, height // 2, 0, 0)
    centre_x, bottom, middle_y = left + box_width // 2, top + box_height, top + box_height // 2
    cv2.circle(image, (centre_x, bottom + radius), radius, 0, SHAPE_THICKNESS_PIXELS)
    cv2.line(image, (left + box_width, middle_y), (left + box_width + 2 * radius, middle_y), 0, SHAPE_THICKNESS_PIXELS)


class FakeCandidateGenerator(CandidateGenerator):
    """
    Labeled fake candidate generator that redraws the strokes at a seed-fixed scale and shift with test shapes.
    """

    def __init__(self, *, delay_seconds: float = 0.0, fail_on_seeds: frozenset[int] = frozenset()) -> None:
        """
        Set an optional delay and the seeds to fail on, as tests ask.

        Args:
            delay_seconds (float, optional): Seconds each call waits, as a model takes time. Defaults to 0.0.
            fail_on_seeds (frozenset[int], optional): Seeds whose requests fail. Defaults to no seeds.

        Returns:
            None: No return value.
        """
        self._delay_seconds = delay_seconds
        self._fail_on_seeds = fail_on_seeds
        self._call_lock = threading.Lock()

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the fake adapter's identity, which has no model.
        """
        return BackendIdentity(adapter=ADAPTER_NAME, adapter_version="1", execution=ExecutionKind.FAKE,
                               model_id=Unavailable("fake candidate generator has no model"))

    def describe(self) -> str:
        """
        Say that the fake draws test shapes, not real AI suggestions.
        """
        return "Using the fake candidate generator, which draws test shapes, not real AI suggestions."

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Decode the request's strokes and draw one fake candidate, one call at a time.
        """
        strokes = decode_strokes(request, strokes_payload)
        with self._call_lock:
            return self._draw_candidate(request, strokes)

    def _draw_candidate(self, request: CandidateRequest, strokes: np.ndarray) -> GeneratedCandidate:
        """
        Pad the strokes to the grid and redraw them scaled and shifted by the seed, with the test shapes added.

        Args:
            request (CandidateRequest): Request with the seed and prompts.
            strokes (np.ndarray): Decoded strokes in grayscale.

        Returns:
            GeneratedCandidate: The fake candidate with its transform recorded as controls.
        """
        # Fail or wait first when a test asked for it, as a real model fails or takes time.
        started = time.perf_counter()
        if request.seed in self._fail_on_seeds:
            raise CandidateGenerationError(f"The fake candidate generator fails on seed {request.seed} by request.")

        time.sleep(self._delay_seconds)

        # Pad the strokes with white to the grid, then redraw them scaled and shifted with the test shapes added.
        height, width = strokes.shape
        padded_width, padded_height = pad_to_grid(width), pad_to_grid(height)
        model_input = cv2.copyMakeBorder(strokes, 0, padded_height - height, 0, padded_width - width, cv2.BORDER_CONSTANT,
                                         value=255)
        scale, shift_x, shift_y = describe_fake_transform(request.seed)
        matrix = np.array([[scale, 0, shift_x], [0, scale, shift_y]], dtype=np.float32)
        output = cv2.warpAffine(model_input, matrix, (padded_width, padded_height), flags=cv2.INTER_LINEAR, borderValue=255)
        draw_shapes(output)
        generation_seconds = time.perf_counter() - started

        # Record the transform as controls, so tests and readers know where the strokes went.
        input_ref, input_payload = encode_png(model_input, MODEL_INPUT_FILE)
        output_ref, output_payload = encode_png(output, OUTPUT_FILE)
        no_model = Unavailable("fake candidate generator runs no model")
        controls = {
            "instruction_template": INSTRUCTION_TEMPLATE,
            "steps": no_model,
            "guidance": no_model,
            "width": padded_width,
            "height": padded_height,
            "scale": scale,
            "shift_x": shift_x,
            "shift_y": shift_y,
        }
        instruction = build_instruction(request.prompt, request.guidance)
        effective = EffectiveSettings(prompt=instruction, negative_prompt=None, controls=controls)
        return GeneratedCandidate(generator=self.identity, effective=effective, seed=request.seed, model_input=input_ref,
                                  output=output_ref, canvas_box=(0, 0, width, height),
                                  timings_seconds={"generation": generation_seconds},
                                  peak_memory_bytes=Unavailable("fake candidate generator uses no model memory"),
                                  payloads={MODEL_INPUT_FILE: input_payload, OUTPUT_FILE: output_payload})

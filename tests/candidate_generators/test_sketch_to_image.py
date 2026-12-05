"""
Tests of the sketch-to-image candidate generator over the diffusers backend with a stand-in pipeline.
"""

import cv2
import numpy as np
import pytest

from typing import Any, Final

from sketchloop.backends.diffusers import DiffusersSketchGenerator, PipelineRunner
from sketchloop.candidate_generators.sketch_to_image import (PROMPT_TEMPLATE, SketchToImageCandidateGenerator,
                                                             build_image_prompt, find_sketch_crop, size_model_input)
from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate, encode_png


CANVAS_SIZE: Final = (512, 360)
CROP_BOX: Final = (90, 74, 220, 132)  # The rectangle's 200 x 120 box at (100, 80), grown by 5% on each side


def generate_from(runner: PipelineRunner, guidance: str = "two wheels") -> GeneratedCandidate:
    """
    Generate a candidate with seed 7 and the Initial prompt "a car" from a canvas with one rectangle, over the given pipeline.
    """
    strokes = np.full(CANVAS_SIZE[::-1], 255, dtype=np.uint8)
    cv2.rectangle(strokes, (100, 80), (299, 199), 0, 1)
    strokes_ref, payload = encode_png(strokes, "strokes.png")
    generator = SketchToImageCandidateGenerator(DiffusersSketchGenerator(mode="quality", device="cpu", runner=runner))
    return generator.generate(CandidateRequest(strokes=strokes_ref, prompt="a car", seed=7, guidance=guidance), payload)


def test_generator_zooms_onto_the_strokes_and_places_the_image_over_them(recording_runner: type[PipelineRunner]) -> None:
    """
    The backend gets the strokes' box zoomed to 512 px with both prompts, and the image lands back in that box on white.
    """
    runner = recording_runner()
    candidate = generate_from(runner)
    call = runner.calls[0]

    # The backend receives the zoomed box on the latent grid, both prompts joined, and the request's seed.
    sent = (call["prompt"], call["seed"], call["width"], call["height"])
    assert sent == ("a car, two wheels", 7, 512, 304), f"Unexpected backend call {sent}"
    model_input = cv2.imdecode(np.frombuffer(candidate.payloads["input.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    assert model_input.shape == (304, 512), f"The model input must be the zoomed box, got {model_input.shape}"

    # The gray image fills the strokes' box on the canvas, with white paper everywhere else.
    output = cv2.imdecode(np.frombuffer(candidate.payloads["output.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    left, top, width, height = CROP_BOX
    inside = output[top:top + height, left:left + width]
    outside = output.copy()
    outside[top:top + height, left:left + width] = 255
    assert output.shape == CANVAS_SIZE[::-1] and abs(int(inside.mean()) - 128) <= 1, "The image must fill the strokes' box"
    assert (outside == 255).all(), "The canvas outside the strokes' box must stay white"

    # The candidate keeps the sketch's layout and records its template, crop, and the backend's steps and guidance.
    controls = candidate.effective.controls
    recorded = (controls["instruction_template"], controls["crop_box"], controls["steps"], controls["guidance"])
    assert recorded == (PROMPT_TEMPLATE, "90,74,220,132", 20, 7.5), f"Unexpected recorded settings {recorded}"
    assert candidate.preserves_layout and candidate.canvas_box == (0, 0, *CANVAS_SIZE), f"Bad layout {candidate.canvas_box}"

    # A blank canvas is used whole, a thin drawing keeps the shortest model side, and an empty Guidance leaves the Initial prompt.
    blank = np.full(CANVAS_SIZE[::-1], 255, dtype=np.uint8)
    helpers = (find_sketch_crop(blank), size_model_input(1000, 10), build_image_prompt(" a car ", " "))
    assert helpers == ((0, 0, *CANVAS_SIZE), (512, 64), "a car"), f"Unexpected crop, size, or prompt {helpers}"


def test_generator_failures_name_the_cause(recording_runner: type[PipelineRunner]) -> None:
    """
    A backend error and an image of another size both fail the candidate with a typed error, never a stand-in image.
    """

    class FailingRunner(PipelineRunner):
        """
        Test-only pipeline stand-in that runs out of memory.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Raise as sampling does when memory runs out.
            """
            raise RuntimeError("synthetic out of memory")

    class SquareRunner(recording_runner):
        """
        Test-only pipeline stand-in that always returns a 64 px square, whatever size it is asked for.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Return a gray 64 x 64 image.
            """
            return super().__call__(seed, **pipeline_kwargs | {"width": 64, "height": 64})

    # The backend's message is kept behind the generator's own prefix.
    with pytest.raises(CandidateGenerationError, match=r"^The image backend failed: .*synthetic out of memory"):
        generate_from(FailingRunner())

    # An image of another size could not lie over the sketch.
    with pytest.raises(CandidateGenerationError, match="returned an image of another size"):
        generate_from(SquareRunner())


def test_start_makes_one_short_warm_up_image(recording_runner: type[PipelineRunner]) -> None:
    """
    Starting the generator makes one blank 512 px image with two steps, so the first hidden image waits for no setup.
    """
    runner = recording_runner()
    SketchToImageCandidateGenerator(DiffusersSketchGenerator(mode="quality", device="cpu", runner=runner)).start()
    warm_up = [(call["width"], call["height"], call["num_inference_steps"]) for call in runner.calls]
    assert warm_up == [(512, 512, 2)], f"Expected one 2-step 512 px image, got {warm_up}"

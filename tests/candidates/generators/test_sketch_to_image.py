"""
Tests of the sketch-to-image candidate generator over the diffusers backend with a stand-in pipeline.
"""

import cv2
import numpy as np
import pytest

from typing import Any, Final

from sketchloop.backends.diffusers import DiffusersSketchGenerator, GenerationMode, PipelineRunner, TorchDevice
from sketchloop.backends.fake import FakeGenerator
from sketchloop.backends.t2i_adapter import T2IAdapterSketchGenerator
from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate, encode_png
from sketchloop.candidates.generators.sketch_to_image import (OBJECT_NEGATIVE_PROMPT, OBJECT_STYLE, PROMPT_TEMPLATE,
                                                              SketchToImageCandidateGenerator, build_image_prompt,
                                                              size_model_input)
from sketchloop.pausing import GenerationCancelled
from tests.conftest import RecordingRunner


CANVAS_SIZE: Final = (640, 448)  # Larger than the model's 512 px, so the paper is scaled down and back up


def generate_from(runner: PipelineRunner, guidance: str = "two wheels") -> GeneratedCandidate:
    """
    Generate a candidate with seed 7 and the Initial prompt "a car" from a canvas with one rectangle, over the given pipeline.
    """
    strokes = np.full(CANVAS_SIZE[::-1], 255, dtype=np.uint8)
    cv2.rectangle(strokes, (100, 80), (299, 199), 0, 1)
    strokes_ref, payload = encode_png(strokes, "strokes.png")
    generator = SketchToImageCandidateGenerator(DiffusersSketchGenerator(mode=GenerationMode.QUALITY, device=TorchDevice.CPU,
                                                                         runner=runner))
    return generator.generate(CandidateRequest(strokes=strokes_ref, prompt="a car", seed=7, guidance=guidance), payload)


@pytest.mark.sanity
def test_generator_draws_the_whole_paper(recording_runner: type[RecordingRunner]) -> None:
    """
    The backend gets the whole paper scaled to 512 px with both prompts, and the image covers the whole paper.
    """
    runner = recording_runner()
    candidate = generate_from(runner)
    call = runner.calls[0]

    # The backend receives the whole paper on the latent grid, both prompts joined, and the request's seed.
    sent = (call["prompt"], call["seed"], call["width"], call["height"])
    assert sent == (f"a car, two wheels, {OBJECT_STYLE}", 7, 512, 360), f"Unexpected backend call {sent}"

    # It asks for the object alone, without a room or scenery, with the strokes guiding loosely and for most steps, and
    # starts the paper's corner white but not the drawing.
    looser = (call["negative_prompt"], call["controlnet_conditioning_scale"], call["control_guidance_end"])
    assert looser == (OBJECT_NEGATIVE_PROMPT, 0.7, 0.8), f"Unexpected object request {looser}"
    white_mask = call["white_mask"]
    assert (white_mask[-1, -1], white_mask[120, 160]) == (1, 0), "Only the paper around the drawing must start white"
    model_input = cv2.imdecode(np.frombuffer(candidate.payloads["input.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    assert model_input is not None, "Expected the model input PNG to decode"
    assert model_input.shape == (360, 512), f"The model input must be the scaled paper, got {model_input.shape}"

    # The gray image covers the whole paper at its own size, with no white paper left around the drawing.
    output = cv2.imdecode(np.frombuffer(candidate.payloads["output.png"], np.uint8), cv2.IMREAD_GRAYSCALE)
    assert output is not None, "Expected the output PNG to decode"
    assert output.shape == CANVAS_SIZE[::-1], f"The image must have the paper's size, got {output.shape}"
    assert abs(int(output.min()) - 128) <= 1 and abs(int(output.max()) - 128) <= 1, "The image must cover the whole paper"

    # The candidate keeps the sketch's layout and records its template and the backend's steps and guidance.
    controls = candidate.effective.controls
    recorded = (controls["instruction_template"], controls["steps"], controls["guidance"])
    assert recorded == (PROMPT_TEMPLATE, 20, 7.5), f"Unexpected recorded settings {recorded}"
    assert candidate.preserves_layout and candidate.canvas_box == (0, 0, *CANVAS_SIZE), f"Bad layout {candidate.canvas_box}"

    # Portrait paper keeps its orientation, a thin paper keeps the shortest model side, and an empty Guidance leaves the
    # Initial prompt.
    helpers = (size_model_input(360, 512), size_model_input(1000, 10), build_image_prompt(" a car ", " "))
    assert helpers == ((360, 512), (512, 64), f"a car, {OBJECT_STYLE}"), f"Unexpected size or prompt {helpers}"


@pytest.mark.sanity
def test_generator_failures_name_the_cause() -> None:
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

    class SquareRunner(RecordingRunner):
        """
        Test-only pipeline stand-in that always returns a 64 px square, whatever size it is asked for.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Return a gray 64 x 64 image.
            """
            return super().__call__(seed, **pipeline_kwargs | {"width": 64, "height": 64})

    class CancellingRunner(PipelineRunner):
        """
        Test-only pipeline stand-in that stops on cancellation.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Raise GenerationCancelled as an interrupted denoising step does.
            """
            raise GenerationCancelled("synthetic stop")

    # The backend's message is kept behind the generator's own prefix, while cancellation propagates unwrapped.
    with pytest.raises(CandidateGenerationError, match=r"^The image backend failed: .*synthetic out of memory"):
        generate_from(FailingRunner())
    with pytest.raises(GenerationCancelled, match="synthetic stop"):
        generate_from(CancellingRunner())

    # An image of another size could not lie over the sketch.
    with pytest.raises(CandidateGenerationError, match="returned an image of another size"):
        generate_from(SquareRunner())


@pytest.mark.sanity
def test_generator_identity_is_public_without_loading_weights(recording_runner: type[RecordingRunner]) -> None:
    """
    Fake, Diffusers, and T2I-Adapter generators expose public identity before loading weights, matching output provenance.
    """
    # The fake backend's wrapper reports the backend's own identity.
    fake = FakeGenerator()
    assert SketchToImageCandidateGenerator(fake).identity == fake.identity, "The wrapper must report the fake's identity"

    # Reading a real backend's identity runs no pipeline, and the candidate it makes records that same identity.
    strokes = np.full(CANVAS_SIZE[::-1], 255, dtype=np.uint8)
    cv2.rectangle(strokes, (100, 80), (299, 199), 0, 1)
    strokes_ref, payload = encode_png(strokes, "strokes.png")
    for backend_class in (DiffusersSketchGenerator, T2IAdapterSketchGenerator):
        runner = recording_runner()
        wrapped = SketchToImageCandidateGenerator(backend_class(mode=GenerationMode.QUALITY, device=TorchDevice.CPU,
                                                                runner=runner))
        identity = wrapped.identity
        assert identity.adapter and runner.calls == [], f"Reading {backend_class.__name__}'s identity must not generate"
        result = wrapped.generate(CandidateRequest(strokes=strokes_ref, prompt="a car", seed=7, guidance=""), payload)
        assert result.generator == identity, f"{backend_class.__name__} recorded {result.generator}, not {identity}"


@pytest.mark.sanity
def test_start_makes_one_short_warm_up_image(recording_runner: type[RecordingRunner]) -> None:
    """
    Starting the generator makes one blank 512 px image with two steps once per start/close cycle.
    """
    runner = recording_runner()
    generator = SketchToImageCandidateGenerator(DiffusersSketchGenerator(mode=GenerationMode.QUALITY, device=TorchDevice.CPU,
                                                                         runner=runner))
    generator.start()
    generator.start()
    warm_up = [(call["width"], call["height"], call["num_inference_steps"]) for call in runner.calls]
    assert warm_up == [(512, 512, 2)], f"Expected one 2-step 512 px image across repeated starts, got {warm_up}"

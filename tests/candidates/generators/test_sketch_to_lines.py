"""
Tests of the sketch-to-lines candidate generator with a stand-in pipeline, and of revealing its candidates in place.
"""

import cv2
import numpy as np
import pytest

from pathlib import Path
from typing import Any, Final

from sketchloop.backends.diffusers import PipelineRunner, TorchDevice, TorchPrecision
from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate
from sketchloop.candidates.generators.sketch_to_lines import NEGATIVE_PROMPT, SketchToLinesCandidateGenerator
from sketchloop.candidates.pool import JobKind, PooledCandidate
from sketchloop.candidates.reveal import RevealParams, decode_candidate, fill_lasso
from sketchloop.capture import CapturedSketch
from sketchloop.domain import SketchSource
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import MemoryStore, RevealRequest
from sketchloop.pausing import GenerationCancelled
from sketchloop.preprocessing import PreprocessedSketch, decode_grayscale, extract_canvas_strokes, make_paper_canvas


CANVAS_SIZE: Final = (512, 360)
LOWER_LASSO: Final = ((170, 225), (330, 225), (330, 340), (170, 340))  # Below the sheet's rectangle, where the stub adds a ring
RING_RADIUS_PIXELS: Final = 25


class RingDrawingRunner(PipelineRunner):
    """
    Test-only stand-in for the SD pipeline that draws only a ring hanging below the strokes it is given, not the strokes.
    """

    def __init__(self, output_size: tuple[int, int] | None = None) -> None:
        """
        Start with no calls and an optional output size that differs from the input's.
        """
        self.calls: list[tuple[int, dict[str, Any]]] = []
        self._output_size = output_size  # Width and height to return instead of the input's, to test the size check

    def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
        """
        Record the call and return a white page with the ring, as RGB values in [0, 1].
        """
        self.calls.append((seed, pipeline_kwargs))
        strokes = (pipeline_kwargs["image"][0, :, :, 0] * 255).round().astype(np.uint8)
        left, top, width, height = cv2.boundingRect((strokes < 128).astype(np.uint8))
        page = np.full_like(strokes, 255)
        cv2.circle(page, (left + width // 2, top + height + RING_RADIUS_PIXELS), RING_RADIUS_PIXELS, 0, 3)
        if self._output_size is not None:
            page = cv2.resize(page, self._output_size)
        return np.repeat(page[:, :, None], 3, axis=2).astype(np.float32) / 255


def make_generator(runner: PipelineRunner) -> SketchToLinesCandidateGenerator:
    """
    Build the generator on the CPU with the stand-in pipeline and a tokenizer that counts words.
    """
    return SketchToLinesCandidateGenerator(Path("models"), device=TorchDevice.CPU, precision=TorchPrecision.FLOAT32,
                                           runner=runner, count_tokens=lambda text: len(text.split()) + 2)


def generate_from(captured: CapturedSketch, generator: SketchToLinesCandidateGenerator,
                  guidance: str = "two round wheels") -> tuple[GeneratedCandidate, PreprocessedSketch]:
    """
    Generate a candidate from the capture's paper strokes with seed 7 and the Initial prompt "a car".
    """
    strokes = extract_canvas_strokes(make_paper_canvas(captured.payload, 0, *CANVAS_SIZE).payload)
    request = CandidateRequest(strokes=strokes.image, prompt="a car", seed=7, guidance=guidance)
    return generator.generate(request, strokes.payload), strokes


@pytest.mark.sanity
def test_generator_draws_over_the_strokes_and_records_its_settings(sheet_capture: CapturedSketch) -> None:
    """
    The candidate starts from the strokes at the canvas size, keeps their layout, and records its prompt, seed, and settings.
    """
    runner = RingDrawingRunner()
    candidate, strokes = generate_from(sheet_capture, make_generator(runner))
    seed, pipeline_kwargs = runner.calls[0]

    # The pipeline starts from the strokes themselves, with the scribble control their inverse, at the canvas size.
    expected_image = strokes.payload == candidate.payloads["input.png"]
    assert seed == 7 and expected_image, f"Expected seed 7 and the strokes as input, got seed {seed}"
    assert (pipeline_kwargs["width"], pipeline_kwargs["height"]) == CANVAS_SIZE, f"Bad size {pipeline_kwargs['width']}"
    assert np.allclose(pipeline_kwargs["control_image"], 1 - pipeline_kwargs["image"]), "Control must invert the strokes"

    # The output lies over the canvas at the origin and declares that it keeps the strokes' layout.
    size = (candidate.output.width, candidate.output.height)
    assert size == CANVAS_SIZE and candidate.canvas_box == (0, 0, *CANVAS_SIZE), f"Got {size} and {candidate.canvas_box}"
    assert candidate.preserves_layout and candidate.effective.controls["preserves_layout"], "Expected layout kept"

    # The exact prompt names the Initial prompt and the Guidance, and every setting is recorded.
    prompt = candidate.effective.prompt
    assert isinstance(prompt, str), f"The prompt must be recorded, got {prompt}"
    assert prompt.startswith("a simple black line drawing of a car, with two round wheels, "), f"Unexpected prompt {prompt!r}"
    assert candidate.effective.negative_prompt == NEGATIVE_PROMPT, f"Got {candidate.effective.negative_prompt!r}"
    controls = candidate.effective.controls
    recorded = (controls["steps"], controls["executed_steps"], controls["prompt_tokens"], controls["prompt_parts"])
    assert recorded == (5, 4, len(prompt.split()) + 2, 1), f"Unexpected recorded settings {recorded}"


@pytest.mark.sanity
def test_generator_failures_name_the_cause(sheet_capture: CapturedSketch) -> None:
    """
    A pipeline error and an output of another size both fail the request with a typed error, never a stand-in image.
    """

    class FailingRunner(PipelineRunner):
        """
        Test-only stand-in for a pipeline that runs out of memory.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Raise as the MPS backend does when memory runs out.
            """
            raise RuntimeError("MPS backend out of memory.\nDetails")

    class CancellingRunner(PipelineRunner):
        """
        Test-only stand-in for a cancelled pipeline step.
        """

        def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
            """
            Raise GenerationCancelled as a stopped step does.
            """
            raise GenerationCancelled("synthetic stop")

    # The library's first line is kept with a recovery action, while cancellation propagates unwrapped.
    with pytest.raises(CandidateGenerationError, match=r"failed: MPS backend out of memory\. Free memory and retry\.$"):
        generate_from(sheet_capture, make_generator(FailingRunner()))
    with pytest.raises(GenerationCancelled, match="synthetic stop"):
        generate_from(sheet_capture, make_generator(CancellingRunner()))

    # An output of another size would not lie over the canvas.
    with pytest.raises(CandidateGenerationError, match="not the requested 512x360"):
        generate_from(sheet_capture, make_generator(RingDrawingRunner(output_size=(256, 256))))


@pytest.mark.sanity
def test_layout_preserving_candidate_is_revealed_in_place(sheet_capture: CapturedSketch) -> None:
    """
    A candidate that keeps the sketch's layout is revealed at scale 1 and no shift over the whole lasso, its own pixels included.
    """
    params = RevealParams()
    candidate, _ = generate_from(sheet_capture, make_generator(RingDrawingRunner()))
    pooled = PooledCandidate(id="ring", job=JobKind.BATCH, prompt_version=1, prompt="two round wheels", seed=candidate.seed,
                             source_seconds=0.0, after_capture=None, generated_seconds=0.1, result=candidate,
                             candidate_gray=decode_candidate(candidate), fit=None)
    store = MemoryStore()
    drawing = GuidedDrawing(store, "session", 1, make_generator(RingDrawingRunner()), canvas_width=CANVAS_SIZE[0],
                            canvas_height=CANVAS_SIZE[1], save_interval_seconds=2.0, initial_prompt="a car")
    capture, canvas = drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(LOWER_LASSO, capture.number).number
    reveal = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                            candidates=[pooled])

    # The candidate stays where it was drawn, although its lines cover the strokes too poorly for a searched fit to count.
    assert reveal is not None, "The ring below the rectangle must be revealed"
    fit = reveal.fit
    assert (fit.scale, fit.shift_x, fit.shift_y) == (1.0, 0.0, 0.0), f"Expected the identity fit, got {fit}"
    assert fit.cost_pixels > params.max_alignment_cost_pixels, f"The ring alone cannot cover the strokes, got {fit}"

    # The candidate is drawn over the sketch, so the piece is the lasso's area where the camera sees the paper, which here
    # leaves out only a thin band near the paper's lower edge.
    revealed = decode_grayscale(store.drawing_files[("session", 1, reveal.mask.path)]) > 0
    inside = fill_lasso(LOWER_LASSO, *CANVAS_SIZE) > 0
    covered = revealed.sum() / inside.sum()
    assert not (revealed & ~inside).any() and covered > 0.98, f"The piece must fill the lasso, got {covered:.3f} of it"
    assert reveal.pixel_count == int(revealed.sum()) and reveal.attached_share == 1.0, f"Unexpected reveal {reveal}"

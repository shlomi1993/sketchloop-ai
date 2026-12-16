"""
Tests of the diffusers backend with an injected pipeline, plus one opt-in real-model test.
"""

import contextlib
import cv2
import numpy as np
import pytest
import weakref

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from repository_paths import EXAMPLE_SKETCH, MODELS_DIR
from sketchloop.backends.diffusers import (DiffusersRunner, DiffusersSketchGenerator, GenerationBackendError, PipelineRunner,
                                           TorchDevice, describe_torch_runtime, split_prompt)
from sketchloop.candidate_generators.sketch_to_image import SketchToImageCandidateGenerator
from sketchloop.domain import GenerationRequest, Guidance, ImageRef
from sketchloop.preprocessing import preprocess_sketch


def test_diffusers_maps_request(recording_runner: type[PipelineRunner], small_sketch: tuple[ImageRef, bytes]) -> None:
    """
    A request maps to pipeline arguments with an inverted 512 px scribble, seed + index seeds, and recorded settings.
    """
    runner = recording_runner()
    generator = DiffusersSketchGenerator(mode="quality", device="cpu", runner=runner)
    sketch, payload = small_sketch
    guidance = Guidance(prompt="chair", negative_prompt="blurry", controls={"steps": 10})
    output = generator.generate(GenerationRequest(sketch=sketch, guidance=guidance, n_candidates=2, seed=7), payload)

    # The pipeline gets the guidance, mode defaults, requested controls, and one seed per candidate.
    first_call = {name: value for name, value in runner.calls[0].items() if name != "image"}
    expected = {"seed": 7, "prompt": "chair", "negative_prompt": "blurry", "width": 512, "height": 384,
                "num_inference_steps": 10, "guidance_scale": 7.5, "controlnet_conditioning_scale": 1.0,
                "control_guidance_end": 1.0}
    assert first_call == expected, f"Unexpected pipeline arguments {first_call}"
    assert [call["seed"] for call in runner.calls] == [7, 8], "Each candidate must use seed + index"

    # The black square becomes white on a black background, as the scribble model expects.
    conditioning = runner.calls[0]["image"]
    inverted = conditioning[0, 120, 120].tolist() == [1, 1, 1] and conditioning[0, 300, 400].tolist() == [0, 0, 0]
    assert conditioning.shape == (1, 384, 512, 3) and inverted, "Conditioning must be white strokes on black at 512 px"

    # The result records a real in-process backend and the settings it actually used.
    result = output.result
    effective = result.effective.controls
    recorded = {name: effective[name] for name in ("mode", "device", "dtype", "scheduler", "resolution", "seeds")}
    expected_settings = {"mode": "quality", "device": "cpu", "dtype": "float32", "scheduler": "UniPCMultistepScheduler",
                         "resolution": "512x384", "seeds": "7 8"}
    assert recorded == expected_settings, f"Unexpected effective settings {recorded}"
    assert result.backend.execution == "in_process" and "scribble" in str(result.backend.model_id), "Backend not identified"
    assert [candidate.image.mode for candidate in result.candidates] == ["RGB", "RGB"], "Candidates must be RGB images"

    # The description names the device, mode, precision, and default step count, so the person expects the run time.
    description = generator.describe()
    assert description.startswith("Using the diffusers backend with "), f"The description must name diffusers, got {description}"
    assert "on CPU in quality mode and float32, running 20 steps" in description, f"Unexpected description {description}"

    # The runtime facts name the torch thread count and attention slicing on every device, which slices only on MPS, and the
    # GPU on CUDA only.
    torch_stub = SimpleNamespace(get_num_threads=lambda: 6, cuda=SimpleNamespace(get_device_name=lambda index: "Synthetic GPU"))
    mps = describe_torch_runtime(torch_stub, TorchDevice.MPS)
    assert mps == {"torch_threads": 6, "attention_slicing": True}, f"MPS must record threads and slicing, got {mps}"
    cuda = describe_torch_runtime(torch_stub, TorchDevice.CUDA)
    expected_cuda = {"torch_threads": 6, "attention_slicing": False, "accelerator": "Synthetic GPU"}
    assert cuda == expected_cuda, f"CUDA must add the accelerator without slicing, got {cuda}"


def test_diffusers_precision(recording_runner: type[PipelineRunner], small_sketch: tuple[ImageRef, bytes]) -> None:
    """
    float16 is the default on a GPU, and the precision is recorded as the effective dtype and named in the description.
    """
    expected = "float16"
    generator = DiffusersSketchGenerator(mode="quality", device="mps", runner=recording_runner())
    sketch, payload = small_sketch
    output = generator.generate(GenerationRequest(sketch=sketch, guidance=Guidance(prompt="chair"), seed=1), payload)

    # The record and the description both name the precision the models ran in.
    dtype = output.result.effective.controls["dtype"]
    assert dtype == expected, f"Expected dtype {expected}, got {dtype}"
    assert f"and {expected}," in generator.describe(), f"The description must name {expected}"


def test_diffusers_refuses_float16_on_cpu_and_names_missing_weights(tmp_path: Path, small_sketch: tuple[ImageRef, bytes]) -> None:
    """
    float16 on the CPU is refused before any model loads, and a missing model folder fails with one helpful line.
    """
    with pytest.raises(GenerationBackendError, match="float16 needs a GPU"):
        DiffusersSketchGenerator(mode="fast", device="cpu", precision="float16")

    # Generating without the model folder fails with a backend error.
    generator = DiffusersSketchGenerator(tmp_path, mode="fast", device="cpu")
    sketch, payload = small_sketch
    with pytest.raises(GenerationBackendError) as raised:
        generator.generate(GenerationRequest(sketch=sketch, guidance=Guidance(prompt="chair")), payload)

    # The error names the missing folder and the download script on one line.
    message = str(raised.value)
    assert "stable-diffusion-v1-5" in message and "download_models.py" in message, f"Unhelpful error {message!r}"
    assert "\n" not in message, "The error must be a single line"


class FailingRunner(PipelineRunner):
    """
    Test-only pipeline stand-in that fails every call, like sampling that runs out of memory.
    """

    def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
        """
        Raise as a failed sampling step would.
        """
        raise RuntimeError("synthetic sampling failure")


@pytest.mark.usefixtures("counting_clock")
def test_diffusers_reports_model_load(monkeypatch: pytest.MonkeyPatch, recording_runner: type[PipelineRunner],
                                     small_sketch: tuple[ImageRef, bytes]) -> None:
    """
    An injected runner loads nothing, a lazy load is timed in the first call only, and a later failure keeps the load time.
    """
    sketch, payload = small_sketch
    request = GenerationRequest(sketch=sketch, guidance=Guidance(prompt="chair"), seed=1)
    injected = DiffusersSketchGenerator(mode="quality", device="cpu", runner=recording_runner()).generate(request, payload)

    # Patch the load to return a stub, which the counting clock times as one 7 s step.
    lazy = DiffusersSketchGenerator(mode="quality", device="cpu")
    monkeypatch.setattr(lazy, "_load_runner", recording_runner)
    first, second = lazy.generate(request, payload), lazy.generate(request, payload)

    # Only the call that loaded reports the load, and an injected runner never does.
    loads = (injected.load_seconds, first.load_seconds, second.load_seconds)
    assert loads == (None, 7.0, None), f"Expected loads None, 7.0, None, got {loads}"

    # When the lazy load succeeds but sampling fails, the error notes how long the load took.
    failing = DiffusersSketchGenerator(mode="quality", device="cpu")
    monkeypatch.setattr(failing, "_load_runner", FailingRunner)
    with pytest.raises(GenerationBackendError) as raised:
        failing.generate(request, payload)
    notes = getattr(raised.value, "__notes__", [])
    assert notes == ["Model load took 7.00 s before generation failed."], f"Expected the load time note, got {notes}"


START, END, PAD = 900, 901, 902  # Special tokens of the stand-in tokenizer


class WordTokenizer:
    """
    Test-only tokenizer that reads a word such as "3,4" as the tokens 3 and 4.
    """
    bos_token_id, eos_token_id, pad_token_id = START, END, PAD

    def __call__(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
        """
        Return the numbers in the text as its tokens.
        """
        return SimpleNamespace(input_ids=[int(number) for word in text.split() for number in word.split(",")])


class WordEncoder:
    """
    Test-only text encoder that returns each token as its own embedding of size one.
    """
    device = "cpu"

    def __call__(self, rows: np.ndarray) -> tuple[np.ndarray]:
        """
        Return the rows of tokens, refusing any length but the 77 CLIP takes.
        """
        assert rows.shape[1] == 77, f"CLIP takes 77 tokens, got {rows.shape[1]}"
        return (rows[:, :, None],)


class WordPipeline:
    """
    Test-only stand-in for a loaded pipeline, whose tokens are the numbers in the prompt and whose embeddings are the tokens.
    """

    def __init__(self) -> None:
        """
        Start with no recorded calls.
        """
        self.calls: list[dict[str, Any]] = []
        self.text_encoder = WordEncoder()
        self.tokenizer = WordTokenizer()

    def __call__(self, **pipeline_kwargs: Any) -> SimpleNamespace:
        """
        Record the arguments and return one blank image.
        """
        self.calls.append(pipeline_kwargs)
        return SimpleNamespace(images=[np.ones((8, 8, 3))])


def test_runner_reads_long_prompts_whole() -> None:
    """
    A prompt that fits goes to the pipeline as text, and a longer one as the embeddings of all its parts.
    """
    pipeline = WordPipeline()
    generator = SimpleNamespace(manual_seed=lambda seed: seed)
    torch_stub = SimpleNamespace(Generator=lambda device: generator, no_grad=contextlib.nullcontext,
                                 tensor=lambda rows, device: np.array(rows))
    runner = DiffusersRunner(pipeline, torch_stub)

    # The longest prompt the encoder takes stays text, so its image is the one made before.
    fitting = " ".join(str(number) for number in range(1, 76))
    runner(7, prompt=fitting, negative_prompt="5", width=8)
    call = pipeline.calls[0]
    assert (call["prompt"], call["negative_prompt"]) == (fitting, "5"), f"Expected the prompts as text, got {call}"
    assert "prompt_embeds" not in call and runner.count_prompt_parts(fitting) == 1, "A prompt that fits must stay one part"

    # One more word starts a second part, and the shorter negative prompt gets an empty part to match.
    runner(7, prompt=f"{fitting} 76", negative_prompt="5", width=8)
    call = pipeline.calls[1]
    tokens = call["prompt_embeds"][0, :, 0].tolist()
    assert tokens == [START, *range(1, 76), END, START, 76, END, *[PAD] * 74], f"Expected every word, got {tokens}"
    negative_tokens = call["negative_prompt_embeds"][0, :, 0].tolist()
    assert negative_tokens == [START, 5, END, *[PAD] * 74, START, END, *[PAD] * 75], f"Unequal length, got {negative_tokens}"
    assert "prompt" not in call and "negative_prompt" not in call and call["width"] == 8, "Text must give way to embeddings"

    # A part ends between words, and only a word longer than a whole part is cut.
    sizes = [len(part) for part in split_prompt(pipeline.tokenizer, f"{'1,' * 69}1 {'2,' * 9}2 {'3,' * 79}3")]
    assert sizes == [70, 10, 75, 5], f"Expected breaks between words, got parts of {sizes}"


def test_closing_releases_the_models(recording_runner: type[PipelineRunner]) -> None:
    """
    Closing a hidden image generator lets go of its backend's pipeline, so the next settings have the memory.
    """
    runner = recording_runner()
    pipeline = weakref.ref(runner)
    generator = SketchToImageCandidateGenerator(DiffusersSketchGenerator(mode="quality", device="cpu", runner=runner))
    del runner
    assert pipeline() is not None, "The generator must keep its pipeline while it is open"
    generator.close()
    assert pipeline() is None, "Closing must release the pipeline"


@pytest.mark.model
def test_diffusers_real_model() -> None:
    """
    The real model turns the example photo into one RGB candidate in fast mode.
    """
    processed = preprocess_sketch(EXAMPLE_SKETCH.read_bytes())
    generator = DiffusersSketchGenerator(MODELS_DIR, mode="fast")
    request = GenerationRequest(sketch=processed.image, guidance=Guidance(prompt="modern chair"), seed=0)
    output = generator.generate(request, processed.payload)

    # The real backend is labeled real and gives a decodable, non-uniform candidate.
    candidate = output.result.candidates[0]
    pixels = cv2.imdecode(np.frombuffer(output.payloads[candidate.image.path], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert not output.result.backend.is_fake, "The real backend must not be labeled fake"
    assert pixels is not None and pixels.std() > 1, "The candidate must decode to a non-uniform image"

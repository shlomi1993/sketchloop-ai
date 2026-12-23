"""
Sketch-to-lines candidate generator: SD 1.5 line drawings by ControlNet over the sketch's own layout, in this process.
"""

import cv2
import hashlib
import numpy as np
import threading
import time

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from sketchloop.backends.diffusers import (BASE_MODEL, CONTROLNET_MODEL, LATENT_SIDE_MULTIPLE, MISSING_LIBRARY_MESSAGE,
                                           MODEL_SOURCES, DiffusersRunner, GenerationBackendError, PipelineRunner,
                                           TorchDevice, TorchPrecision, describe_torch_runtime, encode_rgb_png,
                                           fuse_lcm_lora, local_revision, pick_default_precision, require_model_folders,
                                           select_device, slice_attention_on_apple_gpu)
from sketchloop.candidates import (MODEL_INPUT_FILE, OUTPUT_FILE, CandidateGenerationError, CandidateGenerator,
                                   CandidateRequest, GeneratedCandidate, decode_strokes, encode_png)
from sketchloop.domain import (BackendIdentity, ColorMode, ControlValue, EffectiveSettings, ExecutionKind, ImageRef,
                               Unavailable, first_line)
from sketchloop.pausing import GenerationCancelled, count_held_seconds


ADAPTER_NAME: Final = "sketchloop.controlnet-candidates"  # Saved with every candidate, so never rename it
ADAPTER_VERSION: Final = "1"
PROMPT_TEMPLATE: Final = "sd-line-drawing-v1"  # Name recorded with every candidate, bumped when the wording changes
PROMPT_STYLE: Final = "clean thin black outlines on white paper, coloring book page, minimal"
NEGATIVE_PROMPT: Final = "shading, color, gray, texture, photo, shadow, hatching"
SCHEDULER: Final = "LCMScheduler"
MODEL_LABEL: Final = "Stable Diffusion 1.5, ControlNet scribble, and LCM-LoRA"

# Research defaults of the earlier stroke suggester, where strength 0.85 keeps the strokes and guidance above 1 applies the
# negative prompt.
STRENGTH: Final = 0.85
GUIDANCE_SCALE: Final = 1.5
CONDITIONING_SCALE: Final = 0.8

TokenCounter = Callable[[str], int]  # Counts the tokens a text takes in the pipeline's tokenizer, start and end included


def build_line_drawing_prompt(initial_prompt: str, guidance_prompt: str = "") -> str:
    """
    Build the line-drawing prompt naming the Initial prompt as the subject and the Guidance prompt as what it has.

    Args:
        initial_prompt (str): Initial prompt naming what is drawn, possibly empty.
        guidance_prompt (str, optional): Guidance prompt naming the part to add, possibly empty. Defaults to "".

    Returns:
        str: The prompt in the line-drawing style SD 1.5 follows.
    """
    # Name the Initial prompt as the subject and the Guidance as what it has, in the line-drawing style SD 1.5 follows.
    subject = f" of {initial_prompt.strip()}" if initial_prompt.strip() else ""
    part = f", with {guidance_prompt.strip()}" if guidance_prompt.strip() else ""
    return f"a simple black line drawing{subject}{part}, {PROMPT_STYLE}"


def count_executed_steps(steps: int, strength: float) -> int:
    """
    Return the steps image-to-image runs after skipping the first ones by strength.
    """
    # Image-to-image skips the first steps by strength, as diffusers' get_timesteps does.
    return min(int(steps * strength), steps)


def make_image_batch(gray: np.ndarray) -> np.ndarray:
    """
    Turn a grayscale image into a batch of one RGB image with values from 0 to 1, as diffusers reads it.
    """
    # Diffusers reads a NumPy image as a batch of RGB values in [0, 1], shaped (1, height, width, 3).
    return np.repeat(gray[None, :, :, None], 3, axis=3).astype(np.float32) / 255


def pad_to_latent_grid(strokes: np.ndarray) -> np.ndarray:
    """
    Pad the strokes with white on the right and bottom to the latent grid, keeping every stroke in place.

    Args:
        strokes (np.ndarray): Strokes in grayscale, black on white.

    Returns:
        np.ndarray: The padded strokes.
    """
    # Pad with white on the right and bottom, which keeps every stroke at its canvas position.
    height, width = strokes.shape
    pad_height, pad_width = (-height) % LATENT_SIDE_MULTIPLE, (-width) % LATENT_SIDE_MULTIPLE
    return cv2.copyMakeBorder(strokes, 0, pad_height, 0, pad_width, cv2.BORDER_CONSTANT, value=255)


class SketchToLinesCandidateGenerator(CandidateGenerator):
    """
    Generate hidden candidates as SD 1.5 ControlNet line drawings over the sketch's own layout, in this process.
    """

    def __init__(self, models_dir: Path = Path("models"), *, steps: int = 5, device: TorchDevice | None = None,
                 precision: TorchPrecision | None = None, warm_up_sizes: tuple[tuple[int, int], ...] = (),
                 runner: PipelineRunner | None = None, count_tokens: TokenCounter | None = None) -> None:
        """
        Choose the device and precision and check the settings, loading no model yet.

        Args:
            models_dir (Path, optional): Folder holding the downloaded models. Defaults to Path("models").
            steps (int, optional): Inference steps per candidate. Defaults to 5.
            device (TorchDevice | None, optional): Device, or None to pick the best available. Defaults to None.
            precision (TorchPrecision | None, optional): Precision, or None for the device's default. Defaults to None.
            warm_up_sizes (tuple[tuple[int, int], ...], optional): Canvas widths and heights run once at start.
                Defaults to ().
            runner (PipelineRunner | None, optional): Injected pipeline for tests, or None to load the real one.
                Defaults to None.
            count_tokens (TokenCounter | None, optional): Injected token counter, or None to use the loaded tokenizer.
                Defaults to None.

        Returns:
            None: No return value.
        """
        self._models_dir = models_dir
        self._steps = steps
        self.device = TorchDevice(device) if device else select_device()
        self.precision = TorchPrecision(precision) if precision else pick_default_precision(self.device)
        if self.precision == TorchPrecision.FLOAT16 and self.device == TorchDevice.CPU:
            raise CandidateGenerationError("float16 needs a GPU, but the sketch-to-lines candidate generator runs on the CPU. Use float32.")  # noqa: E501

        if count_executed_steps(steps, STRENGTH) < 1:
            raise CandidateGenerationError(f"{steps} steps at strength {STRENGTH} run no step. Use at least 2 steps.")

        self._warm_up_sizes = warm_up_sizes  # Canvas sizes run once on a blank canvas at start, width then height
        self._runner = runner
        self._count_tokens = count_tokens
        self._runtime: dict[str, ControlValue] = {}
        self._call_lock = threading.Lock()
        self._started = False  # Whether the start warm-up already ran since creation or close

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the adapter's identity, naming each model with its local revision.
        """
        # Name each model with the revision its local folder was downloaded at.
        model_id = " + ".join(f"{source.repo_id}@{local_revision(self._models_dir / source.folder)}" for source in MODEL_SOURCES)
        return BackendIdentity(adapter=ADAPTER_NAME, adapter_version=ADAPTER_VERSION, execution=ExecutionKind.IN_PROCESS,
                               model_id=model_id)

    def describe(self) -> str:
        """
        Describe the models, device, precision, and steps per candidate in one sentence.
        """
        return f"Using {MODEL_LABEL} line drawings on {self.device.upper()} in {self.precision}, at {self._steps} steps per candidate."  # noqa: E501

    def _load_pipeline(self) -> tuple[PipelineRunner, TokenCounter]:
        """
        Load the ControlNet image-to-image pipeline with the LCM scheduler and fused LCM-LoRA.

        Returns:
            tuple[PipelineRunner, TokenCounter]: The pipeline runner and a counter of prompt tokens.
        """
        # Report a missing download before the slow library imports.
        try:
            require_model_folders(self._models_dir, MODEL_SOURCES)
        except GenerationBackendError as error:
            raise CandidateGenerationError(str(error)) from error

        # Import the heavy libraries only when the real model is needed.
        try:
            import diffusers.utils.logging
            import torch
            import transformers

            from diffusers.models.controlnets.controlnet import ControlNetModel
            from diffusers.pipelines.controlnet.pipeline_controlnet_img2img import StableDiffusionControlNetImg2ImgPipeline
            from diffusers.schedulers.scheduling_lcm import LCMScheduler
        except ImportError as error:
            raise CandidateGenerationError(MISSING_LIBRARY_MESSAGE) from error

        # Hide harmless library warnings, such as LoRA keys absent from the text encoder.
        diffusers.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

        # Build an img2img pipeline, switch to the LCM scheduler, and fuse the LCM-LoRA, as the research note did.
        dtype = getattr(torch, self.precision)
        try:
            controlnet = ControlNetModel.from_pretrained(str(self._models_dir / CONTROLNET_MODEL.folder), dtype=dtype)
            pipeline = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                pretrained_model_name_or_path=str(self._models_dir / BASE_MODEL.folder),
                controlnet=controlnet,
                dtype=dtype,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False
            )
            pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config)
            fuse_lcm_lora(pipeline, self._models_dir)
            slice_attention_on_apple_gpu(pipeline, self.device)
            pipeline.to(self.device)
        except Exception as error:
            raise CandidateGenerationError(f"Cannot load the ControlNet candidate models: {first_line(error).rstrip('.')}. Run python scripts/download_models.py and retry.") from error  # noqa: E501

        self._runtime = describe_torch_runtime(torch, self.device)
        tokenizer = pipeline.tokenizer
        return DiffusersRunner(pipeline, torch), lambda text: len(tokenizer(text).input_ids)

    def _ensure_loaded(self) -> None:
        """
        Load the pipeline unless it is already loaded or injected.
        """
        if self._runner is None:
            self._runner, self._count_tokens = self._load_pipeline()

    def _build_pipeline_kwargs(self, strokes: np.ndarray, prompt: str) -> dict[str, Any]:
        """
        Build the pipeline arguments that start from the strokes and condition on their inverse.

        Args:
            strokes (np.ndarray): Padded strokes in grayscale, black on white.
            prompt (str): Line-drawing prompt.

        Returns:
            dict[str, Any]: Keyword arguments for the pipeline call.
        """
        # Start from the strokes, black on white, and condition on their inverse, as the scribble model expects.
        height, width = strokes.shape
        return {
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "image": make_image_batch(strokes),
            "control_image": make_image_batch(255 - strokes),
            "strength": STRENGTH,
            "num_inference_steps": self._steps,
            "guidance_scale": GUIDANCE_SCALE,
            "controlnet_conditioning_scale": CONDITIONING_SCALE,
            "width": width,
            "height": height,
        }

    def _run_pipeline(self, seed: int, pipeline_kwargs: Mapping[str, Any]) -> np.ndarray:
        """
        Run the pipeline with a seed, reporting any failure as a candidate generation error.
        """
        runner = self._runner
        assert runner is not None, "ControlNet pipeline runner must be loaded before running."
        try:
            return runner(seed, **pipeline_kwargs)
        except GenerationCancelled:
            raise
        except Exception as error:
            raise CandidateGenerationError(f"ControlNet candidate generation failed: {first_line(error).rstrip('.')}. Free memory and retry.") from error  # noqa: E501

    def start(self) -> None:
        """
        Load the pipeline and run it once per warm-up canvas size, since the first call at a new size is slower.

        Returns:
            None: No return value.
        """
        # Load at server start, and warm up once per start/close cycle so repeated start calls do not redo warm-ups.
        with self._call_lock:
            if self._started:
                return

            self._ensure_loaded()
            for width, height in self._warm_up_sizes:
                blank = pad_to_latent_grid(np.full((height, width), 255, dtype=np.uint8))
                self._run_pipeline(0, self._build_pipeline_kwargs(blank, build_line_drawing_prompt("")))
            self._started = True

    def close(self) -> None:
        """
        Release the pipeline once it has finished loading or drawing.
        """
        with self._call_lock:
            self._started = False
            self._runner = self._count_tokens = None

    def _describe_prompt(self, prompt: str) -> dict[str, ControlValue | Unavailable]:
        """
        Record the prompt's token count and the parts the text encoder reads it in.

        Args:
            prompt (str): Prompt sent to the pipeline.

        Returns:
            dict[str, ControlValue | Unavailable]: Token and part counts, the tokens unavailable without a tokenizer.
        """
        # Count tokens with the pipeline's tokenizer, and record the count as unavailable when none was loaded.
        runner = self._runner
        assert runner is not None, "ControlNet pipeline runner must be loaded before describing prompts."
        missing = Unavailable("no tokenizer was loaded with the injected pipeline")
        tokens = missing if self._count_tokens is None else self._count_tokens(prompt)
        return {"prompt_tokens": tokens, "prompt_parts": runner.count_prompt_parts(prompt)}

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Generate one line drawing from the padded strokes and the prompts, recording every setting used.

        Args:
            request (CandidateRequest): Strokes reference, prompts, and seed.
            strokes_payload (bytes): Encoded stroke image bytes matching the request.

        Returns:
            GeneratedCandidate: The layout-preserving candidate with its exact input, output, and settings.
        """
        strokes = pad_to_latent_grid(decode_strokes(request, strokes_payload))
        prompt = build_line_drawing_prompt(request.prompt, request.guidance)
        pipeline_kwargs = self._build_pipeline_kwargs(strokes, prompt)

        # One generation at a time, loading the pipeline first when start did not, timed without any pause it waited through.
        with self._call_lock:
            self._ensure_loaded()
            started, held_before = time.perf_counter(), count_held_seconds()
            line_drawing = self._run_pipeline(request.seed, pipeline_kwargs)
            generation_seconds = time.perf_counter() - started - (count_held_seconds() - held_before)
            prompt_info = self._describe_prompt(prompt)

        # A drawing of another size would not lie over the canvas.
        if line_drawing.shape[:2] != strokes.shape:
            raise CandidateGenerationError(f"ControlNet returned {line_drawing.shape[1]}x{line_drawing.shape[0]}, not the requested {strokes.shape[1]}x{strokes.shape[0]}. Retry.")  # noqa: E501

        # Keep the model's whole RGB output, and the padded strokes it started from.
        input_ref, input_payload = encode_png(strokes, MODEL_INPUT_FILE)
        output_payload, height, width = encode_rgb_png(line_drawing)
        output_ref = ImageRef(path=OUTPUT_FILE, width=width, height=height, mode=ColorMode.RGB, media_type="image/png",
                              sha256=hashlib.sha256(output_payload).hexdigest())

        # Record the exact text and every setting the pipeline used.
        controls: dict[str, ControlValue | Unavailable] = {
            "instruction_template": PROMPT_TEMPLATE,
            "steps": self._steps,
            "guidance": GUIDANCE_SCALE,
            "width": width,
            "height": height,
            "strength": STRENGTH,
            "conditioning_scale": CONDITIONING_SCALE,
            "executed_steps": count_executed_steps(self._steps, STRENGTH),
            "preserves_layout": True,
            "device": self.device.value,
            "dtype": self.precision.value,
            "scheduler": SCHEDULER,
            "lcm_lora_fused": True,
            **prompt_info,
            **self._runtime,
        }
        effective = EffectiveSettings(prompt=prompt, negative_prompt=NEGATIVE_PROMPT, controls=controls)
        return GeneratedCandidate(generator=self.identity, effective=effective, seed=request.seed, model_input=input_ref,
                                  output=output_ref, canvas_box=(0, 0, request.strokes.width, request.strokes.height),
                                  timings_seconds={"generation": generation_seconds},
                                  peak_memory_bytes=Unavailable("peak memory is not measured for the in-process pipeline"),
                                  payloads={MODEL_INPUT_FILE: input_payload, OUTPUT_FILE: output_payload},
                                  preserves_layout=True)

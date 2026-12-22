"""
Real generation backend running Stable Diffusion 1.5 with the scribble ControlNet through diffusers.
"""

import cv2
import gc
import hashlib
import inspect
import numpy as np
import random
import sys
import time
import uuid

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final

from sketchloop.capture import InvalidSketchError
from sketchloop.domain import (BackendIdentity, Candidate, ColorMode, ControlValue, EffectiveSettings, ExecutionKind,
                               GenerationRequest, GenerationResult, ImageRef, SketchLoopError, first_line)
from sketchloop.generation import ControlKind, ControlSpec, GenerationOutput, Generator, GeneratorCapabilities, validate_request
from sketchloop.pausing import GenerationCancelled, find_step_gate, pass_step
from sketchloop.preprocessing import STROKE_CONTRAST


# The scribble ControlNet works at 512 px, and Stable Diffusion needs sides divisible by 8.
CONDITIONING_LONG_SIDE_PIXELS: Final = 512
LATENT_SIDE_MULTIPLE: Final = 8
PROMPT_PART_TOKENS: Final = 75  # CLIP reads 77 tokens at a time, and each part's start and end take two
SURROUNDINGS_FADE_SHARE: Final = 0.15  # Share of the drawing's longer side over which its surroundings fade to white
LCM_LORA_WEIGHTS: Final = "pytorch_lora_weights.safetensors"
MISSING_LIBRARY_MESSAGE: Final = "The real backends cannot import torch or diffusers. Run pip install -e . and retry."


class TorchDevice(StrEnum):
    """
    Torch devices the diffusers backend can run on.
    """
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class GenerationMode(StrEnum):
    """
    Speed and quality trade-off of the diffusers backend.
    """
    FAST = "fast"
    QUALITY = "quality"


class TorchPrecision(StrEnum):
    """
    Floating-point precision the diffusers models run in.
    """
    FLOAT16 = "float16"
    FLOAT32 = "float32"


class GenerationBackendError(SketchLoopError, RuntimeError):
    """
    A real generation backend cannot load its models or fails while generating.
    """


@dataclass(frozen=True, slots=True)
class ModelSource:
    """
    A Hugging Face repository, its pinned revision, its local folder name, and the files the backend needs from it.
    """
    folder: str  # Local folder name under models/
    repo_id: str  # Hugging Face repository ID
    revision: str  # Pinned commit SHA to download
    allow_patterns: tuple[str, ...]  # File patterns the backend needs, so unused weights are skipped


@dataclass(frozen=True, slots=True)
class ModeSettings:
    """
    Default sampling settings and scheduler class of one generation mode.
    """
    steps: int  # Default number of denoising steps
    guidance_scale: float  # Default prompt strength (classifier-free guidance)
    scheduler: str  # Diffusers scheduler class name, such as LCMScheduler


# Pinned revisions from the first-model research note, with only the safetensors weights and configs Diffusers loads.
BASE_MODEL: Final = ModelSource(
    folder="stable-diffusion-v1-5",
    repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    allow_patterns=("*.json", "*.txt", "*/diffusion_pytorch_model.safetensors", "text_encoder/model.safetensors"),
)
CONTROLNET_MODEL: Final = ModelSource(
    folder="control_v11p_sd15_scribble",
    repo_id="lllyasviel/control_v11p_sd15_scribble",
    revision="3564ec7b87dd706d5fc760d21c9e90bb160d1e9f",
    allow_patterns=("config.json", "diffusion_pytorch_model.safetensors"),
)
LCM_LORA_MODEL: Final = ModelSource(
    folder="lcm-lora-sdv1-5",
    repo_id="latent-consistency/lcm-lora-sdv1-5",
    revision="cf2fced511dbe7e26c8d1d397e728fbab875db4b",
    allow_patterns=(LCM_LORA_WEIGHTS,),
)
MODEL_SOURCES: Final = (BASE_MODEL, CONTROLNET_MODEL, LCM_LORA_MODEL)

# Fast mode samples in 4 LCM-LoRA steps for CPUs, and quality mode uses the standard ControlNet setup.
MODE_SETTINGS: Final[dict[str, ModeSettings]] = {
    GenerationMode.FAST: ModeSettings(steps=4, guidance_scale=1.5, scheduler="LCMScheduler"),
    GenerationMode.QUALITY: ModeSettings(steps=20, guidance_scale=7.5, scheduler="UniPCMultistepScheduler")
}


class PipelineRunner(ABC):
    """
    Runs the loaded pipeline once for one seed, so tests can inject a stub instead of real weights.
    """

    @abstractmethod
    def __call__(self, seed: int, **pipeline_kwargs: Any) -> np.ndarray:
        """
        Generate one image.

        Args:
            seed (int): Seed for this candidate's random generator.
            **pipeline_kwargs (Any): Keyword arguments for the Diffusers pipeline call.

        Returns:
            np.ndarray: RGB image of shape (height, width, 3) with values in [0, 1].
        """
        ...

    def count_prompt_parts(self, prompt: str) -> int:
        """
        Count the parts the text encoder reads the prompt in, one unless the pipeline splits long prompts.
        """
        return 1


def accepts_step_callback(pipeline: Any) -> bool:
    """
    Tell whether a Diffusers pipeline takes a callback after each denoising step.
    """
    return "callback_on_step_end" in inspect.signature(pipeline.__call__).parameters


def wait_between_steps(pipeline: Any, step: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
    """
    Wait at the thread's step gate after a denoising step, then hand the step's tensors back unchanged.
    """
    pass_step()
    return callback_kwargs


def split_prompt(tokenizer: Any, prompt: str) -> list[list[int]]:
    """
    Split a prompt into parts the CLIP text encoder can read whole, breaking between words.

    Args:
        tokenizer (Any): The pipeline's CLIP tokenizer.
        prompt (str): Prompt of any length.

    Returns:
        list[list[int]]: Token IDs of each part without its start and end, with one empty part for a blank prompt.
    """
    parts: list[list[int]] = [[]]
    for word in prompt.split():
        # Start a new part when the word does not fit, cutting only a word longer than a whole part.
        tokens = tokenizer(word, add_special_tokens=False).input_ids
        for start in range(0, len(tokens), PROMPT_PART_TOKENS):
            piece = tokens[start:start + PROMPT_PART_TOKENS]
            if len(parts[-1]) + len(piece) > PROMPT_PART_TOKENS:
                parts.append([])
            parts[-1].extend(piece)

    return parts


class DiffusersRunner(PipelineRunner):
    """
    Runs a loaded Diffusers pipeline with a fresh CPU random generator per seed.
    """

    def __init__(self, pipeline: Any, torch_module: Any) -> None:
        """
        Keep the loaded pipeline and Torch module for inference.
        """
        self._pipeline = pipeline
        self._torch = torch_module
        self._white_latents: dict[tuple[int, int], Any] = {}  # Encoded white page per image height and width

    def count_prompt_parts(self, prompt: str) -> int:
        """
        Count the parts the text encoder reads the prompt in, each up to 75 tokens.
        """
        return len(split_prompt(self._pipeline.tokenizer, prompt))

    def _encode_parts(self, parts: list[list[int]], part_count: int) -> Any:
        """
        Encode each part on its own and join them into one text embedding.

        Args:
            parts (list[list[int]]): Token IDs of each part.
            part_count (int): Parts to fill with empty ones, so both prompts come out equally long.

        Returns:
            Any: Tensor of shape (1, 77 * part_count, embedding size).
        """
        # Wrap each part in the start and end tokens and pad it to the encoder's length, as Diffusers does for one part.
        tokenizer, encoder = self._pipeline.tokenizer, self._pipeline.text_encoder
        rows = []
        for part in parts + [[]] * (part_count - len(parts)):
            padding = [tokenizer.pad_token_id] * (PROMPT_PART_TOKENS - len(part))
            rows.append([tokenizer.bos_token_id, *part, tokenizer.eos_token_id, *padding])

        with self._torch.no_grad():
            embeddings = encoder(self._torch.tensor(rows, device=encoder.device))[0]
        return embeddings.reshape(1, -1, embeddings.shape[-1])

    def _encode_long_prompts(self, pipeline_kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Replace prompts too long for the text encoder with embeddings of all their parts, which Diffusers would cut instead.

        Args:
            pipeline_kwargs (dict[str, Any]): Pipeline arguments with the prompts as text.

        Returns:
            dict[str, Any]: The same arguments when both prompts fit, or with embeddings in place of the text.
        """
        texts = [pipeline_kwargs.get(name) or "" for name in ("prompt", "negative_prompt")]
        prompts = [split_prompt(self._pipeline.tokenizer, text) for text in texts]
        part_count = max(len(parts) for parts in prompts)
        if part_count == 1:
            return pipeline_kwargs

        # The pipeline takes either text or embeddings, and needs both embeddings at the same length.
        others = {name: value for name, value in pipeline_kwargs.items() if name not in ("prompt", "negative_prompt")}
        prompt_embeds, negative_prompt_embeds = (self._encode_parts(parts, part_count) for parts in prompts)
        return {**others, "prompt_embeds": prompt_embeds, "negative_prompt_embeds": negative_prompt_embeds}

    def _encode_white_page(self, height: int, width: int) -> Any:
        """
        Encode a white image of the given size once, and keep it for later images.
        """
        if (height, width) not in self._white_latents:
            vae = self._pipeline.vae
            page = self._torch.ones((1, 3, height, width), device=vae.device, dtype=vae.dtype)
            with self._torch.no_grad():
                latents = vae.encode(page).latent_dist.mode() * vae.config.scaling_factor
            self._white_latents[height, width] = latents.float().cpu()

        return self._white_latents[height, width]

    def _start_from_white(self, white_mask: np.ndarray, steps: int, generator: Any) -> Any:
        """
        Build starting noise that holds a faint white page where the mask asks, as a noised white image would.

        Args:
            white_mask (np.ndarray): Share of white per pixel, from 0 for plain noise to 1.
            steps (int): Number of denoising steps, which decides the first step's noise level.
            generator (Any): Seeded CPU Torch generator.

        Returns:
            Any: Starting latents on the CPU.
        """
        # Read how much of an image is left at the first step, which the model was trained to see through the noise.
        scheduler = self._pipeline.scheduler
        scheduler.set_timesteps(steps)
        image_share = float(scheduler.alphas_cumprod[int(scheduler.timesteps[0])])

        # Plain noise alone means mid-gray to Stable Diffusion, so it cannot paint a white background from the prompt.
        height, width = white_mask.shape
        white = self._encode_white_page(height, width)
        noise = self._torch.randn(white.shape, generator=generator)
        latent_size = (width // LATENT_SIDE_MULTIPLE, height // LATENT_SIDE_MULTIPLE)
        mask = self._torch.from_numpy(cv2.resize(white_mask, latent_size, interpolation=cv2.INTER_AREA))
        return image_share ** 0.5 * mask * white + (1 - image_share) ** 0.5 * noise

    def __call__(self, seed: int, white_mask: np.ndarray | None = None, **pipeline_kwargs: Any) -> np.ndarray:
        """
        Generate one image, seeding a CPU generator, which Diffusers recommends for reproducibility across devices.

        Args:
            seed (int): Seed for this candidate's random generator.
            white_mask (np.ndarray | None): Share of white per pixel to start from, or None for plain noise.
            **pipeline_kwargs (Any): Keyword arguments for the Diffusers pipeline call.

        Returns:
            np.ndarray: RGB image of shape (height, width, 3) with values in [0, 1].
        """
        pipeline_kwargs = self._encode_long_prompts(pipeline_kwargs)
        generator = self._torch.Generator(TorchDevice.CPU).manual_seed(seed)
        if white_mask is not None:
            latents = self._start_from_white(white_mask, pipeline_kwargs["num_inference_steps"], generator)
            unet = self._pipeline.unet
            pipeline_kwargs = {**pipeline_kwargs, "latents": latents.to(unet.device, unet.dtype)}

        # Wait at the thread's step gate between denoising steps, so a paused image holds mid-way and resumes from there.
        if find_step_gate() is not None and accepts_step_callback(self._pipeline):
            pipeline_kwargs = {**pipeline_kwargs, "callback_on_step_end": wait_between_steps}
        return self._pipeline(**pipeline_kwargs, generator=generator, output_type="np").images[0]


def select_device() -> TorchDevice:
    """
    Pick the fastest available torch device: CUDA, then Apple MPS, then CPU.

    Returns:
        TorchDevice: The torch device.
    """
    # Import torch only here, since it takes seconds to load and the fake backend and other commands never need it.
    try:
        import torch
    except ImportError as error:
        raise GenerationBackendError(MISSING_LIBRARY_MESSAGE) from error

    # Prefer an NVIDIA GPU, then Apple Silicon, then the CPU.
    if torch.cuda.is_available():
        return TorchDevice.CUDA
    if torch.backends.mps.is_available():
        return TorchDevice.MPS
    return TorchDevice.CPU


def pick_default_precision(device: TorchDevice) -> TorchPrecision:
    """
    Choose float32 on CPU and float16 on a GPU.
    """
    # Half precision halves the models' memory and is faster on a GPU, but has no fast CPU kernels, so the CPU uses float32.
    return TorchPrecision.FLOAT32 if device == TorchDevice.CPU else TorchPrecision.FLOAT16


def require_model_folders(models_dir: Path, sources: Sequence[ModelSource]) -> None:
    """
    Check that every required model folder exists locally.

    Args:
        models_dir (Path): Directory containing downloaded model folders.
        sources (Sequence[ModelSource]): Required model sources.

    Returns:
        None: No return value.
    """
    for source in sources:
        folder = models_dir / source.folder
        if not folder.is_dir():
            message = f"Model folder {folder.as_posix()} is missing. Run python scripts/download_models.py from the folder with your settings file and retry."  # noqa: E501
            raise GenerationBackendError(message)


def fuse_lcm_lora(pipeline: Any, models_dir: Path) -> None:
    """
    Load and fuse the local LCM-LoRA weights into the pipeline.
    """
    # Fusing the LCM-LoRA into the model lets 4 to 5 steps give a usable image.
    pipeline.load_lora_weights(str(models_dir / LCM_LORA_MODEL.folder), weight_name=LCM_LORA_WEIGHTS)
    pipeline.fuse_lora()


def slice_attention_on_apple_gpu(pipeline: Any, device: TorchDevice) -> None:
    """
    Compute attention in slices on the Apple GPU, which made 512 px SD 1.5 images about a third faster on an M2 Pro.
    """
    # Full-size fused attention spills out of fast memory on MPS, while CUDA and the CPU keep it whole.
    if device == TorchDevice.MPS:
        pipeline.enable_attention_slicing()


def free_device_memory() -> None:
    """
    Give the memory of released models back to the system, which torch otherwise keeps for its next tensors.
    """
    # A pipeline's parts refer to each other, so collect them before emptying the GPU's cache.
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return

    torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def describe_torch_runtime(torch_module: Any, device: TorchDevice) -> dict[str, ControlValue]:
    """
    Read the torch thread count, and the GPU name on CUDA, which shape latency and are recorded as effective settings.

    Args:
        torch_module (Any): The imported torch module.
        device (TorchDevice): Device the pipeline runs on.

    Returns:
        dict[str, ControlValue]: torch_threads and attention_slicing, plus accelerator on CUDA.
    """
    # On MPS the session's CPU name already names the chip, and on CPU there is no accelerator. Slicing changes float16
    # rounding, so whether it ran is recorded with every image.
    runtime: dict[str, ControlValue] = {"torch_threads": torch_module.get_num_threads(),
                                        "attention_slicing": device == TorchDevice.MPS}
    if device == TorchDevice.CUDA:
        runtime["accelerator"] = torch_module.cuda.get_device_name(0)

    return runtime


def scribble_conditioning(sketch_payload: bytes) -> np.ndarray:
    """
    Turn a dark-on-light sketch into white strokes on black, 512 px on the long side, as the scribble ControlNet expects.

    Args:
        sketch_payload (bytes): Encoded sketch image.

    Returns:
        np.ndarray: Grayscale conditioning image with values 0 or 255 and sides divisible by 8.
    """
    gray = cv2.imdecode(np.frombuffer(sketch_payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise InvalidSketchError("Sketch cannot be decoded for generation. Save it as PNG or JPEG and retry.")

    # Scale the long side to 512 px, rounding both sides to the latent grid.
    height, width = gray.shape
    scale = CONDITIONING_LONG_SIDE_PIXELS / max(width, height)
    multiple = LATENT_SIDE_MULTIPLE
    size = tuple(max(multiple, round(side * scale / multiple) * multiple) for side in (width, height))
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    # Mark pixels clearly darker than the typical paper level as strokes, using the preprocessing threshold.
    strokes = resized < np.median(resized) - STROKE_CONTRAST
    return np.where(strokes, 255, 0).astype(np.uint8)


def mask_surroundings(conditioning: np.ndarray) -> np.ndarray:
    """
    Mark the paper around a drawing, so it can start white while the object and the parts beside it start from plain noise.

    Args:
        conditioning (np.ndarray): White strokes on black.

    Returns:
        np.ndarray: float32 mask, 0 over the strokes' convex hull, rising to 1 away from it, and 1 without strokes.
    """
    points = cv2.findNonZero(conditioning)
    if points is None:
        return np.ones(conditioning.shape, dtype=np.float32)

    # Fade over a share of the drawing's longer side, so a small drawing keeps as much room for new parts as a large one.
    hull = np.full(conditioning.shape, 255, dtype=np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 0)
    fade_pixels = max(1.0, SURROUNDINGS_FADE_SHARE * max(cv2.boundingRect(points)[2:]))
    distance = cv2.distanceTransform(hull, cv2.DIST_L2, cv2.DIST_MASK_5)
    return np.clip(distance / fade_pixels, 0, 1).astype(np.float32)


def encode_rgb_png(image: np.ndarray) -> tuple[bytes, int, int]:
    """
    Encode a pipeline image with values in [0, 1] as an 8-bit RGB PNG.

    Args:
        image (np.ndarray): RGB image of shape (height, width, 3).

    Returns:
        tuple[bytes, int, int]: PNG bytes, height, and width.
    """
    rgb = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    encoded, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not encoded:
        raise GenerationBackendError("Generated image cannot be encoded as PNG. Retry the generation.")

    return buffer.tobytes(), rgb.shape[0], rgb.shape[1]


def local_revision(folder: Path) -> str:
    """
    Read the commit a Hugging Face download recorded for a model folder.

    Args:
        folder (Path): Local model folder.

    Returns:
        str: The first 12 characters of the commit hash, or "unknown-revision" when none was recorded.
    """
    # Each downloaded file's metadata starts with the commit hash it came from.
    metadata = next(folder.glob(".cache/huggingface/download/**/*.metadata"), None)
    return metadata.read_text(encoding="utf-8").split("\n", 1)[0][:12] if metadata else "unknown-revision"


class DiffusersSketchGenerator(Generator):
    """
    Stable Diffusion 1.5 with the ControlNet v1.1 scribble model, loaded lazily from local folders.
    """

    # Saved in every round record and looked up by rerun, so never rename it.
    ADAPTER_NAME: ClassVar[str] = "sketchloop.diffusers"
    BACKEND_NAME: ClassVar[str] = "diffusers"  # Name in generator.backend and --backend
    MODEL_LABEL: ClassVar[str] = "Stable Diffusion 1.5 and ControlNet scribble"
    GUIDES_STEP_SHARE: ClassVar[bool] = True  # Whether the pipeline can let the sketch guide only the first share of steps

    def __init__(self, model_dir: Path = Path("models"), *, mode: GenerationMode | None = None,
                 device: TorchDevice | None = None, precision: TorchPrecision | None = None,
                 runner: PipelineRunner | None = None) -> None:
        """
        Configure local model loading and inference defaults without loading weights.

        Args:
            model_dir (Path): Directory containing downloaded model folders.
            mode (GenerationMode | None): Generation mode or None for the device default.
            device (TorchDevice | None): Torch execution device.
            precision (TorchPrecision | None): Numeric precision or None for the device default.
            runner (PipelineRunner | None): Injected inference callable or None to load the pipeline.

        Returns:
            None: No return value.
        """
        self._model_dir = model_dir
        self.device = TorchDevice(device) if device else select_device()
        default_mode = GenerationMode.FAST if self.device == TorchDevice.CPU else GenerationMode.QUALITY
        self.mode = GenerationMode(mode) if mode else default_mode

        # Half precision needs a GPU, so the CPU runs in float32.
        self.precision = TorchPrecision(precision) if precision else pick_default_precision(self.device)
        if self.precision == TorchPrecision.FLOAT16 and self.device == TorchDevice.CPU:
            message = "float16 needs a GPU, but this backend runs on the CPU. Pass --precision float32 or set generator.diffusers.precision."  # noqa: E501
            raise GenerationBackendError(message)

        self._runner = runner
        self._runtime: dict[str, ControlValue] = {}

        # Negative prompts need classifier-free guidance, which the low LCM guidance scale effectively disables.
        settings = MODE_SETTINGS[self.mode]
        controls = (
            ControlSpec(name="steps", kind=ControlKind.INT, minimum=1, maximum=50, default=settings.steps),
            ControlSpec(name="guidance_scale", kind=ControlKind.FLOAT, minimum=0, maximum=20, default=settings.guidance_scale),
            ControlSpec(name="conditioning_scale", kind=ControlKind.FLOAT, minimum=0, maximum=2, default=1.0),
            *((ControlSpec(name="control_end", kind=ControlKind.FLOAT, minimum=0, maximum=1, default=1.0),)
              if self.GUIDES_STEP_SHARE else ()),
            ControlSpec(name="white_surroundings", kind=ControlKind.BOOL, default=False)
        )
        supports_negative_prompt = self.mode == GenerationMode.QUALITY
        self._capabilities = GeneratorCapabilities(controls=controls, max_candidates=8,
                                                   supports_negative_prompt=supports_negative_prompt, supports_seed=True)

    @property
    def capabilities(self) -> GeneratorCapabilities:
        """
        Return the backend's capabilities in the current mode.
        """
        return self._capabilities

    def describe(self) -> str:
        """
        Say which model, device, mode, precision, and step count this backend uses, so slow CPU runs are expected.
        """
        steps = MODE_SETTINGS[self.mode].steps
        run_conditions = f"on {self.device.upper()} in {self.mode} mode and {self.precision}"
        return f"Using the {self.BACKEND_NAME} backend with {self.MODEL_LABEL} {run_conditions}, running {steps} steps."

    def close(self) -> None:
        """
        Release the loaded models, which a later call would load again.
        """
        self._runner = None

    def _list_model_sources(self) -> tuple[ModelSource, ...]:
        """
        List the model sources required for the selected mode.
        """
        return MODEL_SOURCES if self.mode == GenerationMode.FAST else (BASE_MODEL, CONTROLNET_MODEL)

    def _build_pipeline(self, diffusers: Any, dtype: Any) -> Any:
        """
        Build the image pipeline from local model weights.
        """
        # Load the base model with the scribble ControlNet but no safety checker, whose weights are not downloaded.
        controlnet = diffusers.ControlNetModel.from_pretrained(str(self._model_dir / CONTROLNET_MODEL.folder), dtype=dtype)
        return diffusers.StableDiffusionControlNetPipeline.from_pretrained(
            pretrained_model_name_or_path=str(self._model_dir / BASE_MODEL.folder),
            controlnet=controlnet,
            dtype=dtype,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False
        )

    def _fuse_lcm_lora(self, diffusers: Any, pipeline: Any) -> None:
        """
        Fuse local LCM-LoRA weights into the image pipeline.
        """
        fuse_lcm_lora(pipeline, self._model_dir)

    def _load_runner(self) -> PipelineRunner:
        """
        Load the local model pipeline and wrap its inference call.

        Returns:
            PipelineRunner: Callable that runs the loaded image pipeline.
        """
        # Report a missing download before the slow library imports.
        require_model_folders(self._model_dir, self._list_model_sources())

        # Import the heavy libraries only when a real model is needed.
        try:
            import diffusers
            import torch
            import transformers
        except ImportError as error:
            raise GenerationBackendError(MISSING_LIBRARY_MESSAGE) from error

        # Hide harmless library warnings (missing torchvision, LoRA keys absent from the text encoder), keeping progress bars.
        diffusers.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

        # Load the pipeline in the chosen precision, then switch to the mode's scheduler.
        try:
            pipeline = self._build_pipeline(diffusers, getattr(torch, self.precision))
            scheduler_class = getattr(diffusers, MODE_SETTINGS[self.mode].scheduler)
            pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)

            # Fast mode fuses the LCM-LoRA into the model so 4 steps give a usable image.
            if self.mode == GenerationMode.FAST:
                self._fuse_lcm_lora(diffusers, pipeline)

            slice_attention_on_apple_gpu(pipeline, self.device)
            pipeline.to(self.device)
        except Exception as error:
            message = f"Cannot load the {self.BACKEND_NAME} models: {first_line(error).rstrip('.')}. Rerun scripts/download_models.py."  # noqa: E501
            raise GenerationBackendError(message) from error

        self._runtime = describe_torch_runtime(torch, self.device)
        return DiffusersRunner(pipeline, torch)

    def _build_conditioning_kwargs(self, conditioning: np.ndarray, conditioning_scale: ControlValue) -> dict[str, Any]:
        """
        Build the backend-specific sketch conditioning arguments.
        """
        # Diffusers reads a NumPy image as a batch of RGB values in [0, 1], shaped (1, height, width, 3).
        conditioning_batch = np.repeat(conditioning[None, :, :, None], 3, axis=3).astype(np.float32) / 255
        return {"image": conditioning_batch, "controlnet_conditioning_scale": conditioning_scale}

    def _build_pipeline_kwargs(self, request: GenerationRequest, controls: dict[str, ControlValue],
                         sketch_payload: bytes) -> dict[str, Any]:
        """
        Build inference arguments from the sketch, prompt, and effective controls.

        Args:
            request (GenerationRequest): Validated generation or suggestion request.
            controls (dict[str, ControlValue]): Effective control values.
            sketch_payload (bytes): Encoded sketch image bytes.

        Returns:
            dict[str, Any]: Inference keyword arguments with effective controls and sketch conditioning.
        """
        conditioning = scribble_conditioning(sketch_payload)
        height, width = conditioning.shape
        pipeline_kwargs: dict[str, Any] = {
            "prompt": request.guidance.prompt, "width": width, "height": height,
            "num_inference_steps": controls["steps"], "guidance_scale": controls["guidance_scale"],
            **self._build_conditioning_kwargs(conditioning, controls["conditioning_scale"])
        }

        # Let the sketch guide only the first share of the steps when asked, so later steps may add parts beyond the strokes.
        if "control_end" in controls:
            pipeline_kwargs["control_guidance_end"] = controls["control_end"]

        # Start the paper around the drawing from white when asked, so the model paints the object and not an environment.
        if controls["white_surroundings"]:
            pipeline_kwargs["white_mask"] = mask_surroundings(conditioning)

        # Pass a negative prompt only when one was given, since the fast mode does not support it.
        if request.guidance.negative_prompt is not None:
            pipeline_kwargs["negative_prompt"] = request.guidance.negative_prompt

        return pipeline_kwargs

    def _generate_candidates(self, n_candidates: int, base_seed: int,
                             pipeline_kwargs: dict[str, Any]) -> tuple[list[Candidate], dict[str, bytes]]:
        """
        Generate candidates with consecutive seeds and collect their PNG files.

        Args:
            n_candidates (int): Number of candidate images to generate.
            base_seed (int): Seed for the first candidate.
            pipeline_kwargs (dict[str, Any]): Arguments passed to image inference.

        Returns:
            tuple[list[Candidate], dict[str, bytes]]: Candidate records and their encoded PNG payloads keyed by
                relative path.
        """
        # Generate candidates one at a time to keep peak memory low on CPU.
        runner = self._runner
        assert runner is not None, "Diffusers runner must be loaded before generating candidates."
        candidates = []
        payloads = {}
        for index in range(n_candidates):
            seed = base_seed + index
            try:
                image = runner(seed, **pipeline_kwargs)
            except GenerationCancelled:
                raise
            except Exception as error:
                message = f"Diffusers generation failed: {first_line(error).rstrip('.')}. Free memory and retry."
                raise GenerationBackendError(message) from error

            payload, image_height, image_width = encode_rgb_png(image)
            candidate_id = uuid.uuid4().hex
            image_ref = ImageRef(path=f"candidates/candidate-{index + 1}.png", width=image_width, height=image_height,
                                 mode=ColorMode.RGB, media_type="image/png", sha256=hashlib.sha256(payload).hexdigest())
            candidates.append(Candidate(id=candidate_id, index=index, image=image_ref, seed=seed))
            payloads[image_ref.path] = payload

        return candidates, payloads

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the backend identity with its local model revisions.
        """
        return self._identify_backend()

    def _identify_backend(self) -> BackendIdentity:
        """
        Identify the backend and revisions of its local models.

        Returns:
            BackendIdentity: Adapter identity with local model revisions.
        """
        # Name each model with the revision its local folder was downloaded at.
        sources = self._list_model_sources()
        model_id = " + ".join(f"{source.repo_id}@{local_revision(self._model_dir / source.folder)}" for source in sources)
        return BackendIdentity(adapter=self.ADAPTER_NAME, adapter_version="1", execution=ExecutionKind.IN_PROCESS,
                               model_id=model_id)

    def _collect_effective_settings(self, request: GenerationRequest, controls: dict[str, ControlValue],
                            candidates: list[Candidate], resolution: str) -> EffectiveSettings:
        """
        Record the controls, runtime settings, and seeds actually used.
        """
        # Combine the controls with the mode, device, scheduler, and seeds actually used. session.json records library versions.
        runner = self._runner
        assert runner is not None, "Diffusers runner must be loaded before collecting effective settings."
        settings: dict[str, ControlValue] = {
            "mode": self.mode.value,
            "device": self.device.value,
            "dtype": self.precision.value,
            "scheduler": MODE_SETTINGS[self.mode].scheduler,
            "resolution": resolution,
            "seeds": " ".join(str(candidate.seed) for candidate in candidates),
            "safety_checker": False,
            "prompt_parts": runner.count_prompt_parts(request.guidance.prompt),
        }
        return EffectiveSettings(prompt=request.guidance.prompt, negative_prompt=request.guidance.negative_prompt,
                                 controls=controls | settings | self._runtime)

    def generate(self, request: GenerationRequest, sketch_payload: bytes) -> GenerationOutput:
        """
        Validate the request, condition the model on the sketch, and generate one image per candidate.

        Args:
            request (GenerationRequest): Request to generate from.
            sketch_payload (bytes): Encoded bytes of the request's sketch image.

        Returns:
            GenerationOutput: Candidates, their PNG bytes, and the model load time when this call loaded the models.
        """
        # Refuse bytes that are not the requested sketch, so the record names the image actually used.
        if hashlib.sha256(sketch_payload).hexdigest() != request.sketch.sha256:
            raise InvalidSketchError(f"Sketch bytes do not match {request.sketch.path}. Pass the requested sketch's bytes.")

        # Validate before the slow model load, then apply the mode defaults to unset controls.
        validate_request(request, self._capabilities)
        defaults = {spec.name: spec.default for spec in self._capabilities.controls if spec.default is not None}
        controls: dict[str, ControlValue] = defaults | dict(request.guidance.controls)
        pipeline_kwargs = self._build_pipeline_kwargs(request, controls, sketch_payload)

        # Load the models on first use and time it, so creating the backend stays fast and the round records the load.
        load_seconds = None
        if self._runner is None:
            started = time.perf_counter()
            self._runner = self._load_runner()
            load_seconds = time.perf_counter() - started

        # Draw a base seed when none is given and record it, so each candidate can be regenerated.
        # Keep a load that succeeded before a failed generation on the error, since no output carries it.
        base_seed = request.seed if request.seed is not None else random.randrange(2**31)
        try:
            candidates, payloads = self._generate_candidates(request.n_candidates, base_seed, pipeline_kwargs)
        except Exception as error:
            if load_seconds is not None:
                error.add_note(f"Model load took {load_seconds:.2f} s before generation failed.")
            raise

        # Record the backend and every setting the pipeline actually used.
        resolution = f"{pipeline_kwargs['width']}x{pipeline_kwargs['height']}"
        effective = self._collect_effective_settings(request, controls, candidates, resolution)
        result = GenerationResult(candidates=tuple(candidates), backend=self._identify_backend(), effective=effective)
        return GenerationOutput(result=result, payloads=payloads, load_seconds=load_seconds)

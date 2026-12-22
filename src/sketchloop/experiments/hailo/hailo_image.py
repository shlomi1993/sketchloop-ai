"""
Experimental generation backend that runs SD 1.5 image-to-image from the sketch on a Hailo-10H accelerator.

Hailo's SD 1.5 package for HailoRT 5.0.1 has a text encoder, a UNet, and an image decoder, but no image encoder and no
ControlNet. So the sketch only starts the image, as SDEdit: its latent, from the PyTorch image encoder, is noised to the
strength and denoised by the UNet on the device. The text encoder runs on the host too, since only two models fit on the
device at once. The device runs in a worker process with HailoRT's Python, from hailo_image_worker.py.
"""

import cv2
import hashlib
import io
import math
import numpy as np
import random
import struct
import subprocess
import time
import uuid

from contextlib import suppress
from pathlib import Path
from typing import Any, Final

from sketchloop.backends.diffusers import BASE_MODEL, GenerationBackendError, local_revision
from sketchloop.capture import InvalidSketchError
from sketchloop.components import ExperimentalGenerator
from sketchloop.domain import (BackendIdentity, Candidate, ColorMode, ControlValue, EffectiveSettings, ExecutionKind,
                               GenerationRequest, GenerationResult, ImageRef)
from sketchloop.generation import ControlKind, ControlSpec, GenerationOutput, GeneratorCapabilities, validate_request
from sketchloop.pausing import pass_step
from sketchloop.settings import HailoSettings, Settings


ADAPTER_NAME: Final = "sketchloop.hailo-image"  # Saved in round and candidate records, so never rename it
HEF_FOLDER: Final = Path("hailo") / "stable-diffusion-1.5"  # Under the models folder, from Hailo's 5.0.1 package
WORKER_SCRIPT: Final = Path(__file__).with_name("hailo_image_worker.py")
SIDE_PIXELS: Final = 512  # The UNet's fixed 64x64 latent, so smaller sketches are padded with white paper
LATENT_SCALE: Final = 0.18215  # SD 1.5's latent scaling, which the device decoder applies itself
TIME_EMBEDDING_SIZE: Final = 320  # Sinusoidal timestep embedding the UNet's time layers take
CLOSE_TIMEOUT_SECONDS: Final = 10.0  # Longest wait for the worker to leave by itself
TOKENS: Final = 77  # CLIP's prompt length, which the compiled UNet fixes, so a longer prompt is cut


def embed_timestep(timestep: float) -> np.ndarray:
    """
    Return SD's sinusoidal timestep embedding, cosine first, as the device UNet's time layers expect.
    """
    half = TIME_EMBEDDING_SIZE // 2
    angles = timestep * np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    return np.concatenate([np.cos(angles), np.sin(angles)]).astype(np.float32)


def pad_to_square(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Center a grayscale sketch on white paper at the UNet's side, and return it with the sketch's top-left offset.
    """
    height, width = gray.shape
    if height > SIDE_PIXELS or width > SIDE_PIXELS:
        raise InvalidSketchError(f"The sketch is {width}x{height}. The Hailo UNet takes at most {SIDE_PIXELS} px a side.")

    top, left = (SIDE_PIXELS - height) // 2, (SIDE_PIXELS - width) // 2
    square = np.full((SIDE_PIXELS, SIDE_PIXELS), 255, np.uint8)
    square[top:top + height, left:left + width] = gray
    return square, (top, left)


class HailoWorker:
    """
    The worker process that holds the UNet and decoder on the device, started with HailoRT's Python.
    """

    def __init__(self, python: Path, hef_folder: Path) -> None:
        """
        Start the worker and wait until both models are configured on the device.
        """
        try:
            self._process = subprocess.Popen([str(python), str(WORKER_SCRIPT), str(hef_folder)], stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE)
        except OSError as error:
            raise GenerationBackendError(f"The Hailo worker could not start with {python.name}: {error.strerror or error}. Set generator.hailo.worker_python.") from None  # noqa: E501

        assert self._process.stdin is not None and self._process.stdout is not None, "Hailo worker must open stdin and stdout pipes."  # noqa: E501
        self._stdin = self._process.stdin
        self._stdout = self._process.stdout
        self.load_seconds = float(self._read()["load_seconds"])  # Seconds the device took to configure both models

    def _read(self) -> dict[str, np.ndarray]:
        """
        Read one reply, explaining a worker that stopped.
        """
        header = self._stdout.read(8)
        if len(header) < 8:
            raise GenerationBackendError(f"The Hailo worker stopped with exit code {self._process.wait()}. Check the device and its terminal output.")  # noqa: E501

        (length,) = struct.unpack("<Q", header)
        with np.load(io.BytesIO(self._stdout.read(length)), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def run(self, kind: str, **inputs: np.ndarray) -> np.ndarray:
        """
        Run the UNet or the decoder on frames stacked on the first axis, and return their stacked outputs.
        """
        buffer = io.BytesIO()
        arrays: dict[str, Any] = {"kind": np.array(kind),
                                  **{name: value.astype(np.float32) for name, value in inputs.items()}}
        np.savez(buffer, **arrays)
        try:
            self._stdin.write(struct.pack("<Q", buffer.tell()) + buffer.getvalue())
            self._stdin.flush()
        except OSError:
            raise GenerationBackendError("The Hailo worker stopped. Check the device and its terminal output.") from None

        return self._read()["output"]

    def close(self) -> None:
        """
        End the worker, which leaves once its input closes, so the device is free for the next one.
        """
        with suppress(OSError):
            self._stdin.close()
        try:
            self._process.wait(CLOSE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


class HailoImageGenerator(ExperimentalGenerator):
    """
    SD 1.5 image-to-image from the sketch, with the UNet and decoder on a Hailo-10H and the rest on the host CPU.
    """
    key = "hailo-image"
    label = "Stable Diffusion 1.5 on Hailo-10H"
    note = "Needs the accelerator plugged in. Reads only about the first 40 words of the prompt, Guidance included."
    settings_table = "generator.hailo"
    max_side_pixels = SIDE_PIXELS

    def __init__(self, model_dir: Path, settings: HailoSettings) -> None:
        """
        Keep the model folders and options without loading anything, which the first image does.
        """
        self._model_dir = model_dir
        self._settings = settings
        self._capabilities = GeneratorCapabilities(controls=(
            ControlSpec(name="steps", kind=ControlKind.INT, minimum=1, maximum=50, default=settings.steps),
            ControlSpec(name="strength", kind=ControlKind.FLOAT, minimum=0.05, maximum=1, default=settings.strength),
            ControlSpec(name="guidance_scale", kind=ControlKind.FLOAT, minimum=0, maximum=20, default=7.5),
        ), max_candidates=1, supports_negative_prompt=True, supports_seed=True)
        self._worker: HailoWorker | None = None
        self._host: dict[str, Any] = {}  # Tokenizer, text encoder, image encoder, and scheduler on the host, once loaded

    @classmethod
    def from_settings(cls, settings: Settings) -> "HailoImageGenerator":
        """
        Create the backend from the models folder and the [generator.hailo] options, without loading anything.
        """
        return cls(settings.models.dir, settings.generator.hailo)

    @property
    def capabilities(self) -> GeneratorCapabilities:
        """
        Return the step count, strength, and prompt strength the backend takes.
        """
        return self._capabilities

    def describe(self) -> str:
        """
        Say that the experimental Hailo backend runs.
        """
        return "Using the experimental Hailo backend: SD 1.5 image-to-image from the sketch on a Hailo-10H."

    def close(self) -> None:
        """
        Stop the device worker and release the host's models.
        """
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._host = {}

    @property
    def identity(self) -> BackendIdentity:
        """
        Return the backend identity with the host model's local revision and the Hailo device package.
        """
        return self._identify_backend()

    def _identify_backend(self) -> BackendIdentity:
        """
        Identify the backend with the host model's local revision and the device package.
        """
        revision = local_revision(self._model_dir / BASE_MODEL.folder)
        model_id = f"{BASE_MODEL.repo_id}@{revision} + Hailo SD 1.5 HEFs (HailoRT 5.0.1)"
        return BackendIdentity(adapter=ADAPTER_NAME, adapter_version="1", execution=ExecutionKind.LOCAL_WORKER, model_id=model_id)

    def _load(self) -> float:
        """
        Load the host models and start the device worker, returning the seconds it took.
        """
        # Import the libraries only when the backend first runs, so choosing another backend never loads them.
        import torch

        from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
        from diffusers.schedulers.scheduling_euler_discrete import EulerDiscreteScheduler
        from transformers import CLIPTextModel, CLIPTokenizer

        started = time.perf_counter()
        folder = self._model_dir / BASE_MODEL.folder
        self._host = {
            "torch": torch,
            "tokenizer": CLIPTokenizer.from_pretrained(folder / "tokenizer"),
            "text_model": CLIPTextModel.from_pretrained(folder / "text_encoder").eval(),
            "vae": AutoencoderKL.from_pretrained(folder / "vae").eval(),
            "scheduler": EulerDiscreteScheduler.from_pretrained(folder / "scheduler"),
        }
        self._worker = HailoWorker(self._settings.worker_python, self._model_dir / HEF_FOLDER)
        return time.perf_counter() - started

    def _encode_prompts(self, negative_prompt: str, prompt: str) -> np.ndarray:
        """
        Encode the negative and positive prompts with the CLIP text encoder on the host.
        """
        tokenizer, torch = self._host["tokenizer"], self._host["torch"]
        ids = tokenizer([negative_prompt, prompt], padding="max_length", max_length=TOKENS, truncation=True,
                        return_tensors="pt").input_ids
        with torch.no_grad():
            return self._host["text_model"](ids).last_hidden_state.numpy()

    def _encode_sketch(self, square: np.ndarray) -> Any:
        """
        Encode the padded grayscale sketch into a scaled latent with the PyTorch image encoder on the host.
        """
        torch = self._host["torch"]
        rgb = torch.from_numpy(np.repeat(square[None], 3, 0).astype(np.float32) / 127.5 - 1)[None]
        with torch.no_grad():
            return self._host["vae"].encode(rgb).latent_dist.mean * LATENT_SCALE

    def _denoise(self, latents: Any, texts: np.ndarray, start_index: int, guidance_scale: float) -> Any:
        """
        Run the schedule's steps from start_index on the device UNet with classifier-free guidance, waiting at each step
        while generation is paused.
        """
        torch, scheduler, worker = self._host["torch"], self._host["scheduler"], self._worker
        assert worker is not None, "Hailo worker must be loaded before denoising."
        for timestep in scheduler.timesteps[start_index:]:
            pass_step()
            scaled = scheduler.scale_model_input(latents, timestep)[0].permute(1, 2, 0).numpy()
            noise = worker.run("unet", input_layer1=np.stack([scaled] * 2),
                               input_layer2=np.stack([embed_timestep(float(timestep))] * 2)[:, None, None],
                               input_layer3=texts[:, None])
            negative, positive = (torch.from_numpy(noise[index].reshape(64, 64, 4)).permute(2, 0, 1)[None] for index in (0, 1))
            latents = scheduler.step(negative + guidance_scale * (positive - negative), timestep, latents).prev_sample
        return latents

    def _make_image(self, gray: np.ndarray, request: GenerationRequest, controls: dict[str, Any], seed: int) -> np.ndarray:
        """
        Make one RGB image of the sketch's size, by SDEdit from its padded latent.
        """
        # Noise the sketch's latent to the strength, so the last share of the schedule redraws it.
        torch, scheduler = self._host["torch"], self._host["scheduler"]
        square, (top, left) = pad_to_square(gray)
        texts = self._encode_prompts(request.guidance.negative_prompt or "", request.guidance.prompt)
        steps = int(controls["steps"])
        scheduler.set_timesteps(steps)
        start_index = steps - max(1, round(steps * float(controls["strength"])))
        noise = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(seed))
        latents = scheduler.add_noise(self._encode_sketch(square), noise, scheduler.timesteps[start_index:start_index + 1])
        latents = self._denoise(latents, texts, start_index, float(controls["guidance_scale"]))

        # The device decoder takes the scaled latent in NHWC and returns values from -1 to 1.
        worker = self._worker
        assert worker is not None, "Hailo worker must be loaded before decoding."
        decoded = worker.run("decode", input_layer1=latents[0].permute(1, 2, 0).numpy()[None])
        square_rgb = np.clip((decoded.reshape(SIDE_PIXELS, SIDE_PIXELS, 3) + 1) * 127.5, 0, 255).astype(np.uint8)
        return square_rgb[top:top + gray.shape[0], left:left + gray.shape[1]]

    def generate(self, request: GenerationRequest, sketch_payload: bytes) -> GenerationOutput:
        """
        Validate the request and make one image from the sketch on the Hailo-10H.

        Args:
            request (GenerationRequest): Request to generate from.
            sketch_payload (bytes): Encoded bytes of the request's sketch image.

        Returns:
            GenerationOutput: The image, its PNG bytes, and the load time when this call loaded the models.
        """
        # Refuse bytes that are not the requested sketch, then validate before the slow load.
        if hashlib.sha256(sketch_payload).hexdigest() != request.sketch.sha256:
            raise InvalidSketchError(f"Sketch bytes do not match {request.sketch.path}. Pass the requested sketch's bytes.")

        validate_request(request, self._capabilities)
        defaults = {spec.name: spec.default for spec in self._capabilities.controls if spec.default is not None}
        controls: dict[str, ControlValue] = defaults | dict(request.guidance.controls)
        gray = cv2.imdecode(np.frombuffer(sketch_payload, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise InvalidSketchError(f"{request.sketch.path} cannot be decoded as an image.")

        # Load on first use, then make the image from the given or a drawn seed, recorded so it can be regenerated.
        load_seconds = self._load() if self._worker is None else None
        seed = request.seed if request.seed is not None else random.randrange(2**31)
        rgb = self._make_image(gray, request, controls, seed)

        # Encode the image as the candidate and record every setting it used.
        payload = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
        image = ImageRef(path="candidates/candidate-1.png", width=rgb.shape[1], height=rgb.shape[0], mode=ColorMode.RGB,
                         media_type="image/png", sha256=hashlib.sha256(payload).hexdigest())
        settings: dict[str, ControlValue] = {
            "scheduler": "EulerDiscreteScheduler",
            "resolution": f"{SIDE_PIXELS}x{SIDE_PIXELS}",
            "seeds": str(seed),
            "device": "hailo-10h",
            "text_encoder_device": "cpu",
            "prompt_truncated": len(self._host["tokenizer"](request.guidance.prompt).input_ids) > TOKENS,
        }
        effective = EffectiveSettings(prompt=request.guidance.prompt, negative_prompt=request.guidance.negative_prompt,
                                      controls=controls | settings)
        result = GenerationResult(candidates=(Candidate(id=uuid.uuid4().hex, index=0, image=image, seed=seed),),
                                  backend=self._identify_backend(), effective=effective)
        return GenerationOutput(result=result, payloads={image.path: payload}, load_seconds=load_seconds)


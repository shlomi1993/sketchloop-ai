"""
Candidate generator interface for hidden whole-sketch candidates, with its request and result records and errors.
"""

import cv2
import hashlib
import numpy as np

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from sketchloop.domain import (BackendIdentity, ColorMode, EffectiveSettings, ImageRef, SketchLoopError, Unavailable, require,
                               require_duration)


INSTRUCTION_TEMPLATE: Final = "continuation-v2"  # Name recorded with every candidate, bumped when the wording changes
NEUTRAL_SUBJECT: Final = "this partial sketch"
NEUTRAL_PART: Final = "one small plausible next part"  # What to add when the Guidance prompt is empty
INSTRUCTION_RULES: Final = "Keep existing lines and viewpoint. Black outlines on white. Add only a small continuation."
MAX_SEED: Final = 2**31 - 1
MODEL_INPUT_FILE: Final = "input.png"
OUTPUT_FILE: Final = "output.png"
REQUIRED_CONTROLS: Final = ("instruction_template", "steps", "guidance", "width", "height")
PAD_GRID_PIXELS: Final = 64  # The fake pads its output up to this, as some models need


class CandidateGenerationError(SketchLoopError, RuntimeError):
    """
    Raised when the candidate model fails on one request.
    """
    pass  # The model failed on one request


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


def is_whole(value: object) -> bool:
    """
    Return whether the value is a non-negative int and not a bool.
    """
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_seed(value: object) -> bool:
    """
    Return whether the value is a whole number within the seed range.
    """
    return is_whole(value) and value <= MAX_SEED


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateRequest:
    """
    One request for a hidden candidate: the paper-frame strokes, both prompts, and the seed.
    """
    strokes: ImageRef  # Paper-frame strokes, black on white, mode L, at the drawing's canvas size
    prompt: str  # Initial prompt exactly as typed, the subject, possibly empty
    seed: int  # Seed drawn by the runner, an int from 0 to 2**31 - 1
    guidance: str = ""  # Guidance prompt version exactly as typed, possibly empty

    def __post_init__(self) -> None:
        """
        Validate the stroke mode, the prompt types, and the seed.
        """
        require(self.strokes.mode == ColorMode.L, f"Candidate strokes must be mode L, got {self.strokes.mode}.")
        require(isinstance(self.prompt, str), "Candidate prompt must be text, possibly empty.")
        require(isinstance(self.guidance, str), "Candidate guidance must be text, possibly empty.")
        require(is_seed(self.seed), f"Candidate seed must be an int from 0 to {MAX_SEED}, got {self.seed!r}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedCandidate:
    """
    A hidden candidate as the model made it, with its exact input, output, settings, timings, and memory.
    """
    generator: BackendIdentity  # Adapter, version, execution kind, and model ID with revision
    effective: EffectiveSettings  # prompt holds the exact instruction, controls every setting used
    seed: int  # Seed actually used
    model_input: ImageRef  # Image the model received, path "input.png", mode L
    output: ImageRef  # Model output as returned, path "output.png"
    canvas_box: tuple[int, int, int, int]  # Left, top, width, and height of the canvas inside output
    timings_seconds: Mapping[str, float]  # Duration by stage, always with "generation"
    peak_memory_bytes: int | Unavailable  # Peak model memory of this call, unavailable for the fake
    payloads: Mapping[str, bytes]  # Bytes of input.png and output.png, checked against their checksums
    preserves_layout: bool = False  # Whether the canvas inside output keeps the strokes' layout, so it needs no alignment

    def __post_init__(self) -> None:
        """
        Validate the seed, the canvas box, the timings, the peak memory, and the payload checksums.
        """
        # The seed, the images, and the settings say exactly what the model received and used.
        require(is_seed(self.seed), f"Candidate seed must be an int from 0 to {MAX_SEED}, got {self.seed!r}.")
        require(self.model_input.mode == ColorMode.L, f"Candidate model input must be mode L, got {self.model_input.mode}.")
        missing = [name for name in REQUIRED_CONTROLS if name not in self.effective.controls]
        require(not missing, f"Candidate effective controls lack {', '.join(missing)}.")

        # The canvas box is four ints with a positive size inside the output.
        object.__setattr__(self, "canvas_box", tuple(self.canvas_box))
        is_box = len(self.canvas_box) == 4 and all(isinstance(value, int) and value >= 0 for value in self.canvas_box)
        left, top, width, height = self.canvas_box if is_box else (0, 0, 0, 0)
        inside = width >= 1 and height >= 1 and left + width <= self.output.width and top + height <= self.output.height
        require(is_box and inside, f"Candidate canvas box {self.canvas_box} must lie inside the {self.output.width}x{self.output.height} output.")  # noqa: E501

        # Generation time is always measured, and peak memory is bytes or unavailable.
        require("generation" in self.timings_seconds, "Candidate timings need a generation time.")
        for stage, seconds in self.timings_seconds.items():
            require_duration(seconds, f"Candidate {stage} time")
        object.__setattr__(self, "timings_seconds", MappingProxyType(dict(self.timings_seconds)))
        memory = self.peak_memory_bytes
        valid_memory = isinstance(memory, Unavailable) or is_whole(memory)
        require(valid_memory, f"Candidate peak_memory_bytes must be an int >= 0 or unavailable, got {memory!r}.")

        # Exactly the input and output bytes are held, and each matches its checksum.
        object.__setattr__(self, "payloads", MappingProxyType(dict(self.payloads)))
        images = {image.path: image for image in (self.model_input, self.output)}
        require(set(self.payloads) == set(images), f"Payload keys must equal {sorted(images)}, got {sorted(self.payloads)}.")
        for path, payload in self.payloads.items():
            require(hashlib.sha256(payload).hexdigest() == images[path].sha256, f"Payload {path} fails its checksum.")


def pad_to_grid(side: int) -> int:
    """
    Round a side length up to the next multiple of the padding grid.
    """
    return -(-side // PAD_GRID_PIXELS) * PAD_GRID_PIXELS


def encode_png(image: np.ndarray, path: str) -> tuple[ImageRef, bytes]:
    """
    Encode a grayscale image as PNG and describe it at the given relative path.

    Args:
        image (np.ndarray): Grayscale image to encode.
        path (str): Relative path the image is recorded under.

    Returns:
        tuple[ImageRef, bytes]: The image reference with its checksum, and the PNG bytes.
    """
    payload = cv2.imencode(".png", image)[1].tobytes()
    height, width = image.shape
    image_ref = ImageRef(path=path, width=width, height=height, mode=ColorMode.L, media_type="image/png",
                         sha256=hashlib.sha256(payload).hexdigest())
    return image_ref, payload


def decode_strokes(request: CandidateRequest, strokes_payload: bytes) -> np.ndarray:
    """
    Decode the request's stroke bytes after checking they match its checksum and size.

    Args:
        request (CandidateRequest): Request the strokes belong to.
        strokes_payload (bytes): Encoded stroke image bytes.

    Returns:
        np.ndarray: The strokes as a grayscale image.
    """
    # Refuse bytes other than the request's, since the record would then describe another image.
    if hashlib.sha256(strokes_payload).hexdigest() != request.strokes.sha256:
        raise CandidateGenerationError("Candidate strokes fail their checksum. Capture the paper again and retry.")

    gray = cv2.imdecode(np.frombuffer(strokes_payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (request.strokes.height, request.strokes.width):
        raise CandidateGenerationError("Candidate strokes cannot be decoded at the requested size. Capture again and retry.")

    return gray


def check_candidate_fits_request(candidate: GeneratedCandidate, request: CandidateRequest) -> None:
    """
    Refuse a candidate that used another seed or holds a canvas of another size than the request.

    Args:
        candidate (GeneratedCandidate): Candidate the generator returned.
        request (CandidateRequest): Request it answers.

    Returns:
        None: No return value.
    """
    # A candidate answers the request when it used its seed and holds a canvas of its size.
    if candidate.seed != request.seed:
        raise CandidateGenerationError(f"Candidate used seed {candidate.seed}, not the requested {request.seed}. Retry it.")

    _, _, width, height = candidate.canvas_box
    expected = (request.strokes.width, request.strokes.height)
    if (width, height) != expected:
        raise CandidateGenerationError(f"Candidate canvas is {width}x{height}, not the requested {expected[0]}x{expected[1]}. Retry the request.")  # noqa: E501


class CandidateGenerator(ABC):
    """
    Interface for a model that makes hidden whole-sketch candidates from the strokes and prompts.
    """

    @property
    @abstractmethod
    def identity(self) -> BackendIdentity:
        """
        Return the adapter, version, execution kind, and model that make the candidates.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        """
        Return a one-sentence description of the generator for the page.
        """
        ...

    def start(self) -> None:
        """
        Load the model before the first request, doing nothing by default.
        """
        return None

    @abstractmethod
    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Make one candidate from the strokes and prompts in the request.

        Args:
            request (CandidateRequest): Strokes reference, prompts, and seed.
            strokes_payload (bytes): Encoded stroke image bytes matching the request.

        Returns:
            GeneratedCandidate: The candidate with its model input, output, and provenance.
        """
        ...

    def close(self) -> None:
        """
        Release the model, doing nothing by default.
        """
        return None

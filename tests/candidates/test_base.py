"""
Tests of the candidate generator contract: requests, generated candidates, and the continuation instruction.
"""

import hashlib
import pytest

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from sketchloop.candidates import CandidateGenerationError, CandidateRequest, GeneratedCandidate, check_candidate_fits_request
from sketchloop.candidates.generators.fake import INSTRUCTION_TEMPLATE, build_instruction
from sketchloop.domain import (BackendIdentity, ColorMode, EffectiveSettings, ExecutionKind, ImageRef, InvalidRecordError,
                               Unavailable)


INPUT_BYTES = b"input bytes"
OUTPUT_BYTES = b"output bytes"


def make_image(path: str, payload: bytes, width: int = 512, height: int = 384, mode: ColorMode = ColorMode.L) -> ImageRef:
    """
    Describe test bytes as a PNG image of the given size.
    """
    return ImageRef(path=path, width=width, height=height, mode=mode, media_type="image/png",
                    sha256=hashlib.sha256(payload).hexdigest())


def make_candidate(**changes: Any) -> GeneratedCandidate:
    """
    Build a valid generated candidate for a 512x360 canvas, with optional field overrides.
    """
    controls = {"instruction_template": INSTRUCTION_TEMPLATE, "steps": 4, "guidance": 1.0, "width": 512, "height": 384}
    fields = {
        "generator": BackendIdentity(adapter="test", adapter_version="1", execution=ExecutionKind.LOCAL_WORKER, model_id="m@1"),
        "effective": EffectiveSettings(prompt=build_instruction("a car"), negative_prompt=None, controls=controls),
        "seed": 7,
        "model_input": make_image("input.png", INPUT_BYTES),
        "output": make_image("output.png", OUTPUT_BYTES, mode=ColorMode.RGB),
        "canvas_box": (0, 0, 512, 360),
        "timings_seconds": {"generation": 14.1, "worker_roundtrip": 14.4},
        "peak_memory_bytes": 4_300_000_000,
        "payloads": {"input.png": INPUT_BYTES, "output.png": OUTPUT_BYTES},
    }
    return GeneratedCandidate(**(fields | changes))


@pytest.mark.sanity
@pytest.mark.parametrize(("initial_prompt", "guidance_prompt", "expected_request"), [
    ("", "", "one small plausible next part to this partial sketch."),
    ("   ", "  ", "one small plausible next part to this partial sketch."),
    ("  a car, side view ", "", "one small plausible next part to this partial sketch of a car, side view."),
    ("a car, side view", " two round wheels ", "two round wheels to this partial sketch of a car, side view."),
])
def test_build_instruction_names_the_prompts_only_when_given(initial_prompt: str, guidance_prompt: str,
                                                             expected_request: str) -> None:
    """
    The instruction keeps the trial's wording, naming the Initial prompt as the subject and the guidance as the part to add.
    """
    instruction = build_instruction(initial_prompt, guidance_prompt)

    # The request sentence names what to add and to what, and the fixed rules follow unchanged.
    expected = (f"Add {expected_request} Keep existing lines and viewpoint. "
                "Black outlines on white. Add only a small continuation.")
    assert instruction == expected, f"Unexpected instruction {instruction!r}"


@pytest.mark.sanity
def test_candidate_records_refuse_broken_fields(read_refusal: Callable[..., str]) -> None:
    """
    A request needs grayscale strokes and a seed from 0 to 2**31 - 1, and a candidate's payloads match their checksums, its
    canvas box lies inside the output, and its settings are complete.
    """
    request_fields = {"strokes": make_image("strokes.png", b"x", height=360), "prompt": "", "seed": 0}
    request_changes = [
        ({"seed": -1}, "seed"),
        ({"seed": 2**31}, "seed"),
        ({"strokes": make_image("strokes.png", b"x", mode=ColorMode.RGB)}, "mode L"),
    ]
    candidate_changes = [
        ({"payloads": {"input.png": INPUT_BYTES, "output.png": b"changed"}}, "checksum"),
        ({"payloads": {"input.png": INPUT_BYTES}}, "Payload keys"),
        ({"canvas_box": (0, 30, 512, 360)}, "inside"),
        ({"canvas_box": (0, 0, 0, 360)}, "inside"),
        ({"effective": EffectiveSettings(prompt="x", negative_prompt=None, controls={"steps": 4})}, "controls"),
        ({"model_input": make_image("input.png", INPUT_BYTES, mode=ColorMode.RGB)}, "mode L"),
    ]

    # Each broken request field is refused and named.
    for changes, message in request_changes:
        refusal = read_refusal(lambda: CandidateRequest(**(request_fields | changes)), InvalidRecordError)
        assert message in refusal, f"Expected {message!r} for request {changes}, got {refusal!r}"

    # Each broken candidate field is refused and named.
    for changes, message in candidate_changes:
        refusal = read_refusal(lambda: make_candidate(**changes), InvalidRecordError)
        assert message in refusal, f"Expected {message!r} for candidate {list(changes)}, got {refusal!r}"


@pytest.mark.sanity
def test_candidate_must_fit_its_request() -> None:
    """
    A candidate whose canvas box differs from the request's canvas size is refused, and a matching one passes.
    """
    request = CandidateRequest(strokes=make_image("strokes.png", b"x", height=360), prompt="", seed=7)
    candidate = make_candidate(peak_memory_bytes=Unavailable("fake"))
    check_candidate_fits_request(candidate, request)

    # A box of another size, or another seed, does not answer this request.
    with pytest.raises(CandidateGenerationError, match="512x384"):
        check_candidate_fits_request(replace(candidate, canvas_box=(0, 0, 512, 384)), request)
    with pytest.raises(CandidateGenerationError, match="seed"):
        check_candidate_fits_request(replace(candidate, seed=8), request)

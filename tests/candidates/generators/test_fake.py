"""
Tests of the deterministic fake candidate generator, which redraws the strokes at a known scale and shift.
"""

import cv2
import hashlib
import numpy as np
import pytest

from sketchloop.candidates import CandidateGenerationError, CandidateRequest
from sketchloop.candidates.generators.fake import FakeCandidateGenerator, build_instruction, describe_fake_transform
from sketchloop.domain import ColorMode, ExecutionKind, ImageRef
from sketchloop.preprocessing import decode_grayscale


def encode_strokes(width: int = 512, height: int = 360) -> tuple[ImageRef, bytes]:
    """
    Encode a white canvas with a black rectangle outline near its centre, and describe it.
    """
    canvas = np.full((height, width), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (200, 120), (300, 200), 0, 3)
    payload = cv2.imencode(".png", canvas)[1].tobytes()
    image = ImageRef(path="strokes.png", width=width, height=height, mode=ColorMode.L, media_type="image/png",
                     sha256=hashlib.sha256(payload).hexdigest())
    return image, payload


def decode_output(payload: bytes) -> np.ndarray:
    """
    Decode output bytes to a grayscale array.
    """
    return decode_grayscale(payload)


@pytest.mark.sanity
@pytest.mark.parametrize(("width", "height", "padded"), [(512, 360, (512, 384)), (360, 512, (384, 512))])
def test_fake_redraws_strokes_with_known_transform(width: int, height: int, padded: tuple[int, int]) -> None:
    """
    The fake is deterministic per seed, labeled fake, padded to the 64 px grid, and moves the strokes by its stated transform.
    """
    image, payload = encode_strokes(width, height)
    request = CandidateRequest(strokes=image, prompt="a car", seed=12)
    generator = FakeCandidateGenerator()
    first, again = generator.generate(request, payload), generator.generate(request, payload)

    # The same seed gives the same bytes, and the record says what made them and how they fit the canvas.
    assert first.payloads == again.payloads, "The fake must be deterministic for one seed"
    assert first.generator.execution == ExecutionKind.FAKE and first.seed == 12, f"Unexpected identity {first.generator}"
    assert (first.output.width, first.output.height) == padded, f"Expected the padded size {padded}, got {first.output}"
    assert first.canvas_box == (0, 0, width, height), f"Unexpected canvas box {first.canvas_box}"
    assert first.effective.prompt == build_instruction("a car"), f"Unexpected instruction {first.effective.prompt!r}"

    # The rectangle's top-left stroke corner lands where the stated scale and shift put it.
    scale, shift_x, shift_y = describe_fake_transform(12)
    output = decode_output(first.payloads["output.png"])
    rows, columns = np.nonzero(output[:height, :width] < 128)
    expected = (200 * scale + shift_x, 120 * scale + shift_y)
    corner = (columns.min(), rows.min())
    assert abs(corner[0] - expected[0]) <= 2 and abs(corner[1] - expected[1]) <= 2, f"Corner {corner}, expected {expected}"


@pytest.mark.sanity
def test_fake_refuses_strokes_that_do_not_match_the_request() -> None:
    """
    Bytes that fail the request's checksum are refused before any drawing.
    """
    image, payload = encode_strokes()

    # Changed bytes fail their checksum.
    with pytest.raises(CandidateGenerationError, match="checksum"):
        FakeCandidateGenerator().generate(CandidateRequest(strokes=image, prompt="", seed=1), payload + b"x")

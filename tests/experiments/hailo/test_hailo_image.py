"""
Tests of the experimental hailo-image backend, which need a Hailo-10H, its HailoRT Python, and the downloaded models.
"""

import cv2
import numpy as np
import pytest

from dataclasses import replace

from repository_paths import MODELS_DIR, REPOSITORY_ROOT
from sketchloop.candidates import CandidateRequest, encode_png
from sketchloop.candidates.generators.sketch_to_image import SketchToImageCandidateGenerator
from sketchloop.experiments.hailo.hailo_image import HailoImageGenerator
from sketchloop.settings import load_settings


@pytest.mark.model
def test_hailo_image_makes_a_candidate_over_a_portrait_sketch() -> None:
    """
    A portrait chair sketch becomes one RGB hidden image of the paper's size, made on the Hailo-10H.
    """
    # Read the worker's Python from hailo.toml, with fewer steps to keep the test short.
    settings = replace(load_settings(REPOSITORY_ROOT / "configs" / "hailo.toml").generator.hailo, steps=8)
    if not settings.worker_python.exists():
        pytest.skip("hailo.toml names no installed HailoRT Python. See docs/insights/hailo-accelerator.md.")

    # A chair outline on a portrait sheet, which the backend pads to its square latent and crops back.
    strokes = np.full((512, 360), 255, np.uint8)
    cv2.rectangle(strokes, (100, 250), (260, 300), 40, 3)
    cv2.line(strokes, (110, 300), (110, 420), 40, 3)
    cv2.line(strokes, (250, 300), (250, 420), 40, 3)
    strokes_ref, payload = encode_png(strokes, "strokes.png")
    generator = SketchToImageCandidateGenerator(HailoImageGenerator(MODELS_DIR, settings))
    candidate = generator.generate(CandidateRequest(strokes=strokes_ref, prompt="a wooden chair", seed=0), payload)

    # The image covers the paper exactly, is labeled as a local worker, and is not blank.
    image = cv2.imdecode(np.frombuffer(candidate.payloads[candidate.output.path], np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[:2] == (512, 360), f"Expected a 360x512 image, got {image.shape}"
    assert candidate.generator.execution == "local_worker", f"Unexpected execution {candidate.generator.execution}"
    assert image.std() > 5, "The image must not be uniform"

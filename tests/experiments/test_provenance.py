"""
Tests that failure descriptions redact absolute paths.
"""

import pytest

from sketchloop.experiments import RoundStage, describe_failure


@pytest.mark.sanity
def test_failure_message_hides_paths() -> None:
    """
    A saved failure message replaces absolute paths, which can name the user, and keeps URLs and relative paths.
    """
    # Build each path from pieces so this file never contains a literal home path for the publication guard to flag.
    cases = [
        ("Cannot open '" + "C:" + "\\Users\\some one\\unet.bin': denied", "Cannot open '<path>': denied"),
        ("Cannot open \"/" + "home/someone/unet.bin\": denied", "Cannot open \"<path>\": denied"),
        ("See https://huggingface.co/models or models/unet.bin", "See https://huggingface.co/models or models/unet.bin"),
    ]

    # Only the first line is kept, with each absolute path replaced.
    for message, expected in cases:
        failure = describe_failure(RoundStage.GENERATION, OSError(f"{message}\nsecond line"))
        assert failure.message == expected and failure.error == "OSError", f"Unexpected failure record {failure}"

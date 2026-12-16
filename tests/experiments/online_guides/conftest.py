"""
Shared fixtures of the online guide tests: stand-in commands, a polling helper, and the scenario every guide must pass.
"""

import cv2
import json
import numpy as np
import pytest
import sys
import time

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from sketchloop.app import GUIDE_LASSO_MESSAGE, AppController
from sketchloop.backends.fake import FakeGenerator
from sketchloop.domain import SketchLoopError
from sketchloop.experiments import FolderStore, StudyCondition
from sketchloop.guide import GuideFactory
from sketchloop.reveal import InvalidLassoError


LOWER_LASSO: Final = ((170, 225), (330, 225), (330, 340), (170, 340))  # Below the sheet's rectangle
LINE_REPLY: Final = json.dumps({"sketching": "pausing", "note": "n", "remove": [], "show": [
    {"id": "s1", "label": "wheel", "shapes": [{"polyline": [[20, 300], [490, 300]]}]}]})


def poll_until(check: Callable[[], bool]) -> bool:
    """
    Poll the check for up to 10 s and return whether it became true.
    """
    deadline = time.monotonic() + 10
    while not check() and time.monotonic() < deadline:
        time.sleep(0.02)

    return check()


@pytest.fixture
def wait_until() -> Callable[[Callable[[], bool]], bool]:
    """
    Provide the helper that polls a check until it becomes true.
    """
    return poll_until


FAKE_CLAUDE_SCRIPT: Final = '''
import json, sys
replies = json.load(open(sys.argv[1]))
with open(sys.argv[2], "a") as received:
    for index, line in enumerate(sys.stdin):
        content = json.loads(line)["message"]["content"]
        received.write(json.dumps([block.get("text") for block in content if block["type"] == "text"]) + "\\n")
        received.flush()
        print(json.dumps({"type": "system"}), flush=True)
        result = {"type": "result", "result": replies[min(index, len(replies) - 1)], "is_error": False, "duration_api_ms": 1}
        print(json.dumps(result), flush=True)
'''


@pytest.fixture(name="fake_claude")
def provide_fake_claude(tmp_path: Path) -> Callable[[Sequence[str]], tuple[list[str], Path]]:
    """
    Provide a function that makes a stand-in claude command answering each turn with the next canned reply, the last one
    repeated, and the file where it writes each turn's texts as a JSON line.
    """
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLAUDE_SCRIPT)

    def make_fake_claude(replies: Sequence[str]) -> tuple[list[str], Path]:
        """
        Write the replies and return the command and the received texts' file.
        """
        replies_path, received = tmp_path / "replies.json", tmp_path / "received.jsonl"
        replies_path.write_text(json.dumps(list(replies)))
        return [sys.executable, str(script), str(replies_path), str(received)], received

    return make_fake_claude


@pytest.fixture
def check_guide_in_app(tmp_path: Path, sheet_frame: np.ndarray) -> Callable[[GuideFactory, str, Path], None]:
    """
    Provide the scenario every guide must pass in the app, for a guide whose stand-in command always replies LINE_REPLY.
    """
    def check_guide(make_guide: GuideFactory, warning: str, received: Path) -> None:
        """
        Check that the guide replaces hidden candidates on the preview, a lasso, a right click, and every page button.
        """
        controller = AppController(FakeGenerator(), FolderStore(tmp_path / "runs"), guide_factory=make_guide,
                                   guide_warning=warning)

        # A remote guide is refused before a real study drawing is opened or any frame is sent.
        with pytest.raises(SketchLoopError, match="disabled for study"):
            controller.start_drawing("study", StudyCondition.AI, initial_prompt="a car")
        controller.start_drawing("p1", initial_prompt="a car")
        try:
            controller.preview_guided_sketch(sheet_frame, 0)
            shown = poll_until(lambda: controller.describe_candidates().visible_reveals == 1)
            payload = controller.preview_guided_sketch(sheet_frame, 0)
            preview = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)

            # The suggestion's line shows in color on the preview, and the status reports the guide with its warning.
            status = controller.describe_candidates()
            blue, green, red = (int(level) for level in preview[300, 250])
            assert shown and status.guided and red > blue + 60, f"Expected a reddish line, got {(red, green, blue)}"
            assert controller.list_stand_in_warnings() == (warning,), "Expected the guide's own privacy warning"

            # A lasso explains how to ask the guide, and a right click on the line hides it.
            with pytest.raises(InvalidLassoError, match=GUIDE_LASSO_MESSAGE):
                controller.reveal_in_lasso(sheet_frame, "webcam", rotation=0, points=LOWER_LASSO, experiment="p1",
                                           drawing_number=1)
            hidden = controller.hide_piece_at(250, 302, experiment="p1", drawing_number=1)
            assert hidden == 1 and controller.describe_candidates().visible_reveals == 0, "Expected the right click to hide it"

            # The controller methods route Pause, Guidance, Suggest, and Reset to the guide.
            controller.set_generation_paused(True)
            controller.save_guidance_prompt("curved armrests", experiment="p1", drawing_number=1)
            controller.request_guide_suggestion("p1", 1)
            controller.reset_suggestions("p1", 1)
            controller.set_generation_paused(False)
            delivered = poll_until(lambda: received.exists() and "Reset Suggestions" in received.read_text())
            assert delivered and "pressed Suggest" in received.read_text(), "The guide did not receive the page events"
        finally:
            controller.finish_drawing(sheet_frame, "webcam", rotation=0)

        # Finishing closes the guide, whose log sits in the drawing's folder.
        assert (tmp_path / "runs" / "p1" / "drawing-1" / "guide.json").exists(), "Expected the guide's log with the drawing"

    return check_guide


@pytest.fixture
def line_reply() -> str:
    """
    Provide the reply that suggests one horizontal line, which check_guide_in_app expects from every turn.
    """
    return LINE_REPLY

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

from sketchloop.app import AppController
from sketchloop.app.frames import FrameInput
from sketchloop.app.suggestions import GUIDE_LASSO_MESSAGE
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates.reveal import InvalidLassoError
from sketchloop.domain import SketchLoopError, SketchSource
from sketchloop.experiments import FolderStore, StudyCondition
from sketchloop.guide import GuideFactory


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


FAKE_CODEX_SCRIPT: Final = '''
import json
import shutil
import subprocess
import sys

from pathlib import Path

if "--version" in sys.argv[4:]:
    print("codex-cli fake")
    raise SystemExit(0)

replies_path, received_path, images_root = (Path(value) for value in sys.argv[1:4])
recipes = json.loads(replies_path.read_text())
index = len(received_path.read_text().splitlines()) if received_path.exists() else 0
recipe = recipes[min(index, len(recipes) - 1)]
session = "00000000-0000-0000-0000-000000000001"
arguments = sys.argv[4:]
view = Path(arguments[arguments.index("--image") + 1])
entry = {
    "prompt": arguments[-1],
    "resumed": "resume" in arguments,
    "model": arguments[arguments.index("--model") + 1],
    "image_exists": view.exists(),
    "reference_exists": view.with_name("paper.png").exists(),
    "arguments": arguments,
}
with received_path.open("a") as stream:
    stream.write(json.dumps(entry) + "\\n")

reply = recipe["reply"]
delay = recipe.get("delay_seconds", 0)
if delay:
    subprocess.run([sys.executable, "-c", f"import time; time.sleep({float(delay)})"])
if recipe["image"] is not None:
    target = images_root / session / f"generated-{index}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(recipe["image"], target)
    reply = reply.replace('"$IMAGE"', json.dumps(str(target)))

print(json.dumps({"type": "thread.started", "thread_id": session}))
print(json.dumps({"type": "turn.started"}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": reply}}))
print(json.dumps({"type": "turn.completed"}))
'''


@pytest.fixture(name="fake_codex")
def provide_fake_codex(tmp_path: Path) -> Callable[..., tuple[list[str], Path, Path]]:
    """
    Provide a function that makes a stand-in codex command answering each turn with the next canned reply, image, and
    delay, with the file where it logs each turn's arguments and the folder that receives its images.
    """
    script = tmp_path / "fake_codex.py"
    script.write_text(FAKE_CODEX_SCRIPT)

    def make_fake_codex(replies: Sequence[str], images: Sequence[Path | None] = (),
                        delays_seconds: Sequence[float] = ()) -> tuple[list[str], Path, Path]:
        """
        Write the recipes outside the CLI's empty folder, so successive fake processes share one journal.
        """
        replies_path, received = tmp_path / "codex-replies.json", tmp_path / "codex-received.jsonl"
        images_root = tmp_path / "codex-images"
        recipes = [{"reply": reply, "image": str(images[index]) if index < len(images) and images[index] else None,
                    "delay_seconds": delays_seconds[index] if index < len(delays_seconds) else 0}
                   for index, reply in enumerate(replies)]
        replies_path.write_text(json.dumps(recipes))
        return [sys.executable, str(script), str(replies_path), str(received), str(images_root)], received, images_root

    return make_fake_codex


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
            assert payload is not None, "An open drawing must have a preview"
            preview = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)

            # The suggestion's line shows in color on the preview, and the status reports the guide with its warning.
            status = controller.describe_candidates()
            blue, green, red = (int(level) for level in preview[300, 250])
            assert shown and status.guided and red > blue + 60, f"Expected a reddish line, got {(red, green, blue)}"
            assert controller.list_stand_in_warnings() == (warning,), "Expected the guide's own privacy warning"

            # Codex routes circles and clicks to part requests. Other guides retain their explicit lasso refusal.
            controller.set_generation_paused(True)
            frame = FrameInput(sketch=sheet_frame, source=SketchSource.WEBCAM, rotation=0)
            if status.guided_focus:
                controller.reveal_in_lasso(frame, points=LOWER_LASSO, experiment="p1", drawing_number=1)
                controller.show_next_at(frame, x=250, y=300, experiment="p1", drawing_number=1)
            else:
                with pytest.raises(InvalidLassoError, match=GUIDE_LASSO_MESSAGE):
                    controller.reveal_in_lasso(frame, points=LOWER_LASSO, experiment="p1", drawing_number=1)

            hidden = controller.hide_piece_at(250, 302, experiment="p1", drawing_number=1)
            assert hidden == 1, "Expected the right click to hit the line"

            # The controller methods route Pause, Guidance, Suggest, and Reset to the guide.
            controller.set_generation_paused(True)
            controller.save_guidance_prompt("curved armrests", experiment="p1", drawing_number=1)
            controller.request_guide_suggestion("p1", 1)
            controller.reset_suggestions("p1", 1)
            controller.set_generation_paused(False)
            delivered = poll_until(lambda: received.exists() and "Reset Suggestions" in received.read_text())
            text = received.read_text() if delivered else ""
            assert "with a right click" in text and "pressed Suggest" in text, "The guide did not receive the page events"
            if status.guided_focus:
                assert "selected an area" in text, "The circle and click never reached the guide's next turn"
        finally:
            controller.finish_drawing(FrameInput(sketch=sheet_frame, source=SketchSource.WEBCAM, rotation=0))

        # Finishing closes the guide, whose log sits in the drawing's folder.
        assert (tmp_path / "runs" / "p1" / "drawing-1" / "guide.json").exists(), "Expected the guide's log with the drawing"

    return check_guide


@pytest.fixture
def line_reply() -> str:
    """
    Provide the reply that suggests one horizontal line, which check_guide_in_app expects from every turn.
    """
    return LINE_REPLY

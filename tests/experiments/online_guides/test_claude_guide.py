"""
Tests of the experimental Claude guide: reading replies, hitting suggestions, and taking turns with a stand-in command.
"""

import cv2
import json
import numpy as np
import pytest
import sys
import threading

from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sketchloop.experiments.online_guides import loop as guide_loop
from sketchloop.experiments.online_guides.claude_guide import (CLAUDE_WARNING, ClaudeGuide, GuideReply, GuideReplyError,
                                                               GuideShape, GuideSketching, GuideSuggestion,
                                                               draw_guide_overlay, find_suggestion_at, make_stroke_map,
                                                               parse_guide_reply, split_command, track_drawing, warp_shapes)
from sketchloop.preprocessing import make_paper_canvas


WHEEL_REPLY = json.dumps({"sketching": "pausing", "note": "The body is done.", "remove": [], "show": [
    {"id": "s1", "label": "front wheel", "shapes": [{"path": "M 120 230 A 30 30 0 1 0 180 230 A 30 30 0 1 0 120 230"}]}]})
EARLY_REMOVAL_REPLY = json.dumps({"sketching": "pausing", "note": "Rethinking.", "remove": [{"id": "s1", "reason": "outdated"}],
                                  "show": []})
WAIT_REPLY = json.dumps({"sketching": "drawing", "note": "Still drawing.", "remove": [], "show": []})


def make_guide(command: Sequence[str], folder: Path | None) -> ClaudeGuide:
    """
    Make a guide on a 512x360 canvas that takes turns quickly.
    """
    return ClaudeGuide(command, model="opus", initial_prompt="a car", canvas_size=(512, 360), folder=folder,
                       idle_seconds=0.05, min_turn_seconds=0.01)


@pytest.mark.sanity
def test_parse_guide_reply_clips_shapes_and_skips_undrawable_ones() -> None:
    """
    A reply wrapped in text is read, paths become sampled lines, strokes are clipped, and undrawable shapes go.
    """
    shapes = [{"polyline": [[-20, 10], [600, 400]]}, {"polyline": [[1, 2]]}, {"ellipse": [100, 100, 0, 5]}, {"star": 3},
              {"path": "M 10 10 C 10 50 50 50 50 10"}, {"path": "m 100 100 l 20 0 m 0 20 l 20 0"}]
    text = "Here it is: " + json.dumps({"sketching": "pausing", "note": "n", "remove": [{"id": "s0", "reason": "followed"}],
                                        "show": [{"id": "s1", "label": "wheel", "shapes": shapes},
                                                 {"id": "s2", "label": "empty", "shapes": [{"polyline": "bad"}]}]})
    reply = parse_guide_reply(text, 512, 360)

    # Only s1 survives, since s2 has no drawable shape.
    assert reply.sketching == GuideSketching.PAUSING and reply.remove == (("s0", "followed"),), f"Unexpected reply {reply}"
    assert [suggestion.id for suggestion in reply.show] == ["s1"], f"Expected only s1, got {reply.show}"

    # The line is clipped, the curve passes its midpoint, and the relative path gives two separate lines.
    line, curve, *moves = reply.show[0].shapes
    assert line == GuideShape(polyline=((0, 10), (511, 359))), f"Unexpected clipped line {line}"
    assert (30, 40) in curve.polyline and len(curve.polyline) > 10, f"Expected a sampled curve, got {curve.polyline}"
    assert [shape.polyline for shape in moves] == [((100, 100), (120, 100)), ((120, 120), (140, 120))], f"Got {moves}"


@pytest.mark.sanity
@pytest.mark.parametrize("text", ["no json here", '{"note": "no judgment"}', '{"sketching": "sleeping"}', "{broken"])
def test_parse_guide_reply_refuses_a_reply_without_a_judgment(text: str) -> None:
    """
    A reply that is not a JSON object with a known sketching judgment is refused.
    """
    with pytest.raises(GuideReplyError):
        parse_guide_reply(text, 512, 360)


@pytest.mark.sanity
@pytest.mark.parametrize("shape", [{"polyline": [["1e309", 2], [3, 4]]}, {"polyline": [["nan", 2], [3, 4]]},
                                   {"ellipse": [100, 100, "-inf", 5]}, {"ellipse": [1e300, 100, 5, 5]},
                                   {"path": "M 1e309 10 L 20 20"}, {"path": "M 10 10 A 1e-200 5 0 0 1 200 200"}])
def test_parse_guide_reply_skips_shapes_with_unusable_numbers(shape: dict[str, Any]) -> None:
    """
    A shape with an infinite, missing, or huge number, or one that breaks the arc arithmetic, is skipped beside a valid one.
    """
    text = json.dumps({"sketching": "pausing", "show": [{"id": "s1", "shapes": [shape, {"polyline": [[10, 10], [50, 50]]}]},
                                                        {"id": "s2", "shapes": [shape]}]})
    reply = parse_guide_reply(text, 512, 360)

    # Only the valid line of s1 is kept, and s2, with nothing drawable, is dropped.
    assert [suggestion.id for suggestion in reply.show] == ["s1"], f"Expected only s1, got {reply.show}"
    assert reply.show[0].shapes == (GuideShape(polyline=((10, 10), (50, 50))),), f"Got {reply.show[0].shapes}"


@pytest.mark.sanity
def test_suggestions_are_drawn_and_hit_within_reach() -> None:
    """
    The overlay draws a suggestion in its color, and a right click near its stroke hits it while one far off misses.
    """
    circle = parse_guide_reply(WHEEL_REPLY, 512, 360).show[0].shapes
    wheel = GuideSuggestion(id="s1", label="wheel", shapes=circle, color=(1, 2, 3))
    overlay = draw_guide_overlay([wheel], 512, 360)

    # The stroke on the circle is opaque in the suggestion's color, and there is no overlay without suggestions.
    assert overlay is not None and tuple(overlay[230, 180]) == (1, 2, 3, 255), f"Unexpected pixel {overlay[230, 180]}"
    assert draw_guide_overlay([], 512, 360) is None, "Expected no overlay without suggestions"

    # A click 6 px off the stroke hits, one in the circle's middle misses, and one off the canvas misses.
    hits = [find_suggestion_at([wheel], x, y, 512, 360) for x, y in ((186, 230), (150, 230), (600, 10))]
    assert hits == ["s1", None, None], f"Unexpected hits {hits}"


@pytest.mark.sanity
def test_tracking_keeps_suggestions_on_a_zoomed_and_shifted_drawing() -> None:
    """
    When the view zooms and shifts, tracking maps a suggestion's stroke to the same spot on the moved drawing.
    """
    reference = np.full((360, 512), 235, np.uint8)
    cv2.rectangle(reference, (150, 120), (330, 220), 60, 3)
    cv2.line(reference, (150, 220), (130, 300), 60, 3)
    cv2.line(reference, (330, 220), (350, 300), 60, 3)
    cv2.circle(reference, (240, 90), 25, 60, 3)
    moved = np.array([[1.2, 0, -30], [0, 1.2, -15]], dtype=np.float32)
    current = cv2.warpAffine(reference, moved, (512, 360), borderValue=235)
    warp = track_drawing(make_stroke_map(reference), make_stroke_map(current), None)

    # A stroke at a leg's foot lands where the moved drawing puts it, within 3 px.
    assert warp is not None, "Expected tracking to find the moved drawing"
    mapped = warp_shapes([GuideShape(polyline=((130, 300), (350, 300)))], warp)[0].polyline
    expected = ((126, 345), (390, 345))
    error = max(abs(a - b) for point, target in zip(mapped, expected) for a, b in zip(point, target))
    assert error <= 3, f"Expected {expected}, got {mapped}"


def test_guide_shows_suggestions_and_tells_claude_about_page_events(tmp_path: Path, sheet_frame: np.ndarray,
                                                                       fake_claude: Callable, wait_until: Callable) -> None:
    """
    A turn shows Claude's suggestion, an early removal is refused and reported, a right click hides it, Suggest reaches the
    next turn, and the log keeps both.
    """
    command, received = fake_claude([WHEEL_REPLY, EARLY_REMOVAL_REPLY, WAIT_REPLY])
    guide = make_guide(command, tmp_path / "drawing-1")
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        shown = wait_until(lambda: len(guide.list_suggestions()) == 1)

        # Claude's removal of the young suggestion in the second turn is refused and reported in the third.
        refused = wait_until(lambda: received.exists() and "The app kept s1" in received.read_text())
        assert refused and len(guide.list_suggestions()) == 1, "Expected s1 kept after an early removal"

        # The suggestion shows on the overlay, and a right click on its stroke hides it.
        assert shown and guide.draw_overlay() is not None, "Expected Claude's suggestion on screen"
        assert guide.dismiss_at(180, 230) == "s1" and guide.list_suggestions() == (), "Expected the right click to hide s1"

        # Suggest and the dismissal reach Claude in the next turn's text.
        guide.request_suggestion()
        told = wait_until(lambda: received.exists() and "pressed Suggest" in received.read_text())
        assert told and "hid s1 (front wheel)" in received.read_text(), f"Unexpected texts {received.read_text()}"
        assert wait_until(lambda: guide.describe().sketching), "Expected Claude's later judgment that the person draws"
    finally:
        guide.close()

    # The log keeps every turn's frame and the suggestion's end by the person.
    log = json.loads((tmp_path / "drawing-1" / "guide.json").read_text())
    assert log["suggestions"]["s1"]["removed_by"] == "person", f"Unexpected suggestion log {log['suggestions']}"
    frames = [turn["frame"] for turn in log["turns"]]
    assert all((tmp_path / "drawing-1" / frame).exists() for frame in frames), f"Missing frames among {frames}"


def test_guide_stops_after_failing_turns_in_a_row(sheet_frame: np.ndarray, wait_until: Callable) -> None:
    """
    A command that ends without answering fails each turn, and the guide stops after three with the problem named.
    """
    guide = make_guide([sys.executable, "-c", "import sys; sys.exit(3)"], None)
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        stopped = wait_until(lambda: guide.describe().stopped)
    finally:
        guide.close()

    # The guide gave up after three failed turns, naming the exit code.
    status = guide.describe()
    assert stopped and status.turns == 3, f"Expected a stop after 3 turns, got {status}"
    assert "exit code 3" in (status.problem or ""), f"Expected the exit code in the problem, got {status.problem}"


def test_guide_takes_the_next_turn_after_a_reply_with_unusable_numbers(sheet_frame: np.ndarray, fake_claude: Callable,
                                                                       wait_until: Callable) -> None:
    """
    A reply whose only shape holds an overflowing number shows nothing, and the next reply's suggestion still shows.
    """
    overflowing = json.dumps({"sketching": "pausing", "show": [{"id": "s0", "shapes": [{"polyline": [["1e309", 2], [3, 4]]}]}]})
    command, _ = fake_claude([overflowing, WHEEL_REPLY])
    guide = make_guide(command, None)
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        guide.request_suggestion()
        shown = wait_until(lambda: [suggestion.id for suggestion in guide.list_suggestions()] == ["s1"])
    finally:
        guide.close()

    # The second turn showed its wheel, and neither turn left a problem.
    status = guide.describe()
    assert shown and status.turns >= 2, f"Expected s1 shown after two turns, got {status}"
    assert status.problem is None and not status.stopped, f"Expected no problem, got {status}"


def test_guide_stops_after_unexpected_errors_without_thinking_forever(sheet_frame: np.ndarray, fake_claude: Callable,
                                                                        wait_until: Callable,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An unexpected error while reading replies fails each turn, and the guide stops after three, no longer thinking.
    """
    def fail_to_read(*arguments: object) -> None:
        """
        Fail as a bug in reading a reply would.
        """
        raise OverflowError("cannot convert float infinity to integer")

    command, _ = fake_claude([WAIT_REPLY])
    guide = make_guide(command, None)
    monkeypatch.setattr(guide, "_read_reply", fail_to_read)
    guide.start_thread()
    try:
        guide.observe(make_paper_canvas(sheet_frame, 0, 512, 360))
        stopped = wait_until(lambda: guide.describe().stopped)
    finally:
        guide.close()

    # The guide gave up after three failed turns, naming the error, and shows no turn in progress.
    status = guide.describe()
    assert stopped and status.turns == 3, f"Expected a stop after 3 turns, got {status}"
    assert "Unexpected OverflowError" in (status.problem or ""), f"Expected the error in the problem, got {status.problem}"
    assert status.thinking_seconds is None, f"Expected no turn in progress, got {status.thinking_seconds}"


@pytest.mark.sanity
def test_claude_guide_replaces_hidden_candidates_in_the_app(fake_claude: Callable, line_reply: str,
                                                            check_guide_in_app: Callable) -> None:
    """
    The app shows the Claude guide's suggestions in place of hidden candidates and routes every page action to it.
    """
    command, received = fake_claude([line_reply])

    def make_app_guide(initial_prompt: str, canvas_size: tuple[int, int], folder: Path | None) -> ClaudeGuide:
        """
        Make a guide that answers from the stand-in command.
        """
        return ClaudeGuide(command, model="opus", initial_prompt=initial_prompt, canvas_size=canvas_size, folder=folder,
                           idle_seconds=60.0)

    check_guide_in_app(make_app_guide, CLAUDE_WARNING, received)


@pytest.mark.sanity
def test_configured_command_keeps_windows_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A configured command splits into its parts, and on Windows a quoted path keeps its backslashes without its quotes.
    """
    # Elsewhere the command splits as a shell would.
    assert split_command("claude --debug") == ["claude", "--debug"], "Expected the command and its argument"

    # On Windows the backslashes stay and the quotes go.
    monkeypatch.setattr(guide_loop, "os", SimpleNamespace(name="nt"))
    parts = split_command('"C:\\Program Files\\codex.exe" --debug')
    assert parts == ["C:\\Program Files\\codex.exe", "--debug"], f"Expected the Windows path kept, got {parts}"


@pytest.mark.sanity
def test_claude_session_rotation_carries_notes() -> None:
    """
    When a Claude session reaches its turn limit and rotates, the new session's first prompt carries prior turn notes.
    """
    prompts: list[str] = []

    class RecordingProcess:
        """
        Minimal in-memory stand-in process that records each turn's prompt text and replies with a note.
        """
        is_cancelled = False

        def ask(self, content: list[dict[str, Any]], timeout_seconds: float) -> dict[str, Any]:
            """
            Record the text block and return a valid guide reply carrying a memorable note.
            """
            text = "\n".join(str(block["text"]) for block in content if block.get("type") == "text")
            prompts.append(text)
            return {"result": json.dumps({"sketching": "pausing", "note": f"keep wheelbase {len(prompts)}",
                                          "remove": [], "show": []})}

        def kill(self) -> None:
            """
            No-op kill for the in-memory process.
            """

        def close(self) -> None:
            """
            No-op close for the in-memory process.
            """

    guide = ClaudeGuide([sys.executable], model="opus", initial_prompt="a car", canvas_size=(512, 360), folder=None,
                        turns_per_session=1, start_process=lambda *args: RecordingProcess())
    blank = np.full((360, 512), 255, dtype=np.uint8)
    guide._take_turn(blank, [], [], "")
    guide._take_turn(blank, [], [], "")
    assert len(prompts) == 2 and "keep wheelbase 1" in prompts[1], f"Rotated session missed carried notes: {prompts}"


@pytest.mark.sanity
def test_close_stops_process_started_in_parallel_and_flushes_paused_dismissal(
        tmp_path: Path, wait_until: Callable[[Callable[[], bool]], bool]) -> None:
    """
    Closing during process construction closes the late process without running ask(), GuideSuggestions.wait_until_stopped()
    joins guide threads, and close() flushes paused dismissal updates to guide.json.
    """
    from sketchloop.app.suggestions import GuideSuggestions

    entered = threading.Event()
    release = threading.Event()
    events: list[str] = []

    class BlockingProcess:
        """
        Stand-in process that records whether ask() or close() was called after construction.
        """
        def ask(self, content: list[dict[str, object]], timeout_seconds: float) -> dict[str, object]:
            """
            Record an unexpected ask() after close.
            """
            events.append("ask")
            return {"result": WAIT_REPLY}

        def kill(self) -> None:
            """
            Record kill.
            """
            events.append("kill")

        def close(self) -> None:
            """
            Record close.
            """
            events.append("close")

    def slow_start(*args: object) -> BlockingProcess:
        """
        Pause construction until close() has begun.
        """
        entered.set()
        assert release.wait(timeout=15.0), "Process construction was not released after close began"
        return BlockingProcess()

    folder = tmp_path / "drawing-1"
    guide = ClaudeGuide([sys.executable], model="opus", initial_prompt="a car", canvas_size=(512, 360), folder=folder,
                        idle_seconds=60.0, start_process=slow_start)
    blank = np.full((360, 512), 255, np.uint8)
    guide.observe(SimpleNamespace(pixels=blank, payload=b""))  # type: ignore[arg-type]
    guide.start_thread()
    assert entered.wait(timeout=2.0), "Expected worker to enter _start_process"

    # Close while _start_process is blocked; once released, the newly built process must close without calling ask().
    closer = threading.Thread(target=guide.close, args=(2.0,))
    closer.start()
    try:
        assert wait_until(lambda: guide._closed), "Close did not mark the guide closed before process construction finished"
    finally:
        release.set()
        closer.join(timeout=5.0)

    assert not closer.is_alive(), "Close did not finish after process construction was released"
    assert "ask" not in events and "close" in events, f"Expected late process closed without ask(), got {events}"

    # GuideSuggestions.wait_until_stopped delegates to the guide's threads.
    suggestions = GuideSuggestions(guide, SimpleNamespace())  # type: ignore[arg-type]
    assert suggestions.wait_until_stopped(1.0), "Expected GuideSuggestions.wait_until_stopped to confirm threads ended"

    # A right-click dismissal while paused is persisted to guide.json when close() runs.
    dismiss_folder = tmp_path / "drawing-2"
    paused_guide = ClaudeGuide([sys.executable], model="opus", initial_prompt="a car", canvas_size=(512, 360),
                               folder=dismiss_folder, idle_seconds=60.0)
    shape = GuideShape(polyline=((40, 40), (140, 40)))
    paused_guide._apply_reply(
        GuideReply(sketching=GuideSketching.PAUSING, note="line", remove=(),
                   show=(GuideSuggestion(id="s1", label="roof", shapes=(shape,)),)),
        1, None,
    )
    paused_guide.set_paused(True)
    assert paused_guide.dismiss_at(90, 40) == "s1", "Expected right click to dismiss s1"
    paused_guide.close()
    saved = json.loads((dismiss_folder / "guide.json").read_text(encoding="utf-8"))
    assert saved["suggestions"]["s1"]["removed_reason"] == "dismissed", f"Expected flushed dismissal, got {saved}"

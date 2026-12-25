"""
Tests of the browser page's handlers without starting a server.
"""

import json
import numpy as np
import pytest
import re
import socket

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

from sketchloop.app import FAKE_CANDIDATES_WARNING, NO_INITIAL_PROMPT_MESSAGE, AppController
from sketchloop.app.views import CandidateStatusView, DrawingView, RevealOutcome
from sketchloop.candidates.pool import JobKind
from sketchloop.candidates.reveal import LASSO_MESSAGE
from sketchloop.candidates.runner import RunnerState
from sketchloop.domain import CanvasOrientation
from sketchloop.experiments import StoreError, StudyCondition
from sketchloop.page.status import (ANOTHER_LABEL, CAMERA_STOPPED_NOTICE, CHOOSE_CONDITION_MESSAGE, CIRCLE_AGAIN_STATUS,
                                    CIRCLE_FIRST_MESSAGE, DRAWING_STATUS, FAKE_CANDIDATES_PREFIX, FINISHED_STATUS,
                                    FINISH_LABEL, GUIDANCE_PROMPT_PLACEHOLDER, HIDE_HINT_STATUS,
                                    INITIAL_PROMPT_PLACEHOLDER, LASSO_CLASS, LASSO_HINT_STATUS, LASSO_PENDING_CLASS,
                                    LOCKED_FIELD_CLASS, NO_OTHER_STATUS, NO_SUGGESTION_STATUS, PREPARING_STATUS,
                                    PREPARING_WAIT, PROPOSAL_HINT_STATUS, START_LABEL, UNAVAILABLE_STATUS,
                                    WAITING_STATUS, describe_candidate_progress, describe_experimenter_status,
                                    describe_participant_status, label_generation_button, label_start_button)
from tests.conftest import load_saved


def test_last_tab_disconnect_stops_server_after_reload_grace(controller: AppController,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Shutdown waits for every tab, allows reloads, and ignores timer throttling and unknown disconnects.
    """
    import gradio

    from sketchloop.page import server as page_server, tabs, ui

    now = [0.0]
    monkeypatch.setattr(tabs.time, "monotonic", lambda: now[0])
    page = ui.SketchPage(controller)
    first, second = gradio.Request(session_hash="first"), gradio.Request(session_hash="second")

    # No connection or an unknown disconnect must not stop startup.
    page.tabs.forget(first)
    assert not page.should_close_server(), "Startup must wait for the first browser connection"
    page.tabs.note(first)
    page.tabs.note(second)
    page.tabs.forget(first)
    now[0] += tabs.OPEN_TAB_SECONDS + 1
    assert page.tabs.count_open() == 0, "Silent tabs must leave the extra-tab warning count"
    assert not page.should_close_server(), "A connected background tab must keep the server alive"

    # Closing the last tab starts a grace period, and a reloaded tab cancels it.
    page.tabs.forget(second)
    now[0] += tabs.RECONNECT_WAIT_SECONDS - 1
    assert not page.should_close_server(), "A refresh must have time to reconnect"
    page.tabs.note(first)
    now[0] += tabs.RECONNECT_WAIT_SECONDS + 1
    assert not page.should_close_server(), "A reconnected tab must cancel shutdown"

    # A repeated unload cannot extend the grace period or cause the browser opener to reopen a closed tab.
    page.tabs.forget(first)
    closed_at = now[0]
    now[0] += 1
    page.tabs.forget(first)
    opened: list[str] = []
    monkeypatch.setattr(page_server.webbrowser, "open", opened.append)
    page_server.open_tab_unless_reconnected(cast(gradio.Blocks, SimpleNamespace(local_url="http://127.0.0.1:7860")), page)
    assert opened == [], "Startup must not reopen a tab the person just closed"
    now[0] = closed_at + tabs.RECONNECT_WAIT_SECONDS
    assert page.should_close_server(), "The server must stop after the last tab's grace period"

    # The serving loop closes Gradio and cancels its pending browser opener before returning to CLI cleanup.
    app, opener = Mock(is_running=True), Mock()
    monkeypatch.setattr(page_server.threading, "Timer", lambda *args, **kwargs: opener)
    page_server.serve_app(app, controller, page)
    assert app.close.call_count == 1, "Serving must release Gradio's server after the last tab closes"
    assert opener.cancel.call_count == 1, "Shutdown must cancel the delayed browser opener"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Make every non-loopback socket connection fail and disable Gradio analytics, so a build that needs the network fails.
    """
    connect = socket.socket.connect

    def refuse_remote_connection(sock: socket.socket, address: object) -> None:
        """
        Refuse a connection unless it targets loopback, which the Windows asyncio event loop uses internally.
        """
        # Allow loopback, since asyncio builds its self-pipe with a local socket pair.
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost"):
            return connect(sock, address)

        raise OSError(f"Network access is blocked in this test, refused {address!r}.")

    monkeypatch.setattr(socket.socket, "connect", refuse_remote_connection)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")


def make_drawing_view(*, is_open: bool, condition: StudyCondition | None = None) -> DrawingView:
    """
    Build a drawing view of experiment p1 with the given state and study condition.
    """
    return DrawingView(number=1, experiment="p1", is_open=is_open, capture_count=1,
                       condition=condition, suggestions_enabled=condition != StudyCondition.NO_AI,
                       started_at=datetime(2026, 11, 22, 10, 2), initial_prompt="a car", guidance_prompt="two wheels")


def make_candidate_status(*, lasso: int | None = None, outcome: RevealOutcome | None = None, visible: int = 0,
                          state: RunnerState = RunnerState.IDLE, job_kind: JobKind | None = None) -> CandidateStatusView:
    """
    Build a candidate status with the given latest lasso, outcome, visible pieces, runner state, and running job.
    """
    return CandidateStatusView(state=state, job_kind=job_kind, pool_count=2, latest_lasso=lasso, latest_outcome=outcome,
                               visible_reveals=visible, problem=None)


LOWER_LASSO = [[170, 225], [330, 225], [330, 340], [170, 340]]  # Below the sheet's rectangle, where the fake adds a ring


def find_container(block: object, container_type: type) -> object | None:
    """
    Return the nearest enclosing layout of the given type around a page block, or None when it has none.
    """
    parent = getattr(block, "parent", None)
    while parent is not None and not isinstance(parent, container_type):
        parent = getattr(parent, "parent", None)
    return parent


@pytest.mark.sanity
def test_study_status_and_controls_follow_the_condition_and_drawing() -> None:
    """
    The participant's status hides the name and condition, the lasso controls exist only with AI, and gestures parse.
    """
    from sketchloop.page import ui

    with_ai = make_drawing_view(is_open=True, condition=StudyCondition.AI)
    without_ai = make_drawing_view(is_open=True, condition=StudyCondition.NO_AI)

    # Without suggestion news the participant sees the same words in both conditions, never the name or condition.
    open_lines = {describe_participant_status(with_ai), describe_participant_status(without_ai)}
    assert open_lines == {DRAWING_STATUS}, f"An open drawing must read the same in both conditions, got {open_lines}"
    finished = describe_participant_status(make_drawing_view(is_open=False, condition=StudyCondition.NO_AI))
    assert [describe_participant_status(None), finished] == [WAITING_STATUS, FINISHED_STATUS], f"Bad {finished!r}"
    leaks = [line for line in (*open_lines, finished) if re.search(r"p1|\bAI\b", line)]
    assert not leaks, f"The participant status must not name the experiment or condition, got {leaks}"

    # With AI the status says how to circle an area, what is prepared for a waiting one and for how long, what it gave, and
    # labels fake pieces.
    statuses = [make_candidate_status(),
                make_candidate_status(lasso=1, outcome=RevealOutcome.PREPARING, job_kind=JobKind.LASSO),
                make_candidate_status(lasso=1, outcome=RevealOutcome.NONE),
                make_candidate_status(lasso=1, outcome=RevealOutcome.REVEALED, visible=1),
                make_candidate_status(state=RunnerState.UNAVAILABLE)]
    lines = [describe_participant_status(with_ai, status, is_fake=True, waited_seconds=12.4) for status in statuses]
    expected = [LASSO_HINT_STATUS, f"{PREPARING_STATUS}, 12 s so far. {PREPARING_WAIT}",
                NO_SUGGESTION_STATUS, f"{FAKE_CANDIDATES_PREFIX} {HIDE_HINT_STATUS}", UNAVAILABLE_STATUS]
    assert lines == expected, f"Unexpected suggestion lines {lines}"

    # When the system circles parts at pauses, the hint before any piece says so.
    proposing = describe_participant_status(with_ai, statuses[0], proposes=True)
    assert proposing == PROPOSAL_HINT_STATUS, f"The hint must mention circled parts, got {proposing!r}"

    # Every text about circling names the screen and the mouse, so no participant circles on the paper experts rate, and the
    # text about clicking pieces names the screen and the right click that hides one.
    circling = [LASSO_HINT_STATUS, PROPOSAL_HINT_STATUS, NO_SUGGESTION_STATUS, NO_OTHER_STATUS,
                CIRCLE_FIRST_MESSAGE, CIRCLE_AGAIN_STATUS, LASSO_MESSAGE]
    vague = [line for line in circling if "screen" not in line or ("mouse" not in line and "Keep drawing" not in line)]
    assert not vague, f"Circling texts must name the screen and the mouse, got {vague}"
    assert "screen" in HIDE_HINT_STATUS and "right click" in HIDE_HINT_STATUS, f"Bad hide hint {HIDE_HINT_STATUS!r}"
    no_ai = describe_participant_status(without_ai, make_candidate_status(lasso=1, outcome=RevealOutcome.REVEALED))
    assert no_ai == DRAWING_STATUS, f"Without AI no suggestion line may show, got {no_ai!r}"

    # The experimenter sees the name, condition, start time, and state.
    experimenter = describe_experimenter_status(without_ai)
    assert experimenter == "p1, without AI, started 10:02, drawing open", f"Unexpected experimenter status {experimenter!r}"
    assert describe_experimenter_status(None) == "", "No drawing must leave the status empty"

    # Paused suggestions are named only in an open drawing with AI.
    paused = [describe_experimenter_status(view, paused=True) for view in (with_ai, without_ai)]
    assert paused[0].endswith("drawing open, suggestions paused") and "paused" not in paused[1], f"Bad paused status {paused}"

    # Start is enabled only with a name, a condition, an Initial prompt, and no open drawing, and it repeats the condition.
    readiness = [ui.can_start_study_drawing("p1", "ai", "a car", False), ui.can_start_study_drawing("p1", None, "a car", False),
                 ui.can_start_study_drawing(" ", "no_ai", "a car", False), ui.can_start_study_drawing("p1", "ai", " ", False),
                 ui.can_start_study_drawing("p1", "ai", "a car", True)]
    assert readiness == [True, False, False, False, False], f"Unexpected study Start readiness {readiness}"
    labels = [label_start_button("ai"), label_start_button("no_ai"), label_start_button(None)]
    assert labels == ["Start with AI", "Start without AI", START_LABEL], f"Unexpected Start labels {labels}"

    # The status line shows in both conditions, while Another suggestion and the lasso layer exist only in an open drawing
    # with AI.
    views = [with_ai, without_ai, make_drawing_view(is_open=False, condition=StudyCondition.AI), None]
    outputs = [ui.build_study_drawing_outputs(view, make_candidate_status(lasso=1)) for view in views]
    controls = [(output[0].visible, output[1].visible, LASSO_CLASS in output[2].elem_classes) for output in outputs]
    expected = [(True, True, True)] + [(True, False, False)] * 3
    assert controls == expected, f"Unexpected status line, Another suggestion, and lasso layer {controls}"

    # Reset and Pause Suggestions show only in an open drawing with AI.
    rows = [output[7].visible for output in outputs]
    assert rows == [True, False, False, False], f"Reset and Pause must show only with AI, got {rows}"

    # Another suggestion is enabled only once a lasso exists, and a waiting lasso marks the status so its outline stays.
    built = [ui.build_study_drawing_outputs(with_ai, status) for status in (statuses[0], statuses[1])]
    enabled = [output[1].interactive for output in built]
    assert enabled == [False, True], f"Another suggestion must wait for a lasso, got {enabled}"
    marks = [output[0].elem_classes for output in built]
    assert marks == [[], [LASSO_PENDING_CLASS]], f"Only a waiting lasso may mark the status, got {marks}"

    # After a start the name is emptied, the condition shows the drawing's, both are locked gray, and Finish is enabled.
    _, _, sketch_view, name_box, condition, finish, *_ = ui.build_study_drawing_outputs(without_ai, clear_sketch=True)
    assert name_box.value == "" and condition.value == StudyCondition.NO_AI and sketch_view.value is None, "Bad start inputs"
    assert name_box.interactive is False and condition.interactive is False, "An open drawing must lock the start inputs"
    assert LOCKED_FIELD_CLASS in condition.elem_classes, f"A locked condition must be gray, got {condition.elem_classes}"
    assert finish.interactive is True and finish.value == FINISH_LABEL, f"An open drawing must enable Finish, got {finish}"

    # The Initial prompt shows locked gray while open and empty otherwise, and the Guidance prompt shows only with AI.
    boxes = [ui.build_prompt_boxes(view) for view in views]
    shown = [(initial.value, initial.interactive, guidance.value, guidance.visible) for initial, guidance in boxes]
    expected = [("a car", False, "two wheels", True), ("a car", False, "", False), ("", True, "", False), ("", True, "", False)]
    assert shown == expected, f"Unexpected Initial and Guidance prompts {shown}"
    assert LOCKED_FIELD_CLASS in boxes[0][0].elem_classes, "A locked Initial prompt must be gray"

    # The script's lasso and click are read in canvas pixels, and anything else is ignored.
    # A lasso point without numbers, as from a frame loading mid-drag, is skipped rather than losing the whole lasso.
    gapped = [*LOWER_LASSO[:2], [None, 4], *LOWER_LASSO[2:]]
    gestures = [ui.parse_pointer_payload(json.dumps({"kind": "lasso", "points": LOWER_LASSO})),
                ui.parse_pointer_payload(json.dumps({"kind": "lasso", "points": gapped})),
                ui.parse_pointer_payload('{"kind": "click", "x": 12.4, "y": 30}'),
                ui.parse_pointer_payload(""), ui.parse_pointer_payload('{"kind": "drag"}'), ui.parse_pointer_payload("[1]")]
    expected = [("lasso", LOWER_LASSO), ("lasso", LOWER_LASSO), ("click", (12, 30)), None, None, None]
    assert gestures == expected, f"Unexpected gestures {gestures}"

    # The Suggest button reads the ready count and the running candidate's share done, only in an open drawing with AI.
    running = replace(make_candidate_status(), pool_size=10, job_seconds=3.0, typical_job_seconds=12.0)
    cases = [(with_ai, running), (with_ai, replace(running, job_seconds=None)), (without_ai, running), (views[2], running)]
    progress = [describe_candidate_progress(view, status) for view, status in cases]
    ready = '<div data-ready="2/10" data-progress="{}" data-resets="0"></div>'
    expected = [ready.format(25), ready.format(""), "", ""]
    assert progress == expected, f"Unexpected Suggest button progress {progress}"

    # The sidebar is marked when something needs a check, so the stylesheet can flag it.
    calm, flagged = ui.style_experimenter_panel(False), ui.style_experimenter_panel(True)
    assert (calm.elem_classes, flagged.elem_classes) == (["card"], ["card", "needs-check"]), f"Unexpected sidebar {flagged}"



@pytest.mark.sanity
@pytest.mark.usefixtures("no_network")
def test_study_page_builds_only_the_participant_and_experimenter_controls(controller: AppController) -> None:
    """
    The study page builds both prompts and the lasso controls, no generation components, and the stand-in warning.
    """
    import gradio

    from sketchloop.page import ui
    from sketchloop.settings import UiSettings

    app = ui.SketchPage(controller).build()
    blocks = list(app.blocks.values())
    buttons = {block.value: block for block in blocks if isinstance(block, gradio.Button)}

    # Only Another suggestion, the hidden gesture and focus area buttons, Reset, Pause, Start, and Finish exist, and the AI
    # controls start removed.
    expected = {ANOTHER_LABEL, "Send gesture", "\u21ba\ufe0e Reset Suggestions", label_generation_button(False),
                START_LABEL, FINISH_LABEL, "Send focus area"}
    assert set(buttons) == expected, f"Unexpected study buttons {set(buttons)}"
    hidden = [buttons[ANOTHER_LABEL].visible, buttons["Send gesture"].visible]
    assert hidden == [False, "hidden"], f"The AI controls must start removed and the gesture button hidden, got {hidden}"
    assert buttons[FINISH_LABEL].variant == "stop", f"Finish must look like a stop, got {buttons[FINISH_LABEL].variant}"

    # No gallery, choice, sliders, seed, history, or raw option is built.
    generation_types = (gradio.Gallery, gradio.CheckboxGroup, gradio.Slider, gradio.Dataframe, gradio.Checkbox)
    built = [type(block).__name__ for block in blocks if isinstance(block, generation_types)]
    labels = [str(getattr(block, "label", "") or "") for block in blocks]
    assert not built and "Seed" not in labels, f"The study page must not build generation components, found {built}"

    # The main area has no title, no settings section is built, and the fake candidate generator is warned about.
    texts = [block.value or "" for block in blocks if isinstance(block, gradio.Markdown)]
    assert not any("SketchLoop" in text for text in texts), f"The title must sit in the sidebar, got {texts}"
    html = "".join(block.value or "" for block in blocks if isinstance(block, gradio.HTML))
    assert "System settings" not in html and "Pool size" not in html, "The System settings section must be gone"
    warnings = next(block for block in blocks if isinstance(block, gradio.HTML) and block.elem_id == "stand-in-warnings")
    assert FAKE_CANDIDATES_WARNING in warnings.value, "The fake candidate generator must be warned about"
    assert 'aria-label="Dismiss warning"' in warnings.value, "The warning popup must have an accessible close button"

    # The sketching light is built only in debug.
    debug_blocks = ui.SketchPage(controller, show_sketching_light=True).build().blocks.values()
    debug_ids = {getattr(block, "elem_id", None) for block in debug_blocks}
    lights = ("sketching-light" in {getattr(block, "elem_id", None) for block in blocks}, "sketching-light" in debug_ids)
    assert lights == (False, True), f"The sketching light must be built only in debug, got {lights}"

    # Finish follows the experiment status in the layout rather than sitting beside Start.
    experiment_status = next(block for block in blocks if getattr(block, "elem_id", None) == "experimenter-status")
    assert blocks.index(buttons[FINISH_LABEL]) > blocks.index(experiment_status), "Finish must follow the experiment status"

    # The sidebar's top row holds the logo in both themes, the title, and the button that folds it to a rail, and the
    # theme choices sit in the sidebar too.
    brand = next(block for block in blocks if isinstance(block, gradio.HTML) and block.elem_id == "sidebar-brand")
    assert 'class="logo-light"' in brand.value and 'class="logo-dark"' in brand.value, "Both logo variants must be present"
    assert ">SketchLoop<" in brand.value and 'data-sketchloop-sidebar="toggle"' in brand.value, "Bad sidebar top row"
    assert "(" not in re.sub(r"<[^>]*>", "", brand.value), "The sidebar's top row must have no parentheses"
    theme = next(block for block in blocks if isinstance(block, gradio.HTML) and block.elem_id == "theme-switch")
    assert 'data-sketchloop-theme="dark"' in theme.value, "The sidebar must offer dark mode"

    # The Initial prompt can be typed before Start, the Guidance prompt starts hidden, and the condition has no default.
    prompts = {block.label: block for block in blocks if isinstance(block, gradio.Textbox) and "prompt" in str(block.label)}
    assert set(prompts) == {"Initial prompt", "Guidance prompt"}, f"Unexpected prompt boxes {set(prompts)}"
    initial, guidance = prompts["Initial prompt"], prompts["Guidance prompt"]
    assert initial.placeholder == INITIAL_PROMPT_PLACEHOLDER and initial.interactive is not False, "Bad Initial prompt"
    assert guidance.placeholder == GUIDANCE_PROMPT_PLACEHOLDER and guidance.visible is False, "Bad Guidance prompt"
    radio_labels = [block.label for block in blocks if isinstance(block, gradio.Radio)]
    expected_radios = ["Condition", "Camera", "Source", "Sketch orientation and rotation"]
    assert radio_labels == expected_radios, f"Unexpected choices {radio_labels}"
    conditions = [block for block in blocks if isinstance(block, gradio.Radio) and block.label == "Condition"]
    assert len(conditions) == 1 and conditions[0].value is None, "The condition must have no default"

    # The main area holds the sketch and its dismissible warning, while every drawing control sits in the one sidebar.
    by_id = {block.elem_id: block for block in blocks if getattr(block, "elem_id", None)}
    participant = ["study-sketch-view", "stand-in-warnings"]
    experimenter = ["webcam", "camera-mode", "sketch-file", "rotation", "condition", "initial-prompt", "finish-drawing",
                    "reset-suggestions", "pause-suggestions", "experimenter-status", "theme-switch",
                    "another-suggestion", "guidance-prompt", "sidebar-brand"]
    placed = {elem_id: find_container(by_id[elem_id], gradio.Sidebar) is not None for elem_id in participant + experimenter}
    misplaced = [elem_id for elem_id, in_sidebar in placed.items() if in_sidebar != (elem_id in experimenter)]
    assert not misplaced, f"Controls on the wrong side of the page: {misplaced}"
    sidebars = [block for block in blocks if isinstance(block, gradio.Sidebar)]
    assert len(sidebars) == 1 and sidebars[0].open is True, "One sidebar must start open"

    # The sidebar sits on the left by default and on the right when the settings say so.
    right_blocks = ui.SketchPage(controller, page_settings=UiSettings(sidebar_side="right")).build().blocks.values()
    sides = [sidebars[0].position, *(block.position for block in right_blocks if isinstance(block, gradio.Sidebar))]
    assert sides == ["left", "right"], f"The sidebar must follow the settings' side, got {sides}"


@pytest.mark.sanity
@pytest.mark.usefixtures("no_network")
def test_pause_names_itself(controller: AppController, sheet_frame: np.ndarray) -> None:
    """
    A new drawing offers Pause, and Pause relabels itself and names the pause in the experimenter status.
    """
    from sketchloop.page import ui

    page = ui.SketchPage(controller)

    # A new drawing offers Pause.
    page.store_frame(np.ascontiguousarray(sheet_frame[:, :, ::-1]))
    page.start_study_drawing("p1_car", "ai", "a car")
    assert page.show_generation_button().value == label_generation_button(False), "A new drawing must offer Pause"

    # Pausing relabels the button and names the pause in the experimenter status, and resuming takes both back.
    button, status = page.toggle_generation()
    assert button.value == label_generation_button(True) and status.endswith("suggestions paused"), f"Bad pause {status!r}"
    button, status = page.toggle_generation()
    assert button.value == label_generation_button(False) and "paused" not in status, f"Bad resume {status!r}"
    controller.close()


@pytest.mark.usefixtures("no_network")
def test_study_page_runs_a_no_ai_and_an_ai_drawing(controller: AppController, sheet_frame: np.ndarray,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The study handlers keep both prompts across reloads, send lassos and clicks to the controller, and refuse stale tabs.
    """
    import gradio

    from sketchloop.page import ui

    page = ui.SketchPage(controller)
    frame = np.ascontiguousarray(sheet_frame[:, :, ::-1])
    clock_seconds = [100.0]
    monkeypatch.setattr(ui.time, "monotonic", lambda: clock_seconds[0])
    page.store_frame(frame)

    # Orientation swaps the configured sides before drawing and stays separate from camera rotation.
    original_sides = sorted(controller.canvas_size)
    page.change_canvas_orientation(CanvasOrientation.PORTRAIT)
    assert controller.canvas_size == tuple(original_sides), "Portrait must put the shorter side first"

    # A start without a condition or an Initial prompt is refused, and nothing is started.
    with pytest.raises(gradio.Error, match=re.escape(CHOOSE_CONDITION_MESSAGE)):
        page.start_study_drawing("p1_car", None, "a lamp")
    with pytest.raises(gradio.Error, match=re.escape(NO_INITIAL_PROMPT_MESSAGE)):
        page.start_study_drawing("p1_car", "no_ai", " ")
    assert controller.latest_drawing() is None, "A refused start must not start a drawing"

    # Without AI, Start locks the Initial prompt and hides the Guidance prompt, with no Another suggestion or lasso layer.
    page.save_guidance_prompt("a draft", None)
    started = page.start_study_drawing("p1_car", "no_ai", "a lamp")
    status, another, sketch_view, name_box, condition, _, _, _, start, shown, initial, guidance, _ = started
    assert another.visible is False and LASSO_CLASS not in sketch_view.elem_classes, "Without AI no lasso controls"
    assert name_box.value == "" and condition.value == "no_ai" and start.interactive is False, "Bad start inputs"
    assert initial.value == "a lamp" and initial.interactive is False and guidance.visible is False, "Bad prompts without AI"
    assert sketch_view.value is None and status.value == DRAWING_STATUS, "Bad start"
    assert shown == ("p1_car", 1, True), f"A start must record what the tab shows, got {shown}"

    # A reload restores the locked Initial prompt, and orientation stays changeable, since a change restarts the drawing.
    restored = page.restore_study_view()
    assert restored[-2].value == "a lamp" and restored[-1].visible is False, f"Reload must restore the prompts, got {restored}"
    assert page.show_canvas_orientation().interactive, "Orientation must stay changeable during a drawing"

    # A stopped camera refuses Finish and leaves the drawing open, and the next press saves the frame.
    page.latest_frame_time -= ui.STALE_FRAME_INTERVALS * page.capture_interval_seconds + 1
    with pytest.raises(gradio.Error, match="webcam stopped"):
        page.press_finish("webcam", None, 0, "", shown)
    latest = controller.latest_drawing()
    assert latest is not None and latest.is_open, "A missing final frame must keep the drawing open"
    page.store_frame(frame)
    finished = page.press_finish("webcam", None, 0, "", shown)
    saved = load_saved(controller.session).drawings[0]
    texts = [version.text for version in saved.prompt_versions or ()]
    assert finished[0].value == FINISHED_STATUS and finished[2].value is None, "One Finish click must thank and empty the view"

    # Finish and a reload after it empty both prompts, so nothing carries over to the next participant.
    prompts = [box.value for box in (*finished[-2:], *page.restore_study_view()[-2:])]
    assert prompts == ["", "", "", ""], f"Both prompts must be empty once the drawing finished, got {prompts}"
    assert saved.initial_prompt == "a lamp" and set(texts) == {""}, f"Without AI no Guidance may be recorded, got {texts}"
    assert saved.final_capture is not None and saved.canvas_height > saved.canvas_width, "Finish must keep a portrait frame"

    # With AI, the lasso layer and an empty Guidance prompt show, and Another suggestion waits for a lasso.
    page.change_canvas_orientation(CanvasOrientation.LANDSCAPE)
    started = page.start_study_drawing("p2_car", "ai", "a car")
    shown = started[9]
    assert LASSO_CLASS in started[2].elem_classes, "With AI the sketch view must carry the lasso layer"
    assert started[1].visible and not started[1].interactive, "Another suggestion must show, disabled until a lasso"
    assert started[11].visible and started[11].value == "", f"With AI the Guidance prompt must show empty, got {started[11]}"

    # A Guidance prompt edit is saved, and a reload restores it.
    clock_seconds[0] += 1
    page.save_guidance_prompt("two round wheels", shown)
    restored = page.restore_study_view()[-1].value
    assert restored == "two round wheels", f"Reload must restore the Guidance prompt, got {restored!r}"

    # An old tab's lasso is refused, and one from a tab showing no drawing or that cannot be read asks to circle again.
    lasso = json.dumps({"kind": "lasso", "points": LOWER_LASSO})
    with pytest.raises(gradio.Error, match="no longer open"):
        page.handle_gesture(lasso, "webcam", None, 0, ("p1_car", 1, True))
    retries = [page.handle_gesture(payload, "webcam", None, 0, tab)[0].value for payload, tab in ((lasso, None), ("{", shown))]
    assert all(line.startswith(CIRCLE_AGAIN_STATUS) for line in retries), f"A lost gesture must not be silent, got {retries}"

    # A loop too small to use is a calm status line rather than an error.
    tiny = json.dumps({"kind": "lasso", "points": [[10, 10], [12, 10], [11, 12]]})
    refused = page.handle_gesture(tiny, "webcam", None, 0, shown)[0]
    assert refused.value == LASSO_MESSAGE, f"A refused loop must be a calm line, got {refused.value!r}"

    # Record the controller calls the gestures and Another suggestion make, while still running them.
    calls: list[tuple[str, dict[str, Any]]] = []
    for name in ("reveal_in_lasso", "show_next_at", "dismiss_at", "reveal_another"):
        original = getattr(controller, name)

        def record_call(*args: object, _name: str = name, _original: Callable[..., object] = original,
                        **kwargs: object) -> object:
            """
            Record the call's keyword arguments, then make it.
            """
            calls.append((_name, kwargs))
            return _original(*args, **kwargs)

        monkeypatch.setattr(controller, name, record_call)

    # A lasso reaches reveal_in_lasso with its points and the tab's drawing, enables Another suggestion, and empties the box.
    status, _, another, help_shown, box = page.handle_gesture(lasso, "webcam", None, 0, shown)
    assert calls[0][0] == "reveal_in_lasso" and calls[0][1]["points"] == LOWER_LASSO, f"Unexpected call {calls}"
    assert (calls[0][1]["experiment"], calls[0][1]["drawing_number"]) == ("p2_car", 1), f"Bad drawing {calls[0]}"
    assert another.interactive and help_shown[2] and box == "", f"A lasso must enable Another suggestion, got {another}"
    first_line = status.value.split("\n\n")[0]
    is_known = first_line.startswith(PREPARING_STATUS) or first_line == f"{FAKE_CANDIDATES_PREFIX} {HIDE_HINT_STATUS}"
    assert is_known, f"Unexpected lasso status {status.value!r}"

    # A left click reaches show_next_at and a right click dismiss_at at their positions, and Another suggestion applies to
    # the latest lasso.
    page.handle_gesture('{"kind": "click", "x": 40, "y": 50}', "webcam", None, 0, shown)
    missed = list(page.stream_gesture('{"kind": "dismiss", "x": 60, "y": 70}', "webcam", None, 0, shown))
    page.show_another("webcam", None, 0, shown)
    routed = [(name, kwargs.get("x"), kwargs.get("y"), kwargs.get("lasso")) for name, kwargs in calls[1:]]
    expected_routes = [("show_next_at", 40, 50, None), ("dismiss_at", 60, 70, None), ("reveal_another", None, None, 1)]
    assert routed == expected_routes, f"Unexpected calls {calls[1:]}"
    assert len(missed) == 1, f"A right click that hits no piece must answer once, got {len(missed)} answers"

    # A status tick that finds nothing new changes nothing.
    assert page.refresh_help(page.describe_help()[2]) == (gradio.skip(),) * 3, "An unchanged status must not be resent"
    page.press_finish("webcam", None, 0, "two round wheels", shown)
    record = controller.session.drawings[0].record
    assert record.ended_at is not None and record.guidance_prompt == "two round wheels", "One click must finish the AI drawing"


@pytest.mark.sanity
@pytest.mark.usefixtures("no_network")
def test_study_save_timer_follows_tabs_and_flags_problems(controller: AppController, sheet_frame: np.ndarray,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    """
    The save timer follows other tabs, flags a stopped webcam or failed save once, and clears the flag on recovery.
    """
    import gradio

    from sketchloop.page import ui

    page = ui.SketchPage(controller)
    frame = np.ascontiguousarray(sheet_frame[:, :, ::-1])
    page.store_frame(frame)
    page.start_study_drawing("p1_car", "ai", "a car")

    # A tab that has not shown the drawing started elsewhere shows it at the next tick, with its controls, and only once.
    notice, _, status, another, sketch_view, *_, shown, initial, guidance = page.save_study_capture("webcam", None, 0, "", None)
    assert status.value.startswith(LASSO_HINT_STATUS) and another.visible, f"Bad follow {status!r}"
    assert LASSO_CLASS in sketch_view.elem_classes, "A followed drawing must show its lasso"
    assert initial.value == "a car" and guidance.visible, "A followed drawing must show its Initial and Guidance prompts"
    assert notice == gradio.skip(), f"Without a problem the alert must stay empty, got {notice!r}"
    working = page.save_study_capture("webcam", None, 0, "", shown)
    assert working == (gradio.skip(),) * 14, "A working tick must change nothing"

    # A reload during the drawing shows it again, with Start waiting for a name and condition.
    *_, start, restored_shown, _, _ = page.restore_study_view()
    assert restored_shown == shown and start.interactive is False, "A reload must show the open drawing"

    # A webcam that stopped sending frames flags the panel and prints one line.
    page.latest_frame_time -= ui.STALE_FRAME_INTERVALS * page.capture_interval_seconds + 1
    notice, panel, *rest = page.save_study_capture("webcam", None, 0, "", shown)
    assert notice.value == CAMERA_STOPPED_NOTICE and "needs-check" in panel.elem_classes, f"Bad flag {notice}, {panel}"
    assert rest == [gradio.skip()] * 12, "A camera problem must not touch the participant's status"
    assert page.save_study_capture("webcam", None, 0, notice.value, shown)[:2] == (gradio.skip(),) * 2, "No repeat"
    assert capsys.readouterr().out.count("check needed") == 1, "The terminal must name the problem once"

    # Frames that return clear the flag and the problem, and print the recovery.
    page.store_frame(frame)
    notice, panel, *_ = page.save_study_capture("webcam", None, 0, notice.value, shown)
    assert "needs-check" not in panel.elem_classes, f"Frames must clear the flag, got {panel}"
    assert notice.value == "", f"A cleared problem must empty the alert, got {notice.value!r}"
    assert "work again" in capsys.readouterr().out, "The terminal must say when it works again"

    # A failed save flags the panel with its own notice.
    def fail_to_save(*args: object, **kwargs: object) -> None:
        """
        Fail like a full disk.
        """
        raise StoreError("Could not save drawing.json. Free disk space and retry.")

    monkeypatch.setattr(controller, "record_drawing_capture", fail_to_save)
    notice, panel, *_ = page.save_study_capture("webcam", None, 0, "", shown)
    assert "Free disk space" in notice.value and "needs-check" in panel.elem_classes, f"A failed save must flag, got {notice}"
    controller.close()


@pytest.mark.sanity
@pytest.mark.usefixtures("no_network")
def test_settings_menu_loads_a_file_and_ends_serving(controller: AppController) -> None:
    """
    The header's menu offers the files with the settings page's link, and loading one ends serving so it can start again.
    """
    from sketchloop.page import ui

    switch = Mock(page_url="http://127.0.0.1:7861", current="study", is_requested=False)
    switch.list_names.return_value = ["debug", "study"]
    page = ui.SketchPage(controller, settings_switch=switch)
    components = [block.get_config() for block in page.build().blocks.values()]
    files = next(config for config in components if config.get("label") == "Settings file")
    assert files["value"] == "study" and len(files["choices"]) == 2, f"Expected the files with the one in use, got {files}"
    assert files["filterable"] is False, "The file box must only offer its list, not take typed text"
    assert any(switch.page_url in str(config.get("value")) for config in components), "The menu must link to the settings page"

    # Declining the question loads nothing, and a loaded file covers the page and closes the server.
    assert page.settings_menu is not None, "A page with a settings switch must have the menu"
    page.settings_menu.load(None)
    assert not switch.load.called and not page.should_close_server(), "No file must change nothing"
    switch.load.side_effect = lambda name: setattr(switch, "is_requested", True)
    assert "Loading debug" in page.settings_menu.load("debug"), "The page must say it is loading"
    assert page.should_close_server(), "Loading a file must end serving"

    # Without a settings folder there is no menu.
    plain = [block.get_config() for block in ui.SketchPage(controller).build().blocks.values()]
    assert not any(config.get("label") == "Settings file" for config in plain), "No switch must mean no menu"


def test_stream_records_the_frame_its_preview_came_from(controller: AppController, sheet_frame: np.ndarray,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A frame arriving while the stream handler makes a preview does not pair the preview with the newer camera frame.
    """
    from sketchloop.page import ui

    page = ui.SketchPage(controller)
    newer_frame = np.full_like(sheet_frame, 200)
    previewed: list[np.ndarray | None] = []
    recorded: list[np.ndarray] = []
    make_preview = controller.preview_guided_sketch

    # Another callback stores a newer frame while this one's preview is being made.
    def preview_while_a_frame_arrives(sketch: np.ndarray | None, rotation_degrees: int) -> bytes | None:
        """
        Store a newer frame mid-preview, then make the preview of the frame this handler took.
        """
        page.store_frame(newer_frame)
        previewed.append(sketch)
        return make_preview(sketch, rotation_degrees)

    monkeypatch.setattr(controller, "preview_guided_sketch", preview_while_a_frame_arrives)
    monkeypatch.setattr(controller, "record_frame", lambda frame, payload, age: recorded.append(frame))
    page.stream_study_preview(np.ascontiguousarray(sheet_frame[:, :, ::-1]), "webcam", None, 0)

    # The recorded camera frame is the one the preview was made from, not the frame that arrived meanwhile.
    assert (len(previewed), len(recorded)) == (1, 1), f"Expected one preview and recording, got {len(previewed)}, {len(recorded)}"
    assert recorded[0] is previewed[0], "The recording paired the preview with a different camera frame"
    assert np.array_equal(recorded[0], sheet_frame), "The recorded camera frame must be the streamed one"


def test_camera_control_starts_and_ends_recordings_of_streamed_frames(controller: AppController,
                                                                       sheet_frame: np.ndarray) -> None:
    """
    The Camera control starts on Stream or Off by the settings, Record saves streamed frames with their sketch view, and a
    reload shows a running recording.
    """
    from sketchloop.experiments.recordings import FRAMES_FILE, RECORDINGS_FOLDER
    from sketchloop.page import ui
    from sketchloop.settings import UiSettings

    page = ui.SketchPage(controller)
    manual = ui.SketchPage(controller, page_settings=UiSettings(autostart_record=False))

    # The control starts on Stream, or on Off when the settings leave the stream to the person.
    starts = (page.show_camera_mode().value, manual.show_camera_mode().value)
    assert starts == (ui.CameraMode.STREAM, ui.CameraMode.OFF), f"Unexpected starting modes {starts}"

    # Record starts a recording and marks the control with its start, which a reload shows too.
    recording = page.change_camera_mode(ui.CameraMode.RECORD)
    assert controller.recording_started_at is not None, "Record must start a recording"
    since = int(controller.recording_started_at.timestamp())
    assert recording.elem_classes == [f"{ui.RECORDING_CLASS_PREFIX}{since}"], f"Bad mark {recording.elem_classes}"
    reloaded = page.show_camera_mode()
    assert reloaded.value == ui.CameraMode.RECORD and reloaded.elem_classes == recording.elem_classes, "Bad reload"

    # A streamed frame is saved with the sketch view sent back to the page.
    frame = np.ascontiguousarray(sheet_frame[:, :, ::-1])
    page.stream_study_preview(frame, "webcam", None, 0)
    assert controller.store.root is not None, "The page must save to a folder"
    folder = next((controller.store.root / RECORDINGS_FOLDER).iterdir())
    line = json.loads((folder / FRAMES_FILE).read_text(encoding="utf-8"))
    assert line["sketch"] is not None and (folder / line["camera"]).is_file(), f"Expected a saved pair, got {line}"

    # Stream ends the recording, and the file source hides the control.
    assert page.change_camera_mode(ui.CameraMode.STREAM).elem_classes == [], "Stream must clear the mark"
    assert controller.recording_started_at is None, "Stream must end the recording"
    _, control, *_ = page.toggle_source(ui.SketchSource.UPLOAD)
    assert control.visible is False, "The file source must hide the Camera control"


@pytest.mark.sanity
def test_guide_mode_uses_guide_view_class_and_omits_pool_fraction() -> None:
    """
    In guide mode, the sketch view gets guide-view instead of lasso and the Suggest progress badge omits pool fractions.
    """
    from sketchloop.page.status import GUIDE_VIEW_CLASS, describe_candidate_progress
    from sketchloop.page.ui import build_study_drawing_outputs

    drawing = DrawingView(experiment="p1", number=1, condition=StudyCondition.AI, initial_prompt="a chair",
                          guidance_prompt="", is_open=True, suggestions_enabled=True, started_at=None, capture_count=0)
    guided_status = CandidateStatusView(state=RunnerState.IDLE, job_kind=None, pool_count=0, pool_size=1,
                                        job_seconds=None, typical_job_seconds=None, latest_lasso=None,
                                        latest_outcome=None, visible_reveals=0, problem=None, sketching=False,
                                        suggestion_resets=0, guided=True)

    # Sketch view receives guide-view rather than lasso, while Suggest stays enabled.
    _, another, sketch_view, *_ = build_study_drawing_outputs(drawing, guided_status)
    assert sketch_view.elem_classes == [GUIDE_VIEW_CLASS], f"Expected guide-view class, got {sketch_view.elem_classes}"
    assert LASSO_CLASS not in sketch_view.elem_classes and another.interactive is True, "Guide mode must enable Suggest"

    # Progress HTML omits the x/y pool count in guide mode.
    progress_html = describe_candidate_progress(drawing, guided_status)
    assert 'data-ready=""' in progress_html, f"Expected empty data-ready in guide mode, got {progress_html}"

    # A guide that accepts part focus gets the existing click and circle gesture layer as well.
    _, another, sketch_view, *_ = build_study_drawing_outputs(drawing, replace(guided_status, guided_focus=True))
    assert set(sketch_view.elem_classes) == {GUIDE_VIEW_CLASS, LASSO_CLASS}, "Codex cannot receive area gestures"
    assert another.interactive, "Part focus disabled the Suggest button"

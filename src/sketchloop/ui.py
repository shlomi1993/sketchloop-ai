"""
The Gradio browser page, a thin layer over AppController for webcam or upload rounds and guided drawings.
"""

import cv2
import gradio as gr
import json
import math
import numpy as np
import threading
import time
import webbrowser

from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Final, TypeAlias

from sketchloop.app import (NO_FRAME_MESSAGE, STALE_DRAWING_MESSAGE, AppController, CandidateStatusView, DrawingView,
                           GeneratorReadiness, RevealOutcome, RevealView)
from sketchloop.candidate_runner import RunnerState
from sketchloop.capture import InvalidSketchError
from sketchloop.domain import Rotation, SketchLoopError, SketchSource
from sketchloop.experiments import StudyCondition
from sketchloop.reveal import InvalidLassoError
from sketchloop.settings import UiSettings
from sketchloop.settings_switch import SettingsSwitch


SOURCE_CHOICES: Final = [("Webcam", SketchSource.WEBCAM), ("File", SketchSource.UPLOAD)]

# The page source each ui.source setting starts with.
SOURCE_BY_SETTING: Final = {"webcam": SketchSource.WEBCAM, "file": SketchSource.UPLOAD}

# A webcam facing the person sees the paper upside down.
DEFAULT_ROTATION_BY_SOURCE: Final = {SketchSource.WEBCAM: Rotation.DEG_180, SketchSource.UPLOAD: Rotation.DEG_000}


# Page styles, scripts, and icons shipped as package data.
STATIC_DIR: Final = Path(__file__).parent / "static"
STYLESHEET_PATH: Final = STATIC_DIR / "ui.css"
SCRIPT_PATH: Final = STATIC_DIR / "ui.js"
FAVICON_PATH: Final = STATIC_DIR / "sketchloop-icon-light.svg"
ICON_VIEWBOX: Final = 'viewBox="71 16 655 655"'
LOGO_VIEWBOX: Final = 'viewBox="91 164 614 358"'

STALE_FRAME_MESSAGE: Final = "The webcam stopped sending frames. Restart it and try again."

# Guided drawing texts. Nothing on the page names a task or goal, since the system is never told one.
EXPERIMENT_NAME_HINT: Final = "Use a code such as participant1_car. Never use a real name."
FINISH_FIRST_MESSAGE: Final = "Finish the current drawing first."
OPEN_DRAWING_LABEL: Final = "Sketch"

# Study page texts. The participant's words are the same in both conditions and never name the experiment or condition.
INITIAL_PROMPT_PLACEHOLDER: Final = "What the participant will draw, such as a car, side view"
GUIDANCE_PROMPT_PLACEHOLDER: Final = "A part to add, such as two round wheels"
WAITING_STATUS: Final = "Waiting for the experimenter to start."
DRAWING_STATUS: Final = "Drawing."
FINISHED_STATUS: Final = "Finished. Thank you."
CONDITION_CHOICES: Final = [("With AI", StudyCondition.AI), ("Without AI", StudyCondition.NO_AI)]
CONDITION_WORDS: Final = {StudyCondition.AI: "with AI", StudyCondition.NO_AI: "without AI"}
CHOOSE_CONDITION_MESSAGE: Final = "Choose a condition, then start the drawing."
EXPERIMENTER_LABEL: Final = "Experimenter"
CAMERA_STOPPED_NOTICE: Final = ("**The webcam stopped sending frames, so nothing is being saved.** "
                                 "Open the sidebar and press Record under the camera.")
START_LABEL: Final = "Start drawing"
FINISH_LABEL: Final = "\u25a0\ufe0e Finish Drawing"  # A square, like a music player's stop
SKETCHING_LIGHT_INTERVAL_SECONDS: Final = 0.5  # How often the page checks the sketching light

# Hidden candidate texts for an open drawing with AI. Each lasso text names the screen and the mouse, so no one circles on paper.
ANOTHER_LABEL: Final = "\u2726\ufe0e Suggest"  # A four-pointed sparkle for AI, showing another suggestion in the latest lasso
LASSO_HINT_STATUS: Final = "Circle an area on the screen with the mouse to see a suggestion there."
PROPOSAL_HINT_STATUS: Final = ("When you pause, a part may be circled for you. "
                                "You can also circle an area on the screen with the mouse.")
CIRCLE_FIRST_MESSAGE: Final = "Circle an area on the screen with the mouse first."
PREPARING_STATUS: Final = "No suggestion image is ready yet. The circled area shows one as soon as the next image is done"
PREPARING_WAIT: Final = "This can take about half a minute."
NO_SUGGESTION_STATUS: Final = "No suggestion for this area yet. Keep drawing or circle another area on the screen."
NO_OTHER_STATUS: Final = "No other suggestion for this area yet. Keep drawing or circle another area on the screen."
HIDE_HINT_STATUS: Final = "Click a suggestion on the screen to see another, or right click it to hide it."
GUIDE_STATUS: Final = "The guide suggests when you pause. Right click a suggestion to hide it, or press Suggest to ask now."
UNAVAILABLE_STATUS: Final = "Suggestions are unavailable right now. Keep drawing."
CIRCLE_AGAIN_STATUS: Final = "That circle did not arrive. Circle the area again on the screen with the mouse."
FAKE_CANDIDATES_PREFIX: Final = "**Test shapes:** these come from the fake generator, not from AI."

# The ready count and the bar for the candidate being made, which assumes this many seconds before the first candidate
# and stops short of full until the candidate lands.
FIRST_CANDIDATE_GUESS_SECONDS: Final = 15.0
PROGRESS_CAP: Final = 0.95

# The class that tells ui.js to put the lasso layer over the sketch view, set only in an open drawing with AI.
LASSO_CLASS: Final = "lasso"

# The class that tells ui.js to keep a sent lasso's outline while its suggestion is being prepared.
LASSO_PENDING_CLASS: Final = "lasso-pending"

# The class that grays a start field locked while a drawing is open.
LOCKED_FIELD_CLASS: Final = "locked-field"

# Experimenter alert texts. A problem stays as a calm line once it clears, until the next Start.
GENERATOR_FAILED_LINE: Final = "The suggestion model failed to start. Finish this drawing and restart SketchLoop."
EXTRA_TABS_NOTICE: Final = "**SketchLoop is open in {count} tabs.** Close the others, since they slow the sketch and the lasso."

# A tab that sent nothing for this many seconds counts as closed, since a hidden tab's timers can slow to once a minute.
RECONNECT_WAIT_SECONDS: Final = 8.0  # A tab still open from before a restart reloads within this, so no new one opens
OPEN_TAB_SECONDS: Final = 90.0
NEEDS_CHECK_CLASS: Final = "needs-check"

# The sidebar's width in pixels, which holds every control beside the sketch. ui.css repeats it, and folds the sidebar to
# a narrow rail.
SIDEBAR_WIDTH: Final = 340

# A panel icon, like a chat app's, on the button that folds the sidebar to its rail and opens it again.
FOLD_ICON: Final = ('<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" '
                    'aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg>')
CAMERA_HEIGHT: Final = 240


# A webcam frame older than this many capture intervals means the stream stopped.
STALE_FRAME_INTERVALS: Final = 10

# Serve only on this machine.
SERVER_HOST: Final = "127.0.0.1"

# The study page's only footer link, leaving out the API, runs, and settings pages.
STUDY_FOOTER_LINKS: Final = ["gradio"]

# A neutral look, so the images stand out.
THEME: Final = gr.themes.Default(primary_hue="indigo", neutral_hue="slate", radius_size="lg")


# A drawing's experiment, its number, and an uploaded file's path, so an unchanged upload is saved once per drawing.
UploadCaptureKey: TypeAlias = tuple[str | None, int, str]


# Participant status, Another suggestion, sketch view, name, condition, Finish, and experimenter status.
StudyDrawingOutputs: TypeAlias = tuple[gr.Markdown, gr.Button, gr.Image, gr.Textbox, gr.Radio, gr.Button, str]

# The participant status and whether Another suggestion is shown and enabled, as one tab last showed them.
HelpSignature: TypeAlias = tuple[str, bool, bool]

# A lasso's points or a click's position in canvas pixels, as ui.js sends them.
PointerGesture: TypeAlias = tuple[str, list[list[int]] | tuple[int, int]]

# A drawing's experiment, number, open state, and suggestion count, or None before the first drawing.
DrawingSignature: TypeAlias = tuple[str | None, int, bool, int] | None


# Ask before an orientation change restarts an open drawing, which the locked experiment name marks, and send Cancel if declined.
CONFIRM_ORIENTATION_SCRIPT: Final = """(orientation) => {
    const open = document.querySelector("#experiment-name.locked-field");
    const message = "Changing the orientation finishes this drawing and starts a new one in the same experiment. Continue?";
    if (open && !window.confirm(message)) return "Cancel";
    window.sketchloop?.markReorienting();
    return orientation;
}"""

# Ask before loading settings while a drawing is open, and send no file if declined.
CONFIRM_LOAD_SCRIPT: Final = """(name) => {
    const open = document.querySelector("#experiment-name.locked-field");
    const message = "A drawing is open. Loading settings stops it without finishing it. Continue?";
    return open && !window.confirm(message) ? null : name;
}"""

# Soften the sketch view while a new rotation turns it, passing the rotation on unchanged.
MARK_REORIENTING_SCRIPT: Final = "(degrees) => { window.sketchloop?.markReorienting(); return degrees; }"


def label_generation_button(paused: bool) -> str:
    """
    Name what the pause button does next.
    """
    return "\u25b6\ufe0e Resume Suggestions" if paused else "\u23f8\ufe0e Pause Suggestions"


def build_header_logo() -> str:
    """
    Embed the packaged light and dark icons for the sidebar's top row.

    Returns:
        str: Accessible logo markup with theme-specific image variants.
    """
    # Embed packaged icons cropped to their drawing, so the app needs no repository path or extra file-serving permission.
    images = []
    for mode in ("light", "dark"):
        svg = (STATIC_DIR / f"sketchloop-icon-{mode}.svg").read_text(encoding="utf-8").replace(ICON_VIEWBOX, LOGO_VIEWBOX)
        encoded = b64encode(svg.encode("utf-8")).decode("ascii")
        images.append(f'<img class="logo-{mode}" src="data:image/svg+xml;base64,{encoded}" alt="">')

    return '<span id="logo" role="img" aria-label="SketchLoop logo">' + "".join(images) + '</span>'


def build_sidebar_brand() -> str:
    """
    Build the sidebar's top row: the logo and title, which open a folded sidebar, and the button that folds it to a rail.
    """
    return (f'<div class="sidebar-brand"><div class="brand-home" data-sketchloop-sidebar="open">{build_header_logo()}'
            '<span class="brand-title">SketchLoop</span></div><button type="button" class="fold-button" '
            f'data-sketchloop-sidebar="toggle" aria-label="Close sidebar" title="Close sidebar">{FOLD_ICON}</button></div>')


def pick_rotation(choice: str, use_raw: bool) -> int:
    """
    Pick the rotation the page offers, 0 for the raw sketch, which skips preprocessing and so cannot be turned.
    """
    return Rotation.DEG_000 if use_raw else DEFAULT_ROTATION_BY_SOURCE[choice]


def can_start_drawing(name: str | None, is_open: bool) -> bool:
    """
    Tell whether an experiment name was typed and no drawing is open, so a drawing can start.
    """
    return bool((name or "").strip()) and not is_open


def is_drawing_open(view: DrawingView | None) -> bool:
    """
    Tell whether a drawing is open and so takes suggestions.
    """
    return view is not None and view.is_open


def can_start_study_drawing(name: str | None, condition: str | None, initial_prompt: str | None, is_open: bool) -> bool:
    """
    Tell whether a name, a condition, and an Initial prompt were given and no drawing is open, so a study drawing can start.
    """
    return can_start_drawing(name, is_open) and bool(condition) and bool((initial_prompt or "").strip())


def label_start_button(condition: str | None) -> str:
    """
    Repeat the chosen condition on Start, such as "Start with AI", so a wrong choice shows before the click.
    """
    return f"Start {CONDITION_WORDS[StudyCondition(condition)]}" if condition else START_LABEL


def offers_ai_help(view: DrawingView | None) -> bool:
    """
    Tell whether a drawing is open with AI help, so the participant can draw a lasso and ask for another suggestion.
    """
    return is_drawing_open(view) and view.suggestions_enabled


def describe_preparing(waited_seconds: float) -> str:
    """
    Say that the circled area's suggestion is being prepared, how long it has waited, and how long it can take.
    """
    # Say that the circled area's suggestion is being prepared, how long it has waited, and roughly how long it can take.
    return f"{PREPARING_STATUS}, {waited_seconds:.0f} s so far. {PREPARING_WAIT}"


def describe_suggestion_line(candidates: CandidateStatusView, is_fake: bool, waited_seconds: float = 0.0,
                             proposes: bool = False) -> str:
    """
    Say what the latest lasso gave, or how to draw one, labelling pieces from the fake generator.

    Args:
        candidates (CandidateStatusView): Hidden candidates' status with the latest lasso outcome.
        is_fake (bool): Whether the fake generator made the candidates.
        waited_seconds (float, optional): Seconds a waiting lasso has waited so far. Defaults to 0.0.
        proposes (bool, optional): Whether the system circles a part at each pause. Defaults to False.

    Returns:
        str: One status line for the participant.
    """
    # Say what a lasso gave, or how to draw one, labelling pieces from the fake generator.
    outcome, visible = candidates.latest_outcome, candidates.visible_reveals
    if candidates.state == RunnerState.UNAVAILABLE or outcome == RevealOutcome.UNAVAILABLE:
        return UNAVAILABLE_STATUS

    if candidates.guided:
        return GUIDE_STATUS

    if outcome == RevealOutcome.PREPARING:
        return describe_preparing(waited_seconds)

    # A lasso that found nothing says so, even when pieces show elsewhere. Another suggestion says its own line.
    if outcome == RevealOutcome.NONE:
        return NO_SUGGESTION_STATUS

    if visible:
        return f"{FAKE_CANDIDATES_PREFIX} {HIDE_HINT_STATUS}" if is_fake else HIDE_HINT_STATUS

    return PROPOSAL_HINT_STATUS if proposes else LASSO_HINT_STATUS


def describe_participant_status(view: DrawingView | None, candidates: CandidateStatusView | None = None,
                                is_fake: bool = False, waited_seconds: float = 0.0, proposes: bool = False) -> str:
    """
    Say the drawing's state to the participant in the same words in both conditions, never naming the experiment or condition.

    Args:
        view (DrawingView | None): The latest drawing, or None before the first.
        candidates (CandidateStatusView | None, optional): Hidden candidate status of an open drawing with AI, or None.
            Defaults to None.
        is_fake (bool, optional): Whether the fake generator makes the candidates. Defaults to False.
        waited_seconds (float, optional): Seconds a waiting lasso has waited. Defaults to 0.0.
        proposes (bool, optional): Whether the system circles a part at each pause. Defaults to False.

    Returns:
        str: The participant's status, with the reminder to say when done under any suggestion line.
    """
    if view is None:
        return WAITING_STATUS

    if not view.is_open:
        return FINISHED_STATUS

    # Without AI there is no suggestion line, so the status is the plain drawing line.
    if not offers_ai_help(view) or candidates is None:
        return DRAWING_STATUS

    return describe_suggestion_line(candidates, is_fake, waited_seconds, proposes)


def estimate_job_progress(job_seconds: float | None, typical_job_seconds: float | None) -> float | None:
    """
    Estimate the running candidate's share done, kept below full until it lands.

    Args:
        job_seconds (float | None): Seconds the running job has taken, or None when nothing is generated.
        typical_job_seconds (float | None): Median seconds of recent candidates, or None before the first.

    Returns:
        float | None: Share done from 0 to the cap, or None when nothing is being generated.
    """
    # The running candidate's share done, kept below full until it lands, or None when nothing is being generated.
    if job_seconds is None:
        return None

    return min(job_seconds / (typical_job_seconds or FIRST_CANDIDATE_GUESS_SECONDS), PROGRESS_CAP)


def describe_candidate_progress(view: DrawingView | None, candidates: CandidateStatusView) -> str:
    """
    Give the ready count and the share done of the suggestion being made, which ui.js shows on the Suggest button, only in
    an open drawing with AI.

    Args:
        view (DrawingView | None): The latest drawing, or None before the first.
        candidates (CandidateStatusView): Hidden candidate status of the open drawing.

    Returns:
        str: HTML carrying the count, such as 7/10, the percent done, empty while nothing is generated, and the number of
            resets, which ui.js animates, or "".
    """
    if not offers_ai_help(view) or candidates.state is None:
        return ""

    progress = estimate_job_progress(candidates.job_seconds, candidates.typical_job_seconds)
    percent = "" if progress is None else str(round(100 * progress))
    ready = f"{candidates.pool_count}/{candidates.pool_size}"
    return f'<div data-ready="{ready}" data-progress="{percent}" data-resets="{candidates.suggestion_resets}"></div>'


def describe_sketching_light(sketching: bool) -> str:
    """
    Give the sketching light's state, on while the camera sees the person drawing, which ui.js shows on the sketch view.
    """
    return f'<div data-sketching="{"on" if sketching else "off"}"></div>'


@contextmanager
def report_on_page(*, as_warning: bool = False) -> Iterator[None]:
    """
    Show a typed or file failure in the block as the page's one-line error, or as a warning that lets the action finish.

    Args:
        as_warning (bool, optional): Show a warning and go on instead of stopping with an error. Defaults to False.

    Returns:
        Iterator[None]: Control for the block whose failures the page shows.
    """
    try:
        yield
    except (SketchLoopError, OSError) as error:
        if not as_warning:
            raise gr.Error(str(error)) from error

        gr.Warning(str(error))


def read_page_json(payload: str, unreadable: object = None) -> object:
    """
    Decode JSON that ui.js wrote, giving the unreadable value for a payload that is not JSON.

    Args:
        payload (str): JSON text from the page script.
        unreadable (object, optional): Value to give for text that is not JSON. Defaults to None.

    Returns:
        object: The decoded value, or the unreadable value.
    """
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return unreadable


def is_point(value: object) -> bool:
    """
    Tell whether a value is a pair of finite numbers, as ui.js writes a pointer position.
    """
    return isinstance(value, list) and len(value) == 2 and all(
        isinstance(number, int | float) and math.isfinite(number) for number in value)


def parse_pointer_payload(payload: str | None) -> PointerGesture | None:
    """
    Read the lasso or click the page script wrote, skipping lasso points without numbers.

    Args:
        payload (str | None): JSON gesture from the page script, or None.

    Returns:
        PointerGesture | None: The lasso points or click position by kind, or None for an empty or malformed payload.
    """
    gesture = read_page_json(payload) if payload else None
    if not isinstance(gesture, dict):
        return None

    # Keep a lasso's points with two numbers, skipping one without, as from an image swapped mid-drag.
    kind = gesture.get("kind")
    if kind == "lasso" and isinstance(gesture.get("points"), list):
        points = [[int(point[0]), int(point[1])] for point in gesture["points"] if is_point(point)]
        return ("lasso", points) if len(points) >= 3 else None

    # A click or a right click names one position.
    position = [gesture.get("x"), gesture.get("y")]
    if kind in ("click", "dismiss") and is_point(position):
        return kind, (int(position[0]), int(position[1]))

    return None


def describe_experimenter_status(view: DrawingView | None, problem: str | None = None, paused: bool = False) -> str:
    """
    Name the experiment, its condition, start time, and state, with a failed suggestion's full line or another problem.

    Args:
        view (DrawingView | None): The latest drawing, or None before the first.
        problem (str | None, optional): A problem to name, such as a suggestion error, or None for the latest failed
            suggestion's line, if any. Defaults to None.
        paused (bool, optional): Whether suggestions are paused, named while a drawing with AI is open. Defaults to False.

    Returns:
        str: One status line for the experimenter, such as "p1_car, without AI, started 10:02, drawing open".
    """
    # Before the first drawing there is nothing to name, so the status stays empty.
    if view is None:
        return ""

    # Name each known part, leaving out a condition or start time the drawing does not have.
    parts = [view.experiment or f"Drawing {view.number}"]
    if view.condition is not None:
        parts.append(CONDITION_WORDS[view.condition])
    if view.started_at is not None:
        parts.append(f"started {view.started_at:%H:%M}")
    parts.append("drawing open" if view.is_open else "drawing finished")
    if paused and offers_ai_help(view):
        parts.append("suggestions paused")
    status = ", ".join(parts)

    # Add the problem, or the latest failed suggestion's line, which the participant sees only in calm words.
    detail = problem or (view.suggestion_lines[-1] if view.latest_suggestion_failed and view.suggestion_lines else None)
    return f"{status}. {detail}" if detail else status


def style_experimenter_panel(needs_check: bool) -> gr.Column:
    """
    Label and mark the experimenter panel when something needs a check, in neutral words the participant may see.
    """
    return gr.Column(elem_classes=["card", NEEDS_CHECK_CLASS] if needs_check else ["card"])


def sign_drawing(view: DrawingView | None) -> DrawingSignature:
    """
    Sum up what the participant's status and buttons show for a drawing, so a tab updates them only when it changes.
    """
    if view is None:
        return None

    return view.experiment, view.number, view.is_open, view.suggestion_count


def build_prompt_boxes(view: DrawingView | None) -> tuple[gr.Textbox, gr.Textbox]:
    """
    Show the open drawing's Initial prompt locked gray, and its Guidance prompt only in an open drawing with AI.

    Args:
        view (DrawingView | None): The latest drawing, or None before the first.

    Returns:
        tuple[gr.Textbox, gr.Textbox]: The Initial prompt and Guidance prompt updates, both empty outside an open drawing.
    """
    is_open = is_drawing_open(view)
    initial = gr.Textbox(value=view.initial_prompt if is_open else "", interactive=not is_open,
                         elem_classes=[LOCKED_FIELD_CLASS] if is_open else [])
    shows_ai = offers_ai_help(view)
    guidance = gr.Textbox(value=view.guidance_prompt if shows_ai else "", visible=shows_ai, interactive=shows_ai)
    return initial, guidance


def build_study_drawing_outputs(view: DrawingView | None, candidates: CandidateStatusView | None = None, *,
                                is_fake: bool = False, clear_sketch: bool = False, waited_seconds: float = 0.0,
                                proposes: bool = False, paused: bool = False) -> StudyDrawingOutputs:
    """
    Turn the latest drawing into the study page's statuses, the AI controls, the start inputs, and Finish.

    Args:
        view (DrawingView | None): The latest drawing, or None before the first.
        candidates (CandidateStatusView | None, optional): Hidden candidate status, or None. Defaults to None.
        is_fake (bool, optional): Whether the fake generator makes the candidates. Defaults to False.
        clear_sketch (bool, optional): Empty the sketch view, as after a start or finish. Defaults to False.
        waited_seconds (float, optional): Seconds a waiting lasso has waited. Defaults to 0.0.
        proposes (bool, optional): Whether the system circles a part at each pause. Defaults to False.
        paused (bool, optional): Whether suggestions are paused. Defaults to False.

    Returns:
        StudyDrawingOutputs: Values for the study drawing components.
    """
    # Show Another suggestion and the lasso layer only in an open drawing with AI, removed everywhere else.
    is_open = is_drawing_open(view)
    shows_ai = offers_ai_help(view)
    has_lasso = shows_ai and candidates is not None and (candidates.latest_lasso is not None or candidates.guided)
    another = gr.Button(visible=shows_ai, interactive=has_lasso)
    sketch_update: dict[str, object] = {"value": None} if clear_sketch else {}
    sketch_view = gr.Image(elem_classes=[LASSO_CLASS] if shows_ai else [], **sketch_update)

    # Lock the name and condition gray while a drawing is open, showing the open drawing's name as a placeholder and its
    # condition as the choice, and leave the next drawing an empty choice, so no tab can start it with a stale value.
    locked = [LOCKED_FIELD_CLASS] if is_open else []
    name_update: dict[str, object] = {"value": ""} if is_open else {}
    name_box = gr.Textbox(info=FINISH_FIRST_MESSAGE if is_open else EXPERIMENT_NAME_HINT, interactive=not is_open,
                          placeholder=view.experiment if view is not None and is_open else "", elem_classes=locked,
                          **name_update)
    condition = gr.Radio(value=view.condition if view is not None and is_open else None, interactive=not is_open,
                         elem_classes=locked)
    finish = gr.Button(value=FINISH_LABEL, interactive=is_open, visible=is_open)

    # The status line shows in both conditions, marked while a lasso waits so ui.js keeps its outline.
    pending = shows_ai and candidates is not None and candidates.latest_outcome == RevealOutcome.PREPARING
    status = gr.Markdown(value=describe_participant_status(view, candidates, is_fake, waited_seconds, proposes),
                         elem_classes=[LASSO_PENDING_CLASS] if pending else [])
    return status, another, sketch_view, name_box, condition, finish, describe_experimenter_status(view, paused=paused)


def name_upload_capture(view: DrawingView | None, choice: str, upload_path: str | None) -> UploadCaptureKey | None:
    """
    Name an upload's interval capture by its drawing and file, or None for a webcam frame, which changes with every tick.
    """
    if view is None or upload_path is None or SketchSource(choice) != SketchSource.UPLOAD:
        return None

    return view.experiment, view.number, upload_path


def describe_capture_failure(error: Exception, interval_seconds: float) -> str:
    """
    Say in one line that saving the drawing failed and that the page keeps trying.
    """
    return f"**Saving the drawing failed.** {error} The page tries again every {interval_seconds:g} s."


def decode_preview(payload: bytes) -> np.ndarray:
    """
    Decode encoded preview bytes into an RGB image for display.
    """
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True, slots=True, kw_only=True)
class ParticipantArea:
    """
    The participant sketch with its lasso, the Guidance prompt, Another suggestion, and status.
    """
    sketch_view: gr.Image  # Paper canvas with revealed pieces, carrying the lasso class in an open drawing with AI
    guidance_prompt: gr.Textbox  # Optional part to add, shown and saved on every edit only in an open drawing with AI
    another: gr.Button  # Replaces the latest lasso's piece, shown only in an open drawing with AI
    progress: gr.HTML  # Hidden ready count and share done, which ui.js shows on the Suggest button
    gesture: gr.Textbox  # Lasso or click that ui.js writes, kept in the page but never shown
    send_gesture: gr.Button  # Hidden button ui.js clicks after writing a gesture
    status: gr.Markdown  # Hidden drawing state in the same words in both conditions, shown from the help icon
    shown_drawing: gr.State  # Signature of the drawing the status and buttons show, so the timer follows other tabs
    shown_help: gr.State  # Status and Another suggestion state this tab shows, so the status timer skips unchanged ticks
    shown_progress: gr.State  # Progress HTML this tab shows, so the status timer skips unchanged ticks


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimenterPanel:
    """
    The study page's experimenter controls in the sidebar, beside the participant's sketch.
    """
    panel: gr.Column  # The panel in the sidebar, marked while a problem needs a check
    name: gr.Textbox  # Experiment name, which also names the session folder
    condition: gr.Radio  # With AI or without AI, with no default
    initial_prompt: gr.Textbox  # What will be drawn, required at Start and locked gray while the drawing is open
    start: gr.Button  # Starts a study drawing with the name and condition
    finish: gr.Button  # Finishes the open drawing with the current sketch and the prompt box text
    reset: gr.Button  # Reset Suggestions, which clears the open AI drawing's pieces and hidden candidates
    pause: gr.Button  # Pause or Resume Suggestions, named by what it does next
    status: gr.Markdown  # Experiment, condition, start time, and state
    capture_notice: gr.Markdown  # Hidden current problem, which ui.js shows as a red popup, empty when nothing is wrong
    source: gr.Radio  # Webcam or upload choice
    orientation: gr.Radio  # Landscape or portrait canvas, locked during a drawing
    rotation: gr.Dropdown  # Degrees to turn the sketch clockwise
    webcam: gr.Image  # Live webcam preview that streams frames
    upload: gr.Image  # Uploaded sketch file, for dry runs
    focus_area: gr.Textbox  # Hidden shared focus area as JSON, which ui.js draws over the webcam preview
    sketching_light: gr.HTML | None  # Hidden sketching state, which ui.js shows under the help icon, None outside debug


class SketchPage:
    """
    The browser page, with handlers that share the controller and the newest webcam frame.
    """

    def __init__(self, controller: AppController, *, page_settings: UiSettings = UiSettings(),
                 show_hidden_images: bool = False, show_sketching_light: bool = False,
                 settings_switch: SettingsSwitch | None = None) -> None:
        """
        Store the controller and the page defaults.

        Args:
            controller (AppController): Service holding the generator and the session.
            page_settings (UiSettings, optional): Frame interval and the values the page's fields start with. Defaults
                to the built-in page settings.
            show_hidden_images (bool, optional): Show the open drawing's hidden candidate images below the experimenter
                controls. Defaults to False.
            show_sketching_light (bool, optional): Show a light under the help icon that turns green while sketching is
                detected. Defaults to False.
            settings_switch (SettingsSwitch | None, optional): Loads another settings file, or None to offer none.
                Defaults to None.

        Returns:
            None: No return value.
        """
        self.controller = controller
        self.settings_switch = settings_switch
        self.page_settings = page_settings
        self.show_hidden_images = show_hidden_images
        self.show_sketching_light = show_sketching_light
        self.capture_interval_seconds = page_settings.capture_interval_seconds

        # The newest webcam frame in BGR order and when it arrived, shared by all tabs and read together under the lock.
        self.frame_lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_time = 0.0

        # The failed interval save the experimenter sees, empty while saving works, and the upload saved last.
        self.capture_failure = ""
        self.saved_upload: UploadCaptureKey | None = None

        # The study page's problem last printed in the terminal, empty while everything works.
        self.reported_problem = ""
        self.reported_sketch_change: tuple[int, float] | None = None  # Latest reset of the suggestions printed, None before one

        # A sheet a lasso could not read.
        self.gesture_problem = ""

        # The waiting lasso, by experiment, drawing, and number, and when the page first saw it wait, shared by all tabs.
        self.pending_lasso: tuple[tuple[str | None, int, int | None], float] | None = None

        # Each tab's session and when its webcam stream last brought a frame, whose answer carries the preview, so the frame
        # timer leaves that tab's preview alone.
        self.streaming_tabs: dict[str, float] = {}

        # Each open tab's session and when it last sent a status tick, since extra tabs starve the browser's connections.
        self.open_tabs: dict[str, float] = {}
        self.tab_lock = threading.Lock()
        self.connected_tabs: set[str] = set()  # Sessions connected until Gradio reports their disconnect
        self.last_tab_closed_at: float | None = None  # Start of the reload grace period, absent until the last tab closes

    def take_fresh_frame(self) -> tuple[np.ndarray, float] | None:
        """
        Return the newest webcam frame and its age in seconds, or None when it is missing or stale.
        """
        max_age_seconds = STALE_FRAME_INTERVALS * self.capture_interval_seconds

        # Read the frame and its arrival time together.
        with self.frame_lock:
            frame_age_seconds = time.monotonic() - self.latest_frame_time
            is_fresh = self.latest_frame is not None and frame_age_seconds <= max_age_seconds
            return (self.latest_frame, frame_age_seconds) if is_fresh else None

    def toggle_source(self, choice: str, use_raw: bool = False) -> tuple[gr.Image, gr.Image, gr.Dropdown]:
        """
        Show the input for the chosen source and reset the rotation to its default.
        """
        rotation_choice = gr.Dropdown(value=pick_rotation(choice, use_raw), interactive=not use_raw)
        is_webcam = choice == SketchSource.WEBCAM
        return gr.Image(visible=is_webcam), gr.Image(visible=not is_webcam), rotation_choice

    def show_canvas_orientation(self) -> gr.Radio:
        """
        Show the shared canvas orientation, which stays changeable, since a change during a drawing restarts the experiment.

        Returns:
            gr.Radio: Selected orientation and whether it can be changed.
        """
        # Keep every tab in step with the shared canvas.
        width, height = self.controller.canvas_size
        orientation = "Portrait" if height > width else "Landscape"
        return gr.Radio(value=orientation, interactive=True, render=False)

    def change_canvas_orientation(self, orientation: str) -> gr.Radio:
        """
        Apply a canvas orientation change or warn when a drawing has already started.

        Args:
            orientation (str): Landscape or Portrait selected by the experimenter.

        Returns:
            gr.Radio: The actual shared orientation and its current lock state.
        """
        # The browser sends Cancel when the person declined restarting the drawing, which leaves everything as it was.
        if orientation not in ("Landscape", "Portrait"):
            return self.show_canvas_orientation()

        # During a drawing, the change finishes it and opens the next drawing of the experiment in the new orientation.
        with report_on_page(as_warning=True):
            self.controller.set_canvas_orientation(orientation)

        return self.show_canvas_orientation()

    def show_focus_area(self) -> str:
        """
        Show the shared focus area as a JSON list, or null for the whole frame, for ui.js to draw.
        """
        return json.dumps(self.controller.focus_area)

    def change_focus_area(self, payload: str | None) -> tuple[object, ...]:
        """
        Apply a focus area dragged on the camera view, or clear it, after ui.js asked before restarting an open drawing.

        Args:
            payload (str | None): The focus area as a JSON list of four fractions, or null to clear it.

        Returns:
            tuple[object, ...]: The shared focus area and an emptied change box.
        """
        # Ignore anything but null or a list, which ui.js never sends, and let the controller check the list's values.
        area = read_page_json(payload or "null", unreadable=payload)
        if area is not None and not isinstance(area, list):
            print(f"Study page: a focus area could not be read, so it was ignored: {payload!r}", flush=True)
            return self.show_focus_area(), ""

        # During a drawing, the change finishes it and opens the next drawing of the experiment with the new area.
        with report_on_page(as_warning=True):
            self.controller.set_focus_area(None if area is None else tuple(area))

        return self.show_focus_area(), ""

    def turn_preview(self, degrees: int | None) -> gr.Image:
        """
        Turn the webcam preview by switching its rotation CSS class.
        """
        return gr.Image(elem_classes=[f"rotate-{int(degrees or 0)}"])

    def store_frame(self, frame: np.ndarray | None) -> None:
        """
        Keep the newest streamed webcam frame, converted from RGB to BGR, and when it arrived, ignoring a missing one.
        """
        if frame is not None:
            bgr_frame = np.ascontiguousarray(frame[:, :, ::-1])
            with self.frame_lock:
                self.latest_frame = bgr_frame
                self.latest_frame_time = time.monotonic()

    def pick_current_sketch(self, choice: str, upload_path: str | None) -> Path | np.ndarray | None:
        """
        Return the newest fresh webcam frame or the uploaded file, whichever source is chosen, or None when there is none.
        """
        if SketchSource(choice) == SketchSource.WEBCAM:
            fresh_frame = self.take_fresh_frame()
            return fresh_frame[0] if fresh_frame else None

        return None if upload_path is None else Path(upload_path)

    def show_sketch_preview(self, choice: str, upload_path: str | None, rotation_degrees: int,
                            use_raw: bool) -> np.ndarray | dict | None:
        """
        Show the current sketch with the open drawing's suggestion, or as the generator would receive it otherwise.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            use_raw (bool): Whether to skip preprocessing and rotation.

        Returns:
            np.ndarray | dict | None: The preview in RGB order, a skip that keeps the last guided preview, or None when
                there is no usable sketch yet.
        """
        sketch = self.pick_current_sketch(choice, upload_path)
        rotation = int(rotation_degrees or 0)

        # While a drawing is open, show the paper with the suggestion's overlay, keeping the last one when the paper is hidden.
        guided = self.controller.preview_guided_sketch(sketch, rotation)
        if guided is None and is_drawing_open(self.controller.latest_drawing()):
            return gr.skip()

        payload = guided or self.controller.preview_sketch(sketch, rotation, use_raw)
        return None if payload is None else decode_preview(payload)

    def find_sketch(self, choice: str, upload_path: str | None) -> tuple[Path | np.ndarray | None, float | None]:
        """
        Return the chosen source's sketch and a webcam frame's age, or None and None when there is no fresh sketch.
        """
        if SketchSource(choice) != SketchSource.WEBCAM:
            return None if upload_path is None else Path(upload_path), None

        return self.take_fresh_frame() or (None, None)

    def take_sketch(self, choice: str, upload_path: str | None) -> tuple[Path | np.ndarray | None, float | None]:
        """
        Return the chosen source's sketch and a webcam frame's age, refusing a frame from before the stream stopped.
        """
        sketch, frame_age_seconds = self.find_sketch(choice, upload_path)
        if sketch is None and SketchSource(choice) == SketchSource.WEBCAM and self.latest_frame is not None:
            raise gr.Error(STALE_FRAME_MESSAGE)

        return sketch, frame_age_seconds

    def open_drawing(self, name: str | None, condition: StudyCondition | None = None, initial_prompt: str = "") -> DrawingView:
        """
        Start a named experiment with its first drawing, refusing while a drawing is open and showing errors as one line.
        """
        # Never end an open drawing by starting another, even from a second tab.
        if is_drawing_open(self.controller.latest_drawing()):
            raise gr.Error(FINISH_FIRST_MESSAGE)

        # An invalid or taken name or a blank Initial prompt is refused with one line, and the current session stays.
        with report_on_page():
            return self.controller.start_drawing(name or "", condition, initial_prompt=initial_prompt)

    def close_drawing(self, choice: str, upload_path: str | None, rotation_degrees: int, guidance_prompt: str | None,
                      prompt_suggestion_id: str | None) -> DrawingView:
        """
        Finish the open drawing, keeping the current sketch as its final capture and the Guidance prompt as its final one.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            guidance_prompt (str | None): Guidance prompt text at finish, or None when the page shows no Guidance prompt.
            prompt_suggestion_id (str | None): ID of the prompt suggestion written into the prompt box, or None.

        Returns:
            DrawingView: The finished drawing.
        """
        # Refuse a stopped or missing webcam frame, so the drawing never ends without its final capture.
        sketch, frame_age_seconds = self.take_sketch(choice, upload_path)
        if sketch is None:
            raise gr.Error(NO_FRAME_MESSAGE)

        with report_on_page():
            return self.controller.finish_drawing(sketch, SketchSource(choice), rotation=int(rotation_degrees or 0),
                                                  frame_age_seconds=frame_age_seconds, guidance_prompt=guidance_prompt,
                                                  prompt_suggestion_id=prompt_suggestion_id)

    def record_capture_quietly(self, choice: str, upload_path: str | None, rotation_degrees: int,
                               upload_key: UploadCaptureKey | None) -> None:
        """
        Save an interval capture of the open drawing when one is due, keeping any failure for the notice instead of raising.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            upload_key (UploadCaptureKey | None): The upload's capture key, or None for a webcam frame.
        """
        # A stopped stream passes no frame, which the controller skips, so gaps show only in the capture times.
        sketch, frame_age_seconds = self.find_sketch(choice, upload_path)
        try:
            capture = self.controller.record_drawing_capture(sketch, SketchSource(choice), rotation=int(rotation_degrees or 0),
                                                             frame_age_seconds=frame_age_seconds)
        except (SketchLoopError, OSError) as error:
            # Ignore a drawing that finished meanwhile, and otherwise keep the line until a save works.
            is_open = is_drawing_open(self.controller.latest_drawing())
            self.capture_failure = describe_capture_failure(error, self.controller.save_interval_seconds) if is_open else ""
            return

        # A saved capture clears the notice and marks the upload as saved, while a capture that was not due changes nothing.
        if capture is not None:
            self.capture_failure = ""
            self.saved_upload = upload_key

    def save_due_capture(self, choice: str, upload_path: str | None, rotation_degrees: int) -> None:
        """
        Save the current sketch into the open drawing when a capture is due, keeping any failure for the notice.
        """
        # Save while a drawing is open, skipping an upload already saved in it, since saving it again stores a duplicate.
        view = self.controller.latest_drawing()
        upload_key = name_upload_capture(view, choice, upload_path)
        if not is_drawing_open(view):
            self.capture_failure = ""
        elif upload_key is None or upload_key != self.saved_upload:
            self.record_capture_quietly(choice, upload_path, rotation_degrees, upload_key)

    def update_study_start_button(self, name: str | None, condition: str | None, initial_prompt: str | None) -> gr.Button:
        """
        Name the chosen condition on Start, and enable it once a name, condition, and Initial prompt are given, unless a
        drawing is open.

        Args:
            name (str | None): Experiment name as typed.
            condition (str | None): Chosen study condition, or None.
            initial_prompt (str | None): Initial prompt as typed.

        Returns:
            gr.Button: The Start button with its label and whether it can be pressed.
        """
        is_open = is_drawing_open(self.controller.latest_drawing())
        ready = can_start_study_drawing(name, condition, initial_prompt, is_open)
        return gr.Button(value=label_start_button(condition), interactive=ready)

    def measure_lasso_wait(self, view: DrawingView | None, candidates: CandidateStatusView) -> float:
        """
        Count a waiting lasso's seconds from when the page first saw it wait, so the status can show them.

        Args:
            view (DrawingView | None): Latest drawing, or None.
            candidates (CandidateStatusView): Hidden candidates' status with the latest lasso outcome.

        Returns:
            float: Seconds the lasso has waited, 0 when none waits.
        """
        # Count a waiting lasso's seconds from when the page first saw it wait, so the status can show them.
        if view is None or candidates.latest_outcome != RevealOutcome.PREPARING:
            return 0.0

        key = (view.experiment, view.number, candidates.latest_lasso)
        if self.pending_lasso is None or self.pending_lasso[0] != key:
            self.pending_lasso = (key, time.monotonic())
        return time.monotonic() - self.pending_lasso[1]

    def prefill_start_fields(self) -> tuple[gr.Radio, gr.Button, gr.Textbox]:
        """
        Fill the condition and Initial prompt from the page settings, naming the condition on Start.
        """
        settings = self.page_settings
        condition = gr.Radio(value=settings.condition, interactive=True, elem_classes=[])

        ready = can_start_study_drawing(settings.experiment, settings.condition, settings.initial_prompt, False)
        start = gr.Button(value=label_start_button(settings.condition), interactive=ready, visible=True)
        initial = gr.Textbox(value=settings.initial_prompt or "", interactive=True, elem_classes=[])
        return condition, start, initial

    def build_drawing_state(self, view: DrawingView | None, **options: bool) -> tuple[object, ...]:
        """
        Build the drawing outputs with the candidate status, then Start, the drawing signature, and both prompt boxes.

        Args:
            view (DrawingView | None): Latest drawing, or None before the first.
            **options (bool): Output flags passed on to the study drawing outputs.

        Returns:
            tuple[object, ...]: Values for the drawing outputs in page order.
        """
        # The drawing outputs with the open drawing's candidate status, then Start, the signature, and both prompts.
        candidates = self.controller.describe_candidates()
        is_fake = self.controller.candidate_generator.identity.is_fake
        waited_seconds = self.measure_lasso_wait(view, candidates)
        start = gr.Button(value=START_LABEL, interactive=False, visible=not is_drawing_open(view))
        outputs = build_study_drawing_outputs(view, candidates, is_fake=is_fake, waited_seconds=waited_seconds,
                                              proposes=self.controller.reveal_params.propose_areas,
                                              paused=self.controller.generation_paused, **options)
        initial, guidance = build_prompt_boxes(view)

        # Before the first drawing, keep the start fields the page settings fill, so a reload does not clear them.
        if view is None:
            condition, start, initial = self.prefill_start_fields()
            outputs = (*outputs[:4], condition, *outputs[5:])
        return *outputs, start, sign_drawing(view), initial, guidance

    def start_study_drawing(self, name: str | None, condition: str | None, initial_prompt: str | None = "") -> tuple[object, ...]:
        """
        Start a study drawing with the Initial prompt as typed, which the controller refuses when blank.

        Args:
            name (str | None): Experiment code as typed.
            condition (str | None): Chosen study condition.
            initial_prompt (str | None, optional): Initial prompt as typed. Defaults to "".

        Returns:
            tuple[object, ...]: Drawing controls, both prompts, and the panel update.
        """
        # Refuse a start without a condition before creating any record.
        if not condition:
            raise gr.Error(CHOOSE_CONDITION_MESSAGE)

        view = self.open_drawing(name, StudyCondition(condition), initial_prompt or "")

        # A new drawing starts with a clear alert, since problems from the previous one were seen.
        self.gesture_problem = ""
        return *self.build_drawing_state(view, clear_sketch=True), gr.skip()

    def submit_guidance(self, guidance_prompt: str | None, shown_drawing: tuple[str | None, int, bool, int]) -> None:
        """
        Save a Guidance prompt edit for the drawing this tab shows, so an old tab cannot change another experiment.
        """
        # Bind an edit to the drawing this tab shows, so an old tab cannot change another experiment.
        with report_on_page():
            self.controller.save_guidance_prompt(guidance_prompt or "", shown_drawing[0], shown_drawing[1])

    def save_guidance_prompt(self, guidance_prompt: str | None, shown_drawing: DrawingSignature) -> None:
        """
        Save the Guidance prompt only while the tab shows an open drawing.
        """
        # Only an open drawing's Guidance prompt is saved, since the box shows only then.
        if shown_drawing is not None and shown_drawing[2]:
            self.submit_guidance(guidance_prompt, shown_drawing)

    def press_finish(self, choice: str, upload_path: str | None, rotation_degrees: int, guidance_prompt: str | None,
                     shown_drawing: DrawingSignature) -> tuple[object, ...]:
        """
        Save the final sketch and, with AI, the Guidance prompt on one press, leaving the drawing open if saving fails.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch path or None.
            rotation_degrees (int): Clockwise rotation in degrees.
            guidance_prompt (str | None): Current Guidance prompt text, empty when the box is hidden.
            shown_drawing (DrawingSignature): Drawing signature used to reject stale actions.

        Returns:
            tuple[object, ...]: Finished drawing controls, both prompts, and the sketch update.
        """
        # A tab that shows no open drawing cannot finish one.
        if shown_drawing is None or not shown_drawing[2]:
            raise gr.Error(STALE_DRAWING_MESSAGE)

        # Only a drawing with AI shows the Guidance prompt, so save an unsaved edit and send it, and send none without AI.
        view = self.controller.latest_drawing()
        final_guidance = None
        if offers_ai_help(view):
            final_guidance = guidance_prompt or ""
            if final_guidance != view.guidance_prompt:
                self.submit_guidance(final_guidance, shown_drawing)
        view = self.close_drawing(choice, upload_path, rotation_degrees, final_guidance, None)
        return self.build_drawing_state(view, clear_sketch=True)

    def report_sketch_change(self, sketch_change: tuple[int, float] | None) -> None:
        """
        Print one terminal line for each reset of the suggestions after the sketch changed too much.
        """
        if sketch_change is None or sketch_change == self.reported_sketch_change:
            return

        self.reported_sketch_change = sketch_change
        print(f"Study page: the sketch changed {sketch_change[1]:.0%} since the last pause, so the suggestions were reset.",
              flush=True)

    def describe_help(self) -> tuple[gr.Markdown, gr.Button, HelpSignature]:
        """
        Describe the participant status and Another suggestion for the latest drawing, with the timer's signature.

        Returns:
            tuple[gr.Markdown, gr.Button, HelpSignature]: The status, the Another suggestion button, and a signature.
        """
        # The participant status and Another suggestion for the latest drawing, with the signature the status timer compares.
        view = self.controller.latest_drawing()
        candidates = self.controller.describe_candidates()
        self.report_sketch_change(candidates.sketch_change)
        waited_seconds = self.measure_lasso_wait(view, candidates)
        status = describe_participant_status(view, candidates, self.controller.candidate_generator.identity.is_fake,
                                             waited_seconds, self.controller.reveal_params.propose_areas)

        # Mark a waiting lasso, so ui.js keeps its outline until the suggestion or its absence shows.
        shows_ai = offers_ai_help(view)
        has_lasso = shows_ai and (candidates.latest_lasso is not None or candidates.guided)
        pending = shows_ai and candidates.latest_outcome == RevealOutcome.PREPARING
        return (gr.Markdown(value=status, elem_classes=[LASSO_PENDING_CLASS] if pending else []),
                gr.Button(visible=shows_ai, interactive=has_lasso), (status, shows_ai, has_lasso))

    def refresh_progress(self, shown_progress: str | None) -> tuple[object, ...]:
        """
        Follow the ready count and share done, empty outside a drawing with AI and changed only when they change.

        Args:
            shown_progress (str | None): Progress HTML the tab shows now.

        Returns:
            tuple[object, ...]: The progress HTML and its new value, or skips when unchanged.
        """
        # Follow the ready count and share done, empty outside a drawing with AI and changed only when they change.
        progress = describe_candidate_progress(self.controller.latest_drawing(), self.controller.describe_candidates())
        if progress == shown_progress:
            return gr.skip(), gr.skip()

        return gr.HTML(value=progress), progress

    def refresh_help(self, shown_help: HelpSignature | None) -> tuple[object, ...]:
        """
        Update the status and Another suggestion only when their signature changed.
        """
        # Follow a waiting lasso and other tabs, changing nothing while the status and button stay the same.
        status, another, signature = self.describe_help()
        return (gr.skip(), gr.skip(), gr.skip()) if signature == shown_help else (status, another, signature)

    def note_tab(self, request: gr.Request | None) -> None:
        """
        Remember the tab's session as open, so the experimenter hears about extra tabs.
        """
        # Remember the tab's session as open, so the experimenter hears about extra tabs.
        session = getattr(request, "session_hash", None)
        if session:
            with self.tab_lock:
                self.open_tabs[session] = time.monotonic()
                self.connected_tabs.add(session)
                self.last_tab_closed_at = None

    def forget_tab(self, request: gr.Request | None = None) -> None:
        """
        Forget a tab that closed or reloaded.
        """
        # Only a known session can begin shutdown, and another connected tab keeps the server alive.
        session = getattr(request, "session_hash", None) or ""
        with self.tab_lock:
            self.open_tabs.pop(session, None)
            if session in self.connected_tabs:
                self.connected_tabs.remove(session)
                if not self.connected_tabs:
                    self.last_tab_closed_at = time.monotonic()

    def should_close_server(self) -> bool:
        """
        Close when other settings were loaded, or after the last tab disconnects and the reload grace period passes.
        """
        if self.settings_switch is not None and self.settings_switch.is_requested:
            return True

        with self.tab_lock:
            return self.last_tab_closed_at is not None and time.monotonic() - self.last_tab_closed_at >= RECONNECT_WAIT_SECONDS

    def count_open_tabs(self) -> int:
        """
        Drop tabs silent for too long, which closed without the page hearing, then count the rest.

        Returns:
            int: Open tabs.
        """
        # Drop a tab silent for too long, which closed without the page hearing, then count the rest.
        now = time.monotonic()
        with self.tab_lock:
            for session, seen_at in list(self.open_tabs.items()):
                if now - seen_at > OPEN_TAB_SECONDS:
                    self.open_tabs.pop(session, None)
            return len(self.open_tabs)

    def refresh_status(self, shown_help: HelpSignature | None, shown_progress: str | None,
                       request: gr.Request | None = None) -> tuple[object, ...]:
        """
        Follow a waiting lasso, the ready count, the orientation, and the focus area on one tick, with few requests per tab.

        Args:
            shown_help (HelpSignature | None): The status and Another suggestion state this tab shows.
            shown_progress (str | None): The progress HTML this tab shows.
            request (gr.Request | None, optional): The tab's request, which names its session. Defaults to None.

        Returns:
            tuple[object, ...]: Status, Another suggestion, its signature, the progress, its text, orientation, and focus area.
        """
        self.note_tab(request)
        return (*self.refresh_help(shown_help), *self.refresh_progress(shown_progress), self.show_canvas_orientation(),
                self.show_focus_area())

    def refresh_sketching_light(self) -> str:
        """
        Give the sketching light's current state.
        """
        return describe_sketching_light(self.controller.describe_candidates().sketching)

    def show_after_reveal(self, choice: str, upload_path: str | None, rotation_degrees: int,
                          calm_line: str | None = None) -> tuple[object, ...]:
        """
        Show the changed overlay at once with the new status and button, or a refusal's calm line as the status.

        Args:
            choice (str): Selected sketch source.
            upload_path (str | None): Uploaded file path, or None.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            calm_line (str | None, optional): Line that replaces the status after a refusal, or None. Defaults to None.

        Returns:
            tuple[object, ...]: The status, the preview, the Another suggestion button, and their signature.
        """
        # Show the changed overlay at once rather than at the next frame tick, with the new status and button.
        preview = self.refresh_study_preview(choice, upload_path, rotation_degrees)
        status, another, signature = self.describe_help()
        if calm_line is None:
            return status, preview, another, signature

        # A refusal replaces the status, and the unchanged signature lets the status timer keep it until something changes.
        return gr.Markdown(value=calm_line, elem_classes=[]), preview, another, signature

    def reveal_calmly(self, reveal: Callable[[Path | np.ndarray, float | None], object], choice: str, upload_path: str | None,
                      rotation_degrees: int) -> tuple[object, ...]:
        """
        Run a lasso, click, or Another suggestion with the current sketch, telling the participant only calm lines.

        Args:
            reveal (Callable[[Path | np.ndarray, float | None], object]): Controller call given the sketch and frame age.
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.

        Returns:
            tuple[object, ...]: The status, sketch view, Another suggestion, and its signature.
        """
        # A stopped camera shows on the experimenter's alert through the save timer, so the participant only keeps drawing.
        sketch, frame_age_seconds = self.find_sketch(choice, upload_path)
        if sketch is None:
            return self.show_after_reveal(choice, upload_path, rotation_degrees, UNAVAILABLE_STATUS)

        # A refused lasso is a calm hint, an unreadable sheet goes to the experimenter, and anything else is an error.
        try:
            result = reveal(sketch, frame_age_seconds)
        except InvalidLassoError as error:
            return self.show_after_reveal(choice, upload_path, rotation_degrees, str(error))
        except InvalidSketchError as error:
            self.gesture_problem = f"**A suggestion could not read the sheet.** {error}"
            return self.show_after_reveal(choice, upload_path, rotation_degrees, UNAVAILABLE_STATUS)
        except (SketchLoopError, OSError) as error:
            raise gr.Error(str(error)) from error

        # Only Another suggestion finds nothing at once, since a lasso waits for its own candidate, so say it has no other.
        self.gesture_problem = ""
        found_nothing = isinstance(result, RevealView) and result.outcome == RevealOutcome.NONE
        return self.show_after_reveal(choice, upload_path, rotation_degrees, NO_OTHER_STATUS if found_nothing else None)

    def handle_gesture(self, payload: str | None, choice: str, upload_path: str | None, rotation_degrees: int,
                       shown_drawing: DrawingSignature) -> tuple[object, ...]:
        """
        Reveal a suggestion inside a lasso, or hide the piece under a click, then show the result.

        Args:
            payload (str | None): The lasso or click ui.js wrote.
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            shown_drawing (DrawingSignature): Drawing shown in the tab, used to reject stale gestures.

        Returns:
            tuple[object, ...]: The status, sketch view, Another suggestion, its signature, and an emptied gesture box.
        """
        # Never drop a gesture silently. One that cannot be read, or from a tab showing no open drawing, is named in the
        # terminal, and the participant is asked to circle again while the save timer brings the tab up to date.
        gesture = parse_pointer_payload(payload)
        if gesture is None or shown_drawing is None or not shown_drawing[2]:
            reason = "could not be read" if gesture is None else "came from a tab showing no open drawing"
            print(f"Study page: a lasso or click {reason}, so the participant was asked to circle again.", flush=True)
            calm_line = CIRCLE_AGAIN_STATUS if offers_ai_help(self.controller.latest_drawing()) else None
            return *self.show_after_reveal(choice, upload_path, rotation_degrees, calm_line), ""

        # Send the lasso or click with the current frame and the tab's drawing.
        kind, position = gesture
        source, rotation = SketchSource(choice), int(rotation_degrees or 0)
        shown = {"experiment": shown_drawing[0], "drawing_number": shown_drawing[1]}
        if kind == "lasso":
            def reveal(sketch: Path | np.ndarray, frame_age_seconds: float | None) -> object:
                """
                Ask the controller to reveal a piece in the drawn lasso from this frame.
                """
                return self.controller.reveal_in_lasso(sketch, source, rotation=rotation, points=position,
                                                       frame_age_seconds=frame_age_seconds, **shown)

        # A left click on a piece shows the next suggestion in its lasso, and a right click hides it.
        elif kind == "click":
            def reveal(sketch: Path | np.ndarray, frame_age_seconds: float | None) -> object:
                """
                Ask the controller for the next suggestion under the click from this frame.
                """
                return self.controller.show_next_at(sketch, source, rotation=rotation, x=position[0], y=position[1],
                                                    frame_age_seconds=frame_age_seconds, **shown)
        else:
            def reveal(sketch: Path | np.ndarray, frame_age_seconds: float | None) -> object:
                """
                Ask the controller to dismiss the piece under the click from this frame.
                """
                return self.controller.dismiss_at(sketch, source, rotation=rotation, x=position[0], y=position[1],
                                                  frame_age_seconds=frame_age_seconds, **shown)

        return *self.reveal_calmly(reveal, choice, upload_path, rotation_degrees), ""

    def stream_gesture(self, payload: str | None, choice: str, upload_path: str | None, rotation_degrees: int,
                       shown_drawing: DrawingSignature) -> Iterator[tuple[object, ...]]:
        """
        Handle a gesture, first showing the sketch view without the piece a right click hides, before its record is saved.

        Args:
            payload (str | None): The lasso or click ui.js wrote.
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            shown_drawing (DrawingSignature): Drawing shown in the tab, used to reject stale gestures.

        Returns:
            Iterator[tuple[object, ...]]: The early view after a hit, then the result handle_gesture gives.
        """
        # A right click on a piece takes it off the view at once, since saving the dismiss capture takes a moment more.
        gesture = parse_pointer_payload(payload)
        if gesture is not None and gesture[0] == "dismiss" and shown_drawing is not None and shown_drawing[2]:
            try:
                hidden = self.controller.hide_piece_at(*gesture[1], experiment=shown_drawing[0], drawing_number=shown_drawing[1])
            except SketchLoopError:
                hidden = None
            if hidden is not None:
                yield *self.show_after_reveal(choice, upload_path, rotation_degrees), gr.skip()

        yield self.handle_gesture(payload, choice, upload_path, rotation_degrees, shown_drawing)

    def show_another(self, choice: str, upload_path: str | None, rotation_degrees: int,
                     shown_drawing: DrawingSignature) -> tuple[object, ...]:
        """
        Replace the latest lasso's piece with one from another candidate, then show the result.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            shown_drawing (DrawingSignature): Drawing shown in the tab, used to reject stale presses.

        Returns:
            tuple[object, ...]: The status, sketch view, Another suggestion, and its signature.
        """
        # With an AI guide, Suggest asks it for a suggestion at once.
        candidates = self.controller.describe_candidates()
        if candidates.guided and shown_drawing is not None and shown_drawing[2]:
            with report_on_page():
                self.controller.request_guide_suggestion(shown_drawing[0], shown_drawing[1])

            return self.show_after_reveal(choice, upload_path, rotation_degrees)

        # Another suggestion applies to the latest lasso, which only an open drawing with AI has.
        lasso = candidates.latest_lasso
        if shown_drawing is None or not shown_drawing[2] or lasso is None:
            raise gr.Error(STALE_DRAWING_MESSAGE if lasso is not None else CIRCLE_FIRST_MESSAGE)

        def reveal(sketch: Path | np.ndarray, frame_age_seconds: float | None) -> object:
            """
            Ask the controller for Another suggestion in the lasso from this frame.
            """
            return self.controller.reveal_another(sketch, SketchSource(choice), rotation=int(rotation_degrees or 0), lasso=lasso,
                                                  experiment=shown_drawing[0], drawing_number=shown_drawing[1],
                                                  frame_age_seconds=frame_age_seconds)

        return self.reveal_calmly(reveal, choice, upload_path, rotation_degrees)

    def stream_study_preview(self, frame: np.ndarray | None, choice: str, upload_path: str | None, rotation_degrees: int,
                             request: gr.Request | None = None) -> np.ndarray | dict:
        """
        Keep the streamed frame and answer with its preview at once, so a stroke shows as soon as its frame arrives.

        Args:
            frame (np.ndarray | None): The streamed webcam frame in RGB order, or None.
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            request (gr.Request | None, optional): The tab's request, which names its session. Defaults to None.

        Returns:
            np.ndarray | dict: The preview, or a skip when there is none or the file source is chosen.
        """
        self.store_frame(frame)
        session = getattr(request, "session_hash", None)
        if frame is None or SketchSource(choice) != SketchSource.WEBCAM:
            return gr.skip()

        # Mark this tab as streaming, so its frame timer leaves the preview to the stream.
        if session:
            self.streaming_tabs[session] = time.monotonic()
        return self.refresh_study_preview(choice, upload_path, rotation_degrees)

    def refresh_timed_preview(self, choice: str, upload_path: str | None, rotation_degrees: int,
                              request: gr.Request | None = None) -> np.ndarray | dict:
        """
        Refresh the preview on the frame timer, except in a tab whose own webcam stream brings it with each frame.
        """
        # A tab streaming recently gets its preview from the stream, and any other tab follows the shared frame here.
        streamed_at = self.streaming_tabs.get(getattr(request, "session_hash", None) or "")
        stream_is_live = streamed_at is not None and time.monotonic() - streamed_at < 3 * self.capture_interval_seconds
        if stream_is_live and SketchSource(choice) == SketchSource.WEBCAM:
            return gr.skip()

        return self.refresh_study_preview(choice, upload_path, rotation_degrees)

    def refresh_study_preview(self, choice: str, upload_path: str | None, rotation_degrees: int) -> np.ndarray | dict:
        """
        Show the paper with the open suggestion's overlay, leaving the view as it is outside a drawing or without paper.
        """
        payload = self.controller.preview_guided_sketch(self.pick_current_sketch(choice, upload_path), int(rotation_degrees or 0))
        return gr.skip() if payload is None else decode_preview(payload)

    def find_study_problem(self, view: DrawingView | None, choice: str) -> str:
        """
        Name what the experimenter must check: a failed save, a stopped webcam in an open drawing, an unreadable sheet at a
        lasso, extra tabs, a suggestion model that failed to start, or stopped generation.

        Args:
            view (DrawingView | None): Latest drawing, or None.
            choice (str): Selected sketch source.

        Returns:
            str: The first problem found, or an empty string when nothing needs checking.
        """
        if self.capture_failure:
            return self.capture_failure

        is_webcam = SketchSource(choice) == SketchSource.WEBCAM
        if is_drawing_open(view) and is_webcam and self.take_fresh_frame() is None:
            return CAMERA_STOPPED_NOTICE

        if self.gesture_problem:
            return self.gesture_problem

        tab_count = self.count_open_tabs()
        if tab_count > 1:
            return EXTRA_TABS_NOTICE.format(count=tab_count)

        if self.controller.generator_readiness == GeneratorReadiness.FAILED:
            return self.controller.generator_problem or GENERATOR_FAILED_LINE

        return self.controller.describe_candidates().problem or ""

    def report_problem(self, problem: str) -> None:
        """
        Print one terminal line when a problem starts or changes, and one when everything works again.
        """
        if problem == self.reported_problem:
            return

        # Print without the Markdown emphasis the panel uses.
        plain = problem.replace("**", "")
        print(f"Study page check needed: {plain}" if problem else "Study page: saving and the webcam work again.", flush=True)
        self.reported_problem = problem

    def save_study_capture(self, choice: str, upload_path: str | None, rotation_degrees: int, shown_notice: str | None,
                           shown_drawing: DrawingSignature) -> tuple[object, ...]:
        """
        Save the open drawing when due, flag a failed save or a stopped webcam, and follow drawing changes from other tabs.

        Args:
            choice (str): Chosen sketch source.
            upload_path (str | None): Uploaded sketch file, if any.
            rotation_degrees (int): Degrees to turn the sketch clockwise.
            shown_notice (str | None): The problem this tab shows.
            shown_drawing (DrawingSignature): The drawing state this tab's participant status and buttons show.

        Returns:
            tuple[object, ...]: The problem, drawing controls, and prompt fields, each a skip when unchanged.
        """
        # Save when due, then name any problem once in the terminal.
        self.save_due_capture(choice, upload_path, rotation_degrees)
        view = self.controller.latest_drawing()
        problem = self.find_study_problem(view, choice)
        self.report_problem(problem)

        # Update the problem and the panel only when the problem changes, so ticks never flicker.
        if (shown_notice or "") == problem:
            notice_updates: tuple[object, ...] = (gr.skip(), gr.skip())
        else:
            notice_updates = (gr.Markdown(value=problem), style_experimenter_panel(bool(problem)))

        # Follow a start, finish, or suggestion from another tab, and leave this tab's status alone otherwise.
        signature = sign_drawing(view)
        if signature == shown_drawing:
            return (*notice_updates, *(gr.skip() for _ in range(11)))

        # A change within the same drawing must not overwrite a Guidance prompt being typed in this tab.
        *state, initial, guidance = self.build_drawing_state(view)
        same_drawing = signature is not None and shown_drawing is not None and signature[:3] == shown_drawing[:3]
        prompts = (gr.skip(), gr.skip()) if same_drawing else (initial, guidance)
        return (*notice_updates, *state, *prompts)

    def restore_study_view(self, request: gr.Request | None = None) -> tuple[object, ...]:
        """
        Show the latest drawing on page load, and count the tab as open.
        """
        self.note_tab(request)
        return self.build_drawing_state(self.controller.latest_drawing())

    def show_newest_hidden_image(self, shown_id: str | None) -> tuple[object, ...]:
        """
        Show the newest hidden image once a new one is generated, and leave the hidden images view alone otherwise.

        Args:
            shown_id (str | None): ID of the newest hidden image the view showed, or None.

        Returns:
            tuple[object, ...]: The image, its position, and the newest ID, or skips when nothing is new.
        """
        newest = self.controller.find_newest_hidden_id()
        if newest is None or newest == shown_id:
            return gr.skip(), gr.skip(), gr.skip()

        return (*self.controller.show_hidden_image(0), newest)

    def show_generation_button(self) -> gr.Button:
        """
        Name what the pause button does next, which a new drawing resets to Pause, since each starts with suggestions on.
        """
        return gr.Button(value=label_generation_button(self.controller.generation_paused))

    def toggle_generation(self) -> tuple[gr.Button, str]:
        """
        Pause generating suggestion images when running, or resume it when paused, relabel the button, and name the pause
        in the experimenter status.
        """
        paused = not self.controller.generation_paused
        self.controller.set_generation_paused(paused)
        return gr.Button(value=label_generation_button(paused)), describe_experimenter_status(self.controller.latest_drawing(),
                                                                                             paused=paused)

    def reset_suggestions(self, shown_drawing: DrawingSignature) -> None:
        """
        Clear the open AI drawing's pieces and hidden candidates, so suggestions start from the beginning.
        """
        if shown_drawing is None or not shown_drawing[2]:
            raise gr.Error(STALE_DRAWING_MESSAGE)

        # A drawing without AI has no suggestions to reset, which the controller explains.
        with report_on_page():
            self.controller.reset_suggestions(shown_drawing[0], shown_drawing[1])

    def describe_stand_ins(self) -> str:
        """
        Warn the experimenter about each component that stands in for a real one, or show nothing when all are real.
        """
        warnings = self.controller.list_stand_in_warnings()
        return "".join(f'<p class="settings-warning">{escape(warning)}</p>' for warning in warnings)

    def list_settings_files(self) -> gr.Dropdown:
        """
        Offer the settings files as they are now, since the settings page may have added or deleted some.
        """
        with report_on_page():
            return gr.Dropdown(choices=self.settings_switch.list_names())

    def load_settings(self, name: str | None) -> str | dict[str, object]:
        """
        Load a settings file, which starts the server again, and cover the page until it comes back.
        """
        if not name:
            return gr.skip()

        with report_on_page():
            self.settings_switch.load(name)
        return f'<div role="status"><p>Loading {escape(name)}.</p><p>The page comes back by itself.</p></div>'

    def _build_settings_menu(self) -> None:
        """
        Build the menu ui.js opens from the sidebar's Settings button, with the files to load and the settings page's link.
        """
        switch = self.settings_switch
        names = switch.list_names()
        with gr.Column(elem_id="settings-menu"):
            file = gr.Dropdown(choices=names, value=switch.current if switch.current in names else None, label="Settings file",
                               info="Loading one starts SketchLoop again with it.")
            load = gr.Button("Load", variant="primary")
            gr.HTML(f'<a href="{escape(switch.page_url)}" target="_blank" rel="noopener">Open the settings page</a>',
                    padding=False)
            refresh = gr.Button("List settings files", visible="hidden", elem_id="settings-refresh")

        # The menu lists the files each time it opens, and loading one covers the page until the server is back.
        cover = gr.HTML("", elem_id="settings-loading")
        refresh.click(self.list_settings_files, None, file, show_progress="hidden")
        load.click(self.load_settings, file, cover, js=CONFIRM_LOAD_SCRIPT, concurrency_id="session", concurrency_limit=1,
                   show_progress="hidden")

    def _build_header_options(self) -> None:
        """
        Build the Settings button, when other settings can be loaded, and the Light and Dark choices.
        """
        if self.settings_switch is not None:
            gr.HTML('<div class="theme-options"><button type="button" popovertarget="settings-menu">Settings</button></div>',
                    elem_id="settings-button")
        gr.HTML('<div class="theme-options" role="group" aria-label="Color theme">'
                '<button type="button" data-sketchloop-theme="light" aria-pressed="false">Light</button>'
                '<button type="button" data-sketchloop-theme="dark" aria-pressed="false">Dark</button></div>',
                elem_id="theme-switch")

    def _build_layout(self) -> tuple[ParticipantArea, ExperimenterPanel]:
        """
        Lay out the large sketch, and the sidebar beside it with the logo and title, Suggest, the Guidance prompt, and
        every other control.
        """
        if self.settings_switch is not None:
            self._build_settings_menu()

        # The source and rotation the page starts with, where no rotation setting means the source's usual one.
        settings = self.page_settings
        start_source = SOURCE_BY_SETTING[settings.source]
        is_webcam = start_source == SketchSource.WEBCAM
        start_rotation = DEFAULT_ROTATION_BY_SOURCE[start_source] if settings.rotation is None else settings.rotation

        # The large sketch, with the status ui.js shows from its help icon.
        with gr.Row(elem_id="participant"):
            with gr.Column(scale=1, elem_id="sketch-column"):
                sketch_view = gr.Image(label=OPEN_DRAWING_LABEL, interactive=False, buttons=[], elem_id="study-sketch-view")
                status = gr.Markdown(WAITING_STATUS, visible="hidden", elem_id="participant-status")
                progress = gr.HTML("", visible="hidden", elem_id="candidate-progress")

                # The script's lasso and click channel, kept in the page but never shown.
                gesture = gr.Textbox(label="Gesture", visible="hidden", elem_id="lasso-gesture")
                send_gesture = gr.Button("Send gesture", visible="hidden", elem_id="lasso-send")

        # The sidebar starts open, and ui.js folds it to a rail on request while it stays mounted, so the camera keeps
        # streaming. It holds the brand, the page options, the experiment, the suggestions, the drawing's actions, and the
        # camera with its settings, from the top down.
        with gr.Sidebar(label=EXPERIMENTER_LABEL, width=SIDEBAR_WIDTH, position=settings.sidebar_side,
                        elem_id="experimenter-sidebar"):
            with gr.Column(elem_id="experimenter", elem_classes="card") as panel:
                # The logo, title, and fold button stay at the top, then the Settings menu and the theme choices.
                gr.HTML(build_sidebar_brand(), elem_id="sidebar-brand")
                with gr.Row(elem_id="sidebar-header"):
                    self._build_header_options()
                name = gr.Textbox(value=settings.experiment or "", label="Experiment name", info=EXPERIMENT_NAME_HINT,
                                  max_lines=1, elem_id="experiment-name")
                condition = gr.Radio(choices=CONDITION_CHOICES, value=settings.condition, label="Condition", elem_id="condition")
                initial_prompt = gr.Textbox(value=settings.initial_prompt or "", label="Initial prompt",
                                            placeholder=INITIAL_PROMPT_PLACEHOLDER, lines=4, elem_id="initial-prompt")
                start = gr.Button(label_start_button(settings.condition), interactive=False)
                experimenter_status = gr.Markdown("", elem_id="experimenter-status")
                finish = gr.Button(FINISH_LABEL, variant="stop", interactive=False, visible=False, elem_id="finish-drawing")

                # Suggest and the Guidance prompt, shown only in a drawing with AI.
                another = gr.Button(ANOTHER_LABEL, variant="primary", visible=False, interactive=False,
                                    elem_id="another-suggestion")
                guidance_prompt = gr.Textbox(label="Guidance prompt", placeholder=GUIDANCE_PROMPT_PLACEHOLDER, lines=3,
                                             visible=False, elem_id="guidance-prompt")

                # Reset and pause share one row, half each.
                with gr.Row(equal_height=True):
                    reset = gr.Button("\u21ba\ufe0e Reset Suggestions", variant="secondary", elem_id="reset-suggestions", scale=1)
                    pause = gr.Button(label_generation_button(self.controller.generation_paused), variant="secondary",
                                      elem_id="pause-suggestions", scale=1)

                # The camera or sketch file, with its source, the canvas orientation, and the rotation.
                webcam = gr.Image(label="Camera", sources=["webcam"], streaming=True, type="numpy",
                                  webcam_options=gr.WebcamOptions(mirror=False), height=CAMERA_HEIGHT, elem_id="webcam",
                                  elem_classes=[f"rotate-{start_rotation}"], visible=is_webcam)
                upload = gr.Image(label="Sketch file", sources=["upload"], type="filepath", image_mode=None,
                                  visible=not is_webcam, height=CAMERA_HEIGHT, elem_id="sketch-file")
                source = gr.Radio(choices=SOURCE_CHOICES, value=start_source, label="Source")
                canvas = self.show_canvas_orientation()

                # The orientation and the rotation share one row under one title, since both frame the sketch. The rotation's
                # label stays for screen readers only.
                with gr.Row(elem_id="framing-row"):
                    orientation = gr.Radio(choices=["Landscape", "Portrait"], value=canvas.value,
                                           interactive=canvas.interactive, label="Sketch orientation and rotation",
                                           elem_id="orientation")
                    rotation = gr.Dropdown(choices=list(Rotation), value=start_rotation, label="Rotation", show_label=False,
                                           elem_id="rotation")

                # The focus area is dragged on the camera view, and its channel to the server is never shown.
                focus_area = gr.Textbox(label="Focus area", visible="hidden", elem_id="focus-area")
                focus_change = gr.Textbox(label="Focus area change", visible="hidden", elem_id="focus-area-change")
                send_focus = gr.Button("Send focus area", visible="hidden", elem_id="focus-area-send")
                sketching_light = (gr.HTML(describe_sketching_light(False), visible="hidden", elem_id="sketching-light")
                                   if self.show_sketching_light else None)
                capture_notice = gr.Markdown(visible="hidden", elem_id="capture-notice")
                gr.HTML(self.describe_stand_ins(), elem_id="stand-in-warnings")

                # The newest hidden image appears when it is generated, and a click shows the next one.
                if self.show_hidden_images:
                    gr.Markdown("### Hidden images")
                    hidden_index, hidden_newest = gr.State(0), gr.State(None)
                    hidden_image = gr.Image(label="Hidden image", interactive=False, height=300)
                    hidden_outputs = [hidden_image, hidden_index]
                    hidden_image.select(self.controller.show_hidden_image, hidden_index, hidden_outputs, show_progress="hidden")
                    gr.Timer(2).tick(self.show_newest_hidden_image, hidden_newest, [*hidden_outputs, hidden_newest],
                                     show_progress="hidden")

        participant = ParticipantArea(sketch_view=sketch_view, guidance_prompt=guidance_prompt, another=another,
                                      progress=progress, gesture=gesture, send_gesture=send_gesture, status=status,
                                      shown_drawing=gr.State(None), shown_help=gr.State(None), shown_progress=gr.State(None))
        experimenter = ExperimenterPanel(panel=panel, name=name, condition=condition,
                                         initial_prompt=initial_prompt, start=start, finish=finish, reset=reset, pause=pause,
                                         status=experimenter_status, capture_notice=capture_notice, source=source,
                                         orientation=orientation, rotation=rotation, webcam=webcam, upload=upload,
                                         focus_area=focus_area, sketching_light=sketching_light)

        # A focus area dragged on the camera view, or cleared, arrives from ui.js, which asks first during a drawing.
        send_focus.click(self.change_focus_area, focus_change, [focus_area, focus_change], concurrency_id="session",
                         concurrency_limit=1, show_progress="hidden")
        return participant, experimenter

    def _wire_study_events(self, app: gr.Blocks, participant: ParticipantArea, experimenter: ExperimenterPanel) -> None:
        """
        Wire the study page's camera, start, finish, suggestion, timer, and page load events.

        Args:
            app (gr.Blocks): The page being built.
            participant (ParticipantArea): The participant's components.
            experimenter (ExperimenterPanel): The experimenter's components.
        """
        # Switch inputs, turn the preview, and keep webcam frames.
        sketch_inputs = [experimenter.source, experimenter.upload, experimenter.rotation]
        experimenter.source.change(self.toggle_source, [experimenter.source],
                                   [experimenter.webcam, experimenter.upload, experimenter.rotation])
        experimenter.rotation.change(self.turn_preview, experimenter.rotation, [experimenter.webcam], show_progress="hidden",
                                     js=MARK_REORIENTING_SCRIPT)
        # Every tab streams in its own slot, since a shared one stays held by another tab or a reloaded tab's ended stream.
        # Each frame's answer is its preview, so the sketch follows the pencil with no timer in between.
        experimenter.webcam.stream(self.stream_study_preview, [experimenter.webcam, *sketch_inputs], [participant.sketch_view],
                                   stream_every=self.capture_interval_seconds, show_progress="hidden", time_limit=None,
                                   concurrency_id="webcam-stream", concurrency_limit=None)

        # Apply only user-triggered orientation changes, with Start and Finish sharing the same mutation queue.
        experimenter.orientation.input(self.change_canvas_orientation, [experimenter.orientation], [experimenter.orientation],
                                        concurrency_id="session", concurrency_limit=1, show_progress="hidden",
                                        js=CONFIRM_ORIENTATION_SCRIPT)

        # Keep drawing state and both prompts together on Start, Finish, reload, and cross-tab drawing changes.
        drawing_outputs = [participant.status, participant.another, participant.sketch_view, experimenter.name,
                           experimenter.condition, experimenter.finish, experimenter.status]
        state_outputs = [*drawing_outputs, experimenter.start, participant.shown_drawing, experimenter.initial_prompt,
                         participant.guidance_prompt]
        start_inputs = [experimenter.name, experimenter.condition, experimenter.initial_prompt]
        for component in start_inputs:
            component.change(self.update_study_start_button, start_inputs, [experimenter.start], show_progress="hidden")
        starting = experimenter.start.click(self.start_study_drawing, start_inputs,
                                           [*state_outputs, experimenter.panel], concurrency_id="session",
                                           concurrency_limit=1, show_progress="hidden")
        starting.then(self.show_canvas_orientation, None, [experimenter.orientation], show_progress="hidden")
        starting.then(self.show_generation_button, None, [experimenter.pause], show_progress="hidden")

        # Pause or resume generating suggestion images, which the button's label and the experimenter status name.
        experimenter.pause.click(self.toggle_generation, None, [experimenter.pause, experimenter.status], show_progress="hidden")
        progress_outputs = [participant.progress, participant.shown_progress]
        starting.then(self.refresh_progress, [participant.shown_progress], progress_outputs, show_progress="hidden")

        # Finish saves the current frame and, with AI, the Guidance prompt on one press.
        finish_inputs = [*sketch_inputs, participant.guidance_prompt, participant.shown_drawing]
        finishing = experimenter.finish.click(self.press_finish, finish_inputs, state_outputs, concurrency_id="session",
                                             concurrency_limit=1, show_progress="hidden")
        finishing.then(self.show_canvas_orientation, None, [experimenter.orientation], show_progress="hidden")
        finishing.then(self.refresh_progress, [participant.shown_progress], progress_outputs, show_progress="hidden")

        # Reset suggestions clears the open AI drawing's pieces and hidden candidates and starts generating again, then shows
        # the emptied Suggest button and sketch view at once instead of at the next timer tick or frame.
        resetting = experimenter.reset.click(self.reset_suggestions, participant.shown_drawing, None, concurrency_id="session",
                                             concurrency_limit=1, show_progress="hidden")
        resetting.then(self.refresh_progress, [participant.shown_progress], progress_outputs, show_progress="hidden")
        resetting.then(self.refresh_study_preview, sketch_inputs, [participant.sketch_view], show_progress="hidden")

        # Save each Guidance prompt edit of an open drawing with AI without invoking a model.
        participant.guidance_prompt.input(self.save_guidance_prompt, [participant.guidance_prompt, participant.shown_drawing],
                                          None, concurrency_id="session", concurrency_limit=1, trigger_mode="always_last",
                                          show_progress="hidden")

        # A lasso or click from ui.js, and Another suggestion, show their result at once, with a small timer on the status.
        help_outputs = [participant.status, participant.sketch_view, participant.another, participant.shown_help]
        participant.send_gesture.click(self.stream_gesture, [participant.gesture, *sketch_inputs, participant.shown_drawing],
                                       [*help_outputs, participant.gesture], concurrency_id="session", concurrency_limit=1,
                                       show_progress="minimal", show_progress_on=[participant.status])
        participant.another.click(self.show_another, [*sketch_inputs, participant.shown_drawing], help_outputs,
                                  concurrency_id="session", concurrency_limit=1, show_progress="minimal",
                                  show_progress_on=[participant.status])

        # Follow a waiting lasso, the ready count, the orientation, and the focus area in one tick a second, so a suggestion, its
        # absence, progress, or another tab's start shows unasked with few requests per tab.
        status_timer = gr.Timer(1)
        status_timer.tick(self.refresh_status, [participant.shown_help, participant.shown_progress],
                          [participant.status, participant.another, participant.shown_help, *progress_outputs,
                           experimenter.orientation, experimenter.focus_area], show_progress="hidden")

        # In debug, follow the sketching light twice a second, so it goes out soon after drawing stops.
        if experimenter.sketching_light is not None:
            gr.Timer(SKETCHING_LIGHT_INTERVAL_SECONDS).tick(self.refresh_sketching_light, None, experimenter.sketching_light,
                                                             show_progress="hidden")

        # Follow the paper at the capture interval, and save, check the camera, and follow other tabs at the save interval.
        frame_timer = gr.Timer(self.capture_interval_seconds)
        frame_timer.tick(self.refresh_timed_preview, sketch_inputs, [participant.sketch_view], show_progress="hidden")
        capture_timer = gr.Timer(self.controller.save_interval_seconds)
        capture_outputs = [experimenter.capture_notice, experimenter.panel, *state_outputs]
        capture_timer.tick(self.save_study_capture, [*sketch_inputs, experimenter.capture_notice, participant.shown_drawing],
                           capture_outputs, concurrency_id="drawing-capture", concurrency_limit=1, show_progress="hidden")

        # Restore the drawing, its ready count, the orientation, and the focus area on load, and forget a tab once it closes.
        app.load(self.show_canvas_orientation, None, [experimenter.orientation])
        app.load(self.show_focus_area, None, [experimenter.focus_area])
        app.load(self.restore_study_view, None, state_outputs)
        app.load(self.show_generation_button, None, [experimenter.pause])
        app.load(self.refresh_progress, [participant.shown_progress], progress_outputs)
        app.unload(self.forget_tab)

    def _build_study_page(self, app: gr.Blocks) -> None:
        """
        Lay out and wire the study page: the title, the participant area, and the experimenter panel below it.
        """
        participant, experimenter = self._build_layout()

        self._wire_study_events(app, participant, experimenter)

    def build(self) -> gr.Blocks:
        """
        Build the page and wire its events, without launching it.
        """
        with gr.Blocks(title="SketchLoop", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
            self._build_study_page(app)

        return app


def open_tab_unless_reconnected(app: gr.Blocks, page: "SketchPage") -> None:
    """
    Open the page in a browser tab only when no tab from before a restart reloaded, so restarts never pile up tabs.
    """
    # Do not reopen a tab the person already closed during the startup wait.
    with page.tab_lock:
        should_open = not page.connected_tabs and page.last_tab_closed_at is None
    if should_open:
        webbrowser.open(app.local_url)


def serve_app(app: gr.Blocks, controller: AppController, page: "SketchPage") -> None:
    """
    Serve a built page on this machine only, with no share link, the theme, CSS, and script, and access to the runs folder only.

    Args:
        app (gr.Blocks): Page built by SketchPage.
        controller (AppController): Service whose store holds the runs folder.
        page (SketchPage): The page, which counts the open tabs.

    Returns:
        None: No return value.
    """
    # Show only the "Built with Gradio" footer link and keep no call history, so participants find no API or settings pages.
    # The script reads whether to start the webcam stream by itself from a value set before it.
    autostart = json.dumps(page.page_settings.autostart_record)
    script = SCRIPT_PATH.read_text(encoding="utf-8")
    head = f"<script>window.sketchloopAutostartRecord = {autostart};</script><script>{script}</script>"
    app.launch(server_name=SERVER_HOST, share=False, ssr_mode=False, inbrowser=False, theme=THEME,
               css_paths=[STYLESHEET_PATH], head=head, favicon_path=FAVICON_PATH,
               allowed_paths=[str(controller.store.root.resolve())], max_file_size="20mb", show_error=False,
               footer_links=STUDY_FOOTER_LINKS, run_history=False, prevent_thread_lock=True)

    # A tab left open by the previous server reloads by itself, so open a new one only when none came back.
    opener = threading.Timer(RECONNECT_WAIT_SECONDS, open_tab_unless_reconnected, args=(app, page))
    opener.start()

    # Let a refresh reconnect, but release the server and return to controller cleanup after the last tab closes.
    try:
        while app.is_running and not page.should_close_server():
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        opener.cancel()
        app.close()


def launch_app(controller: AppController, *, page_settings: UiSettings = UiSettings(), show_hidden_images: bool = False,
               show_sketching_light: bool = False, settings_switch: SettingsSwitch | None = None) -> None:
    """
    Build the page for the controller and serve it on this machine.

    Args:
        controller (AppController): Service holding the generator and the session.
        page_settings (UiSettings, optional): Frame interval and the values the page's fields start with. Defaults to
            the built-in page settings.
        show_hidden_images (bool, optional): Show the open drawing's hidden candidate images below the experimenter
            controls. Defaults to False.
        show_sketching_light (bool, optional): Show a light under the help icon that turns green while sketching is
            detected. Defaults to False.
        settings_switch (SettingsSwitch | None, optional): Loads another settings file, which ends serving, or None to
            offer none. Defaults to None.

    Returns:
        None: No return value.
    """
    page = SketchPage(controller, page_settings=page_settings, show_hidden_images=show_hidden_images,
                      show_sketching_light=show_sketching_light, settings_switch=settings_switch)
    serve_app(page.build(), controller, page)

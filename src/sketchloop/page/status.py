"""
The page's wording and status lines: the texts the participant and the experimenter see, and the functions that choose them.
"""

from typing import Final, TypeGuard

from sketchloop.app.views import CandidateStatusView, DrawingView, RevealOutcome
from sketchloop.candidates.runner import RunnerState
from sketchloop.experiments import StudyCondition


# Guided drawing texts. Nothing on the page names a task or goal, since the system is never told one.
EXPERIMENT_NAME_HINT: Final = "Use a code such as participant1_car. Never use a real name."
FINISH_FIRST_MESSAGE: Final = "Finish the current drawing first."
OPEN_DRAWING_LABEL: Final = "Sketch"

# Study page texts. The participant's words are the same in both conditions and never name the experiment or condition.
INITIAL_PROMPT_PLACEHOLDER: Final = "What the participant will draw, such as a car, side view"
GUIDANCE_PROMPT_PLACEHOLDER: Final = "What to add or change next"
WAITING_STATUS: Final = "Waiting for the experimenter to start."
DRAWING_STATUS: Final = "Drawing."
FINISHED_STATUS: Final = "Finished. Thank you."
CONDITION_CHOICES: Final = [("With AI", StudyCondition.AI), ("Without AI", StudyCondition.NO_AI)]
CONDITION_WORDS: Final = {StudyCondition.AI: "with AI", StudyCondition.NO_AI: "without AI"}
CHOOSE_CONDITION_MESSAGE: Final = "Choose a condition, then start the drawing."
EXPERIMENTER_LABEL: Final = "Experimenter"
CAMERA_STOPPED_NOTICE: Final = ("**The webcam stopped sending frames, so nothing is being saved.** "
                                 "Open the sidebar and choose Stream under the camera.")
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

# The class that tells ui.js to enable right-click dismissal without left-drag lassoing in guide mode.
GUIDE_VIEW_CLASS: Final = "guide-view"

# The class that tells ui.js to keep a sent lasso's outline while its suggestion is being prepared.
LASSO_PENDING_CLASS: Final = "lasso-pending"

# The class that grays a start field locked while a drawing is open.
LOCKED_FIELD_CLASS: Final = "locked-field"

# Experimenter alert texts. A problem stays as a calm line once it clears, until the next Start.
GENERATOR_FAILED_LINE: Final = "The suggestion model failed to start. Finish this drawing and restart SketchLoop."
EXTRA_TABS_NOTICE: Final = "**SketchLoop is open in {count} tabs.** Close the others, since they slow the sketch and the lasso."



def is_drawing_open(view: DrawingView | None) -> TypeGuard[DrawingView]:
    """
    Tell whether a drawing is open and so takes suggestions.
    """
    return view is not None and view.is_open


def offers_ai_help(view: DrawingView | None) -> TypeGuard[DrawingView]:
    """
    Tell whether a drawing is open with AI help, so the participant can draw a lasso and ask for another suggestion.
    """
    return is_drawing_open(view) and view.suggestions_enabled


def label_generation_button(paused: bool) -> str:
    """
    Name what the pause button does next.
    """
    return "\u25b6\ufe0e Resume Suggestions" if paused else "\u23f8\ufe0e Pause Suggestions"


def label_start_button(condition: str | None) -> str:
    """
    Repeat the chosen condition on Start, such as "Start with AI", so a wrong choice shows before the click.
    """
    return f"Start {CONDITION_WORDS[StudyCondition(condition)]}" if condition else START_LABEL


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
    ready = "" if candidates.guided else f"{candidates.pool_count}/{candidates.pool_size}"
    return f'<div data-ready="{ready}" data-progress="{percent}" data-resets="{candidates.suggestion_resets}"></div>'


def describe_sketching_light(sketching: bool) -> str:
    """
    Give the sketching light's state, on while the camera sees the person drawing, which ui.js shows on the sketch view.
    """
    return f'<div data-sketching="{"on" if sketching else "off"}"></div>'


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

    # Add the problem, which the participant sees only in calm words.
    return f"{status}. {problem}" if problem else status


def describe_capture_failure(error: Exception, interval_seconds: float) -> str:
    """
    Say in one line that saving the drawing failed and that the page keeps trying.
    """
    return f"**Saving the drawing failed.** {error} The page tries again every {interval_seconds:g} s."

"""
View records the controller gives the browser page: drawings, captures, reveals, and the hidden candidates' state.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final

from sketchloop.candidates.pool import JobKind
from sketchloop.candidates.runner import RunnerState
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import CaptureRecord, LassoStatus, StudyCondition


class GeneratorReadiness(StrEnum):
    """
    Whether the candidate generator is starting, ready, or failed to start.
    """
    STARTING = "starting"  # Not started yet, or loading its model
    READY = "ready"  # Started and able to generate
    FAILED = "failed"  # Could not start


class RevealOutcome(StrEnum):
    """
    What a lasso or Another suggestion gave the page.
    """
    REVEALED = "revealed"  # A piece is shown
    PREPARING = "preparing"  # No usable candidate yet, one is being generated for this lasso
    NONE = "none"  # Nothing usable here after waiting, or no other candidate for Another suggestion
    UNAVAILABLE = "unavailable"  # The generator cannot run in this drawing


# Outcome of a lasso by its recorded status, which changes when a waiting lasso resolves.
LASSO_OUTCOMES: Final = {
    LassoStatus.PENDING: RevealOutcome.PREPARING,
    LassoStatus.REVEALED: RevealOutcome.REVEALED,
    LassoStatus.NO_CANDIDATE: RevealOutcome.NONE,
    LassoStatus.CANCELLED: RevealOutcome.NONE,
    LassoStatus.FAILED: RevealOutcome.UNAVAILABLE,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class RevealView:
    """
    A lasso's or Another suggestion's outcome as the page shows it.
    """
    drawing: int  # Drawing number
    lasso: int  # Lasso number
    outcome: RevealOutcome  # What the lasso or Another suggestion gave
    reveal: int | None  # Reveal number when revealed
    color: str | None  # Overlay color when revealed
    is_fake: bool  # Whether the fake generator made the candidates


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateStatusView:
    """
    The hidden candidates' state, pool, running job, latest lasso, and problem for the page's status line.
    """
    state: RunnerState | None  # None without AI or outside a drawing
    job_kind: JobKind | None  # Kind of candidate being generated, None when not generating
    pool_count: int  # Candidates ready
    pool_size: int = 0  # Most candidates the pool keeps, 0 without a runner
    job_seconds: float | None = None  # Seconds the running job has taken so far, None when not generating
    typical_job_seconds: float | None = None  # Median seconds of recent candidates, None before the first
    latest_lasso: int | None  # The lasso Another suggestion applies to
    latest_outcome: RevealOutcome | None  # Outcome of the latest lasso, which changes when a waiting lasso resolves
    visible_reveals: int  # Pieces on the overlay
    problem: str | None  # One line for the experimenter's alert, None when nothing is wrong
    sketching: bool = False  # Whether the camera sees the person drawing, False without a runner
    sketch_change: tuple[int, float] | None = None  # Number and change share of the latest reset for a changed sketch
    suggestion_resets: int = 0  # Times the open drawing's suggestions were reset, by the button or a changed sketch
    guided: bool = False  # Whether an AI guide serves the open drawing in place of hidden candidates
    guided_focus: bool = False  # Whether guide mode accepts clicks and circles to focus on a part


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureView:
    """
    A saved interval capture as the page may report it.
    """
    drawing: int  # Drawing number in the current session
    number: int  # Capture number in the drawing
    canvas_failed: bool  # Whether the paper canvas could not be made, so the capture holds only the raw frame


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawingView:
    """
    A drawing as the page reports it: its experiment, state, counts, and one line per suggestion.
    """
    number: int  # Drawing number in the current session
    experiment: str | None  # Experiment name of the session, None for a time-named session
    is_open: bool  # Whether the drawing still takes captures and suggestions
    capture_count: int  # Captures saved so far
    condition: StudyCondition | None = None  # Study condition, None outside study mode
    suggestions_enabled: bool = True  # Whether the page offers AI help, revealed and prompt suggestions, in this drawing
    started_at: datetime | None = None  # Local start time for the experimenter's status line, None only in page tests
    initial_prompt: str = ""  # Initial prompt fixed at Start
    guidance_prompt: str = ""  # Latest saved Guidance prompt, empty until edited


def build_drawing_view(drawing: GuidedDrawing, experiment: str | None) -> DrawingView:
    """
    Turn a drawing into the view the page reports.

    Args:
        drawing (GuidedDrawing): The drawing.
        experiment (str | None): Experiment name of its session, or None.

    Returns:
        DrawingView: The drawing as the page reports it.
    """
    record = drawing.record
    return DrawingView(number=record.number, experiment=experiment, is_open=drawing.is_open, capture_count=len(record.captures),
                       condition=record.study.condition if record.study else None,
                       suggestions_enabled=record.suggestions_enabled, started_at=record.started_at.astimezone(),
                       initial_prompt=record.initial_prompt or "", guidance_prompt=record.guidance_prompt)


def build_capture_view(drawing_number: int, capture: CaptureRecord) -> CaptureView:
    """
    Turn a saved interval capture into the view the page may report.
    """
    return CaptureView(drawing=drawing_number, number=capture.number, canvas_failed=capture.failure is not None)

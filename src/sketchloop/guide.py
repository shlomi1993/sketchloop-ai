"""
The interface of an AI guide that watches the paper and suggests on its own in place of hidden candidates.

Guides are experiments: each is a Guide subclass with its own key, which [debug] guide names.
"""

import numpy as np

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias

from sketchloop.domain import SketchLoopError
from sketchloop.experiments.approaches import Approach, list_approaches
from sketchloop.preprocessing import PaperCanvas

if TYPE_CHECKING:
    from sketchloop.settings import DebugSettings


UNTRIED_NOTE: Final = "Not tried yet."


@dataclass(frozen=True, slots=True, kw_only=True)
class GuideStatus:
    """
    The guide's state as the page reports it.
    """
    thinking_seconds: float | None  # Seconds the running turn has taken, None between turns
    typical_turn_seconds: float | None  # Median seconds of recent turns, None before the first
    sketching: bool  # Whether the guide last judged the person to be drawing
    shown: int  # Suggestions on screen
    max_suggestions: int  # Most suggestions on screen at once
    turns: int  # Turns taken
    problem: str | None  # Latest failure, None when the latest turn worked
    stopped: bool  # Whether the guide gave up after failing turns in a row


@dataclass(frozen=True, slots=True, kw_only=True)
class GuideModel:
    """
    A model a guide can run with, as the settings page offers it.
    """
    name: str  # Model name or alias [debug] guide_model takes
    label: str  # Name people read
    note: str = UNTRIED_NOTE  # What the project's trials showed


class Guide(Approach, ABC):
    """
    Base class of a guide for one AI drawing, which the page feeds frames and page events and asks for its overlay.
    """
    warning: ClassVar[str]  # Page warning that frames leave the machine, shown while the guide is chosen
    name: ClassVar[str]  # Provider name people read
    default_model: ClassVar[str]  # Model used unless [debug] guide_model names another
    supports_focus: ClassVar[bool] = False  # Whether clicking or circling an area requests a part there

    @classmethod
    @abstractmethod
    def list_models(cls) -> tuple[GuideModel, ...]:
        """
        Return the models the guide can run with, always including its default.
        """
        ...

    @classmethod
    @abstractmethod
    def prepare(cls, settings: "DebugSettings") -> "GuideFactory":
        """
        Check the guide can run with the debug settings, and return what makes one guide per drawing.
        """
        ...

    @abstractmethod
    def start_thread(self) -> None:
        """
        Start watching and taking turns in the background.
        """
        ...

    @abstractmethod
    def observe(self, canvas: PaperCanvas) -> None:
        """
        Keep the newest paper canvas for the next turn.
        """
        ...

    @abstractmethod
    def request_suggestion(self) -> None:
        """
        Ask for a suggestion at once, as the person pressed Suggest.
        """
        ...

    def request_focus(self, points: Sequence[Sequence[int]]) -> None:
        """
        Refuse area requests unless a guide explicitly supports them.
        """
        raise SketchLoopError("This guide does not accept area requests. Press Suggest to ask for guidance.")

    @abstractmethod
    def set_guidance(self, guidance: str) -> None:
        """
        Use the person's edited Guidance prompt from the next turn.
        """
        ...

    @abstractmethod
    def dismiss_at(self, x: int, y: int) -> str | None:
        """
        Hide the suggestion under a right click at canvas pixels x and y, returning its ID, or None when none is there.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """
        Clear every suggestion, as the person pressed Reset Suggestions.
        """
        ...

    @abstractmethod
    def set_paused(self, paused: bool) -> None:
        """
        Stop or resume taking turns, keeping the suggestions on screen.
        """
        ...

    @abstractmethod
    def draw_overlay(self, canvas: PaperCanvas | None = None) -> np.ndarray | None:
        """
        Observe the canvas when given, and return the RGBA overlay of the suggestions placed on it, or None without any.
        """
        ...

    @abstractmethod
    def show_latest_turn(self) -> tuple[np.ndarray | None, int]:
        """
        Return the newest view as the guide sees it in RGB with its suggestions, and the turn count, or None and 0.
        """
        ...

    @abstractmethod
    def describe(self) -> GuideStatus:
        """
        Report the guide's state for the page.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """
        Stop watching and taking turns, and end any process the guide started.
        """
        ...

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """
        Wait until the guide's background threads have stopped, returning whether all work ended.
        """
        return True


# Makes a drawing's guide from its Initial prompt, canvas size, and folder.
GuideFactory: TypeAlias = Callable[[str, tuple[int, int], Path | None], Guide]


def find_guide_class(key: str) -> type[Guide]:
    """
    Return the registered guide class that [debug] guide names, explaining a key that no registered guide answers to.
    """
    guides = list_approaches(Guide)
    if key not in guides:
        raise SketchLoopError(f'debug.guide = "{key}" names no registered guide. Choose one of {", ".join(guides) or "none"}, or restore the guide in experiments/catalog.py.')  # noqa: E501

    return guides[key]

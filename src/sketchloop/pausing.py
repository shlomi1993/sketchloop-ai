"""
A gate between a model's denoising steps, so a paused hidden image waits mid-way and resumes from the same step.
"""

import time

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar


class GenerationCancelled(Exception):
    """
    Raised at a step gate when the image being made is no longer wanted, so the model stops early.
    """


class StepGate:
    """
    Waits as its owner says between steps and counts the time spent waiting.
    """

    def __init__(self, wait: Callable[[], None]) -> None:
        """
        Keep the owner's wait, which returns to go on, blocks while paused, and raises GenerationCancelled to stop.
        """
        self._wait = wait
        self.held_seconds = 0.0  # Seconds spent waiting at this gate so far

    def pass_step(self) -> None:
        """
        Wait at the gate before the next step, counting the time spent.

        Returns:
            None: No return value.
        """
        started = time.perf_counter()
        try:
            self._wait()
        finally:
            self.held_seconds += time.perf_counter() - started


# The gate of the image being made on this thread, None when nothing may pause it.
STEP_GATE: ContextVar[StepGate | None] = ContextVar("step_gate", default=None)


@contextmanager
def gate_steps(wait: Callable[[], None]) -> Generator[StepGate, None, None]:
    """
    Let a model called inside the block wait between its steps with the given wait.

    Args:
        wait (Callable[[], None]): Returns to go on, blocks while paused, and raises GenerationCancelled to stop.

    Returns:
        Generator[StepGate, None, None]: The gate, whose held_seconds says how long the block waited.
    """
    gate = StepGate(wait)
    token = STEP_GATE.set(gate)
    try:
        yield gate
    finally:
        STEP_GATE.reset(token)


def find_step_gate() -> StepGate | None:
    """
    Return the gate of the image being made on this thread, or None when nothing may pause it.
    """
    return STEP_GATE.get()


def pass_step() -> None:
    """
    Wait at this thread's gate before the next step, or go on at once without one.

    Returns:
        None: No return value.
    """
    gate = STEP_GATE.get()
    if gate is not None:
        gate.pass_step()


def count_held_seconds() -> float:
    """
    Return the seconds this thread's gate has waited so far, or 0 without one.
    """
    gate = STEP_GATE.get()
    return 0.0 if gate is None else gate.held_seconds

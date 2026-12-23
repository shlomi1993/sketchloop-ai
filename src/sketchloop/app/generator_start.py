"""
Starts the candidate generator once in the background and reports whether it is ready or why it failed.
"""

import threading

from typing import Final

from sketchloop.app.views import GeneratorReadiness
from sketchloop.candidates import CandidateGenerator
from sketchloop.candidates.runner import describe_error


RESTART_STEP: Final = "Finish this drawing and restart SketchLoop."  # Ends every candidate generation problem


def add_next_step(problem: str) -> str:
    """
    End a candidate generation problem as a sentence and add the experimenter's next step.
    """
    # End the problem as a sentence, then tell the experimenter what to do.
    sentence = problem if problem.endswith((".", "!", "?")) else f"{problem}."
    return f"{sentence} {RESTART_STEP}"


class GeneratorStarter:
    """
    Starts a candidate generator once on its own thread, so the page opens while its model loads.
    """

    def __init__(self, generator: CandidateGenerator) -> None:
        """
        Hold the generator, not yet started.
        """
        self.generator = generator  # The candidate generator to start
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None  # Thread that starts the generator, once
        self._closing = False  # Prevents starting a new background load once shutdown has begun
        self._readiness = GeneratorReadiness.STARTING
        self._problem: str | None = None  # Why the generator could not start

    def _start(self) -> None:
        """
        Start the generator and record whether it is ready or why it failed.
        """
        # Any error, typed or not, means the generator could not start, which the experimenter then sees.
        try:
            self.generator.start()
            readiness, problem = GeneratorReadiness.READY, None
        except Exception as error:
            readiness = GeneratorReadiness.FAILED
            problem = add_next_step(f"The candidate generator could not start: {describe_error(error)}")
        with self._lock:
            self._readiness, self._problem = readiness, problem

    def start(self) -> None:
        """
        Start the generator once, in the background, ignoring later calls and calls after shutdown begins.
        """
        # Start the thread before releasing the lock so wait() never sees a published-but-unstarted thread.
        with self._lock:
            if self._thread is not None or self._closing:
                return

            thread = threading.Thread(target=self._start, name="generator-start", daemon=True)
            thread.start()
            self._thread = thread

    def wait(self, timeout_seconds: float = 30.0) -> bool:
        """
        Block new startups and wait until any background startup finishes, returning whether it completed.
        """
        with self._lock:
            self._closing = True
            thread = self._thread
        if thread is None:
            return True

        thread.join(timeout=timeout_seconds)
        return not thread.is_alive()

    @property
    def readiness(self) -> GeneratorReadiness:
        """
        Return whether the generator is starting, ready, or failed.
        """
        with self._lock:
            return self._readiness

    @property
    def problem(self) -> str | None:
        """
        Return why the generator could not start, or None.
        """
        with self._lock:
            return self._problem

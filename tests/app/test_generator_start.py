"""
Tests of background candidate-generator startup: readiness, failure reporting, timeout waits, and post-close start refusal.
"""

import pytest
import threading

from unittest.mock import Mock

from sketchloop.app.generator_start import GeneratorStarter
from sketchloop.app.views import GeneratorReadiness
from sketchloop.candidates import CandidateGenerator


@pytest.mark.sanity
def test_generator_starter_waits_reports_timeout_and_blocks_post_close_starts() -> None:
    """
    wait() returns False on timeout, True once startup finishes, and prevents any start() call after shutdown begins.
    """
    started, release = threading.Event(), threading.Event()
    generator = Mock(spec=CandidateGenerator)

    def slow_start() -> None:
        """
        Block startup until the test releases the event.
        """
        started.set()
        release.wait(5.0)

    generator.start.side_effect = slow_start
    starter = GeneratorStarter(generator)
    try:
        starter.start()
        assert started.wait(2.0), "Background startup thread did not enter generator.start()"
        assert not starter.wait(0.02), "Timed-out wait must return False while startup is still running"
        release.set()
        assert starter.wait(2.0), "Wait must return True after startup completes"
        assert starter.readiness == GeneratorReadiness.READY and starter.problem is None, "Expected READY after startup"
    finally:
        release.set()

    # Waiting before start() marks shutdown so a later start() never touches the generator.
    late_generator = Mock(spec=CandidateGenerator)
    closed_starter = GeneratorStarter(late_generator)
    assert closed_starter.wait(0.05), "Wait with no startup must succeed immediately"
    closed_starter.start()
    assert late_generator.start.call_count == 0, "start() after wait() must not start the generator"


@pytest.mark.sanity
def test_generator_starter_records_startup_failure_and_completes_wait() -> None:
    """
    A failing start() records FAILED readiness with a recovery message and lets wait() return True.
    """
    generator = Mock(spec=CandidateGenerator)
    generator.start.side_effect = RuntimeError("out of memory")
    starter = GeneratorStarter(generator)
    starter.start()
    assert starter.wait(2.0), "Failed startup must finish and let wait() return True"
    assert starter.readiness == GeneratorReadiness.FAILED, f"Expected FAILED readiness, got {starter.readiness}"
    assert "out of memory" in (starter.problem or ""), f"Expected cause in problem, got {starter.problem}"

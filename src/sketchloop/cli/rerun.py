"""
The rerun subcommand, which repeats a saved round in a new linked session and compares the results.
"""

import argparse

from dataclasses import replace
from rich.console import Console

from sketchloop.backends.diffusers import GenerationMode, TorchDevice, TorchPrecision, select_device
from sketchloop.cli.common import make_configured_generator, show_round
from sketchloop.cli.show import print_comparison
from sketchloop.components import FAKE_BACKEND, RERUNNABLE_BACKENDS, find_recorded_evaluator, make_evaluator
from sketchloop.domain import SketchLoopError
from sketchloop.evaluation import Evaluator
from sketchloop.experiments import (FolderStore, RerunLink, RoundRecord, RoundStatus, SavedSession, compare_rounds,
                                    load_session, rebuild_request)
from sketchloop.generation import Generator
from sketchloop.preprocessing import PreprocessedSketch
from sketchloop.session import SketchSession
from sketchloop.settings import DiffusersSettings, EvaluatorSettings, GeneratorSettings, Settings


def find_rerunnable_round(saved: SavedSession, round_number: int) -> RoundRecord:
    """
    Return a completed round whose files pass their integrity checks.

    Args:
        saved (SavedSession): Loaded session.
        round_number (int): Round to rerun.

    Returns:
        RoundRecord: The round.
    """
    completed = [record.number for record in saved.rounds if record.status == RoundStatus.COMPLETE]
    if round_number not in completed:
        listed = ", ".join(str(number) for number in completed) or "none"
        session_id = saved.session.session_id
        raise SketchLoopError(f"Session {session_id} has no completed round {round_number}. Completed rounds: {listed}.")

    # Refuse damaged inputs, since the rerun would not repeat the recorded conditions.
    if any(problem.startswith(f"round-{round_number}/") for problem in saved.problems):
        folder = saved.folder.as_posix()
        raise SketchLoopError(f"Round {round_number} fails integrity checks. Run sketchloop dev show {folder} for details.")

    return next(record for record in saved.rounds if record.number == round_number)


def make_rerun_generator(record: RoundRecord, console: Console, settings: Settings) -> tuple[Generator, float]:
    """
    Recreate the backend a round used, with its recorded mode and precision.

    Args:
        record (RoundRecord): Completed round to rerun.
        console (Console): Console used for output.
        settings (Settings): Current settings, of which only the models folder applies.

    Returns:
        tuple[Generator, float]: The recreated backend and the seconds creating it took.
    """
    assert record.iteration is not None, "Rerun takes only a completed round."
    adapter = record.iteration.result.backend.adapter
    if adapter not in RERUNNABLE_BACKENDS:
        raise SketchLoopError(f"Round {record.number} used backend {adapter}, which rerun cannot recreate.")

    # Pass the recorded mode and precision, since the real backends' defaults depend on the device.
    controls = record.iteration.result.effective.controls
    recorded_mode, recorded_precision = controls.get("mode"), controls.get("dtype")
    mode = GenerationMode(recorded_mode) if recorded_mode in list(GenerationMode) else None
    precision = TorchPrecision(recorded_precision) if recorded_precision in list(TorchPrecision) else None

    # A float16 round came from a GPU, and rerun keeps the recorded precision, so a CPU-only machine cannot repeat it.
    backend = RERUNNABLE_BACKENDS[adapter]
    if backend != FAKE_BACKEND and precision == TorchPrecision.FLOAT16 and select_device() == TorchDevice.CPU:
        raise SketchLoopError(f"Round {record.number} ran in float16 on a GPU, so it cannot be rerun on this CPU-only machine.")

    generator = GeneratorSettings(backend=backend, diffusers=DiffusersSettings(mode=mode, precision=precision))
    return make_configured_generator(replace(settings, generator=generator), console)


def make_rerun_evaluator(record: RoundRecord, console: Console, settings: Settings) -> Evaluator:
    """
    Recreate the evaluator a round recorded, or else use the one the settings name and say so.

    Args:
        record (RoundRecord): Completed round to rerun.
        console (Console): Console used for output.
        settings (Settings): Current settings, whose evaluator applies only when the recorded one cannot be recreated.

    Returns:
        Evaluator: The evaluator, with no model loaded yet.
    """
    name = find_recorded_evaluator(record.evaluator, record.score_details)
    if name is not None:
        return make_evaluator(replace(settings, evaluator=EvaluatorSettings(name=name)))

    # Say which evaluator scores instead, since the scores would otherwise compare different evaluators silently.
    message = f"The recorded evaluator {record.evaluator} cannot be recreated, so the rerun scores with {settings.evaluator.name} from the settings."  # noqa: E501
    console.print(message, style="yellow", markup=False, soft_wrap=True)
    return make_evaluator(settings)


def rerun_round(args: argparse.Namespace, console: Console) -> None:
    """
    Rerun a saved round as a new session linked to it, then compare the candidates and conditions.

    Args:
        args (argparse.Namespace): Parsed rerun options.
        console (Console): Console used for output.
    """
    # Take the store and models folder from settings, and everything else from the record, including a known evaluator.
    settings = args.settings
    store = FolderStore(settings.storage.runs_dir)
    original = load_session(args.session_folder)
    record = find_rerunnable_round(original, args.round_number)
    generator, setup_seconds = make_rerun_generator(record, console, settings)

    # Read the stored sketches, reusing the processed one so generation gets the same input bytes.
    assert record.iteration is not None and record.request is not None, "Rerun takes only a completed round."
    round_folder = original.folder / f"round-{record.number}"
    raw_payload = (round_folder / record.raw_sketch.path).read_bytes()
    sketch = record.request.sketch
    reuse = None
    if not record.use_raw:
        reuse = PreprocessedSketch(image=sketch, payload=(round_folder / sketch.path).read_bytes(), steps=record.steps)

    # Run one round in a new linked session with the recorded settings, without asking for a selection or timing a capture.
    request = rebuild_request(record, generator.capabilities)
    link = RerunLink(session_id=original.session.session_id, round_number=record.number, iteration_id=record.iteration.id)
    session = SketchSession(generator, store, make_rerun_evaluator(record, console, settings), rerun_of=link,
                            generator_setup_seconds=setup_seconds)
    outcome = session.run_round(record.raw_sketch, raw_payload, request.guidance, source=record.source,
                                rotation=record.rotation, use_raw=record.use_raw, n_candidates=request.n_candidates,
                                seed=request.seed, reuse=reuse)
    assert session.session_record is not None and session.folder is not None, "A session that ran a round has both."
    show_round(outcome, console, session.session_record.environment.hardware)
    console.print(f"Rerun session folder: {session.folder.as_posix()}", markup=False, soft_wrap=True)
    print_comparison(compare_rounds(original, record.number, load_session(session.folder)), console)

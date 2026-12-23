"""
Command-line parser for every subcommand and the merge of flags with the settings file.
"""

import argparse
import math
import sys

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Final

from sketchloop.backends.diffusers import GenerationMode, TorchPrecision
from sketchloop.components import FAKE_BACKEND, GENERATORS, NO_RUN_SKETCH_MESSAGE, check_component_names
from sketchloop.domain import Rotation
from sketchloop.experiments import EXPERIMENT_NAME_RULE, StudyCondition, is_experiment_name
from sketchloop.preprocessing import FocusArea, find_focus_area_problem
from sketchloop.settings import (ORIENTATIONS, PAGE_SOURCES, Settings, SettingsError, check_candidate_settings,
                                 find_settings_file, load_settings, override_settings)


CONFIG_HELP: Final = "settings file to read explicitly. Omitted means built-in defaults"


class Command(StrEnum):
    """
    Subcommands of the sketchloop command.
    """
    RUN = "run"
    SHOW = "show"
    RERUN = "rerun"
    START = "start"
    BENCHMARK = "benchmark"
    STUDY = "study"
    CONFIG = "config"


class StudyAction(StrEnum):
    """
    Supported study data actions.
    """
    EXPORT = "export"
    SUMMARY = "summary"


# Settings key each flag overrides, by command and the attribute argparse stores the flag in.
FLAG_SETTINGS: Final[dict[str, dict[str, str]]] = {
    Command.RUN: {
        "candidates": "run.candidates",
        "seed": "run.seed",
        "runs_dir": "storage.runs_dir",
        "raw": "preprocessing.raw",
        "rotate": "preprocessing.rotation",
        "backend": "generator.backend",
        "mode": "generator.diffusers.mode",
        "precision": "generator.diffusers.precision",
        "camera_index": "capture.camera_index",
    },
    Command.START: {
        "runs_dir": "storage.runs_dir",
        "capture_interval": "ui.capture_interval_seconds",
        "backend": "generator.backend",
        "mode": "generator.diffusers.mode",
        "precision": "generator.diffusers.precision",
        "source": "ui.source",
        "autostart_record": "ui.autostart_record",
        "orientation": "ui.orientation",
        "rotation": "ui.rotation",
        "experiment": "ui.experiment",
        "condition": "ui.condition",
        "initial_prompt": "ui.initial_prompt",
        "focus_area": "ui.focus_area",
        "show_hidden_images": "debug.show_hidden_images",
        "show_sketching_light": "debug.show_sketching_light",
        "show_outlines": "debug.show_outlines",
        "propose_areas": "candidates.propose_areas",
        "temporary_runs": "debug.temporary_runs",
    },
    Command.RERUN: {"runs_dir": "storage.runs_dir"},
    Command.STUDY: {"runs_dir": "storage.runs_dir"},
    Command.BENCHMARK: {
        "candidates": "run.candidates",
        "seed": "run.seed",
        "runs_dir": "storage.runs_dir",
        "raw": "preprocessing.raw",
        "rotate": "preprocessing.rotation",
        "backend": "generator.backend",
        "mode": "generator.diffusers.mode",
        "precision": "generator.diffusers.precision",
    },
}


def make_int_parser(minimum: int) -> Callable[[str], int]:
    """
    Make an argparse type that reads an integer of at least the minimum, so bad values fail before anything is saved.

    Args:
        minimum (int): Smallest accepted value.

    Returns:
        Callable[[str], int]: Function that parses the option text.
    """
    def parse_int(text: str) -> int:
        """
        Parse an integer and enforce the configured lower bound.

        Args:
            text (str): Text to parse or classify.

        Returns:
            int: Integer meeting the configured minimum.
        """
        # Name the limit in the error, which argparse prints with the option name.
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")

        return value

    return parse_int


def parse_positive_seconds(text: str) -> float:
    """
    Read a time in seconds that is greater than zero, so argparse rejects a capture interval that would never fire.
    """
    seconds = float(text)
    if not (seconds > 0 and math.isfinite(seconds)):
        raise argparse.ArgumentTypeError(f"must be greater than 0 seconds, got {text}")

    return seconds


def parse_experiment_name(text: str) -> str:
    """
    Read an experiment name that follows the naming rules, so a bad name fails before any model loads.
    """
    if not is_experiment_name(text):
        raise argparse.ArgumentTypeError(EXPERIMENT_NAME_RULE)

    return text


def parse_prompt(text: str) -> str:
    """
    Read a prompt that is not blank, since a blank Initial prompt cannot start a drawing.
    """
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be blank")

    return text


def parse_focus_area(text: str) -> FocusArea | None:
    """
    Read a focus area written as x,y,width,height fractions of the turned frame, or none for the whole frame.
    """
    if text.strip().lower() == "none":
        return None

    # Refuse anything but four numbers that fit in the frame, naming the problem as the settings file does.
    try:
        values = tuple(float(part) for part in text.split(","))
    except ValueError:
        values = ()
    problem = find_focus_area_problem(values)
    if problem is not None:
        raise argparse.ArgumentTypeError(f"{problem}, got {text}")

    left, top, width, height = list(values)
    return left, top, width, height


def check_run_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """
    Reject run or benchmark flags that contradict each other, before any settings file is read.

    Args:
        parser (argparse.ArgumentParser): The run or benchmark subcommand parser, used to report errors.
        args (argparse.Namespace): Parsed run or benchmark options.
    """
    # Take the sketch from at most one source, since the settings file may name the camera.
    if args.sketch is not None and getattr(args, "camera", False):
        parser.error("give exactly one of a sketch file or --camera")

    # Rotation is part of preprocessing, which --raw skips.
    if getattr(args, "rotate", 0) and getattr(args, "raw", False):
        parser.error("--rotate cannot be combined with --raw, which skips preprocessing")


def collect_flag_overrides(args: argparse.Namespace) -> dict[str, object]:
    """
    Collect the settings the given flags override, by dotted key, where a sketch file or --camera sets the capture source.

    Args:
        args (argparse.Namespace): Parsed options, where a flag that was not given is absent.

    Returns:
        dict[str, object]: Flag values by dotted settings key, such as "run.candidates".
    """
    overrides = {key: getattr(args, name) for name, key in FLAG_SETTINGS[args.command].items() if name in args}
    if args.command == Command.RUN and (args.sketch is not None or args.camera):
        overrides["capture.source"] = "camera" if args.camera else "file"

    # Benchmark always reads its sketch file, since a camera benchmark would need a person for every round.
    if args.command == Command.BENCHMARK:
        overrides["capture.source"] = "file"

    return overrides


def check_settings(args: argparse.Namespace, settings: Settings, label: str) -> None:
    """
    Reject effective settings that contradict each other once the file and the flags are combined.

    Args:
        args (argparse.Namespace): Parsed options, to tell flags from file values.
        settings (Settings): Settings after the flags were applied.
        label (str): Settings file name used in messages.
    """
    # Candidate settings must agree with each other and with the frame interval, which a flag can change.
    check_candidate_settings(settings, label)

    # Only the real backends have modes and precisions, while values in the file's [generator.diffusers] are simply unused.
    for option in ("mode", "precision"):
        if option in args and settings.generator.backend == FAKE_BACKEND:
            raise SettingsError(f"--{option} needs a real backend, such as --backend diffusers")

    if args.command not in (Command.RUN, Command.BENCHMARK):
        return

    # Rotation is part of preprocessing, which raw skips, and a file source needs a sketch file.
    preprocessing = settings.preprocessing
    if preprocessing.rotation and preprocessing.raw:
        rotation = preprocessing.rotation
        raise SettingsError(f"preprocessing.rotation {rotation} cannot be combined with preprocessing.raw, which skips preprocessing. Change one in {label} or pass --rotate 0 or --no-raw.")  # noqa: E501

    if settings.capture.source == "file" and args.sketch is None:
        raise SettingsError(NO_RUN_SKETCH_MESSAGE)


def read_settings(args: argparse.Namespace, config: Path | None) -> None:
    """
    Read a settings file, apply the given flags, and check the result, storing it in args.settings.

    Args:
        args (argparse.Namespace): Parsed options, which gain settings and settings_file, unchanged by a refused file.
        config (Path | None): Settings file, or None for the built-in settings.
    """
    # Check the file's own values before flags replace any of them, so a typo in the file is always reported.
    settings_file = find_settings_file(config)
    label = settings_file.as_posix() if settings_file else "built-in settings"
    file_settings = load_settings(settings_file)
    check_component_names(file_settings, label)
    settings = override_settings(file_settings, collect_flag_overrides(args))
    check_settings(args, settings, label)
    args.settings_file, args.settings = settings_file, settings


def resolve_settings(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """
    Read the settings the command starts with, reporting a problem with exit code 2.
    """
    try:
        read_settings(args, args.config)
    except SettingsError as error:
        parser.error(str(error))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    Parse the sketchloop subcommand and its options.

    Args:
        argv (list[str] | None): Arguments to parse, or None for the process arguments.

    Returns:
        argparse.Namespace: Parsed options, with the subcommand in `command`, and for every command but show the effective
            `settings` and the `settings_file` they came from.
    """
    # Options that a settings file can also set are absent unless given, so the file and the defaults can apply.
    formatter = argparse.HelpFormatter
    unset = argparse.SUPPRESS
    parser = argparse.ArgumentParser(prog="sketchloop", description="A GenAI-assisted workspace for design ideation through physical sketching.")  # noqa: E501
    commands = parser.add_subparsers(dest="command", required=True)

    # Serve the local browser interface.
    ui_parser = commands.add_parser(Command.START, help="open the local browser interface", description="Run sessions from a local browser page.", formatter_class=formatter)  # noqa: E501
    ui_parser.add_argument("--runs-dir", type=Path, default=unset, help="folder for run outputs. Defaults to runs")  # noqa: E501
    ui_parser.add_argument("--capture-interval", type=parse_positive_seconds, default=unset, help="seconds between the webcam frames the page keeps. Defaults to 0.5")  # noqa: E501
    ui_parser.add_argument("--backend", choices=list(GENERATORS), default=unset, help="generation backend to use. Defaults to fake")  # noqa: E501
    ui_parser.add_argument("--mode", type=GenerationMode, choices=list(GenerationMode), default=unset, help="mode of a real backend. Defaults to fast on CPU and quality on a GPU")  # noqa: E501
    ui_parser.add_argument("--precision", type=TorchPrecision, choices=list(TorchPrecision), default=unset, help="precision of a real backend. Defaults to float16 on a GPU and float32 on CPU")  # noqa: E501
    ui_parser.add_argument("--config", type=Path, help=CONFIG_HELP)
    ui_parser.add_argument("--source", choices=list(PAGE_SOURCES), default=unset, help="sketch source the page starts with. Defaults to webcam")  # noqa: E501
    ui_parser.add_argument("--autostart-record", action=argparse.BooleanOptionalAction, default=unset, help="start the webcam stream by itself when the webcam source is shown. Defaults to on")  # noqa: E501
    ui_parser.add_argument("--orientation", choices=list(ORIENTATIONS), default=unset, help="sketch orientation the page starts with. Defaults to landscape")  # noqa: E501
    ui_parser.add_argument("--rotation", type=int, choices=list(Rotation), default=unset, help="degrees the page starts turning the sketch clockwise. Defaults to 180 for the webcam and 0 for a file")  # noqa: E501
    ui_parser.add_argument("--experiment", type=parse_experiment_name, default=unset, help="experiment name the page starts with. With --condition and --initial-prompt, the drawing opens at launch")  # noqa: E501
    ui_parser.add_argument("--condition", choices=list(StudyCondition), default=unset, help="study condition the page starts with. Defaults to no choice")  # noqa: E501
    ui_parser.add_argument("--initial-prompt", type=parse_prompt, default=unset, help="Initial prompt the page starts with. Defaults to empty")  # noqa: E501
    ui_parser.add_argument("--focus-area", type=parse_focus_area, default=unset, help="camera area to find the sheet in, as x,y,width,height fractions of the turned frame such as 0.1,0.05,0.8,0.9, or none. Defaults to the whole frame")  # noqa: E501
    ui_parser.add_argument("--show-hidden-images", action=argparse.BooleanOptionalAction, default=unset, help="show the open drawing's hidden candidate images below the experimenter controls. Defaults to off")  # noqa: E501
    ui_parser.add_argument("--show-sketching-light", action=argparse.BooleanOptionalAction, default=unset, help="show a light under the help icon that turns green while sketching is detected. Defaults to off")  # noqa: E501
    ui_parser.add_argument("--show-outlines", action=argparse.BooleanOptionalAction, default=unset, help="show suggestions as thin lines to draw over instead of pieces of the hidden images. Defaults to off")  # noqa: E501
    ui_parser.add_argument("--propose-areas", action=argparse.BooleanOptionalAction, default=unset, help="circle and reveal the likeliest next part each time drawing pauses, without a lasso. Defaults to off")  # noqa: E501
    ui_parser.add_argument("--temporary-runs", action=argparse.BooleanOptionalAction, default=unset, help="save runs in a temporary folder that is deleted when the server stops. Defaults to off")  # noqa: E501

    # Serve the page that edits the settings files.
    config_parser = commands.add_parser(Command.CONFIG, help="edit the settings files in the browser", description="Create, change, and delete settings files on a local browser page.")  # noqa: E501
    config_parser.add_argument("--folder", type=Path, default=Path("configs"), help="folder holding the settings files. Defaults to configs")  # noqa: E501

    # Export the study's final drawings under random codes, or summarize its drawings.
    study_parser = commands.add_parser(Command.STUDY, help="export or summarize the study drawings", description="Export the final study drawings for blinded rating, or summarize them.")  # noqa: E501
    study_actions = study_parser.add_subparsers(dest="study_action", required=True)
    export_parser = study_actions.add_parser(StudyAction.EXPORT, help="write each final drawing under a random code", description="Write each study drawing's final canvas under a random code, with a key that stays on this machine.")  # noqa: E501
    summary_parser = study_actions.add_parser(StudyAction.SUMMARY, help="print one row per study drawing", description="Print one row per study drawing without writing anything.")  # noqa: E501
    for action_parser in (export_parser, summary_parser):
        action_parser.add_argument("--runs-dir", type=Path, default=unset, help="folder the study saved into. Defaults to runs")  # noqa: E501
        action_parser.add_argument("--match", default="*", help='glob on experiment names, ignoring case, such as "p3_*". Defaults to every experiment')  # noqa: E501
        action_parser.add_argument("--config", type=Path, help=CONFIG_HELP)
    export_parser.add_argument("--output", type=Path, help="new or empty folder for the export. Defaults to export-<UTC time> in the configured export folder")  # noqa: E501

    # Group research tools separately while retaining their leaf command for dispatch and settings.
    dev_parser = commands.add_parser("dev", help="development and research tools")
    dev_commands = dev_parser.add_subparsers(dest="command", required=True)

    # Run a new session.
    run_parser = dev_commands.add_parser(Command.RUN, help="run a new session", description="Generate alternatives from a sketch and pick some.", formatter_class=formatter)  # noqa: E501
    run_parser.add_argument("sketch", type=Path, nargs="?", help="PNG or JPEG sketch image to start from")
    run_parser.add_argument("--camera", action="store_true", help="capture the sketch from a webcam instead of a file")  # noqa: E501
    run_parser.add_argument("--camera-index", type=make_int_parser(0), default=unset, help="webcam to use with --camera. Defaults to 0")  # noqa: E501
    run_parser.add_argument("--prompt", required=True, help="text guidance for generation")
    run_parser.add_argument("--candidates", type=make_int_parser(1), default=unset, help="number of candidates to generate. Defaults to 4")  # noqa: E501
    run_parser.add_argument("--seed", type=make_int_parser(0), default=unset, help="base seed for reproducible candidates. Defaults to random")  # noqa: E501
    run_parser.add_argument("--runs-dir", type=Path, default=unset, help="folder for run outputs. Defaults to runs")  # noqa: E501
    run_parser.add_argument("--raw", action=argparse.BooleanOptionalAction, default=unset, help="generate from your original sketch instead of the processed one. Defaults to off")  # noqa: E501
    run_parser.add_argument("--rotate", type=int, choices=list(Rotation), default=unset, help="degrees to turn the sketch clockwise before processing. Defaults to 0")  # noqa: E501
    run_parser.add_argument("--backend", choices=list(GENERATORS), default=unset, help="generation backend to use. Defaults to fake")  # noqa: E501
    run_parser.add_argument("--mode", type=GenerationMode, choices=list(GenerationMode), default=unset, help="mode of a real backend. Defaults to fast on CPU and quality on a GPU")  # noqa: E501
    run_parser.add_argument("--precision", type=TorchPrecision, choices=list(TorchPrecision), default=unset, help="precision of a real backend. Defaults to float16 on a GPU and float32 on CPU")  # noqa: E501
    run_parser.add_argument("--config", type=Path, help=CONFIG_HELP)

    # Show or rerun a saved session.
    show_parser = dev_commands.add_parser(Command.SHOW, help="show a saved session without loading a model", description="Show a saved session and check its files.")  # noqa: E501
    show_parser.add_argument("session_folder", type=Path, help="session folder, such as runs/<session>")
    rerun_parser = dev_commands.add_parser(Command.RERUN, help="rerun a saved round as a new linked session", description="Rerun a saved round with its recorded sketch and settings.", formatter_class=formatter)  # noqa: E501
    rerun_parser.add_argument("session_folder", type=Path, help="session folder, such as runs/<session>")
    rerun_parser.add_argument("--round", type=make_int_parser(1), required=True, dest="round_number", help="round number to rerun")  # noqa: E501
    rerun_parser.add_argument("--runs-dir", type=Path, default=unset, help="folder for the new session. Defaults to runs")  # noqa: E501
    rerun_parser.add_argument("--config", type=Path, help=CONFIG_HELP)

    # Measure repeated rounds from one sketch file.
    benchmark_parser = dev_commands.add_parser(Command.BENCHMARK, help="time repeated rounds from one sketch file", description="Run warm-up and measured rounds and print stage timing statistics.", formatter_class=formatter)  # noqa: E501
    benchmark_parser.add_argument("sketch", type=Path, help="PNG or JPEG sketch image to load for every round")
    benchmark_parser.add_argument("--prompt", required=True, help="text guidance for generation")
    benchmark_parser.add_argument("--rounds", type=make_int_parser(1), default=5, help="measured rounds the statistics cover. Defaults to 5")  # noqa: E501
    benchmark_parser.add_argument("--warmup", type=make_int_parser(0), default=1, help="rounds run first and left out of the statistics. Defaults to 1")  # noqa: E501
    benchmark_parser.add_argument("--candidates", type=make_int_parser(1), default=unset, help="number of candidates per round. Defaults to 4")  # noqa: E501
    benchmark_parser.add_argument("--seed", type=make_int_parser(0), default=unset, help="base seed for every round. Defaults to 0")  # noqa: E501
    benchmark_parser.add_argument("--raw", action=argparse.BooleanOptionalAction, default=unset, help="generate from your original sketch instead of the processed one. Defaults to off")  # noqa: E501
    benchmark_parser.add_argument("--rotate", type=int, choices=list(Rotation), default=unset, help="degrees to turn the sketch clockwise before processing. Defaults to 0")  # noqa: E501
    benchmark_parser.add_argument("--backend", choices=list(GENERATORS), default=unset, help="generation backend to use. Defaults to fake")  # noqa: E501
    benchmark_parser.add_argument("--mode", type=GenerationMode, choices=list(GenerationMode), default=unset, help="mode of a real backend. Defaults to fast on CPU and quality on a GPU")  # noqa: E501
    benchmark_parser.add_argument("--precision", type=TorchPrecision, choices=list(TorchPrecision), default=unset, help="precision of a real backend. Defaults to float16 on a GPU and float32 on CPU")  # noqa: E501
    benchmark_parser.add_argument("--runs-dir", type=Path, default=unset, help="folder for run outputs. Defaults to runs")  # noqa: E501
    benchmark_parser.add_argument("--config", type=Path, help=CONFIG_HELP)

    # A bare sketchloop opens the browser page with the settings file's choices.
    if not (sys.argv[1:] if argv is None else argv):
        argv = [Command.START]

    args = parser.parse_args(argv)

    # Reject contradicting flags, then combine the settings file with the flags, before anything is loaded or saved.
    args.settings_file = None
    command_parsers = {
        Command.RUN: run_parser,
        Command.RERUN: rerun_parser,
        Command.START: ui_parser,
        Command.BENCHMARK: benchmark_parser,
        Command.STUDY: study_parser,
    }
    if args.command in (Command.RUN, Command.BENCHMARK):
        check_run_flags(command_parsers[args.command], args)

    if args.command in command_parsers:
        resolve_settings(command_parsers[args.command], args)

    return args

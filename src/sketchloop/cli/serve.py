"""
The ui subcommand, which creates the backend once and serves the browser page on localhost.
"""

import argparse
import faulthandler
import os
import signal
import tempfile
import threading

from collections.abc import Generator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from pathlib import Path

from rich.console import Console

from sketchloop.app import AppController
from sketchloop.backends.diffusers import free_device_memory
from sketchloop.cli.arguments import read_settings
from sketchloop.cli.common import make_configured_generator
from sketchloop.components import (make_candidate_generator, make_evaluator, make_pool_policy, make_preprocessor,
                                   make_reveal_params)
from sketchloop.domain import SketchLoopError
from sketchloop.experiments import FolderStore, StudyCondition
from sketchloop.guide import GuideFactory, find_guide_class
from sketchloop.hands import HandDetector, PalmDetector, StillPalmFilter
from sketchloop.page.settings import SettingsServer
from sketchloop.settings import Settings, UiSettings
from sketchloop.settings.files import SettingsFolder
from sketchloop.settings.switch import SettingsSwitch


def make_hand_detector(settings: Settings, console: Console) -> HandDetector | None:
    """
    Load the palm detector the debug sketching light follows, ignoring palms that stay still, or warn and return None
    when it is off or not downloaded.

    Args:
        settings (Settings): Effective settings.
        console (Console): Console used for output.

    Returns:
        HandDetector | None: The detector, or None to light only on changing strokes.
    """
    if not settings.debug.show_sketching_light:
        return None

    try:
        return StillPalmFilter(PalmDetector(settings.models.dir))
    except SketchLoopError as error:
        console.print(f"{error} The sketching light follows strokes only.", style="yellow", markup=False, soft_wrap=True)
        return None


def make_guide_factory(settings: Settings) -> tuple[GuideFactory, str] | None:
    """
    Load the AI guide that [debug] guide chooses, and return what makes each AI drawing's guide and the page's warning, or
    None for hidden candidates.

    Args:
        settings (Settings): Effective settings.

    Returns:
        tuple[GuideFactory, str] | None: Makes a guide from a drawing's Initial prompt, canvas size, and folder, with the
            warning that frames leave the machine, or None.
    """
    if settings.debug.guide is None:
        return None

    # Remote frames are allowed only for the owner's temporary debug drawings, never durable study recordings.
    if not settings.debug.temporary_runs:
        raise SketchLoopError("Remote guides are disabled for study recordings. Set debug.temporary_runs = true for your own trials.")  # noqa: E501

    # The guide finds its command now, rather than at the first turn of a drawing.
    guide_class = find_guide_class(settings.debug.guide)
    return guide_class.prepare(settings.debug), guide_class.warning


def make_controller(settings: Settings, console: Console) -> AppController:
    """
    Create the backend, candidate generator, and controller once.

    Args:
        settings (Settings): Effective settings.
        console (Console): Console used for output.

    Returns:
        AppController: Controller holding the loaded generator and a new session.
    """
    guide = make_guide_factory(settings)
    store = FolderStore(settings.storage.runs_dir)
    generator, setup_seconds = make_configured_generator(settings, console)

    drawing = settings.drawing
    return AppController(generator, store, make_evaluator(settings),
                         preprocessor=make_preprocessor(settings.preprocessing), generator_setup_seconds=setup_seconds,
                         canvas_size=(drawing.canvas_width, drawing.canvas_height),
                         save_interval_seconds=drawing.save_interval_seconds,
                         candidate_generator=make_candidate_generator(settings),
                         pool_policy=make_pool_policy(settings.candidates),
                         reveal_params=make_reveal_params(settings.candidates, settings.debug.show_outlines),
                         hand_detector=make_hand_detector(settings, console),
                         guide_factory=guide[0] if guide is not None else None,
                         guide_warning=guide[1] if guide is not None else "",
                         allow_remote_guides=settings.debug.temporary_runs)


def announce_study_mode(controller: AppController, console: Console) -> None:
    """
    Say that the page is in study mode, and warn about each suggester that stands in for a real one.
    """
    console.print("Serving the study page: participants see the sketch, the prompt, and AI help only in the AI condition.")
    for warning in controller.list_stand_in_warnings():
        console.print(warning, style="yellow", markup=False, soft_wrap=True)


def open_configured_drawing(controller: AppController, page_settings: UiSettings, console: Console) -> None:
    """
    Open a study drawing at launch when the experiment name, condition, and Initial prompt are all set, and do nothing
    otherwise, since a partial set only fills the page's fields.

    Args:
        controller (AppController): Controller that opens the drawing.
        page_settings (UiSettings): Page settings with the experiment name, condition, and Initial prompt.
        console (Console): Console used for output.

    Returns:
        None: No return value.
    """
    experiment, condition, initial_prompt = page_settings.experiment, page_settings.condition, page_settings.initial_prompt
    if experiment is None or condition is None or initial_prompt is None:
        return

    controller.start_drawing(experiment, StudyCondition(condition), initial_prompt=initial_prompt)
    console.print(f"Drawing {experiment!r} is open with condition {condition} and the Initial prompt {initial_prompt!r}.")


@contextmanager
def serve_settings_switch(args: argparse.Namespace) -> Generator[SettingsSwitch | None, None, None]:
    """
    Serve the settings page beside the drawing page, and provide what loads one of its files into the drawing page.

    Args:
        args (argparse.Namespace): Parsed ui options, whose settings a loaded file replaces while given flags still win.

    Returns:
        Generator[SettingsSwitch | None, None, None]: The switch while serving settings, or None without a settings folder.
    """
    folder = args.settings_file.parent if args.settings_file is not None else Path("configs")
    if not folder.is_dir():
        yield None
        return

    def read_usable_settings(path: Path) -> None:
        """
        Keep a file's settings, unless its guide cannot run here, which would otherwise stop the server.
        """
        previous = args.settings_file, args.settings
        read_settings(args, path)
        try:
            make_guide_factory(args.settings)
        except SketchLoopError:
            args.settings_file, args.settings = previous
            raise

    current = args.settings_file.stem if args.settings_file is not None else None
    with SettingsServer(SettingsFolder(folder)) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, name="settings-page", daemon=True).start()
        try:
            yield SettingsSwitch(server.folder, server.url, current, read_usable_settings)
        finally:
            server.shutdown()


def close_controller(controller: AppController) -> None:
    """
    Close the controller, and stop the command when its background generation did not stop, so no new model loads beside it.
    """
    if not controller.close():
        raise SketchLoopError("Background generation did not stop in time, so its model is still loaded. Stop sketchloop and start it again.")  # noqa: E501


def serve_drawing_page(settings: Settings, console: Console, settings_switch: SettingsSwitch | None) -> None:
    """
    Serve the drawing page with one set of settings until its last tab closes, other settings are loaded, or Ctrl+C.

    Args:
        settings (Settings): Effective settings.
        console (Console): Console used for output.
        settings_switch (SettingsSwitch | None): Loads other settings from the page, or None to offer none.
    """
    # Import Gradio only for this command, so the other commands start without loading it.
    from sketchloop.page.server import launch_app

    with ExitStack() as stack:
        # With temporary runs, keep every record in a folder deleted at exit, so trying the page never adds to the runs folder.
        if settings.debug.temporary_runs:
            temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix="sketchloop-runs-", ignore_cleanup_errors=True))
            settings = replace(settings, storage=replace(settings.storage, runs_dir=Path(temporary)))
            console.print("Runs are saved in a temporary folder that is deleted when the server stops.")

        # Start the candidate generator in the background, so its model loads while the page opens.
        controller = make_controller(settings, console)
        stack.callback(close_controller, controller)
        controller.generator_starter.start()

        # Tell the experimenter which stand-ins are in use before the page opens.
        announce_study_mode(controller, console)

        # Start in the orientation and focus area asked for, before any drawing opens.
        controller.set_canvas_orientation(settings.ui.orientation)
        controller.set_focus_area(settings.ui.focus_area)

        # Stop on a terminate signal as on Ctrl+C, so cleanup runs and temporary runs are deleted. Only the main
        # thread can set a handler, and the previous one comes back after serving.
        if threading.current_thread() is threading.main_thread():
            previous_terminate = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            stack.callback(signal.signal, signal.SIGTERM, previous_terminate)

        # Open the configured drawing, which the page shows as started, then serve until the person stops the server.
        open_configured_drawing(controller, settings.ui, console)
        launch_app(controller, page_settings=settings.ui, show_hidden_images=settings.debug.show_hidden_images,
                   show_sketching_light=settings.debug.show_sketching_light, settings_switch=settings_switch)


def launch_ui(args: argparse.Namespace, console: Console) -> None:
    """
    Serve the browser interface until its last tab closes or the person presses Ctrl+C, starting it again when the person
    loads other settings on the page.

    Args:
        args (argparse.Namespace): Parsed ui options.
        console (Console): Console used for output.
    """
    # Turn off Gradio and Hugging Face telemetry before Gradio is imported.
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    # Print every thread's stack on SIGUSR1, which Windows lacks, so a page stuck on a blocked handler can be diagnosed
    # without stopping it. A captured stderr without a file descriptor, as under tests, cannot take the dump.
    if hasattr(signal, "SIGUSR1"):
        with suppress(OSError, ValueError):
            faulthandler.register(signal.SIGUSR1, all_threads=True)

    # A tab left open reloads by itself once the page is served again.
    with serve_settings_switch(args) as settings_switch:
        serve_drawing_page(args.settings, console, settings_switch)
        while settings_switch is not None and settings_switch.take_request():
            # Closing released the previous models, so free their memory before other settings load theirs.
            free_device_memory()
            console.print(f"Settings: {args.settings_file.as_posix()}", markup=False, soft_wrap=True)
            serve_drawing_page(args.settings, console, settings_switch)

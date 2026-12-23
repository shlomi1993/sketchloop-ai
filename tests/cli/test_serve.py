"""
Tests that the start command launches the page with telemetry off and the settings applied.
"""

import pytest
import sys

from pathlib import Path

from rich.console import Console
from typing import Any

from sketchloop.app import AppController
from sketchloop.app.views import DrawingView
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.cli import main
from sketchloop.cli.serve import make_guide_factory, make_hand_detector
from sketchloop.domain import SketchLoopError
from sketchloop.experiments import StudyCondition
from sketchloop.settings import DebugSettings, ModelsSettings, Settings


@pytest.mark.sanity
def test_guides_need_temporary_runs_and_a_registered_key() -> None:
    """
    A guide is refused for study recordings, and a key no guide registered is explained.
    """
    # Study recordings refuse any remote guide before its command is looked up.
    with pytest.raises(SketchLoopError, match="disabled for study"):
        make_guide_factory(Settings(debug=DebugSettings(guide="missing")))

    # A guide removed from the catalog is explained with the registered ones.
    with pytest.raises(SketchLoopError, match='debug.guide = "missing" names no registered guide'):
        make_guide_factory(Settings(debug=DebugSettings(guide="missing", temporary_runs=True)))


def test_cli_ui_launches_controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    launches: list[tuple[AppController, dict[str, Any]]]) -> None:
    """
    sketchloop start launches with telemetry off and takes its components from --config.
    """
    runs_dir = tmp_path / "runs"
    closed: list[AppController] = []

    def record_close(controller: AppController) -> bool:
        """
        Record the closed controller and report that its workers stopped.
        """
        closed.append(controller)
        return True

    monkeypatch.setattr(AppController, "close", record_close)
    fakes = ["--backend", "fake"]
    exit_code = main(["start", *fakes, "--runs-dir", str(runs_dir)])
    diffusers_calls: list[tuple[object, Path]] = []

    def record_diffusers(model_dir: Path = Path("models"), *, mode: Any = None, **options: Any) -> FakeGenerator:
        """
        Record the diffusers mode and models folder, and return a fake so no model loads.
        """
        diffusers_calls.append((mode, Path(model_dir)))
        return FakeGenerator()

    # A settings file in another folder chooses diffusers in quality mode, its models and runs folders.
    monkeypatch.setattr("sketchloop.components.DiffusersSketchGenerator", record_diffusers)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "ui.toml"
    config.write_text("\n".join(['[generator]', 'backend = "diffusers"', '[generator.diffusers]', 'mode = "quality"',
                                 '[models]', 'dir = "weights"', '[storage]', 'runs_dir = "file-runs"',
                                 '[drawing]', 'canvas_width = 640',
                                 'canvas_height = 480', 'save_interval_seconds = 3.0', '[candidates]', 'pool_size = 4',
                                 'batch_size = 1', '']),
                      encoding="utf-8")
    config_exit = main(["start", "--config", str(config)])
    fake_flag_exit = main(["start", "--config", str(config), "--backend", "fake"])

    # The three valid commands each launch once, and the first has a controller for the runs folder.
    exit_codes = (exit_code, config_exit, fake_flag_exit)
    assert exit_codes == (0, 0, 0) and len(launches) == 3, f"Expected three launches, got {exit_codes} and {launches}"
    controller, options = launches[0]
    assert isinstance(controller, AppController) and controller.store.root == runs_dir, f"Bad controller {controller}"

    # Telemetry is off before the UI module runs.
    telemetry = (options["GRADIO_ANALYTICS_ENABLED"], options["HF_HUB_DISABLE_TELEMETRY"])
    assert telemetry == ("False", "1"), f"Telemetry must be disabled at launch, got {telemetry}"

    # Launching writes nothing until a drawing starts.
    assert not runs_dir.exists(), "Launching the UI must not create a session folder before the first round"

    # The file's diffusers backend gets quality mode and the models folder next to the file, and its other defaults apply.
    config_controller = launches[1][0]
    expected_call = ("quality", (config_dir / "weights").resolve())
    resolved_calls = [(mode, model_dir.resolve()) for mode, model_dir in diffusers_calls]
    assert resolved_calls == [expected_call], f"Expected one diffusers backend {expected_call}, got {diffusers_calls}"
    controller_runs = config_controller.store.root.resolve()
    assert controller_runs == (config_dir / "file-runs").resolve(), f"Runs must sit next to the file, got {controller_runs}"

    # The controller holds the file's drawing settings.
    drawing = (config_controller.canvas_size, config_controller.save_interval_seconds)
    assert drawing == ((640, 480), 3.0), f"Expected the file's canvas and interval, got {drawing}"

    # The controller holds the fake candidate generator with the file's pool, and every launched controller was closed.
    assert isinstance(config_controller.candidate_generator, FakeCandidateGenerator), f"Bad generator {config_controller}"
    pool = (config_controller.pool_policy.pool_size, config_controller.pool_policy.batch_size)
    assert pool == (4, 1), f"Expected the file's pool settings, got {pool}"
    assert closed == [launched for launched, _ in launches], f"Each launched controller must be closed, got {closed}"

    # --backend fake beats the file without a mode conflict, so no diffusers backend is created.
    assert len(diffusers_calls) == 1, f"--backend fake must win over the file's diffusers, got {len(diffusers_calls)} calls"


@pytest.mark.sanity
def test_cli_ui_warns_about_stand_ins(capsys: pytest.CaptureFixture[str],
                                      launches: list[tuple[AppController, dict[str, Any]]]) -> None:
    """
    The page prints a warning for each stand-in before it opens.
    """
    exit_code = main(["start", "--backend", "fake"])
    output = " ".join(capsys.readouterr().out.split())

    # Only the active candidate stand-in is named before the page opens.
    assert exit_code == 0 and len(launches) == 1, f"Expected one launch, got {exit_code}"
    assert "fake candidate generator" in output and "fixed style templates" not in output, f"Unexpected warnings in {output}"


def test_cli_opens_the_configured_drawing_in_temporary_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            launches: list[tuple[AppController, dict[str, Any]]]) -> None:
    """
    A full set of page settings opens the drawing at launch in a temporary folder deleted at stop, and a partial set opens none.
    """
    seen: list[tuple[Path | None, bool, DrawingView | None]] = []
    stub_launch = sys.modules["sketchloop.page.server"].launch_app

    def record_open_drawing(controller: AppController, **options: Any) -> None:
        """
        Record where the drawing is saved and what is open while the page would be served.
        """
        stub_launch(controller, **options)
        seen.append((controller.store.root, controller.store.root.exists(), controller.latest_drawing()))

    # The file names the experiment and condition, and the flags add the Initial prompt, orientation, and debug views.
    monkeypatch.setattr("sketchloop.page.server.launch_app", record_open_drawing)
    config = tmp_path / "page.toml"
    config.write_text('[ui]\nexperiment = "debug"\ncondition = "ai"\n', encoding="utf-8")
    page_flags = ["--orientation", "portrait", "--show-hidden-images", "--show-sketching-light", "--temporary-runs"]
    exit_code = main(["start", "--backend", "fake", "--config", str(config), "--initial-prompt", "a wooden chair", *page_flags])
    partial_exit = main(["start", "--backend", "fake", "--config", str(config), "--temporary-runs"])
    (root, existed, view), (_, _, partial_view) = seen
    controller, options = launches[0]

    # While serving, an open With AI drawing in portrait sits in a temporary folder, not runs.
    assert exit_code == 0 and existed and root.name.startswith("sketchloop-runs-"), f"Bad folder {root}, exit {exit_code}"
    assert view.is_open and view.experiment == "debug" and view.initial_prompt == "a wooden chair", f"Bad drawing {view}"
    assert view.condition == StudyCondition.AI and controller.canvas_size == (360, 512), f"Bad drawing {view}"
    assert not Path("runs").exists(), "Temporary runs must not write to the runs folder"

    # The page receives the effective page settings.
    page_settings = options["page_settings"]
    shown = (options["show_hidden_images"], options["show_sketching_light"], page_settings.orientation)
    assert shown == (True, True, "portrait"), f"Bad page settings {options}"

    # Stopping the server removes the temporary folder with every file of the drawing.
    assert not root.exists(), f"The temporary folder must be deleted when the server stops, found {root}"

    # A failure during controller creation also deletes the temporary folder before exiting.
    created_dirs: list[Path] = []

    def fail_controller(settings: Settings, console: Console) -> AppController:
        """
        Record the temporary runs folder and simulate a startup failure.
        """
        created_dirs.append(settings.storage.runs_dir)
        raise SketchLoopError("Simulated startup failure.")

    monkeypatch.setattr("sketchloop.cli.serve.make_controller", fail_controller)
    assert main(["start", "--backend", "fake", "--config", str(config), "--temporary-runs"]) == 1, "Expected failure exit 1"
    assert len(created_dirs) == 1 and not created_dirs[0].exists(), f"Leaked temp folder after failure: {created_dirs}"

    # Without an Initial prompt, the name and condition only fill the page, so no drawing opens.
    assert partial_exit == 0 and partial_view is None, f"A partial set must not open a drawing, got {partial_view}"


@pytest.mark.sanity
def test_sketching_light_loads_the_palm_detector_only_in_debug(tmp_path: Path) -> None:
    """
    The palm detector is loaded only for the debug sketching light, and a missing model leaves the light to strokes with a
    warning instead of stopping the server.
    """
    console = Console(record=True, width=200)
    light_off = Settings(models=ModelsSettings(dir=tmp_path))
    light_on = Settings(models=ModelsSettings(dir=tmp_path), debug=DebugSettings(show_sketching_light=True))
    detectors = (make_hand_detector(light_off, console), make_hand_detector(light_on, console))

    # Neither setting gives a detector, and only the light without its model is warned about.
    output = console.export_text()
    assert detectors == (None, None), f"Expected no detector without the light or the model, got {detectors}"
    assert output.count("palm detector is not downloaded") == 1 and "follows strokes only" in output, f"Bad warning {output}"


def test_loading_settings_serves_the_page_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                launches: list[tuple[AppController, dict[str, Any]]]) -> None:
    """
    A settings file loaded on the page closes the controller and serves a new page with it, and a refused file changes nothing.
    """
    (tmp_path / "first.toml").write_text('[ui]\nexperiment = "first"\n', encoding="utf-8")
    (tmp_path / "second.toml").write_text('[ui]\nexperiment = "second"\norientation = "portrait"\n', encoding="utf-8")
    (tmp_path / "remote.toml").write_text('[ui]\nexperiment = "remote"\n', encoding="utf-8")
    (tmp_path / "broken.toml").write_text("[ui\n", encoding="utf-8")
    stub_launch = sys.modules["sketchloop.page.server"].launch_app

    def refuse_remote(settings: Settings) -> None:
        """
        Stand in for a guide whose command is missing on this machine.
        """
        if settings.ui.experiment == "remote":
            raise SketchLoopError("The guide cannot run here.")

    def load_second_file(controller: AppController, **options: Any) -> None:
        """
        Try a file whose guide cannot run, then load the second file, as the person would on the first page.
        """
        stub_launch(controller, **options)
        switch = options["settings_switch"]
        if len(launches) > 1:
            return

        assert switch.current == "first" and sorted(switch.list_names()) == ["first", "remote", "second"], "Bad list of files"
        with pytest.raises(SketchLoopError, match="cannot run here"):
            switch.load("remote")
        assert switch.current == "first" and not switch.is_requested, "A refused file must leave the page running"
        switch.load("second")

    # The page is served twice, once per file, and the flag still wins over the second file.
    monkeypatch.setattr("sketchloop.cli.serve.make_guide_factory", refuse_remote)
    monkeypatch.setattr("sketchloop.page.server.launch_app", load_second_file)
    exit_code = main(["start", "--config", str(tmp_path / "first.toml"), "--orientation", "landscape"])
    shown = [(options["page_settings"].experiment, options["page_settings"].orientation) for _, options in launches]
    assert exit_code == 0 and shown == [("first", "landscape"), ("second", "landscape")], f"Unexpected pages {shown}"
    assert launches[0][0] is not launches[1][0], "Other settings need a controller of their own"


def test_a_close_that_times_out_stops_the_command_before_other_settings_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        launches: list[tuple[AppController, dict[str, Any]]]) -> None:
    """
    A controller whose workers outlast its close stops the command with an error, so no second page or model starts.
    """
    (tmp_path / "first.toml").write_text('[ui]\nexperiment = "first"\n', encoding="utf-8")
    (tmp_path / "second.toml").write_text('[ui]\nexperiment = "second"\n', encoding="utf-8")
    stub_launch = sys.modules["sketchloop.page.server"].launch_app
    freed: list[None] = []

    def load_second_file(controller: AppController, **options: Any) -> None:
        """
        Load the second file from the first page only, as the person would, so a regression ends instead of looping.
        """
        stub_launch(controller, **options)
        if len(launches) == 1:
            options["settings_switch"].load("second")

    # The first controller's close times out while the person asked for other settings.
    monkeypatch.setattr(AppController, "close", lambda controller: False)
    monkeypatch.setattr("sketchloop.cli.serve.free_device_memory", lambda: freed.append(None))
    monkeypatch.setattr("sketchloop.page.server.launch_app", load_second_file)
    exit_code = main(["start", "--backend", "fake", "--config", str(tmp_path / "first.toml")])

    # The command fails with the reason, and neither frees memory for nor serves the second file.
    assert exit_code == 1 and "did not stop in time" in capsys.readouterr().err, "Expected the timeout to stop the command"
    assert len(launches) == 1 and freed == [], f"Expected no second page, got {len(launches)} launches and {len(freed)} frees"

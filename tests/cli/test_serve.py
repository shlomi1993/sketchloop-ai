"""
Tests that the ui subcommand launches the page with telemetry off and the settings applied.
"""

import os
import pytest
import sys
import types

from pathlib import Path

import sketchloop
from sketchloop.app import AppController
from sketchloop.backends.fake import FakeGenerator
from sketchloop.candidate_generators.fake import FakeCandidateGenerator
from sketchloop.cli import main
from sketchloop.experiments import StudyCondition
from sketchloop.suggestion import TemplateSuggester


# Run every test from tmp_path, so a sketchloop.toml in the repository cannot change CLI settings.
pytestmark = pytest.mark.usefixtures("isolated_cwd")


EXAMPLE_SKETCH = Path(__file__).resolve().parents[2] / "examples" / "sketch-photo.jpg"


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[tuple[AppController, dict[str, object]]]:
    """
    Replace sketchloop.ui with a stub whose launch_app records its arguments and the telemetry settings, without gradio.
    """
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    calls: list[tuple[AppController, dict[str, object]]] = []

    def record_launch(controller: AppController, **options: object) -> None:
        """
        Record a launch instead of starting a server.
        """
        telemetry = {name: os.environ.get(name) for name in ("GRADIO_ANALYTICS_ENABLED", "HF_HUB_DISABLE_TELEMETRY")}
        calls.append((controller, options | telemetry))

    stub = types.ModuleType("sketchloop.ui")
    stub.launch_app = record_launch
    monkeypatch.setitem(sys.modules, "sketchloop.ui", stub)
    monkeypatch.setattr(sketchloop, "ui", stub, raising=False)
    return calls


def test_cli_ui_launches_controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                    launches: list[tuple[AppController, dict[str, object]]]) -> None:
    """
    sketchloop start launches with telemetry off, refuses too many candidates, and takes its components from --config.
    """
    runs_dir = tmp_path / "runs"
    closed: list[AppController] = []
    monkeypatch.setattr(AppController, "close", lambda controller: closed.append(controller))
    fakes = ["--backend", "fake"]
    exit_code = main(["start", *fakes, "--runs-dir", str(runs_dir), "--seed", "5"])
    over_limit_exit = main(["start", *fakes, "--runs-dir", str(runs_dir), "--candidates", "9"])
    errors = capsys.readouterr().err
    diffusers_calls: list[tuple[object, Path]] = []

    def record_diffusers(model_dir: Path = Path("models"), *, mode: object = None, **options: object) -> FakeGenerator:
        """
        Record the diffusers mode and models folder, and return a fake so no model loads.
        """
        diffusers_calls.append((mode, Path(model_dir)))
        return FakeGenerator()

    # A settings file in another folder chooses diffusers in quality mode, its models and runs folders, and 3 candidates.
    monkeypatch.setattr("sketchloop.components.DiffusersSketchGenerator", record_diffusers)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "ui.toml"
    config.write_text("\n".join(['[generator]', 'backend = "diffusers"', '[generator.diffusers]', 'mode = "quality"',
                                 '[models]', 'dir = "weights"', '[storage]', 'runs_dir = "file-runs"', '[ui]', 'candidates = 3',
                                 '[prompt_suggester]', 'name = "florence"', '[drawing]', 'canvas_width = 640',
                                 'canvas_height = 480', 'save_interval_seconds = 3.0', '[candidates]', 'pool_size = 4',
                                 'batch_size = 1', '']),
                      encoding="utf-8")
    config_exit = main(["start", "--config", str(config)])
    fake_flag_exit = main(["start", "--config", str(config), "--backend", "fake"])

    # The three valid commands each launch once, and the first has a controller for the runs folder and 2 candidates.
    exit_codes = (exit_code, config_exit, fake_flag_exit)
    assert exit_codes == (0, 0, 0) and len(launches) == 3, f"Expected three launches, got {exit_codes} and {launches}"
    controller, options = launches[0]
    assert isinstance(controller, AppController) and controller.store.root == runs_dir, f"Bad controller {controller}"

    # Telemetry is off before the UI module runs.
    telemetry = (options["GRADIO_ANALYTICS_ENABLED"], options["HF_HUB_DISABLE_TELEMETRY"])
    assert telemetry == ("False", "1"), f"Telemetry must be disabled at launch, got {telemetry}"

    # Asking for more candidates than the fake allows fails with the limit and does not launch.
    limit_message = "9 candidates exceed the limit of 8. Lower --candidates or ui.candidates."
    assert over_limit_exit == 1 and limit_message in errors, f"Expected the limit error, got {over_limit_exit} and {errors!r}"
    assert not runs_dir.exists(), "Launching the UI must not create a session folder before the first round"

    # The file's diffusers backend gets quality mode and the models folder next to the file, and its other defaults apply.
    config_controller = launches[1][0]
    expected_call = ("quality", (config_dir / "weights").resolve())
    resolved_calls = [(mode, model_dir.resolve()) for mode, model_dir in diffusers_calls]
    assert resolved_calls == [expected_call], f"Expected one diffusers backend {expected_call}, got {diffusers_calls}"
    controller_runs = config_controller.store.root.resolve()
    assert controller_runs == (config_dir / "file-runs").resolve(), f"Runs must sit next to the file, got {controller_runs}"

    # A legacy prompt setting never creates or loads a prompt model for the page.
    assert isinstance(config_controller.suggester, TemplateSuggester), "The page must not instantiate Florence-2"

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


def test_cli_ui_builds_prompt_suggester_from_settings(tmp_path: Path,
                                                      launches: list[tuple[AppController, dict[str, object]]]) -> None:
    """
    The page ignores legacy prompt model settings and never constructs Florence-2.
    """
    config = tmp_path / "prompts.toml"
    config.write_text('[prompt_suggester]\nname = "florence"\n\n[models]\ndir = "no-weights"\n', encoding="utf-8")
    default_exit = main(["start", "--backend", "fake"])
    florence_exit = main(["start", "--backend", "fake", "--config", str(config)])
    default_controller, florence_controller = launches[0][0], launches[1][0]

    # Legacy settings remain readable, but neither launch creates or loads a prompt model.
    assert (default_exit, florence_exit) == (0, 0), f"Expected two launches, got {default_exit}, {florence_exit}"
    assert isinstance(default_controller.suggester, TemplateSuggester), "Default launch must be model-free for prompts"
    assert isinstance(florence_controller.suggester, TemplateSuggester), "Legacy Florence setting must not load a prompt model"


def test_cli_ui_warns_about_stand_ins(capsys: pytest.CaptureFixture[str],
                                      launches: list[tuple[AppController, dict[str, object]]]) -> None:
    """
    The page prints a warning for each stand-in before it opens.
    """
    exit_code = main(["start", "--backend", "fake"])
    output = " ".join(capsys.readouterr().out.split())

    # Only the active candidate stand-in is named before the page opens.
    assert exit_code == 0 and len(launches) == 1, f"Expected one launch, got {exit_code}"
    assert "fake candidate generator" in output and "fixed style templates" not in output, f"Unexpected warnings in {output}"


def test_cli_opens_the_configured_drawing_in_temporary_runs(tmp_path: Path,
                                                            launches: list[tuple[AppController, dict[str, object]]]) -> None:
    """
    A full set of page settings opens the drawing at launch in a temporary folder deleted at stop, and a partial set opens none.
    """
    seen: list[tuple[Path, bool, object]] = []
    stub_launch = sys.modules["sketchloop.ui"].launch_app

    def record_open_drawing(controller: AppController, **options: object) -> None:
        """
        Record where the drawing is saved and what is open while the page would be served.
        """
        stub_launch(controller, **options)
        seen.append((controller.store.root, controller.store.root.exists(), controller.latest_drawing()))

    # The file names the experiment and condition, and the flags add the Initial prompt, orientation, and hidden images.
    sys.modules["sketchloop.ui"].launch_app = record_open_drawing
    config = tmp_path / "page.toml"
    config.write_text('[ui]\nexperiment = "debug"\ncondition = "ai"\n', encoding="utf-8")
    page_flags = ["--orientation", "portrait", "--show-hidden-images", "--temporary-runs"]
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
    assert options["show_hidden_images"] and page_settings.orientation == "portrait", f"Bad page settings {options}"

    # Stopping the server removes the temporary folder with every file of the drawing.
    assert not root.exists(), f"The temporary folder must be deleted when the server stops, found {root}"

    # Without an Initial prompt, the name and condition only fill the page, so no drawing opens.
    assert partial_exit == 0 and partial_view is None, f"A partial set must not open a drawing, got {partial_view}"

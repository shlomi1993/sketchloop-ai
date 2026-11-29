"""
Tests of command-line parsing and how flags override the settings file.
"""

import os
import pytest
import re
import sys
import types

from pathlib import Path

import sketchloop
from sketchloop.app import AppController
from sketchloop.cli import main
from sketchloop.cli.arguments import parse_args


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


@pytest.mark.usefixtures("launches")
@pytest.mark.parametrize(("command", "option", "settings_text", "error_pattern"), [
    ("start", ["--backend", "fake", "--mode", "fast"], None, r"--mode needs a real backend, such as --backend diffusers"),
    ("run", [], '[generator]\nbackend = "difusers"\n', r'sketchloop\.toml: generator\.backend must be one of .+"difusers"\.'),
    ("run", [], '[generator\nbackend = "fake"\n', r"sketchloop\.toml is not valid TOML: .+\. Fix the file and retry\."),
    ("run", [], "[preprocessing]\nrotation = 90\nraw = true\n",
     re.escape("preprocessing.rotation 90 cannot be combined with preprocessing.raw, which skips preprocessing. Change one in sketchloop.toml or pass --rotate 0 or --no-raw.")),  # noqa: E501
    ("rerun", ["--config", "missing.toml"], None, re.escape("Settings file missing.toml not found. Check the --config path.")),
    ("run", [], "seed = 7\n", re.escape("sketchloop.toml: unknown section [seed]. Use generator, "))
], ids=["mode-without-diffusers", "misspelled-backend", "broken-toml", "rotation-with-raw", "missing-config", "top-level-key"])
def test_cli_rejects_invalid_options(tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, option: list[str],
                                     settings_text: str | None, error_pattern: str) -> None:
    """
    Bad flags, a bad settings file, or a missing --config file are rejected with a one-line reason before anything is saved.
    """
    runs_option = ["--runs-dir", str(tmp_path / "runs")]
    base = {
        "run": ["dev", "run", str(EXAMPLE_SKETCH), "--prompt", "chair", *runs_option],
        "start": ["start", *runs_option],
        "rerun": ["dev", "rerun", str(tmp_path / "runs" / "earlier"), "--round", "1", *runs_option],
    }[command]

    # Invalid file values are checked when the file is explicitly requested.
    if settings_text is not None:
        (tmp_path / "sketchloop.toml").write_text(settings_text, encoding="utf-8")
        base += ["--config", "sketchloop.toml"]

    # Argparse exits with its usage error code.
    with pytest.raises(SystemExit) as raised:
        main([*base, *option])
    errors = capsys.readouterr().err

    # The error names the reason, and nothing is saved for the rejected command.
    assert raised.value.code == 2, f"Expected the usage error code 2, got {raised.value.code}"
    assert re.search(error_pattern, errors), f"Expected an error matching {error_pattern!r}, got {errors!r}"
    assert not (tmp_path / "runs").exists(), "No session folder may be created for invalid options"


def test_cli_without_command_opens_ui_with_settings(tmp_path: Path) -> None:
    """
    A bare command opens the page with built-in defaults despite a local settings file.
    """
    (tmp_path / "sketchloop.toml").write_text('[generator]\nbackend = "diffusers"\n')
    args = parse_args([])

    # The page uses built-in defaults unless a settings file is explicitly requested.
    assert args.command == "start", f"Expected the start command, got {args.command!r}"
    assert args.settings.generator.backend == "fake", f"Expected fake backend, got {args.settings.generator.backend!r}"


def test_cli_ui_chooses_suggesters(tmp_path: Path) -> None:
    """
    The stroke suggester flag chooses the page model and the removed prompt flag is rejected.
    """
    (tmp_path / "sketchloop.toml").write_text('[prompt_suggester]\nname = "templates"\n', encoding="utf-8")
    settings = parse_args(["start", "--stroke-suggester", "controlnet"]).settings

    # Each flag sets its suggester's registry name over the file.
    chosen = (settings.stroke_suggester.name, settings.prompt_suggester.name)
    assert chosen == ("controlnet", "templates"), f"Expected the stroke flag and legacy default, got {chosen}"

    # Removed prompt suggestions have no page option.
    with pytest.raises(SystemExit):
        parse_args(["start", "--prompt-suggester", "florence"])

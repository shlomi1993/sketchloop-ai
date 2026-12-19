"""
Tests of command-line parsing and how flags override the settings file.
"""

import pytest
import re

from pathlib import Path
from typing import Final

from repository_paths import EXAMPLE_SKETCH
from sketchloop.cli import main
from sketchloop.cli.arguments import parse_args


# Commands with one mistake each: the command, its extra flags, a settings file text or None, and the error it must print.
INVALID_OPTIONS: Final = (
    ("start", ["--backend", "fake", "--mode", "fast"], None, r"--mode needs a real backend, such as --backend diffusers"),
    ("run", [], '[generator]\nbackend = "difusers"\n', r'sketchloop\.toml: generator\.backend must be one of .+"difusers"\.'),
    ("run", [], '[generator\nbackend = "fake"\n', r"sketchloop\.toml is not valid TOML: .+\. Fix the file and retry\."),
    ("run", [], "[preprocessing]\nrotation = 90\nraw = true\n",
     re.escape("preprocessing.rotation 90 cannot be combined with preprocessing.raw, which skips preprocessing. Change one in sketchloop.toml or pass --rotate 0 or --no-raw.")),  # noqa: E501
    ("rerun", ["--config", "missing.toml"], None, re.escape("Settings file missing.toml not found. Check the --config path.")),
    ("run", [], "seed = 7\n", re.escape("sketchloop.toml: unknown section [seed]. Use generator, ")),
    ("start", ["--experiment", "my car"], None, r"argument --experiment: Experiment name must be 1 to 64 letters"),
    ("start", ["--initial-prompt", " "], None, r"argument --initial-prompt: must not be blank"),
    ("start", ["--focus-area", "0.2,0,0,1"], None, r"argument --focus-area: must have x and y from 0 to below 1, and width"),
)


@pytest.mark.sanity
@pytest.mark.usefixtures("launches")
def test_cli_rejects_invalid_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Bad flags, a bad settings file, or a missing --config file are rejected with a one-line reason before anything is saved.
    """
    runs_option = ["--runs-dir", str(tmp_path / "runs")]
    bases = {
        "run": ["dev", "run", str(EXAMPLE_SKETCH), "--prompt", "chair", *runs_option],
        "start": ["start", *runs_option],
        "rerun": ["dev", "rerun", str(tmp_path / "runs" / "earlier"), "--round", "1", *runs_option],
    }
    for command, option, settings_text, error_pattern in INVALID_OPTIONS:
        # Invalid file values are checked when the file is explicitly requested.
        config = []
        if settings_text is not None:
            (tmp_path / "sketchloop.toml").write_text(settings_text, encoding="utf-8")
            config = ["--config", "sketchloop.toml"]
        arguments = [*bases[command], *config, *option]

        # Argparse exits with its usage error code.
        with pytest.raises(SystemExit) as raised:
            main(arguments)
        errors = capsys.readouterr().err

        # The error names the reason, and nothing is saved for the rejected command.
        assert raised.value.code == 2, f"Expected the usage error code 2 for {arguments}, got {raised.value.code}"
        assert re.search(error_pattern, errors), f"Expected an error matching {error_pattern!r}, got {errors!r}"
        assert not (tmp_path / "runs").exists(), f"No session folder may be created for {arguments}"


@pytest.mark.sanity
def test_cli_without_command_opens_ui_with_settings(tmp_path: Path) -> None:
    """
    A bare command opens the page with built-in defaults despite a local settings file.
    """
    (tmp_path / "sketchloop.toml").write_text('[generator]\nbackend = "diffusers"\n')
    args = parse_args([])

    # The page uses built-in defaults unless a settings file is explicitly requested.
    assert args.command == "start", f"Expected the start command, got {args.command!r}"
    assert args.settings.generator.backend == "fake", f"Expected fake backend, got {args.settings.generator.backend!r}"


@pytest.mark.sanity
def test_cli_page_flags_override_the_settings_file(tmp_path: Path) -> None:
    """
    Every page key is read from the file and replaced by its start flag, and the built-in values apply without either.
    """
    config = tmp_path / "page.toml"
    lines = ["[ui]", 'source = "file"', "autostart_record = false", 'orientation = "portrait"', "rotation = 90",
             'experiment = "p1_car"', 'condition = "no_ai"', 'initial_prompt = "a car"', "focus_area = [0.1, 0.2, 0.5, 0.6]",
             "[debug]", "show_hidden_images = true", "show_outlines = true", "[candidates]", "propose_areas = true", ""]
    config.write_text("\n".join(lines), encoding="utf-8")
    flags = ["--source", "webcam", "--autostart-record", "--orientation", "landscape", "--rotation", "0", "--experiment",
             "p2_chair", "--condition", "ai", "--initial-prompt", "a chair", "--focus-area", "0,0,0.5,0.5",
             "--no-show-hidden-images", "--no-show-outlines", "--no-propose-areas"]

    def read_page_keys(argv: list[str]) -> tuple[object, ...]:
        """
        Return the effective page keys after parsing the arguments.
        """
        settings = parse_args(argv).settings
        page = settings.ui
        return (page.source, page.autostart_record, page.orientation, page.rotation, page.experiment, page.condition,
                page.initial_prompt, page.focus_area, settings.debug.show_hidden_images, settings.debug.show_outlines,
                settings.candidates.propose_areas)

    # The file sets each key, each flag beats the file, and the defaults leave the start fields empty.
    file_keys = read_page_keys(["start", "--config", str(config)])
    flag_keys = read_page_keys(["start", "--config", str(config), *flags])
    default_keys = read_page_keys(["start"])
    file_area, flag_area = (0.1, 0.2, 0.5, 0.6), (0.0, 0.0, 0.5, 0.5)
    file_expected = ("file", False, "portrait", 90, "p1_car", "no_ai", "a car", file_area, True, True, True)
    flag_expected = ("webcam", True, "landscape", 0, "p2_chair", "ai", "a chair", flag_area, False, False, False)
    default_expected = ("webcam", True, "landscape", None, None, None, None, None, False, False, False)
    assert file_keys == file_expected, f"Bad file keys {file_keys}"
    assert flag_keys == flag_expected, f"Bad flags {flag_keys}"
    assert default_keys == default_expected, f"Bad defaults {default_keys}"

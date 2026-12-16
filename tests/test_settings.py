"""
Tests of the settings file loader: values, relative folders, and refused mistakes.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

from sketchloop.settings import (CandidateSettings, Settings, SettingsError, UiSettings, check_candidate_settings,
                                 load_settings)


def test_file_values_resolve_against_the_file(tmp_path: Path) -> None:
    """
    A file sets the guided sketching and study keys, with relative folders read next to the file.
    """
    config = tmp_path / "config" / "sketchloop.toml"
    config.parent.mkdir()
    lines = ["[models]", 'dir = "weights"', "[drawing]", "canvas_width = 1024", "canvas_height = 256",
             "save_interval_seconds = 3", "[storage]", 'export_dir = "exports"', "[prompt_suggester]", 'name = "florence"',
             "[candidates]", "pool_size = 8", "settle_seconds = 2", "[debug]", 'guide = "codex"', 'guide_model = "local-model"',
             "[generator.hailo]", 'worker_python = "hailo-venv/bin/python"', ""]
    config.write_text("\n".join(lines), encoding="utf-8")
    settings = load_settings(config)

    # Relative folders join the file's folder.
    folders = (settings.models.dir, settings.storage.export_dir)
    assert folders == (tmp_path / "config" / "weights", tmp_path / "config" / "exports"), f"Unexpected folders {folders}"

    # Each key takes the file's value, and an integer interval becomes seconds as a float.
    drawing = (settings.drawing.canvas_width, settings.drawing.canvas_height, settings.drawing.save_interval_seconds)
    assert drawing == (1024, 256, 3.0), f"Expected the file's drawing values, got {drawing}"
    assert isinstance(settings.drawing.save_interval_seconds, float), "The interval must be held as a float"
    assert settings.prompt_suggester.name == "florence", f"Unexpected prompt suggester {settings.prompt_suggester.name}"
    candidates = settings.candidates
    assert (candidates.generator, candidates.pool_size, candidates.settle_seconds) == ("fake", 8, 2.0), f"Got {candidates}"

    # The guide's choice and model are read, its command is left to the guide's default, and the Hailo worker resolves.
    debug = settings.debug
    assert (debug.guide, debug.guide_model, debug.guide_command) == ("codex", "local-model", None), f"Got {debug}"
    worker = settings.generator.hailo.worker_python
    assert worker == config.parent / "hailo-venv" / "bin" / "python", f"Hailo worker not resolved, got {worker}"


# Settings file texts with one mistake each, a canvas off the latent grid, a too-short save interval, a task key, a removed
# section or key, a value out of range, or a bad page value, and the message that refuses it.
FILE_MISTAKES: Final = (
    ("[drawing]\ncanvas_width = 500\n", "drawing.canvas_width must be a multiple of 8 from 256 to 1024, got 500."),
    ("[drawing]\nsave_interval_seconds = 0.5\n", "drawing.save_interval_seconds must be greater than 0.5, got 0.5."),
    ('[candidates]\ngoal = "a car"\n', "unknown key candidates.goal. Keys in [candidates]: generator, pool_size,"),
    ('[stroke_suggester]\nname = "controlnet"\n', "sketchloop.toml: unknown section [stroke_suggester]. Use generator, "),
    ('[generator.diffusers]\nmodels_dir = "models"\n',
     "unknown key generator.diffusers.models_dir. Keys in [generator.diffusers]: mode, precision."),
    ("[candidates]\npool_size = 21\n", "candidates.pool_size must be at most 20, got 21."),
    ("[candidates]\nlasso_wait_candidates = 0\n", "candidates.lasso_wait_candidates must be at least 1, got 0."),
    ("[candidates]\nmax_alignment_cost_pixels = 0\n", "candidates.max_alignment_cost_pixels must be greater than 0, got 0."),
    ("[candidates]\nprompt_settle_seconds = -1\n", "candidates.prompt_settle_seconds must be at least 0, got -1."),
    ("[candidates]\nreset_change_share = 1.5\n", "candidates.reset_change_share must be above 0 and at most 1, got 1.5."),
    ('[ui]\nsource = "camera"\n', 'ui.source must be one of webcam or file, got "camera".'),
    ("[ui]\nrotation = 45\n", "ui.rotation must be one of 0, 90, 180, or 270, got 45."),
    ('[ui]\ncondition = "no-ai"\n', 'ui.condition must be one of ai or no_ai, got "no-ai".'),
    ('[ui]\nexperiment = "my car"\n', "ui.experiment is not a valid name. Experiment name must be 1 to 64 letters"),
    ('[ui]\ninitial_prompt = " "\n', "ui.initial_prompt must not be blank. Leave it out for an empty field."),
    ("[ui]\nfocus_area = [0, 0, 1]\n", "ui.focus_area must be four numbers x, y, width, and height, got [0, 0, 1]."),
    ("[ui]\nfocus_area = [0.5, 0.5, 0.6, 0.2]\n",
     "ui.focus_area must fit in the frame, with x + width and y + height at most 1, got [0.5, 0.5, 0.6, 0.2]."),
)


def test_settings_mistakes_refused(tmp_path: Path, read_refusal: Callable[..., str]) -> None:
    """
    Each mistake in a settings file is refused with its one-line message, and so are candidate keys that contradict others.
    """
    config = tmp_path / "sketchloop.toml"

    # Each file mistake is refused on load and named in the message.
    for text, message in FILE_MISTAKES:
        config.write_text(text, encoding="utf-8")
        refusal = read_refusal(lambda: load_settings(config), SettingsError)
        assert message in refusal, f"Expected {message!r} for {text!r}, got {refusal!r}"

    # A batch larger than the pool, or a settle time shorter than the frame interval, is refused with both keys.
    contradictions = [
        (Settings(candidates=CandidateSettings(pool_size=2, batch_size=3)),
         "candidates.batch_size must be at most candidates.pool_size (2), got 3."),
        (Settings(candidates=CandidateSettings(settle_seconds=0.4)),
         "candidates.settle_seconds must be at least ui.capture_interval_seconds (0.5), got 0.4."),
    ]
    for settings, message in contradictions:
        refusal = read_refusal(lambda: check_candidate_settings(settings, "sketchloop.toml"), SettingsError)
        assert message in refusal, f"Expected {message!r}, got {refusal!r}"

    # The defaults, and a settle time equal to the frame interval, are accepted.
    check_candidate_settings(Settings(ui=UiSettings(capture_interval_seconds=1.75)), "sketchloop.toml")

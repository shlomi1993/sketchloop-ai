"""
Tests of the settings files behind the settings page: reading choices, editing with comments kept, and refusing bad changes.
"""

import json
import os
import pytest

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from repository_paths import REPOSITORY_ROOT
import sketchloop.experiments.catalog  # noqa: F401  Registers the guides and engines the repository's files name
from sketchloop.domain import SketchLoopError
from sketchloop.guide import Guide
from sketchloop.settings import load_settings
from sketchloop.settings.files import SettingsFileError, SettingsFolder, SettingsForm, check_form, make_form
from sketchloop.settings.listed import CANVAS_HEIGHT_KEY, CANVAS_WIDTH_KEY, PAPER_SIZES


FILE_TEXT = """# Why this file exists.

[generator]
backend = "diffusers"

[ui]
source = "webcam"  # says the default
orientation = "portrait"  # the sheet stands

# For my own trials.
[debug]
guide = "watcher"
guide_model = "small"
guide_command = "my-watcher"
temporary_runs = true

[run]
seed = 7
"""


@pytest.fixture
def watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Register a stand-in guide alone, so these tests hold whichever experiments the repository keeps.
    """
    def list_stand_ins(base: type) -> dict[str, Any]:
        """
        Return the stand-in guide, and no experimental engine.
        """
        return {"watcher": SimpleNamespace(default_model="big")} if base is Guide else {}

    for module in ("settings.listed", "components", "settings.files"):
        monkeypatch.setattr(f"sketchloop.{module}.list_approaches", list_stand_ins)


def open_folder(tmp_path: Path, text: str = FILE_TEXT) -> SettingsFolder:
    """
    Make a folder with one settings file named mine.
    """
    (tmp_path / "mine.toml").write_text(text, encoding="utf-8", newline="\n")
    return SettingsFolder(tmp_path)


@pytest.mark.sanity
def test_repository_files_open_and_survive_unchanged() -> None:
    """
    Every settings file in configs/ can be edited, and writing its own choices back changes nothing.
    """
    folder = SettingsFolder(REPOSITORY_ROOT / "configs")
    files = folder.list_files()
    problems = {file.name: file.problem for file in files if file.form is None}
    assert files and not problems, f"Every repository settings file must be usable, got {problems}"
    for file in files:
        assert file.form is not None, f"{file.name} must be usable"
        assert folder.build_text(file.name, file.form) == file.text, f"{file.name} changed without a change"


@pytest.mark.sanity
@pytest.mark.usefixtures("watcher")
def test_saving_changes_only_what_the_choice_means(tmp_path: Path) -> None:
    """
    Switching a guide file to hidden images drops what only the guide used, and keeps comments and hidden settings.
    """
    folder = open_folder(tmp_path)
    file = folder.read_file("mine")
    assert file.form is not None, f"The file must be usable, got {file.problem}"
    assert (file.form.method, file.form.guide_model) == ("guide", "small"), f"Unexpected choices {file.form}"
    runs_dir = str(tmp_path.parent / "runs")
    changed = replace(file.form, method="image", temporary_runs=False, runs_dir=runs_dir, orientation="landscape")
    saved = folder.save("mine", changed, file.version)

    # The guide's keys and the orientation are gone with the emptied table, and new keys join as tables at the end.
    assert saved.text == """# Why this file exists.

[generator]
backend = "diffusers"

[ui]
source = "webcam"  # says the default

[run]
seed = 7

[storage]
runs_dir = "../runs"

[candidates]
generator = "sketch-to-image"
""", f"Unexpected text {saved.text}"

    # The page shows the folder's full path, while a relative one is refused and one outside the project stays as typed.
    assert saved.form.runs_dir == runs_dir, f"Expected the full path, got {saved.form.runs_dir}"
    assert "runs_dir" in check_form(replace(changed, runs_dir="runs")), "A relative folder must be refused"
    outside = str(Path(tmp_path.anchor) / "elsewhere")
    text = folder.build_text("mine", replace(changed, runs_dir=outside))
    assert f"runs_dir = {json.dumps(outside)}" in text, f"A folder outside the project was changed, got {text}"

    # The app reads the saved file as chosen.
    settings = load_settings(tmp_path / "mine.toml")
    assert settings.debug.guide is None and settings.candidates.generator == "sketch-to-image", f"Unexpected settings {settings}"


@pytest.mark.sanity
@pytest.mark.usefixtures("watcher")
def test_irrelevant_choices_are_not_written(tmp_path: Path) -> None:
    """
    A guide always deletes its records, and line drawings and some engines take no speed, whatever the form holds.
    """
    folder = open_folder(tmp_path, "")
    guide = folder.build_text("mine", SettingsForm(method="guide", guide="watcher", guide_model="small", runs_dir="kept"))
    assert "temporary_runs = true" in guide and "runs_dir" not in guide, f"A guide must not keep records, got {guide}"
    outlined = SettingsForm(show_outlines=True, propose_areas=True)
    image = folder.build_text("mine", outlined)
    assert "show_outlines = true" in image and "propose_areas = true" in image, "Images can show outlines and propose areas"
    guide = folder.build_text("mine", replace(outlined, method="guide", guide="watcher", guide_model="small"))
    assert "show_outlines" not in guide and "propose_areas" not in guide, f"A guide has no images to outline, got {guide}"
    for form in (SettingsForm(kind="sketch-to-lines", mode="fast"), SettingsForm(engine="device", mode="fast")):
        assert "mode" not in folder.build_text("mine", form), f"{form.kind} with {form.engine} has no speed"


@pytest.mark.sanity
def test_text_the_line_editing_cannot_follow_is_rewritten(tmp_path: Path) -> None:
    """
    A value that spans lines is still changed correctly, by writing the values anew.
    """
    folder = open_folder(tmp_path, "[ui]\nfocus_area = [\n  0.1, 0.1,\n  0.5, 0.5,\n]\n[run]\nseed = 3\n")
    file = folder.read_file("mine")
    assert file.form is not None, f"The file must be usable, got {file.problem}"
    form = replace(file.form, focus_area=None, open_drawing=True, experiment="p1", initial_prompt='a "car"')
    text = folder.build_text("mine", form)
    assert text == '[run]\nseed = 3\n\n[ui]\nexperiment = "p1"\ncondition = "ai"\ninitial_prompt = "a \\"car\\""\n', f"Got {text}"


@pytest.mark.sanity
@pytest.mark.usefixtures("watcher")
def test_create_copies_settings_and_delete_removes_one_file(tmp_path: Path) -> None:
    """
    A copy holds every setting of its source, and names that are invalid, taken, or outside the folder are refused.
    """
    folder = open_folder(tmp_path)
    copy = folder.create("copy", "mine")
    source = folder.read_file("mine")
    assert copy.form == source.form and "Why this file" not in copy.text, f"Unexpected copy {copy.text}"
    assert folder.create("fresh", None).form.method == "image", "The defaults must be hidden images"
    for name in ("../outside", "two words", "MINE"):
        with pytest.raises(SettingsFileError):
            folder.create(name, None)

    # Only the named file goes, and a path is not a name.
    folder.delete("copy", copy.version)
    with pytest.raises(SettingsFileError, match="no longer there"):
        folder.delete("../mine", source.version)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fresh.toml", "mine.toml"], "Only the copy may go"


@pytest.mark.sanity
@pytest.mark.usefixtures("watcher")
def test_bad_or_outdated_saves_leave_the_file(tmp_path: Path) -> None:
    """
    A missing name, a value the app would refuse, and a file changed elsewhere each stop a save.
    """
    folder = open_folder(tmp_path)
    file = folder.read_file("mine")
    assert file.form is not None, f"The file must be usable, got {file.problem}"
    for form, message in ((replace(file.form, open_drawing=True), "Give the drawing a name"),
                          (replace(file.form, method="image", engine="nope"), "generator.backend must be one of")):
        with pytest.raises(SketchLoopError, match=message):
            folder.save("mine", form, file.version)
    assert folder.read_file("mine").version == file.version, "A refused save must not touch the file"

    # A change made in an editor wins over the page's older view.
    (tmp_path / "mine.toml").write_text(FILE_TEXT + "# mine\n", encoding="utf-8")
    with pytest.raises(SettingsFileError, match="changed outside this page"):
        folder.save("mine", replace(file.form, source="file"), file.version)


@pytest.mark.sanity
def test_files_are_listed_last_modified_first(tmp_path: Path) -> None:
    """
    The newest file leads the list, and files of the same time follow by name.
    """
    folder = open_folder(tmp_path, "")
    for name, seconds in (("beta", 100), ("alpha", 100), ("newest", 200)):
        (tmp_path / f"{name}.toml").write_text("", encoding="utf-8")
        os.utime(tmp_path / f"{name}.toml", (seconds, seconds))
    os.utime(tmp_path / "mine.toml", (150, 150))
    names = [file.name for file in folder.list_files()]
    assert names == ["newest", "mine", "alpha", "beta"], f"Unexpected order {names}"


@pytest.mark.sanity
def test_unusable_file_is_listed_with_its_problem(tmp_path: Path) -> None:
    """
    A file the app would refuse is listed without choices, so the page can explain and delete it.
    """
    file = open_folder(tmp_path, "[ui]\ntilt = 90\n").list_files()[0]
    assert file.form is None and "unknown key ui.tilt" in (file.problem or ""), f"Unexpected problem {file.problem}"


@pytest.mark.sanity
@pytest.mark.usefixtures("watcher")
def test_listed_settings_are_written_only_when_used_and_changed(tmp_path: Path) -> None:
    """
    A changed listed setting is saved while the method uses it, and one at its default or of another method is not.
    """
    folder = open_folder(tmp_path, "")
    changed = SettingsForm().listed | {"candidates.pool_size": 12, "debug.guide_idle_seconds": 9, "ui.rotation": 90}
    text = folder.build_text("mine", SettingsForm(listed=changed))
    assert "pool_size = 12" in text and "rotation = 90" in text, f"Changed settings were lost, got {text}"
    assert "guide_idle" not in text and "batch_size" not in text, f"Only used and changed settings may be written, got {text}"

    # Switching to a guide swaps which of them count.
    text = folder.build_text("mine", SettingsForm(method="guide", guide="watcher", guide_model="big", listed=changed))
    assert "guide_idle_seconds = 9" in text and "pool_size" not in text, f"A guide uses its own pace, got {text}"


@pytest.mark.sanity
@pytest.mark.parametrize(("method", "changes", "key", "message"), [
    ("image", {"candidates.pool_size": None}, "candidates.pool_size", "Enter a value."),
    ("image", {"drawing.canvas_width": 500}, "drawing.canvas_width", "ultiple of 8"),
    ("image", {"candidates.batch_size": 11}, "candidates.batch_size", 'at most "Suggestions kept ready"'),
    ("guide", {"ui.capture_interval_seconds": 5}, "ui.capture_interval_seconds", "Must be at most"),
    ("guide", {"candidates.batch_size": 11}, None, ""),
    ("image", {"ui.rotation": 90, "generator.diffusers.precision": "float16"}, None, ""),
])
@pytest.mark.usefixtures("watcher")
def test_listed_problems_name_their_field(method: str, changes: dict[str, Any], key: str | None, message: str) -> None:
    """
    A value out of range and two that contradict each other are explained at a field the page shows.
    """
    form = SettingsForm(method=method, guide="watcher", guide_model="big", listed=SettingsForm().listed | changes)
    errors = check_form(form)
    assert list(errors) == ([key] if key else []), f"Unexpected fields {errors}"
    assert key is None or message in errors[key], f"Unexpected message {errors}"


@pytest.mark.sanity
def test_common_papers_are_valid_and_start_with_the_default() -> None:
    """
    Every paper the page offers passes the app's own canvas checks, and the first is the default canvas.
    """
    defaults = SettingsForm().listed
    for label, width, height in PAPER_SIZES:
        errors = check_form(SettingsForm(listed=defaults | {CANVAS_WIDTH_KEY: width, CANVAS_HEIGHT_KEY: height}))
        assert not errors, f"{label} is refused with {errors}"
    first = PAPER_SIZES[0][1:]
    assert first == (defaults[CANVAS_WIDTH_KEY], defaults[CANVAS_HEIGHT_KEY]), f"The default canvas must come first, got {first}"


@pytest.mark.sanity
def test_page_data_is_checked() -> None:
    """
    Data from the page that lacks a field, has the wrong type, or leaves the picture is refused.
    """
    data = {name: getattr(SettingsForm(), name) for name in SettingsForm.__dataclass_fields__}
    assert make_form(data) == SettingsForm(), "The defaults must pass"
    for bad in ({}, data | {"extra": 1}, data | {"temporary_runs": "yes"}, data | {"listed": {}},
                data | {"focus_area": [0.5, 0, 0.9, 1]}):
        with pytest.raises(SettingsFileError):
            make_form(bad)

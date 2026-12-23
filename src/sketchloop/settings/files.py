"""
The settings files of a folder, read into the choices the settings page shows and written back with their comments kept.
"""

import hashlib
import json
import math
import os
import re
import tomllib

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Final

from sketchloop.backends.diffusers import DiffusersSketchGenerator
from sketchloop.components import FAKE_BACKEND, ExperimentalGenerator, check_component_names
from sketchloop.domain import SketchLoopError
from sketchloop.experiments import EXPERIMENT_NAME_RULE, StudyCondition, is_experiment_name
from sketchloop.experiments.approaches import list_approaches
from sketchloop.experiments.stores import write_bytes_atomic
from sketchloop.guide import Guide
from sketchloop.preprocessing import find_focus_area_problem
from sketchloop.settings import (Settings, SettingsError, UiSettings, check_candidate_settings, convert_value, find_value_type,
                                 override_settings, parse_settings)
from sketchloop.settings.listed import (CANVAS_HEIGHT_KEY, CANVAS_WIDTH_KEY, DIFFUSERS_BACKENDS, LISTED_SETTINGS,
                                        SuggestionMethod, find_default, list_engines)


SUFFIX: Final = ".toml"
IMAGE_KIND: Final = "sketch-to-image"  # The hidden-candidate generator that uses the [generator] backend
FAKE_KIND: Final = "fake"  # The hidden-candidate generator that draws test shapes
NEW_FILE_HEADER: Final = "# SketchLoop settings made on the settings page. Pass this file to sketchloop start with --config.\n"

TABLE_LINE: Final = re.compile(r"\s*\[([A-Za-z0-9_.-]+)\]\s*(?:#.*)?")
KEY_LINE: Final = re.compile(r"\s*([A-Za-z0-9_-]+)\s*=")

# Tables in the order a file lists them, as the settings records declare them.
TABLE_ORDER: Final = ("generator", "generator.diffusers", "generator.hailo", *(item.name for item in fields(Settings)[1:]))


class SettingsFileError(SketchLoopError):
    """
    A settings file could not be listed, created, saved, or deleted as asked.
    """


def make_listed_defaults() -> dict[str, Any]:
    """
    Return the built-in value of every listed setting by its key, with empty text for a path left to its default.
    """
    defaults = {setting.key: find_default(setting.key) for setting in LISTED_SETTINGS}
    return {key: "" if isinstance(value, Path) else value for key, value in defaults.items()}


@dataclass(frozen=True, slots=True, kw_only=True)
class SettingsForm:
    """
    The choices the settings page shows for one file, in which settings that rule each other out cannot both be chosen.
    """
    method: str = SuggestionMethod.IMAGE  # How suggestions are made: image, guide, or fake
    kind: str = IMAGE_KIND  # Hidden-candidate generator when the method is image
    engine: str = DiffusersSketchGenerator.BACKEND_NAME  # Image backend when the kind uses one
    mode: str = ""  # fast, quality, or empty for the device default
    guide: str = ""  # Key of the AI guide when the method is guide
    guide_model: str = ""  # Model of the AI guide
    source: str = UiSettings().source  # Sketch source the page starts with
    orientation: str = UiSettings().orientation  # Paper orientation the page starts with
    focus_area: tuple[float, ...] | None = None  # Part of the picture to find the paper in, None for all
    open_drawing: bool = False  # Start with a drawing open, which takes the next three
    experiment: str = ""  # Experiment name of that drawing
    condition: str = StudyCondition.AI  # Study condition of that drawing
    initial_prompt: str = ""  # Initial prompt of that drawing
    temporary_runs: bool = False  # Delete every record when the server stops, always on with a guide
    runs_dir: str = ""  # Folder records are kept in, as a full path on the page, empty for the default
    show_hidden_images: bool = False  # Show the hidden images, or what the guide sees
    show_sketching_light: bool = False  # Show the light that turns green while the person draws
    show_outlines: bool = False  # Show suggestions as lines, when the method makes images
    propose_areas: bool = False  # Circle and reveal the next part at each pause, when the method makes images
    listed: dict[str, Any] = field(default_factory=make_listed_defaults)  # Listed settings by key


@dataclass(frozen=True, slots=True, kw_only=True)
class SettingsFile:
    """
    One settings file as it is on disk.
    """
    name: str  # File name without its suffix
    text: str  # The file's text
    version: str  # Hash of the file's bytes, which tells whether someone changed it since
    form: SettingsForm | None  # Choices the page shows, None when the file cannot be used
    problem: str | None  # Why the file cannot be used, None when it can


def flatten_table(table: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """
    Return a parsed TOML table's values by dotted key, such as "generator.diffusers.mode".
    """
    values: dict[str, Any] = {}
    for name, value in table.items():
        values.update(flatten_table(value, f"{prefix}{name}.") if isinstance(value, dict) else {f"{prefix}{name}": value})

    return values


def find_default_guide() -> str:
    """
    Return the key of the guide offered first, or empty text when no guide is registered.
    """
    return next(iter(list_approaches(Guide)), "")


def read_form(values: Mapping[str, Any]) -> SettingsForm:
    """
    Read a valid settings file's values into the page's choices.

    Args:
        values (Mapping[str, Any]): The file's values by dotted key.

    Returns:
        SettingsForm: The choices, with defaults for what the file leaves out or does not use.
    """
    defaults = SettingsForm()
    kind = values.get("candidates.generator", FAKE_KIND)
    guide = values.get("debug.guide")
    guide_key = guide or find_default_guide()
    guide_class = list_approaches(Guide).get(guide_key)
    area = values.get("ui.focus_area")

    # Another method than hidden images leaves the image choices at their defaults, ready for when the person switches to it.
    is_image = guide is None and kind != FAKE_KIND
    engine = values.get("generator.backend", FAKE_BACKEND) if is_image and kind == IMAGE_KIND else defaults.engine

    # A file with any part of an open drawing shows it, so a partly filled start form is never dropped unseen.
    drawing_keys = ("ui.experiment", "ui.condition", "ui.initial_prompt")
    return SettingsForm(
        method=SuggestionMethod.GUIDE if guide else SuggestionMethod.IMAGE if is_image else SuggestionMethod.FAKE,
        kind=kind if is_image else defaults.kind,
        engine=engine,
        mode=values.get("generator.diffusers.mode", defaults.mode),
        guide=guide_key,
        guide_model=values.get("debug.guide_model") or (guide_class.default_model if guide_class else ""),
        source=values.get("ui.source", defaults.source),
        orientation=values.get("ui.orientation", defaults.orientation),
        focus_area=tuple(float(number) for number in area) if area is not None else None,
        open_drawing=any(key in values for key in drawing_keys),
        experiment=values.get("ui.experiment", defaults.experiment),
        condition=values.get("ui.condition", defaults.condition),
        initial_prompt=values.get("ui.initial_prompt", defaults.initial_prompt),
        temporary_runs=guide is not None or values.get("debug.temporary_runs", defaults.temporary_runs),
        runs_dir=values.get("storage.runs_dir", defaults.runs_dir),
        show_hidden_images=values.get("debug.show_hidden_images", defaults.show_hidden_images),
        show_sketching_light=values.get("debug.show_sketching_light", defaults.show_sketching_light),
        show_outlines=values.get("debug.show_outlines", defaults.show_outlines),
        propose_areas=values.get("candidates.propose_areas", defaults.propose_areas),
        listed={key: values.get(key, default) for key, default in defaults.listed.items()},
    )


def list_relevant_settings(form: SettingsForm) -> list[str]:
    """
    Return the keys of the listed settings the other choices use, which are the ones the page shows and writes.
    """
    engine = form.engine if form.method == SuggestionMethod.IMAGE and form.kind == IMAGE_KIND else None
    relevant = []
    for setting in LISTED_SETTINGS:
        engines = list_engines(setting.key)
        if form.method in setting.methods and (engines is None or engine in engines):
            relevant.append(setting.key)

    return relevant


def list_form_values(form: SettingsForm) -> dict[str, Any]:
    """
    Return the value of every setting the page manages, by dotted key, with None for one the file should leave out.

    Args:
        form (SettingsForm): The page's choices.

    Returns:
        dict[str, Any]: The values, where a setting the other choices make irrelevant is None.
    """
    is_image, is_guide = form.method == SuggestionMethod.IMAGE, form.method == SuggestionMethod.GUIDE
    uses_engine = is_image and form.kind == IMAGE_KIND
    temporary = form.temporary_runs or is_guide

    # A listed setting is left out when the other choices do not use it or when it holds its default.
    relevant, defaults = set(list_relevant_settings(form)), make_listed_defaults()
    listed = {key: value if key in relevant and value != defaults[key] else None for key, value in form.listed.items()}
    return listed | {
        "generator.backend": form.engine if uses_engine and form.engine != FAKE_BACKEND else None,
        "generator.diffusers.mode": form.mode or None if uses_engine and form.engine in DIFFUSERS_BACKENDS else None,
        "storage.runs_dir": form.runs_dir.strip() or None if not temporary else None,
        "ui.source": form.source if form.source != UiSettings().source else None,
        "ui.orientation": form.orientation if form.orientation != UiSettings().orientation else None,
        "ui.experiment": form.experiment.strip() if form.open_drawing else None,
        "ui.condition": form.condition if form.open_drawing else None,
        "ui.initial_prompt": form.initial_prompt.strip() if form.open_drawing else None,
        "ui.focus_area": list(form.focus_area) if form.focus_area is not None else None,
        "candidates.generator": form.kind if is_image else None,
        "debug.temporary_runs": temporary or None,
        "debug.show_hidden_images": form.show_hidden_images or None,
        "debug.show_sketching_light": form.show_sketching_light or None,
        "debug.show_outlines": form.show_outlines or None if is_image else None,
        "candidates.propose_areas": form.propose_areas or None if is_image else None,
        "debug.guide": form.guide if is_guide else None,
        "debug.guide_model": form.guide_model if is_guide else None,
    }


def format_toml(value: object) -> str:
    """
    Write a value as TOML, whose text takes JSON's escapes and also needs the delete character escaped.
    """
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def write_tables(values: Mapping[str, Any]) -> str:
    """
    Write values by dotted key as TOML tables, in the order the settings records declare them.
    """
    tables: dict[str, list[str]] = {}
    for key, value in values.items():
        table, _, name = key.rpartition(".")
        tables.setdefault(table, []).append(f"{name} = {format_toml(value)}")

    return "\n".join(f"[{table}]\n" + "\n".join(tables[table]) + "\n" for table in sorted(tables, key=TABLE_ORDER.index))


def edit_lines(text: str, changes: Mapping[str, Any]) -> str:
    """
    Change, add, and remove one-line values in TOML text, leaving every other line as it is.

    A changed line loses the comment after its value, which described the old one, and a table left empty goes with the
    comment lines right above it.

    Args:
        text (str): The file's text.
        changes (Mapping[str, Any]): New value by dotted key, or None to remove the key.

    Returns:
        str: The edited text, which the caller checks, since values can span lines in ways this does not follow.
    """
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    remaining = dict(changes)
    edited: list[str] = []
    table = ""
    header_at: dict[str, int] = {}  # Line of each table's header in the edited text
    last_key_at: dict[str, int] = {}  # Line of each table's last key, or its header while it has none
    emptied: set[str] = set()  # Tables that lost a key

    # Copy each line, replacing or leaving out the keys that change.
    for line in lines:
        header, key_line = TABLE_LINE.fullmatch(line), KEY_LINE.match(line)
        if header:
            table = header.group(1)
            header_at[table] = last_key_at[table] = len(edited)
        elif key_line:
            key = f"{table}.{key_line.group(1)}"
            if key in remaining:
                value = remaining.pop(key)
                if value is None:
                    emptied.add(table)
                    continue

                line = f"{key_line.group(1)} = {format_toml(value)}"
            last_key_at[table] = len(edited)
        edited.append(line)

    # Add each new key after its table's last one, from the bottom up, so the line numbers above stay right.
    added = {key: value for key, value in remaining.items() if value is not None}
    for table in sorted(last_key_at, key=lambda name: last_key_at[name], reverse=True):
        new_lines = [f"{key.rpartition('.')[2]} = {format_toml(value)}" for key, value in added.items()
                     if key.rpartition(".")[0] == table]
        added = {key: value for key, value in added.items() if key.rpartition(".")[0] != table}
        insert_at = last_key_at[table] + 1
        edited[insert_at:insert_at] = new_lines

        # Remove a table that lost its last key, with the comment lines above it and the empty lines after it, unless a
        # comment sits inside it.
        has_comment = insert_at < len(edited) and edited[insert_at].lstrip().startswith("#")
        if table in emptied and last_key_at[table] == header_at[table] and not new_lines and not has_comment:
            start, end = header_at[table], insert_at
            while start > 0 and edited[start - 1].lstrip().startswith("#"):
                start -= 1
            while end < len(edited) and not edited[end].strip():
                end += 1
            del edited[start:end]

    # Put tables the file did not have at the end.
    body = newline.join(edited).rstrip()
    new_tables = write_tables(added).rstrip().replace("\n", newline)
    return (newline * 2).join(part for part in (body, new_tables) if part) + newline


def find_meaning(key: str, values: Mapping[str, Any]) -> object:
    """
    Return what a setting is set to by these values, which is its default when they leave it out.

    Args:
        key (str): Dotted key, such as "ui.source".
        values (Mapping[str, Any]): Values by dotted key, where None means left out.

    Returns:
        object: The value that applies.
    """
    if values.get(key) is not None:
        return values[key]

    # A guide's model is the one default that depends on another setting.
    guide_class = list_approaches(Guide).get(values.get("debug.guide") or "")
    if key == "debug.guide_model" and guide_class is not None:
        return guide_class.default_model

    return find_default(key)


def apply_form(text: str, form: SettingsForm) -> str:
    """
    Write the page's choices into a settings file's text, changing only the lines whose setting changed.

    Args:
        text (str): The file's text, which must be valid.
        form (SettingsForm): The page's choices.

    Returns:
        str: The new text, with the settings the page does not show and the comments kept.
    """
    values = flatten_table(tomllib.loads(text))
    if form == read_form(values):
        return text

    # Change only what means something else now, so a line that merely repeats a default stays as written. A value the other
    # choices make irrelevant goes, such as a guide's model without a guide.
    wanted = list_form_values(form)
    changes = {key: value for key, value in wanted.items() if find_meaning(key, values) != find_meaning(key, wanted)}

    # The command is the one hidden setting tied to a choice here, since another guide cannot run with it.
    if "debug.guide_command" in values and wanted["debug.guide"] != values.get("debug.guide"):
        changes["debug.guide_command"] = None

    expected = {key: value for key, value in (values | changes).items() if value is not None}
    edited = edit_lines(text, changes)

    # Fall back to writing the values alone when the file's layout is one the line editing cannot follow.
    try:
        if flatten_table(tomllib.loads(edited)) == expected:
            return edited
    except tomllib.TOMLDecodeError:
        pass

    return write_tables(expected)


def capitalize_first(message: str) -> str:
    """
    Return a message with a capital first letter and the rest as it was.
    """
    return message[:1].upper() + message[1:]


def check_together(settings: Settings, relevant: list[str]) -> dict[str, str]:
    """
    Say what is wrong when two listed settings that are fine alone contradict each other.

    Args:
        settings (Settings): Defaults with the page's listed values in use.
        relevant (list[str]): Keys of the listed settings in use.

    Returns:
        dict[str, str]: The message by the key of a setting on the page, empty when the settings agree.
    """
    try:
        check_candidate_settings(settings, "")
    except SettingsError as error:
        key, _, message = str(error).removeprefix(": ").partition(" ")
    else:
        return {}

    # Without hidden images the pause is not on the page, yet the app still holds the webcam interval to it.
    if key not in relevant:
        return {"ui.capture_interval_seconds": f"Must be at most {settings.candidates.settle_seconds} here."}

    for setting in LISTED_SETTINGS:
        message = message.replace(setting.key, f'"{setting.title}"')
    return {key: capitalize_first(message)}


def check_listed(form: SettingsForm) -> dict[str, str]:
    """
    Say what is wrong with the listed settings in use, by key, in the words of the settings file's own checks.

    Args:
        form (SettingsForm): The page's choices.

    Returns:
        dict[str, str]: One message per setting that must be fixed.
    """
    errors: dict[str, str] = {}
    settings, defaults = Settings(), make_listed_defaults()
    relevant = list_relevant_settings(form)
    for key in relevant:
        value = form.listed[key]

        # Only a setting whose default is nothing, or a path left to its default, may be empty.
        if value is None or value == "":
            if value != defaults[key]:
                errors[key] = "Enter a value."
            continue

        table, _, name = key.rpartition(".")
        field_types = {item.name: item.type for item in fields(find_default(table))}
        try:
            value = convert_value(key, value, find_value_type(field_types[name]), Path(), key)
        except SettingsError as error:
            errors[key] = capitalize_first(str(error).removeprefix(f"{key}: {key} "))
            continue

        settings = override_settings(settings, {key: value})

    if errors:
        return errors

    # An engine with a fixed input size refuses a larger paper once drawing starts, so say it here.
    uses_engine = form.method == SuggestionMethod.IMAGE and form.kind == IMAGE_KIND
    engine = list_approaches(ExperimentalGenerator).get(form.engine)
    if uses_engine and engine is not None and engine.max_side_pixels is not None:
        for key in (CANVAS_WIDTH_KEY, CANVAS_HEIGHT_KEY):
            if form.listed[key] > engine.max_side_pixels:
                errors[key] = f"{engine.label} takes at most {engine.max_side_pixels} pixels."

    return errors | check_together(settings, relevant)


def check_form(form: SettingsForm) -> dict[str, str]:
    """
    Say what is wrong with the page's choices, by field name.

    Args:
        form (SettingsForm): The page's choices.

    Returns:
        dict[str, str]: One message per field that must be fixed, empty when the form can be saved.
    """
    errors: dict[str, str] = {}
    if form.method not in list(SuggestionMethod):
        errors["method"] = "Choose how suggestions are made."
    if form.method == SuggestionMethod.GUIDE and not form.guide_model.strip():
        errors["guide_model"] = "Choose a model."

    # A drawing can only open with a valid name and a prompt.
    if form.open_drawing and not is_experiment_name(form.experiment.strip()):
        errors["experiment"] = EXPERIMENT_NAME_RULE if form.experiment.strip() else "Give the drawing a name."
    if form.open_drawing and not form.initial_prompt.strip():
        errors["initial_prompt"] = "Say what will be drawn."

    # A full path cannot be mistaken for one relative to some other folder.
    is_kept = not form.temporary_runs and form.method != SuggestionMethod.GUIDE
    if is_kept and form.runs_dir.strip() and not Path(form.runs_dir.strip()).is_absolute():
        errors["runs_dir"] = "Write the full path of the folder, or leave it empty for the default."

    return errors | check_listed(form)


def check_text(text: str, folder: Path, name: str) -> None:
    """
    Refuse settings text that sketchloop start would refuse.
    """
    label = f"{name}{SUFFIX}"
    settings = parse_settings(text, folder, label)
    check_component_names(settings, label)
    check_candidate_settings(settings, label)


class SettingsFolder:
    """
    The settings files in one folder, which the settings page lists, creates, saves, and deletes.
    """

    def __init__(self, folder: Path) -> None:
        """
        Keep the folder, which must exist.
        """
        if not folder.is_dir():
            raise SettingsFileError(f"Settings folder {folder.as_posix()} not found. Run from the repository folder or pass --folder.")  # noqa: E501

        self.folder = folder

    def find_path(self, name: str) -> Path:
        """
        Return the path of a listed file, so a name from the page can never reach outside the folder.
        """
        path = next((path for path in self.folder.glob(f"*{SUFFIX}") if path.stem == name and path.is_file()), None)
        if path is None:
            raise SettingsFileError(f"{name}{SUFFIX} is no longer there.")

        return path

    def _read_path(self, path: Path) -> SettingsFile:
        """
        Read one file, keeping the reason when it cannot be used, so the page can still show and delete it.
        """
        payload = path.read_bytes()
        text, form, problem = payload.decode("utf-8", errors="replace"), None, None
        try:
            check_text(payload.decode("utf-8"), self.folder, path.stem)
            form = read_form(flatten_table(tomllib.loads(text)))
            if form.runs_dir:
                form = replace(form, runs_dir=os.path.abspath(self.folder / form.runs_dir))
        except (SettingsError, UnicodeDecodeError) as error:
            problem = str(error)

        version = hashlib.sha256(payload).hexdigest()
        return SettingsFile(name=path.stem, text=text, version=version, form=form, problem=problem)

    def list_files(self) -> list[SettingsFile]:
        """
        Read every settings file in the folder, the last modified first, and by name when the times are equal.
        """
        paths = [path for path in self.folder.glob(f"*{SUFFIX}") if path.is_file()]
        return [self._read_path(path) for path in sorted(paths, key=lambda path: (-path.stat().st_mtime_ns, path.stem.lower()))]

    def read_file(self, name: str) -> SettingsFile:
        """
        Read one settings file by its name without the suffix.
        """
        return self._read_path(self.find_path(name))

    def _read_unchanged(self, name: str, version: str) -> SettingsFile:
        """
        Read a file the page is about to change, refusing when it is no longer the version the page shows.
        """
        current = self.read_file(name)
        if current.version != version:
            raise SettingsFileError(f"{name}{SUFFIX} was changed outside this page. Undo your changes to see it as it is now.")

        return current

    def _shorten_path(self, path: str) -> str:
        """
        Write a full path inside the project relative to the settings folder, so a tracked file names no home folder.
        """
        is_inside = Path(path).is_absolute() and Path(os.path.abspath(path)).is_relative_to(os.path.abspath(self.folder.parent))
        return Path(os.path.relpath(path, self.folder)).as_posix() if is_inside else path

    def build_text(self, name: str, form: SettingsForm) -> str:
        """
        Return the text the file would hold with the page's choices, without writing it.
        """
        current = self.read_file(name)
        if current.form is None:
            raise SettingsFileError(f"{name}{SUFFIX} cannot be edited here. {current.problem}")

        # A folder the person left alone keeps its spelling, and a new one is written the way the file can be shared.
        written = read_form(flatten_table(tomllib.loads(current.text))).runs_dir
        runs_dir = written if form.runs_dir == current.form.runs_dir else self._shorten_path(form.runs_dir.strip())
        return apply_form(current.text, replace(form, runs_dir=runs_dir))

    def create(self, name: str, source: str | None) -> SettingsFile:
        """
        Create a settings file from the defaults or from another file's settings.

        Args:
            name (str): Name of the new file without the suffix, following the experiment naming rules.
            source (str | None): Name of the file to copy the settings from, or None for the defaults.

        Returns:
            SettingsFile: The new file.
        """
        if not is_experiment_name(name):
            raise SettingsFileError("Use 1 to 64 letters, digits, - or _, starting with a letter or digit.")

        # Compare names without case, since macOS and Windows treat them as one file.
        if name.lower() in {path.stem.lower() for path in self.folder.glob(f"*{SUFFIX}")}:
            raise SettingsFileError(f"{name}{SUFFIX} already exists.")

        # Copy the values alone, since the source's comments describe the source.
        if source is None:
            values = {key: value for key, value in list_form_values(SettingsForm()).items() if value is not None}
        else:
            copied = self.read_file(source)
            if copied.form is None:
                raise SettingsFileError(f"{source}{SUFFIX} cannot be copied. {copied.problem}")

            values = flatten_table(tomllib.loads(copied.text))

        text = f"{NEW_FILE_HEADER}\n{write_tables(values)}"
        check_text(text, self.folder, name)

        # Open in exclusive mode, so a file that appeared meanwhile is never replaced.
        path = self.folder / f"{name}{SUFFIX}"
        with path.open("xb") as file:
            file.write(text.encode("utf-8"))

        return self._read_path(path)

    def save(self, name: str, form: SettingsForm, version: str) -> SettingsFile:
        """
        Write the page's choices into a file.

        Args:
            name (str): The file's name without the suffix.
            form (SettingsForm): The page's choices.
            version (str): Version the page shows, so a change made elsewhere is never overwritten.

        Returns:
            SettingsFile: The saved file.
        """
        self._read_unchanged(name, version)
        if errors := check_form(form):
            raise SettingsFileError(f"Fix the marked fields first. {next(iter(errors.values()))}")

        # Check the result as sketchloop start will, before the file changes.
        text = self.build_text(name, form)
        check_text(text, self.folder, name)
        path = self.find_path(name)
        write_bytes_atomic(path, text.encode("utf-8"))
        return self._read_path(path)

    def delete(self, name: str, version: str) -> None:
        """
        Delete a file, refusing when it is no longer the version the page shows.
        """
        self._read_unchanged(name, version)
        self.find_path(name).unlink()


def is_writable(value: object) -> bool:
    """
    Tell whether a value from the page is nothing, a switch, a finite number, or text a file can hold.
    """
    if isinstance(value, str):
        return value == value.encode("utf-8", errors="ignore").decode("utf-8")

    return value is None or isinstance(value, bool | int) or isinstance(value, float) and math.isfinite(value)


def make_form(data: object) -> SettingsForm:
    """
    Build the page's choices from decoded JSON, refusing missing, unknown, or wrongly typed fields.

    Args:
        data (object): JSON object with one value per form field.

    Returns:
        SettingsForm: The choices.
    """
    defaults = asdict(SettingsForm())
    if not isinstance(data, dict) or data.keys() != defaults.keys():
        raise SettingsFileError("The page sent an incomplete form. Reload it.")

    area = data["focus_area"]
    if area is not None and (not isinstance(area, list) or find_focus_area_problem(area)):
        raise SettingsFileError("The focus area must be four fractions inside the picture.")

    # Every other field holds a switch or text, which must be writable to a file.
    for name in defaults.keys() - {"focus_area", "listed"}:
        if not isinstance(data[name], bool if isinstance(defaults[name], bool) else str) or not is_writable(data[name]):
            raise SettingsFileError(f"The page sent a wrong value for {name}. Reload it.")

    # The listed settings are checked as the file's own values later, so here they need only be single values.
    listed = data["listed"]
    is_complete = isinstance(listed, dict) and listed.keys() == defaults["listed"].keys()
    if not is_complete or not all(is_writable(value) for value in listed.values()):
        raise SettingsFileError("The page sent a wrong value. Reload it.")

    choices: dict[str, Any] = data | {"focus_area": tuple(float(number) for number in area) if area is not None else None}
    return SettingsForm(**choices)

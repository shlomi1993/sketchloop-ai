"""
Loading and validation of explicitly supplied TOML settings.
"""

import math
import tomllib

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, TypeVar, get_args, get_origin

from sketchloop.domain import CanvasOrientation, Rotation, SketchLoopError
from sketchloop.experiments import EXPERIMENT_NAME_RULE, StudyCondition, is_experiment_name
from sketchloop.experiments.drawings import CANVAS_GRID_PIXELS
from sketchloop.preprocessing import find_focus_area_problem

# The protocol of a dataclass exists only for type checkers.
if TYPE_CHECKING:
    from _typeshed import DataclassInstance

Record = TypeVar("Record", bound="DataclassInstance")  # A settings dataclass, replaced by a copy of the same type

# Smallest accepted value of each integer key that has one.
MINIMUMS: Final[dict[str, int]] = {
    "candidates.batch_size": 1,
    "candidates.change_threshold_pixels": 1,
    "candidates.lasso_wait_candidates": 1,
    "candidates.min_reveal_pixels": 1,
    "candidates.pool_size": 1,
    "capture.camera_index": 0,
    "debug.guide_max_suggestions": 1,
    "generator.hailo.steps": 1,
    "run.candidates": 1,
    "run.seed": 0,
}

# Paper canvas sides of guided sketching, which must fit the model's 8-pixel latent grid.
CANVAS_SIDE_KEYS: Final = ("drawing.canvas_width", "drawing.canvas_height")
CANVAS_SIDE_RANGE_PIXELS: Final = (256, 1024)

# Captures are saved less often than webcam frames arrive, which is every 0.5 s by default.
MIN_SAVE_INTERVAL_SECONDS: Final = 0.5

# Number keys that must be finite and greater than 0, and the largest candidate pool.
POSITIVE_KEYS: Final = (
    "ui.capture_interval_seconds",
    "candidates.settle_seconds",
    "candidates.proposal_pause_seconds",
    "debug.guide_idle_seconds",
    "debug.guide_min_turn_seconds",
)
MAX_POOL_SIZE: Final = 20

# Page source, orientation, and sidebar side choices, as the settings file and the start flags write them.
PAGE_SOURCES: Final = ("webcam", "file")
ORIENTATIONS: Final = tuple(CanvasOrientation)
SIDEBAR_SIDES: Final = ("left", "right")

# Accepted values of each key that takes one of a fixed set.
CHOICES: Final[dict[str, tuple[object, ...]]] = {
    "preprocessing.rotation": tuple(Rotation),
    "ui.rotation": tuple(Rotation),
    "ui.source": PAGE_SOURCES,
    "ui.orientation": ORIENTATIONS,
    "ui.sidebar_side": SIDEBAR_SIDES,
    "ui.condition": tuple(StudyCondition),
}


class SettingsError(SketchLoopError, ValueError):
    """
    A settings file or a combination of settings is invalid.
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusersSettings:
    """
    Options shared by the diffusers and t2i-adapter backends.
    """
    mode: str | None = None  # fast or quality, None for the device default
    precision: str | None = None  # float16 or float32, None for float16 on a GPU and float32 on CPU


@dataclass(frozen=True, slots=True, kw_only=True)
class HailoSettings:
    """
    Options of the experimental Hailo backend, which runs SD 1.5 on a Hailo-10H accelerator.
    """
    worker_python: Path = Path("data/hailo-venv/bin/python")  # Python 3.12 that has HailoRT's hailo_platform
    steps: int = 20  # Denoising steps of the full schedule, of which strength redoes the last share
    strength: float = 0.65  # Share of the steps redone from the sketch's noised latent, up to 1


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratorSettings:
    """
    The generation backend and its options.
    """
    backend: str = "fake"  # Registry name of the generation backend, or an experimental backend's key
    diffusers: DiffusersSettings = DiffusersSettings()  # Options shared by the diffusers and t2i-adapter backends
    hailo: HailoSettings = HailoSettings()  # Options of the experimental Hailo backend


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelsSettings:
    """
    Where every downloaded model lives, shared by the backends, candidate generators, and evaluators.
    """
    dir: Path = Path("models")  # Folder holding the downloaded model folders


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureSettings:
    """
    Settings for acquiring raw sketches.
    """
    source: str = "file"  # Registry name of the capture source
    camera_index: int = 0  # Webcam index for the camera source


@dataclass(frozen=True, slots=True, kw_only=True)
class PreprocessingSettings:
    """
    Preprocessor selection and input transformation defaults.
    """
    name: str = "strokes"  # Registry name of the preprocessor
    rotation: int = Rotation.DEG_000  # Clockwise degrees before preprocessing
    raw: bool = False  # Generate from the raw sketch and skip preprocessing


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluatorSettings:
    """
    The candidate scorer.
    """
    name: str = "none"  # Registry name of the evaluator


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSettings:
    """
    Where sessions are saved and where the blinded export writes.
    """
    runs_dir: Path = Path("runs")  # Folder for saved sessions
    export_dir: Path = Path("data/study-exports")  # Parent folder for new study exports


@dataclass(frozen=True, slots=True, kw_only=True)
class RunSettings:
    """
    Defaults for image-generation rounds.
    """
    candidates: int = 4  # Candidates per round
    seed: int | None = None  # Base seed, None for random


@dataclass(frozen=True, slots=True, kw_only=True)
class UiSettings:
    """
    Defaults for the browser interface.
    """
    capture_interval_seconds: float = 0.5  # Seconds between kept webcam frames
    source: str = "webcam"  # Sketch source the page starts with, webcam or file
    autostart_record: bool = True  # Start the webcam stream by itself when the webcam source is shown
    orientation: str = CanvasOrientation.LANDSCAPE  # Sketch orientation the page starts with, landscape or portrait
    rotation: int | None = None  # Clockwise degrees the page starts with, None for 180 on the webcam and 0 for a file
    experiment: str | None = None  # Experiment name the page starts with, None for an empty field
    condition: str | None = None  # Study condition the page starts with, ai or no_ai, None for no choice
    initial_prompt: str | None = None  # Initial prompt the page starts with, None for an empty field
    focus_area: tuple[float, float, float, float] | None = None  # Area x, y, width, height of the turned frame, None for all
    sidebar_side: str = "left"  # Side of the page the sidebar sits on, left or right


@dataclass(frozen=True, slots=True, kw_only=True)
class DebugSettings:
    """
    Options for developing the system, off in a study.
    """
    temporary_runs: bool = False  # Save runs in a temporary folder that is deleted when the server stops
    show_hidden_images: bool = False  # Show the open drawing's hidden candidate images below the experimenter controls
    show_sketching_light: bool = False  # Show a light under the help icon that turns green while sketching is detected
    show_outlines: bool = False  # Show suggestions as thin lines to draw over instead of pieces of the hidden images
    guide: str | None = None  # Key of the experimental guide in place of hidden candidates, None for hidden candidates
    guide_command: str | None = None  # Command that runs the guide's CLI, None for the guide's own default
    guide_model: str | None = None  # Model name or alias the guide's CLI accepts, None for the guide's own default
    guide_idle_seconds: float = 15.0  # Quiet seconds after which the guide sees an unchanged view again
    guide_min_turn_seconds: float = 2.0  # Fewest seconds between turns, except right after a page event
    guide_max_suggestions: int = 3  # Most suggestions the guide keeps on screen
    guide_grid: bool = True  # Draw a labeled pixel grid on the frames the guide sees


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateSettings:
    """
    The hidden-candidate generator and the rules of its pool and reveals.
    """
    generator: str = "fake"  # Registry name of the hidden-candidate generator
    pool_size: int = 10  # Most candidates kept, from 1 to 20
    batch_size: int = 2  # Candidates queued by each batch trigger, from 1 to pool_size
    change_threshold_pixels: int = 400  # New stroke pixels since the last batch's source that start a new batch
    settle_seconds: float = 1.75  # Quiet time that counts as settled, at least ui.capture_interval_seconds
    prompt_settle_seconds: float = 1.5  # Time after the last Guidance edit before it is used, at least 0
    lasso_wait_candidates: int = 2  # Candidates made for a waiting lasso before it gives up
    reset_change_share: float = 0.5  # Share of the strokes changed between two pauses that replaces every candidate, up to 1
    propose_areas: bool = False  # Circle and reveal the likeliest next part each time drawing pauses, without a lasso
    proposal_pause_seconds: float = 4.0  # Time without stroke changes before propose_areas circles the next part
    min_reveal_pixels: int = 25  # Fewest new-line pixels inside a lasso that are shown, at least 1
    require_attachment: bool = False  # Show only new lines that connect to the sketch, or any lines inside the lasso


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawingSettings:
    """
    The paper canvas and capture interval of guided sketching.
    """
    canvas_width: int = 512  # Paper frame width in pixels, a multiple of 8
    canvas_height: int = 360  # Paper frame height in pixels, so 512x360 is A4 or Letter in landscape on the latent grid
    save_interval_seconds: float = 1.0  # Seconds between saved captures while a drawing is open


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """
    Every component choice and default, from built-in values, a settings file, and command-line flags.
    """
    generator: GeneratorSettings = GeneratorSettings()  # Generation backend and its options
    models: ModelsSettings = ModelsSettings()  # Folder holding every downloaded model
    capture: CaptureSettings = CaptureSettings()  # Image source
    preprocessing: PreprocessingSettings = PreprocessingSettings()  # Preprocessor and run defaults
    evaluator: EvaluatorSettings = EvaluatorSettings()  # Candidate scorer
    storage: StorageSettings = StorageSettings()  # Folders for saved sessions and study exports
    run: RunSettings = RunSettings()  # Defaults for image-generation rounds
    ui: UiSettings = UiSettings()  # Defaults for the browser interface
    drawing: DrawingSettings = DrawingSettings()  # Paper canvas and capture interval of guided sketching
    candidates: CandidateSettings = CandidateSettings()  # Hidden-candidate generator and its pool
    debug: DebugSettings = DebugSettings()  # Development options, off in a study


def join_choices(choices: Sequence[object]) -> str:
    """
    Join choices for a message, such as "fake or diffusers" or "a, b, or c".
    """
    words = [str(choice) for choice in choices]
    return " or ".join(words) if len(words) < 3 else f"{', '.join(words[:-1])}, or {words[-1]}"


def format_toml_value(value: object) -> str:
    """
    Show a value as it would appear in TOML, quoting text and writing booleans in lower case.
    """
    if isinstance(value, bool):
        return str(value).lower()

    return f'"{value}"' if isinstance(value, str) else str(value)


def find_settings_file(explicit: Path | None) -> Path | None:
    """
    Validate an explicitly supplied settings path, or use built-in defaults.

    Args:
        explicit (Path | None): Settings file path, or None for built-in defaults.

    Returns:
        Path | None: The settings file to read, or None for the built-in defaults.
    """
    # A file named explicitly must exist, since silently using defaults would hide a typo.
    if explicit is not None:
        if not explicit.is_file():
            raise SettingsError(f"Settings file {explicit.as_posix()} not found. Check the --config path.")

        return explicit

    return None


def describe_type(value_type: type) -> str:
    """
    Name the kind of value a field type takes, for a wrong-type message.
    """
    names = {bool: "true or false", int: "an integer", float: "a number", Path: "non-empty text", str: "text"}
    return names[value_type]


def find_value_type(field_type: Any) -> type:
    """
    Return the type a field holds, ignoring None in an optional field such as int | None.
    """
    return next(value_type for value_type in (get_args(field_type) or (field_type,)) if value_type is not type(None))


def check_range(key: str, value: Any, label: str) -> None:
    """
    Check a value against the limits of its key, for the keys that have them.

    Args:
        key (str): Dotted key, such as run.candidates.
        value (Any): Value read from the file, already of the right type.
        label (str): Settings file name used in messages.
    """
    if key in MINIMUMS and value < MINIMUMS[key]:
        raise SettingsError(f"{label}: {key} must be at least {MINIMUMS[key]}, got {value}.")

    if key in CHOICES and value not in CHOICES[key]:
        raise SettingsError(f"{label}: {key} must be one of {join_choices(CHOICES[key])}, got {format_toml_value(value)}.")

    if key == "ui.experiment" and not is_experiment_name(value):
        raise SettingsError(f"{label}: {key} is not a valid name. {EXPERIMENT_NAME_RULE}")

    if key == "ui.initial_prompt" and not value.strip():
        raise SettingsError(f"{label}: {key} must not be blank. Leave it out for an empty field.")

    if key in POSITIVE_KEYS and not (value > 0 and math.isfinite(value)):
        raise SettingsError(f"{label}: {key} must be greater than 0, got {value}.")

    if key == "candidates.pool_size" and value > MAX_POOL_SIZE:
        raise SettingsError(f"{label}: {key} must be at most {MAX_POOL_SIZE}, got {value}.")

    if key in ("candidates.reset_change_share", "generator.hailo.strength") and not 0 < value <= 1:
        raise SettingsError(f"{label}: {key} must be above 0 and at most 1, got {value}.")

    if key == "candidates.prompt_settle_seconds" and not (value >= 0 and math.isfinite(value)):
        raise SettingsError(f"{label}: {key} must be at least 0, got {value}.")

    smallest, largest = CANVAS_SIDE_RANGE_PIXELS
    grid = CANVAS_GRID_PIXELS
    if key in CANVAS_SIDE_KEYS and not (smallest <= value <= largest and value % grid == 0):
        raise SettingsError(f"{label}: {key} must be a multiple of {grid} from {smallest} to {largest}, got {value}.")

    if key == "drawing.save_interval_seconds" and not (value > MIN_SAVE_INTERVAL_SECONDS and math.isfinite(value)):
        raise SettingsError(f"{label}: {key} must be greater than {MIN_SAVE_INTERVAL_SECONDS}, got {value}.")


def check_candidate_settings(settings: Settings, label: str) -> None:
    """
    Refuse a batch larger than the pool, or a settle time shorter than one frame interval.

    Args:
        settings (Settings): Settings to check.
        label (str): Settings file name used in messages.

    Returns:
        None: No return value.
    """
    # A batch fits in the pool, and settling needs at least two kept frames, so it lasts at least one frame interval.
    candidates, interval = settings.candidates, settings.ui.capture_interval_seconds
    if candidates.batch_size > candidates.pool_size:
        raise SettingsError(f"{label}: candidates.batch_size must be at most candidates.pool_size ({candidates.pool_size}), got {candidates.batch_size}.")  # noqa: E501

    if candidates.settle_seconds < interval:
        raise SettingsError(f"{label}: candidates.settle_seconds must be at least ui.capture_interval_seconds ({interval}), got {candidates.settle_seconds}.")  # noqa: E501


def convert_value(key: str, value: Any, value_type: type, folder: Path, label: str) -> object:
    """
    Check one value's type and range, and convert it to the field's type.

    Args:
        key (str): Dotted key, such as run.candidates.
        value (Any): Value read from the file.
        value_type (type): Type the field holds.
        folder (Path): Folder of the settings file, which relative paths are resolved against.
        label (str): Settings file name used in messages.

    Returns:
        object: The value as the field holds it.
    """
    # A focus area is a list of four fractions of the turned frame, held as a tuple.
    if get_origin(value_type) is tuple:
        problem = find_focus_area_problem(value) if isinstance(value, list) else "must be a list of four numbers"
        if problem is not None:
            raise SettingsError(f"{label}: {key} {problem}, got {format_toml_value(value)}.")

        return tuple(float(number) for number in value)

    # Refuse the wrong kind of value, since TOML booleans are not integers and paths must not be empty.
    is_integer = isinstance(value, int) and not isinstance(value, bool)
    type_matches = {
        bool: isinstance(value, bool),
        int: is_integer,
        float: is_integer or isinstance(value, float),
        Path: isinstance(value, str) and bool(value.strip()),
        str: isinstance(value, str),
    }
    if not type_matches[value_type]:
        raise SettingsError(f"{label}: {key} must be {describe_type(value_type)}, got {format_toml_value(value)}.")

    check_range(key, value, label)

    # Resolve a relative folder against the file's folder, so the file works from any working folder.
    if value_type is Path:
        return folder / str(value)

    return float(value) if value_type is float else value


def build_record(record_type: type[Record], table: object, prefix: str, folder: Path, label: str) -> Record:
    """
    Build a settings record from a TOML table, checking every key against the record's fields.

    Args:
        record_type (type[Record]): Settings dataclass to build.
        table (object): Parsed TOML value, which must be a table.
        prefix (str): Dotted name of the table, such as generator.
        folder (Path): Folder of the settings file.
        label (str): Settings file name used in messages.

    Returns:
        Record: The record, with defaults for every key the table leaves out.
    """
    if not isinstance(table, dict):
        raise SettingsError(f"{label}: {prefix} must be a table such as [{prefix}], got {format_toml_value(table)}.")

    field_types = {field.name: field.type for field in fields(record_type)}
    values: dict[str, object] = {}
    for name, value in table.items():
        key = f"{prefix}.{name}" if prefix else name

        # Refuse a misspelled section or key, listing the ones this table accepts.
        if name not in field_types and not prefix:
            raise SettingsError(f"{label}: unknown section [{name}]. Use {join_choices(list(field_types))}.")

        if name not in field_types:
            raise SettingsError(f"{label}: unknown key {key}. Keys in [{prefix}]: {', '.join(field_types)}.")

        # Build a nested table, such as [generator.diffusers], as its own record.
        value_type = find_value_type(field_types[name])
        if is_dataclass(value_type):
            values[name] = build_record(value_type, value, key, folder, label)
        else:
            values[name] = convert_value(key, value, value_type, folder, label)

    return record_type(**values)


def parse_settings(text: str, folder: Path, label: str) -> Settings:
    """
    Read settings file text over the built-in defaults, resolving relative folders against the file's folder.

    Args:
        text (str): TOML text.
        folder (Path): Folder of the settings file.
        label (str): Settings file name used in messages.

    Returns:
        Settings: The settings.
    """
    # Name the TOML error, which includes the line and column.
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(f"{label} is not valid TOML: {error}. Fix the file and retry.") from error

    return build_record(Settings, document, "", folder, label)


def load_settings(path: Path | None) -> Settings:
    """
    Read a settings file over the built-in defaults, resolving relative folders against the file's folder.

    Args:
        path (Path | None): Settings file, or None for the built-in defaults.

    Returns:
        Settings: The settings.
    """
    if path is None:
        return Settings()

    label = path.as_posix()

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise SettingsError(f"Cannot read settings file {label}: {error.strerror}. Check the file and retry.") from error
    except UnicodeDecodeError as error:
        raise SettingsError(f"{label} is not valid TOML: {error}. Fix the file and retry.") from error

    return parse_settings(text, path.parent, label)


def replace_field(record: Record, parts: Sequence[str], value: object) -> Record:
    """
    Return a copy of a settings record with the value at the dotted path replaced.
    """
    if len(parts) == 1:
        return replace(record, **{parts[0]: value})

    return replace(record, **{parts[0]: replace_field(getattr(record, parts[0]), parts[1:], value)})


def override_settings(settings: Settings, overrides: Mapping[str, object]) -> Settings:
    """
    Return new settings with values replaced by dotted key, such as "run.candidates".

    Args:
        settings (Settings): Settings to start from.
        overrides (Mapping[str, object]): New value by dotted key.

    Returns:
        Settings: The updated settings.
    """
    for key, value in overrides.items():
        settings = replace_field(settings, key.split("."), value)

    return settings

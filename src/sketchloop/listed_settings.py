"""
The settings most files never change, as a table the settings page shows them from.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from sketchloop.backends.diffusers import DiffusersSketchGenerator, TorchPrecision
from sketchloop.backends.t2i_adapter import T2IAdapterSketchGenerator
from sketchloop.components import ExperimentalGenerator
from sketchloop.domain import Rotation
from sketchloop.experiments.approaches import list_approaches
from sketchloop.settings import Settings


class SuggestionMethod(StrEnum):
    """
    How the page makes suggestions: hidden images, an AI guide, or test shapes.
    """
    IMAGE = "image"
    GUIDE = "guide"
    FAKE = "fake"


ALL_METHODS: Final = tuple(SuggestionMethod)  # Every way the page offers to make suggestions
POOL_METHODS: Final = (SuggestionMethod.IMAGE, SuggestionMethod.FAKE)  # The ways that keep a pool of hidden candidates
IMAGE_METHODS: Final = (SuggestionMethod.IMAGE,)  # Hidden images from a real model only
GUIDE_METHODS: Final = (SuggestionMethod.GUIDE,)  # An online AI guide only
DIFFUSERS_BACKENDS: Final = (DiffusersSketchGenerator.BACKEND_NAME, T2IAdapterSketchGenerator.BACKEND_NAME)

CANVAS_WIDTH_KEY: Final = "drawing.canvas_width"
CANVAS_HEIGHT_KEY: Final = "drawing.canvas_height"

# Common papers by name, with the canvas of their proportions in landscape on the 8-pixel grid the image models need. The
# page shows any other canvas as Custom.
PAPER_SIZES: Final = (
    ("A3 / A4 / A5", 512, 360),
    ("Letter, 8.5 × 11 in", 512, 392),
    ("Legal, 8.5 × 14 in", 512, 312),
    ("Tabloid, 11 × 17 in", 512, 328),
    ("Square", 512, 512),
)

# What each number precision means, which its name does not say.
PRECISION_WORDS: Final = {
    TorchPrecision.FLOAT16: "Smaller numbers, so a little faster. Needs a GPU.",
    TorchPrecision.FLOAT32: "Larger numbers, so a little slower. Works everywhere, and images look almost the same.",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedSetting:
    """
    One setting most files never change.
    """
    key: str  # Dotted settings key
    group: str  # Title of the page's section it appears in
    title: str  # Name people read
    note: str  # What it does, with its limits
    unit: str = ""  # Unit shown after the value
    step: float = 1  # Smallest change the input's arrows make, for a number
    methods: tuple[str, ...] = ALL_METHODS  # Ways of making suggestions that use it
    choices: tuple[tuple[object, str, str], ...] | None = None  # Each value with its name and any explanation


LISTED_SETTINGS: Final = (
    ListedSetting(key=CANVAS_WIDTH_KEY, group="Sketch", title="Width", note="", unit="pixels", step=8),
    ListedSetting(key=CANVAS_HEIGHT_KEY, group="Sketch", title="Height", note="", unit="pixels", step=8),
    ListedSetting(key="ui.rotation", group="Camera", title="Turn the picture",
                    note="Clockwise.",
                    choices=((None, "Automatic", "180° for the webcam, and 0° for a file."),
                             *((int(angle), f"{int(angle)}°", "") for angle in Rotation))),
    ListedSetting(key="ui.sidebar_side", group="Page", title="Sidebar side", note="Where the controls sit beside the sketch.",
                    choices=(("left", "Left", ""), ("right", "Right", ""))),
    ListedSetting(key="ui.autostart_record", group="Camera", title="Start the webcam by itself",
                    note="Off means pressing Record on the page."),
    ListedSetting(key="ui.capture_interval_seconds", group="Camera", title="Look at the webcam every",
                    note="A shorter time follows the drawing more closely and works the computer harder.", unit="seconds",
                    step=0.1),
    ListedSetting(key="drawing.save_interval_seconds", group="Camera", title="Save the drawing every",
                    note="More than 0.5 seconds.", unit="seconds", step=0.5),
    ListedSetting(key="candidates.pool_size", group="Suggestions", title="Suggestions kept ready", note="From 1 to 20.",
                    methods=POOL_METHODS),
    ListedSetting(key="candidates.batch_size", group="Suggestions", title="Suggestions made at a time",
                    note="At the start, after a Guidance edit, and after enough new strokes. No more than are kept ready.",
                    methods=POOL_METHODS),
    ListedSetting(key="candidates.change_threshold_pixels", group="Suggestions", title="New strokes that bring new ones",
                    note="Drawn since the last time they were made.", unit="pixels", step=50, methods=POOL_METHODS),
    ListedSetting(key="candidates.settle_seconds", group="Suggestions", title="Pause that ends a stroke",
                    note="At least the time between looks at the webcam.", unit="seconds", step=0.25, methods=POOL_METHODS),
    ListedSetting(key="candidates.prompt_settle_seconds", group="Suggestions", title="Wait after a Guidance edit",
                    note="The edit is used once typing stops for this long.", unit="seconds", step=0.25, methods=POOL_METHODS),
    ListedSetting(key="candidates.reset_change_share", group="Suggestions", title="Change that starts over",
                    note="Share of the strokes that changed between two pauses, up to 1.", step=0.05, methods=POOL_METHODS),
    ListedSetting(key="candidates.proposal_pause_seconds", group="Suggestions", title="Pause before circling a part",
                    note="Without new strokes, when circling the next part is on.", unit="seconds", step=0.5,
                    methods=POOL_METHODS),
    ListedSetting(key="candidates.lasso_wait_candidates", group="Suggestions", title="Tries for an empty lasso",
                    note="Suggestions made for a lasso with nothing to show before it gives up.", methods=POOL_METHODS),
    ListedSetting(key="candidates.min_reveal_pixels", group="Suggestions", title="Smallest piece shown",
                    note="New lines inside the lasso.", unit="pixels", step=5, methods=POOL_METHODS),
    ListedSetting(key="candidates.require_attachment", group="Suggestions", title="Only lines joined to the sketch",
                    note="Off shows any new lines inside the lasso.", methods=POOL_METHODS),
    ListedSetting(key="debug.guide_max_suggestions", group="Guide pace", title="Suggestions on screen",
                    note="The most at once.", methods=GUIDE_METHODS),
    ListedSetting(key="debug.guide_idle_seconds", group="Guide pace", title="Look again after",
                    note="When nothing on the paper changed.", unit="seconds", methods=GUIDE_METHODS),
    ListedSetting(key="debug.guide_min_turn_seconds", group="Guide pace", title="Time between looks",
                    note="The least, except right after a press on the page.", unit="seconds", step=0.5, methods=GUIDE_METHODS),
    ListedSetting(key="debug.guide_grid", group="Guide pace", title="Pixel grid for the guide",
                    note="Helps it place strokes. The person never sees it.", methods=GUIDE_METHODS),
    ListedSetting(key="generator.diffusers.precision", group="Hidden images", title="Number precision", note="",
                    methods=IMAGE_METHODS,
                    choices=((None, "Automatic", "float16 on a GPU, float32 on a CPU."),
                             *((str(precision), str(precision), words) for precision, words in PRECISION_WORDS.items()))),
    ListedSetting(key="generator.hailo.steps", group="Hidden images", title="Steps", note="More steps take longer.",
                    methods=IMAGE_METHODS),
    ListedSetting(key="generator.hailo.strength", group="Hidden images", title="Change from the sketch", step=0.05,
                    note="In our trial 0.5 repeated the sketch and 0.8 moved the object. Up to 1.", methods=IMAGE_METHODS),
    ListedSetting(key="generator.hailo.worker_python", group="Hidden images", title="Python of the Hailo software",
                    note="A relative path starts from the settings folder.", methods=IMAGE_METHODS),
)


def find_default(key: str) -> object:
    """
    Return the built-in value of a setting by its dotted key.
    """
    value: object = Settings()
    for part in key.split("."):
        value = getattr(value, part)

    return value


def list_engines(key: str) -> tuple[str, ...] | None:
    """
    Return the image engines that use a listed setting, or None for one that does not depend on the engine.
    """
    table = key.rpartition(".")[0]
    if table == "generator.diffusers":
        return DIFFUSERS_BACKENDS

    # An experimental engine names the table of its own options.
    if table.startswith("generator."):
        engines = list_approaches(ExperimentalGenerator).items()
        return tuple(name for name, engine in engines if engine.settings_table == table)

    return None

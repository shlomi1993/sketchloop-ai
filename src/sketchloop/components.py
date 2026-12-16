"""
Factories that build the capture, preprocessing, evaluation, storage, and suggestion components the settings name.
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, TypeAlias

from sketchloop.backends.diffusers import DiffusersSketchGenerator, GenerationMode, ModelSource, TorchPrecision
from sketchloop.backends.fake import FakeGenerator
from sketchloop.backends.t2i_adapter import T2IAdapterSketchGenerator
from sketchloop.candidate_generators.fake import FakeCandidateGenerator
from sketchloop.candidate_generators.sketch_to_image import SketchToImageCandidateGenerator
from sketchloop.candidate_generators.sketch_to_lines import SketchToLinesCandidateGenerator
from sketchloop.candidate_pool import PoolPolicy
from sketchloop.candidates import CandidateGenerator
from sketchloop.capture import CameraCapture, CaptureSource, FileCapture
from sketchloop.evaluation import Evaluator, NoOpEvaluator
from sketchloop.evaluators.clip import CLIP_B32_MODEL, CLIP_L14_MODEL, ClipEvaluator
from sketchloop.experiments import ExperimentStore, FolderStore
from sketchloop.experiments.approaches import Approach, list_approaches
from sketchloop.generation import Generator
from sketchloop.guide import Guide
from sketchloop.preprocessing import MinimalPreprocessor, Preprocessor, StrokePreprocessor
from sketchloop.reveal import RevealParams
from sketchloop.settings import (CandidateSettings, CaptureSettings, PreprocessingSettings, Settings, SettingsError,
                                 StorageSettings, join_choices)
from sketchloop.suggestion import FlorenceSuggester, PromptSuggester, TemplateSuggester


FAKE_BACKEND: Final = "fake"
NO_RUN_SKETCH_MESSAGE: Final = 'give a sketch file or --camera, or set capture.source = "camera" in the settings file'

GeneratorFactory: TypeAlias = Callable[[Settings], Generator]
CaptureFactory: TypeAlias = Callable[[CaptureSettings, Path | None], CaptureSource]
PreprocessorFactory: TypeAlias = Callable[[PreprocessingSettings], Preprocessor]
EvaluatorFactory: TypeAlias = Callable[[Settings], Evaluator]
StoreFactory: TypeAlias = Callable[[StorageSettings], ExperimentStore]
PromptSuggesterFactory: TypeAlias = Callable[[Settings], PromptSuggester]
CandidateGeneratorFactory: TypeAlias = Callable[[Settings], CandidateGenerator]


class ExperimentalGenerator(Generator, Approach):
    """
    Base class of an experimental generation backend, which [generator] backend chooses by its key.
    """

    @classmethod
    @abstractmethod
    def from_settings(cls, settings: Settings) -> "ExperimentalGenerator":
        """
        Create the backend from the settings, without loading any model.
        """
        ...


def make_diffusers_generator(settings: Settings, generator_class: type[DiffusersSketchGenerator]) -> Generator:
    """
    Create an SD 1.5 backend of the given class with the configured mode, precision, and models folder.

    Args:
        settings (Settings): Settings whose generator.diffusers options and models folder apply.
        generator_class (type[DiffusersSketchGenerator]): Backend class to create, such as the ControlNet or adapter one.

    Returns:
        Generator: The backend, with no model loaded yet.
    """
    options = settings.generator.diffusers
    return generator_class(settings.models.dir, mode=GenerationMode(options.mode) if options.mode else None,
                           precision=TorchPrecision(options.precision) if options.precision else None)


def make_sketch_to_image_generator(settings: Settings) -> CandidateGenerator:
    """
    Create the sketch-to-image candidate generator with its own instance of the configured image backend.
    """
    # Its own instance of the configured image backend, which loads its model only at the first hidden image.
    return SketchToImageCandidateGenerator(make_generator(settings))


def make_sketch_to_lines_generator(settings: Settings) -> CandidateGenerator:
    """
    Create the sketch-to-lines candidate generator, warmed up at the configured canvas in both orientations.

    Args:
        settings (Settings): Settings with the models folder and canvas size.

    Returns:
        CandidateGenerator: The generator, with no model loaded yet.
    """
    # Warm up at the configured canvas in both orientations, since the page can swap them.
    width, height = settings.drawing.canvas_width, settings.drawing.canvas_height
    sizes = tuple(dict.fromkeys(((width, height), (height, width))))
    return SketchToLinesCandidateGenerator(settings.models.dir, warm_up_sizes=sizes)


def make_file_capture(settings: CaptureSettings, sketch_file: Path | None) -> CaptureSource:
    """
    Create a source that reads the sketch file given on the command line.

    Args:
        settings (CaptureSettings): Capture settings, unused by the file source.
        sketch_file (Path | None): Sketch file from the command line, or None when none was given.

    Returns:
        CaptureSource: The file source.
    """
    if sketch_file is None:
        raise SettingsError(NO_RUN_SKETCH_MESSAGE)

    return FileCapture(sketch_file)


# Components by the name a settings file uses. Tests and library callers may add entries, and nothing is discovered.
GENERATORS: Final[dict[str, GeneratorFactory]] = {
    FAKE_BACKEND: lambda settings: FakeGenerator(),
    DiffusersSketchGenerator.BACKEND_NAME: lambda settings: make_diffusers_generator(settings, DiffusersSketchGenerator),
    T2IAdapterSketchGenerator.BACKEND_NAME: lambda settings: make_diffusers_generator(settings, T2IAdapterSketchGenerator),
}
CAPTURE_SOURCES: Final[dict[str, CaptureFactory]] = {
    "file": make_file_capture,
    "camera": lambda settings, sketch_file: CameraCapture(settings.camera_index),
}
PREPROCESSORS: Final[dict[str, PreprocessorFactory]] = {
    "strokes": lambda settings: StrokePreprocessor(),
    "minimal": lambda settings: MinimalPreprocessor(),
}
EVALUATORS: Final[dict[str, EvaluatorFactory]] = {
    "none": lambda settings: NoOpEvaluator(),
    "clip-b32": lambda settings: ClipEvaluator(CLIP_B32_MODEL, settings.models.dir),
    "clip-l14": lambda settings: ClipEvaluator(CLIP_L14_MODEL, settings.models.dir),
}
STORES: Final[dict[str, StoreFactory]] = {
    "folder": lambda settings: FolderStore(settings.runs_dir)
}
PROMPT_SUGGESTERS: Final[dict[str, PromptSuggesterFactory]] = {
    "templates": lambda settings: TemplateSuggester(),
    "florence": lambda settings: FlorenceSuggester(settings.models.dir),
}
CANDIDATE_GENERATORS: Final[dict[str, CandidateGeneratorFactory]] = {
    "fake": lambda settings: FakeCandidateGenerator(),
    "sketch-to-lines": make_sketch_to_lines_generator,
    "sketch-to-image": make_sketch_to_image_generator,
}


# Weights by evaluator name, which scripts/download_models.py fetches only for the evaluators asked for.
EVALUATOR_MODELS: Final[dict[str, ModelSource]] = {
    "clip-b32": CLIP_B32_MODEL,
    "clip-l14": CLIP_L14_MODEL,
}

# Backend names by the adapter name a round recorded, so rerun can recreate the backend.
RERUNNABLE_BACKENDS: Final[dict[str, str]] = {
    FakeGenerator.ADAPTER_NAME: FAKE_BACKEND,
    DiffusersSketchGenerator.ADAPTER_NAME: DiffusersSketchGenerator.BACKEND_NAME,
    T2IAdapterSketchGenerator.ADAPTER_NAME: T2IAdapterSketchGenerator.BACKEND_NAME,
}


def find_recorded_evaluator(evaluator: str | None, score_details: Mapping[str, str]) -> str | None:
    """
    Find the registry name of the evaluator a round recorded, so rerun can score with the same one.

    Args:
        evaluator (str | None): Evaluator class name the round recorded.
        score_details (Mapping[str, str]): What the round recorded about its scores, such as the CLIP model.

    Returns:
        str | None: The evaluator's registry name, or None when the record does not name a known one.
    """
    if evaluator == NoOpEvaluator.__name__:
        return "none"

    # Tell the CLIP models apart by the repository the round recorded, since they share one class.
    if evaluator == ClipEvaluator.__name__:
        return next((name for name, model in EVALUATOR_MODELS.items() if model.repo_id == score_details.get("model")), None)

    return None


def make_generator(settings: Settings) -> Generator:
    """
    Create the configured generation backend, which reads the models folder from the settings, without loading any model.
    """
    # A backend that is not registered by name here is an experiment, which registered itself by its key.
    backend = settings.generator.backend
    if backend not in GENERATORS:
        return list_approaches(ExperimentalGenerator)[backend].from_settings(settings)

    return GENERATORS[backend](settings)


def make_capture_source(settings: CaptureSettings, sketch_file: Path | None) -> CaptureSource:
    """
    Create the configured capture source.

    Args:
        settings (CaptureSettings): Capture settings naming the source.
        sketch_file (Path | None): Sketch file from the command line, or None.

    Returns:
        CaptureSource: The capture source.
    """
    return CAPTURE_SOURCES[settings.source](settings, sketch_file)


def make_preprocessor(settings: PreprocessingSettings) -> Preprocessor:
    """
    Create the configured preprocessor.
    """
    return PREPROCESSORS[settings.name](settings)


def make_evaluator(settings: Settings) -> Evaluator:
    """
    Create the configured evaluator, which reads the models folder from the settings, without loading any model.
    """
    return EVALUATORS[settings.evaluator.name](settings)


def make_store(settings: StorageSettings) -> ExperimentStore:
    """
    Create the configured experiment store.
    """
    return STORES[settings.store](settings)


def make_prompt_suggester(settings: Settings) -> PromptSuggester:
    """
    Create the configured prompt suggester, which reads the models folder from the settings, without loading any model.
    """
    return PROMPT_SUGGESTERS[settings.prompt_suggester.name](settings)


def make_candidate_generator(settings: Settings) -> CandidateGenerator:
    """
    Create the configured hidden-candidate generator without loading any model.
    """
    # The factory receives every setting, so a model generator finds the models folder and its own sub-table.
    return CANDIDATE_GENERATORS[settings.candidates.generator](settings)


def make_pool_policy(settings: CandidateSettings) -> PoolPolicy:
    """
    Create the candidate pool policy from the candidate settings.
    """
    return PoolPolicy(pool_size=settings.pool_size, batch_size=settings.batch_size,
                      change_threshold_pixels=settings.change_threshold_pixels, settle_seconds=settings.settle_seconds,
                      prompt_settle_seconds=settings.prompt_settle_seconds, lasso_wait_candidates=settings.lasso_wait_candidates,
                      reset_change_share=settings.reset_change_share)


def make_reveal_params(settings: CandidateSettings) -> RevealParams:
    """
    Create the reveal settings, dropping the attachment rule when the settings do not require it.
    """
    # Without the attachment rule, any new lines inside the lasso count, scored by their pixels alone.
    attached_share = RevealParams().min_attached_share if settings.require_attachment else 0.0
    return RevealParams(max_alignment_cost_pixels=settings.max_alignment_cost_pixels,
                        min_reveal_pixels=settings.min_reveal_pixels, min_attached_share=attached_share)


def check_component_names(settings: Settings, label: str) -> None:
    """
    Refuse a backend, mode, precision, or component name that no registry knows, naming the first bad key.

    Args:
        settings (Settings): Settings to check.
        label (str): Settings file name used in messages.
    """
    choices_by_key: dict[str, tuple[str | None, Mapping[str, object] | list[str]]] = {
        "generator.backend": (settings.generator.backend, [*GENERATORS, *list_approaches(ExperimentalGenerator)]),
        "generator.diffusers.mode": (settings.generator.diffusers.mode, list(GenerationMode)),
        "generator.diffusers.precision": (settings.generator.diffusers.precision, list(TorchPrecision)),
        "capture.source": (settings.capture.source, CAPTURE_SOURCES),
        "preprocessing.name": (settings.preprocessing.name, PREPROCESSORS),
        "evaluator.name": (settings.evaluator.name, EVALUATORS),
        "storage.store": (settings.storage.store, STORES),
        "prompt_suggester.name": (settings.prompt_suggester.name, PROMPT_SUGGESTERS),
        "candidates.generator": (settings.candidates.generator, CANDIDATE_GENERATORS),
        "debug.guide": (settings.debug.guide, list_approaches(Guide)),
    }

    # An unset mode or precision means the device default, so only a set one is checked.
    for key, (value, choices) in choices_by_key.items():
        if value is not None and value not in choices:
            raise SettingsError(f'{label}: {key} must be one of {join_choices(list(choices))}, got "{value}".')

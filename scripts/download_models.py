"""
Download the pinned model weights into the models folder the settings name, converting pickled weights to safetensors.
"""

import argparse

from pathlib import Path

from sketchloop.backends.diffusers import MODEL_SOURCES, ModelSource, first_line
from sketchloop.backends.t2i_adapter import T2I_ADAPTER_MODEL
from sketchloop.components import EVALUATOR_MODELS
from sketchloop.hands import PALM_MODEL
from sketchloop.settings import Settings, SettingsError, find_settings_file, load_settings
from sketchloop.suggestion import FLORENCE_MODEL


BYTES_PER_GIGABYTE = 1e9

# Hub repositories by model name.
HUB_MODELS = {
    "sd15": MODEL_SOURCES,
    "t2i-adapter": (T2I_ADAPTER_MODEL,),
    "florence": (FLORENCE_MODEL,),
    "palm": (PALM_MODEL,),
    **{name: (model,) for name, model in EVALUATOR_MODELS.items()},
}
MODEL_NAMES = tuple(HUB_MODELS)

# Converted names that differ from the pickled file's, since transformers loads model.safetensors.
CONVERTED_NAMES = {"pytorch_model.bin": "model.safetensors"}


def folder_bytes(folder: Path) -> int:
    """
    Sum the sizes of a model folder's files, ignoring the download cache.
    """
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and ".cache" not in path.parts)


def convert_pickled_weights(folder: Path) -> None:
    """
    Convert each pickled .bin weights file in a model folder to safetensors once, so the backends load only safetensors.

    Args:
        folder (Path): Downloaded model folder.
    """
    # Import torch only here, since --help and the other models do not need it.
    import torch

    from safetensors.torch import save_file

    # Skip a file already converted, and write through a temporary name so an interrupted run leaves no partial file.
    for pickled in folder.glob("*.bin"):
        converted = folder / CONVERTED_NAMES.get(pickled.name, pickled.with_suffix(".safetensors").name)
        if converted.exists():
            continue

        print(f"Converting {pickled.name} to {converted.name}.", flush=True)
        state_dict = torch.load(pickled, map_location="cpu", weights_only=True)
        partial = converted.with_name(f"{converted.name}.tmp")
        save_file({name: tensor.contiguous() for name, tensor in state_dict.items()}, str(partial))
        partial.replace(converted)


def find_settings(config: Path | None) -> Settings:
    """
    Read the same settings file the sketchloop command uses, and say which file and models folder apply.

    Args:
        config (Path | None): Settings file named by --config, or None for built-in defaults.

    Returns:
        Settings: The settings, whose models.dir is where the models go.
    """
    settings_file = find_settings_file(config)
    if settings_file is not None:
        print(f"Settings: {settings_file.as_posix()}")

    settings = load_settings(settings_file)
    print(f"Models folder: {settings.models.dir.as_posix()}", flush=True)
    return settings


def list_required_models(settings: Settings) -> list[str]:
    """
    Name the models the settings' image backend, evaluator, candidate generator, and sketching light need, none for stand-ins.

    Args:
        settings (Settings): Settings that choose the components.

    Returns:
        list[str]: Model names, such as sd15 or t2i-adapter, in download order.
    """
    # The image backend, evaluator, candidate generator, and sketching light the settings choose need weights, and stand-ins
    # need none.
    names = []
    if settings.generator.backend in ("diffusers", "t2i-adapter") or settings.candidates.generator == "sketch-to-lines":
        names.append("sd15")
    if settings.generator.backend == "t2i-adapter":
        names.append("t2i-adapter")
    if settings.evaluator.name in EVALUATOR_MODELS:
        names.append(settings.evaluator.name)
    if settings.debug.show_sketching_light:
        names.append("palm")
    return names


def list_download_sources(model_names: list[str]) -> tuple[ModelSource, ...]:
    """
    List the hub repositories of the named models, in order.
    """
    return tuple(source for name in model_names for source in HUB_MODELS.get(name, ()))


def main(argv: list[str] | None = None) -> int:
    """
    Download the models the settings need, or those named with --models, at their pinned revisions.

    Args:
        argv (list[str] | None, optional): Command-line arguments. Defaults to the process arguments.

    Returns:
        int: Process exit code, 0 when every model is present.
    """
    parser = argparse.ArgumentParser(description="Download model weights into the models.dir folder, skipping files already present.")  # noqa: E501
    parser.add_argument("--config", type=Path, help="settings file to read explicitly. Omitted means built-in defaults")  # noqa: E501
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, metavar="NAME", help=f"models to download, from {', '.join(MODEL_NAMES)}. Defaults to the models the settings need: sd15 for the diffusers backend, sd15 and t2i-adapter for t2i-adapter, the CLIP evaluator named, sd15 for the sketch-to-lines candidate generator, and palm for the sketching light")  # noqa: E501
    args = parser.parse_args(argv)

    # Import the download library only after parsing, so --help works before installation.
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install SketchLoop first: pip install -e .")
        return 1

    # Use the folder the backend reads, so the download and the backend always agree.
    try:
        settings = find_settings(args.config)
    except SettingsError as error:
        print(error)
        return 1

    models_dir = settings.models.dir
    model_names = list(dict.fromkeys(args.models)) if args.models else list_required_models(settings)
    if not model_names:
        print("These settings need no model weights. Name models with --models to download some anyway.")
        return 0

    print(f"Models: {', '.join(model_names)}", flush=True)

    # Download each repository, where files whose recorded metadata already matches are skipped.
    total_bytes = 0
    downloaded_bytes = 0
    for source in list_download_sources(model_names):
        folder = models_dir / source.folder
        print(f"Downloading {source.repo_id} to {folder.as_posix()}.", flush=True)
        before_bytes = folder_bytes(folder) if folder.is_dir() else 0
        try:
            snapshot_download(source.repo_id, revision=source.revision, local_dir=folder, allow_patterns=source.allow_patterns)
        except Exception as error:
            print(f"Download of {source.repo_id} failed: {first_line(error)} Check the network and rerun.")
            return 1

        # Keep the pickled original, so the next run skips its download, but give the backend a safetensors copy.
        try:
            convert_pickled_weights(folder)
        except Exception as error:
            print(f"Converting {source.repo_id} failed: {first_line(error)} Delete {folder.as_posix()} and rerun.")
            return 1

        after_bytes = folder_bytes(folder)
        total_bytes += after_bytes
        downloaded_bytes += after_bytes - before_bytes

    print(f"Total: {total_bytes / BYTES_PER_GIGABYTE:.2f} GB, downloaded now: {downloaded_bytes / BYTES_PER_GIGABYTE:.2f} GB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

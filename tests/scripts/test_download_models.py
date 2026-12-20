"""
Tests of the model download script's default and named models, and one-time conversion of pickled weights to safetensors.
"""

import huggingface_hub
import pytest
import torch

from pathlib import Path
from safetensors.torch import load

from download_models import convert_pickled_weights
from download_models import main as download_main
from sketchloop.backends.diffusers import MODEL_SOURCES
from sketchloop.evaluators.clip import CLIP_B32_MODEL, CLIP_L14_MODEL
from sketchloop.hands import PALM_MODEL


@pytest.mark.sanity
def test_convert_pickled_weights(tmp_path: Path) -> None:
    """
    A pickled .bin becomes an equal safetensors file once under the name its library loads, and a rerun leaves it alone.
    """
    weights = {"conv.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3).t(), "conv.bias": torch.ones(2)}
    torch.save(weights, tmp_path / "diffusion_pytorch_model.bin")
    convert_pickled_weights(tmp_path)
    converted = tmp_path / "diffusion_pytorch_model.safetensors"

    # The safetensors file holds the same tensors, and no temporary file is left behind. Its bytes are read rather than
    # mapped, since Windows refuses to rewrite a mapped file below.
    loaded = load(converted.read_bytes())
    assert loaded.keys() == weights.keys(), f"Expected the same tensor names, got {sorted(loaded)}"
    assert all(torch.equal(loaded[name], tensor) for name, tensor in weights.items()), "Converted tensors must be equal"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["diffusion_pytorch_model.bin", converted.name], "Unexpected files"

    # A second run skips the existing file instead of converting again.
    converted.write_bytes(b"kept")
    convert_pickled_weights(tmp_path)
    assert converted.read_bytes() == b"kept", "An existing safetensors file must not be converted again"

    # A transformers pytorch_model.bin becomes model.safetensors, the name transformers loads.
    transformers_folder = tmp_path / "transformers"
    transformers_folder.mkdir()
    torch.save({"proj.weight": torch.ones(2, 2)}, transformers_folder / "pytorch_model.bin")
    convert_pickled_weights(transformers_folder)
    assert (transformers_folder / "model.safetensors").is_file(), f"Expected model.safetensors in {transformers_folder}"


@pytest.mark.sanity
@pytest.mark.usefixtures("isolated_cwd")
def test_download_defaults_to_required_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    By default only the models the settings need are fetched, and --models replaces that list with the named ones.
    """
    requested: list[tuple[str, str, Path]] = []

    def record_download(repo_id: str, *, revision: str, local_dir: Path, allow_patterns: tuple[str, ...]) -> None:
        """
        Record the requested repository instead of downloading it.
        """
        requested.append((repo_id, revision, local_dir))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", record_download)
    config = tmp_path / "sketchloop.toml"
    settings_lines = ["[models]", 'dir = "models"', "[generator]", 'backend = "diffusers"', "[evaluator]", 'name = "clip-b32"']
    config.write_text("\n".join(settings_lines), encoding="utf-8")

    # The diffusers backend and the named evaluator need SD 1.5 and CLIP ViT-B/32, each at its pin under the models folder.
    assert download_main(["--config", str(config)]) == 0, "The default download must succeed"
    expected = [(model.repo_id, model.revision, tmp_path / "models" / model.folder) for model in (*MODEL_SOURCES, CLIP_B32_MODEL)]
    assert requested == expected, f"Expected only the required models {expected}, got {requested}"

    # Named models replace the default, so neither SD 1.5 nor the settings' evaluator is fetched.
    requested.clear()
    assert download_main(["--config", str(config), "--models", "clip-l14", "palm"]) == 0, "The named download must succeed"
    repo_ids = [repo_id for repo_id, revision, local_dir in requested]
    assert repo_ids == [CLIP_L14_MODEL.repo_id, PALM_MODEL.repo_id], f"Expected only the named models, got {repo_ids}"

    # Settings with only stand-ins need nothing, and the run says so instead of downloading.
    requested.clear()
    config.write_text("[models]\ndir = \"models\"", encoding="utf-8")
    assert download_main(["--config", str(config)]) == 0 and not requested, f"Stand-ins need no weights, got {requested}"

    # The debug sketching light needs only the palm detector.
    config.write_text("[models]\ndir = \"models\"\n[debug]\nshow_sketching_light = true", encoding="utf-8")
    assert download_main(["--config", str(config)]) == 0, "The palm download must succeed"
    assert [repo_id for repo_id, _, _ in requested] == [PALM_MODEL.repo_id], f"Expected only the palm model, got {requested}"
    requested.clear()

    # The ControlNet candidate generator needs SD 1.5 even with the fake image backend.
    config.write_text("[models]\ndir = \"models\"\n[candidates]\ngenerator = \"sketch-to-lines\"", encoding="utf-8")
    assert download_main(["--config", str(config)]) == 0, "The sketch-to-lines candidate download must succeed"
    repo_ids = [repo_id for repo_id, revision, local_dir in requested]
    assert repo_ids == [model.repo_id for model in MODEL_SOURCES], f"Expected SD 1.5 for sketch-to-lines, got {repo_ids}"

"""
Compare pinned four-bit Klein image edits on synthetic continuation requests in an isolated MLX environment.
"""

import argparse
import cv2
import fnmatch
import hashlib
import importlib.metadata
import json
import numpy as np
import os
import psutil
import subprocess
import sys
import time

from pathlib import Path
from typing import Any

from compare_continuations import build_cases, save_image
from compare_instruct_continuations import build_instruction, build_sheet, save_result


MODEL_REPO = "mlx-community/flux2-klein-4b-4bit"
MODEL_REVISION = "860e87183ceb29e39627c0612ebd66d8ea66e68c"
MODEL_FILES = ("transformer/*", "text_encoder/*", "vae/*", "tokenizer/*")
EXPECTED_BYTES = 4_619_700_117
EXPECTED_MFLUX = "0.24.0"


def require_gpu() -> dict[str, str]:
    """
    Verify Metal execution and the pinned trial framework version.

    Returns:
        dict[str, str]: Runtime device and framework versions.
    """
    # Refuse a CPU fallback before any weight download or inference.
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is unavailable. Run this trial with GPU access instead of falling back to CPU.")

    if importlib.metadata.version("mflux") != EXPECTED_MFLUX:
        raise RuntimeError(f"This trial requires mflux {EXPECTED_MFLUX}. Use its isolated environment.")

    mx.set_default_device(mx.gpu)
    mx.eval(mx.array([1.0]) + 1)
    return {"device": "mlx-gpu-metal", "mlx": importlib.metadata.version("mlx"), "mflux": EXPECTED_MFLUX}


def hash_file(path: Path, *, git_blob: bool = False) -> str:
    """
    Hash a file without loading its full contents into memory.

    Args:
        path (Path): File to hash.
        git_blob (bool): Whether to use Git blob SHA-1 instead of SHA-256.

    Returns:
        str: Hexadecimal content hash.
    """
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())

    # Stream large weights rather than allocating another full model-sized buffer.
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def download_model(folder: Path) -> None:
    """
    Download the approved pinned file selection and verify its hashes.

    Args:
        folder (Path): Ignored local model directory.

    Returns:
        None: Verified weights and a download manifest are saved locally.
    """
    from huggingface_hub import HfApi, snapshot_download

    runtime = require_gpu()
    info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION, files_metadata=True)
    selected = [item for item in info.siblings if any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in MODEL_FILES)]
    total = sum(item.size for item in selected)
    if total != EXPECTED_BYTES:
        raise ValueError("Pinned file sizes differ from the approved selection. Review metadata before downloading.")

    print(f"Runtime: {runtime}. Downloading {total / 1e9:.3f} GB at {MODEL_REVISION}.", flush=True)
    snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=folder, allow_patterns=MODEL_FILES, max_workers=2)
    files = {}

    # Verify every selected file against its repository hash, including ordinary Git blobs.
    for item in selected:
        path = folder / item.rfilename
        if path.stat().st_size != item.size:
            raise ValueError(f"Incorrect downloaded size for {item.rfilename}.")

        lfs_hash = item.lfs.sha256 if item.lfs is not None else None
        expected_hash = lfs_hash or item.blob_id
        actual_hash = hash_file(path, git_blob=lfs_hash is None)
        if actual_hash != expected_hash:
            raise ValueError(f"Incorrect downloaded hash for {item.rfilename}.")

        files[item.rfilename] = {"bytes": item.size, "sha256": actual_hash if lfs_hash else hash_file(path)}

    manifest = {
        "repo_id": MODEL_REPO,
        "revision": MODEL_REVISION,
        "bytes": total,
        "runtime": runtime,
        "files": files,
    }
    (folder / "download.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("All pinned model files verified.", flush=True)


def verify_model(folder: Path) -> None:
    """
    Check local weights against the pinned download manifest.

    Args:
        folder (Path): Directory containing weights and download.json.

    Returns:
        None: No return value.
    """
    downloaded = json.loads((folder / "download.json").read_text())
    if downloaded["revision"] != MODEL_REVISION or downloaded["bytes"] != EXPECTED_BYTES:
        raise ValueError("Local model manifest differs from the pinned trial selection.")

    # Recheck content before inference so a stale manifest cannot conceal changed weights.
    for filename, recorded in downloaded["files"].items():
        path = folder / filename
        if path.stat().st_size != recorded["bytes"] or hash_file(path) != recorded["sha256"]:
            raise ValueError(f"Local model file changed: {filename}.")


def run_worker(args: argparse.Namespace) -> None:
    """
    Run one offline Klein edit with measured GPU time and memory.

    Args:
        args (argparse.Namespace): Worker options with local model, input, output, instruction, and seed.

    Returns:
        None: Raw output and runtime metadata are saved in the worker folder.
    """
    # Force offline loading before importing the model implementation.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    runtime = require_gpu()
    import mlx.core as mx

    from mflux.callbacks.callback_manager import CallbackManager
    from mflux.cli.parser.parsers import lora_init_kwargs_from_args
    from mflux.models.common.compute_precision import ComputePrecision
    from mflux.models.common.resolution.config_resolution import ConfigResolution
    from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
    from mflux.models.flux2.cli.flux2_edit_generate import FAMILY_MODELS, build_parser
    from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
    from mflux.models.flux2.variants import Flux2KleinEdit

    worker_arguments = [
        "--model", str(args.models_dir.resolve()),
        "--base-model", "flux2-klein-4b", "--quantize", "4", "--steps", "4",
        "--width", "512", "--height", "384", "--image-paths", str(args.input.resolve()),
        "--prompt", args.instruction, "--seed", str(args.seed), "--low-ram", "--mlx-cache-limit-gb", "1",
        "--compute-precision", "float16", "--output", str(args.output / "raw-padded.png"),
    ]
    original_arguments = sys.argv
    try:
        sys.argv = ["klein-worker", *worker_arguments]
        options = build_parser().parse_args()
    finally:
        sys.argv = original_arguments

    started = time.perf_counter()
    config = ConfigResolution.resolve_restricted(options.model, "flux2-klein-4b", model_path=options.model_path,
                                                  extra_keys=FAMILY_MODELS, base_model=options.base_model)
    model = Flux2KleinEdit(model_config=config, quantize=options.quantize, model_path=options.model_path,
                           compute_precision=ComputePrecision.dtype_for(options.compute_precision),
                           **lora_init_kwargs_from_args(options))
    VAEDecodeOptions.apply(options, model)
    load_seconds = time.perf_counter() - started
    memory_saver = CallbackManager.register_callbacks(args=options, model=model, latent_creator=Flux2LatentCreator)
    started = time.perf_counter()
    image = model.generate_image(seed=args.seed, prompt=args.instruction, width=512, height=384, guidance=1.0,
                                 image_paths=[args.input.resolve()], num_inference_steps=4,
                                 scheduler="flow_match_euler_discrete")
    mx.synchronize()
    generation_seconds = time.perf_counter() - started
    image.save(path=options.output, export_json_metadata=True)
    record = {
        **runtime,
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "steps": 4,
        "guidance": 1.0,
        "quantization_bits": model.bits,
        "compute_precision": model.compute_precision.name,
        "low_ram": True,
        "cache_limit_gb": 1,
    }
    (args.output / "runtime.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if memory_saver:
        print(memory_saver.memory_stats(), flush=True)


def run_isolated_call(folder: Path, model: Path, input_path: Path, instruction: str, seed: int) -> dict[str, Any]:
    """
    Run and monitor one edit in a fresh process.

    Args:
        folder (Path): New result directory for this call.
        model (Path): Pinned local model directory.
        input_path (Path): Padded synthetic sketch image.
        instruction (str): Exact edit instruction.
        seed (int): Inference seed.

    Returns:
        dict[str, Any]: Worker runtime measurements, wall time, and sampled peak RSS.
    """
    folder.mkdir()
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--models-dir", str(model.resolve()),
               "--input", str(input_path.resolve()), "--output", str(folder.resolve()), "--instruction", instruction,
               "--seed", str(seed)]
    started = time.perf_counter()
    peak_rss = 0
    low_memory_samples = 0

    # Keep model logs beside the result and monitor each short-lived inference process.
    with (folder / "worker.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            monitored = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    peak_rss = max(peak_rss, monitored.memory_info().rss)
                except psutil.NoSuchProcess:
                    break

                low_memory_samples = low_memory_samples + 1 if psutil.virtual_memory().available < 512 * 1024**2 else 0
                if peak_rss > 12 * 1024**3 or low_memory_samples >= 10:
                    process.terminate()
                    raise RuntimeError("Trial stopped for memory pressure. Close other model processes before retrying.")

                time.sleep(0.5)
            return_code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()

    if return_code:
        raise RuntimeError(f"Klein inference failed with exit code {return_code}. Inspect {folder.name}/worker.log.")

    runtime = json.loads((folder / "runtime.json").read_text())
    return {**runtime, "wall_seconds": time.perf_counter() - started, "peak_process_rss_bytes": peak_rss}


def run_comparison(args: argparse.Namespace) -> None:
    """
    Run the fixed case, instruction, and seed matrix and save its comparisons.

    Args:
        args (argparse.Namespace): Trial options containing the model directory, output directory, and seeds.

    Returns:
        None: Comparison images and an incrementally saved manifest are written locally.
    """
    runtime = require_gpu()
    verify_model(args.models_dir)
    args.output.mkdir(parents=True)
    versions = {item.metadata["Name"]: item.version for item in importlib.metadata.distributions()}
    manifest = {
        "repo_id": MODEL_REPO,
        "revision": MODEL_REVISION,
        "runtime": runtime,
        "packages": versions,
        "padding": {"input": [512, 360], "model": [512, 384], "placement": "top-left"},
        "seeds": args.seeds,
        "results": [],
    }
    cases = build_cases()
    sparse = np.full((360, 512), 255, dtype=np.uint8)
    points = np.array([(x, round(190 + 7 * np.sin((x - 200) / 13))) for x in range(200, 321)], np.int32)
    cv2.polylines(sparse, [points], False, 0, 2)
    cases.append(("sparse-curve", "a car", "wheels that fit the existing sketch", sparse))
    raw_rows, overlay_rows, labels = [], [], []

    # Run the fixed case/mode/seed matrix, retaining a manifest even if a later call fails.
    for name, initial, guidance, canvas in cases:
        case_folder = args.output / name
        case_folder.mkdir()
        input_path = case_folder / "input-padded.png"
        save_image(input_path, cv2.copyMakeBorder(canvas, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=255))
        save_image(case_folder / "input.png", canvas)
        case_raw_rows, case_overlay_rows, case_labels = [], [], []
        for mode in ("guided", "neutral"):
            used_guidance = guidance if mode == "guided" else ""
            instruction = build_instruction(initial, used_guidance)
            raw_panels = [cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)]
            overlay_panels = [cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)]
            for seed in args.seeds:
                print(f"Running {name}, {mode}, seed {seed}", flush=True)
                folder = case_folder / f"{mode}-{seed}"
                record = {
                    "case": name,
                    "mode": mode,
                    "seed": seed,
                    "initial_prompt": initial,
                    "guidance_prompt": used_guidance,
                    "instruction": instruction,
                }
                try:
                    record.update(run_isolated_call(folder, args.models_dir, input_path, instruction, seed))
                    raw = cv2.imread(str(folder / "raw-padded.png"))
                    if raw is None or raw.shape[:2] != (384, 512):
                        raise ValueError("Model output does not match the declared 512x384 canvas.")

                    cropped = cv2.cvtColor(raw[:360], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                    raw, measurements = save_result(folder / "diagnostics", canvas, cropped)
                    record.update(measurements)
                    raw_panels.append(raw)
                    overlay_panels.append(cv2.imread(str(folder / "diagnostics" / "overlay.png")))
                    record["status"] = "completed"
                except Exception as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}")
                    raise
                finally:
                    manifest["results"].append(record)
                    (args.output / "comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            raw_rows.append(raw_panels)
            overlay_rows.append(overlay_panels)
            labels.append(f"{name} / {mode}: input, then seeds {args.seeds}")
            case_raw_rows.append(raw_panels)
            case_overlay_rows.append(overlay_panels)
            case_labels.append(labels[-1])
            build_sheet(case_raw_rows, case_labels, case_folder / "raw-comparison.png")
            build_sheet(case_overlay_rows, case_labels, case_folder / "overlay-comparison.png")
            build_sheet(raw_rows, labels, args.output / "raw-comparison.png")
            build_sheet(overlay_rows, labels, args.output / "overlay-comparison.png")


def main() -> int:
    """
    Download pinned weights or run the isolated continuation trial.

    Returns:
        int: Zero when the requested operation completes.
    """
    parser = argparse.ArgumentParser(description="Compare pinned local Klein edits without changing the app.")
    parser.add_argument("--models-dir", type=Path, default=Path("models/klein-4b-4bit"), help="pinned local model folder")  # noqa: E501
    parser.add_argument("--output", type=Path, help="new comparison folder in ignored local storage")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42], help="comparison seeds")
    parser.add_argument("--download-only", action="store_true", help="verify GPU access and download the pinned weights")  # noqa: E501
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--instruction", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if args.worker:
        run_worker(args)
    elif args.download_only:
        download_model(args.models_dir)
    else:
        if args.output is None or args.output.exists():
            parser.error("Pass a new --output folder for inference.")

        run_comparison(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

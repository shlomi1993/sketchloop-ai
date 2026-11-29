"""
Evaluate pinned local InstructPix2Pix weights on synthetic continuation requests across seeds.
"""

import argparse
import cv2
import fnmatch
import json
import numpy as np
import os
import time

from pathlib import Path
from typing import Any

from compare_continuations import build_cases, build_overlay, save_image

from sketchloop.backends.diffusers import DiffusersRunner, pick_default_precision, select_device
from sketchloop.stroke_suggesters.controlnet import make_image_batch
from sketchloop.stroke_suggesters.line_parts import LinePartParams, extract_new_lines, group_parts, list_extraction_settings


MODEL_REVISION = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
MODEL_FILES = (
    "model_index.json",
    "scheduler/*.json",
    "tokenizer/*",
    "unet/config.json",
    "unet/*.fp16.safetensors",
    "text_encoder/config.json",
    "text_encoder/*.fp16.safetensors",
    "vae/config.json",
    "vae/*.fp16.safetensors",
)


def download_model(folder: Path) -> None:
    """
    Download the pinned safetensors selection and record its file manifest.

    Args:
        folder (Path): Local model destination.

    Returns:
        None: Weights and their download manifest are saved locally.
    """
    from huggingface_hub import HfApi, snapshot_download

    # Pin both metadata inspection and download, and refuse a selection larger than the approved budget.
    repo = "timbrooks/instruct-pix2pix"
    info = HfApi().model_info(repo, revision=MODEL_REVISION, files_metadata=True)
    selected = [item for item in info.siblings if any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in MODEL_FILES)]
    total_bytes = sum(item.size for item in selected)
    if total_bytes > 2_300_000_000:
        raise ValueError("Selected download exceeds 2.3 GB. Review the pinned file selection.")

    print(f"Downloading {len(selected)} files, {total_bytes / 1e9:.3f} GB at {MODEL_REVISION}.", flush=True)
    snapshot_download(repo, revision=MODEL_REVISION, local_dir=folder, allow_patterns=MODEL_FILES, max_workers=3)
    manifest = {
        "repo_id": repo,
        "revision": MODEL_REVISION,
        "bytes": total_bytes,
        "files": {item.rfilename: item.size for item in selected},
    }
    (folder / "download.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_instruction(initial: str, guidance: str) -> str:
    """
    Combine sketch context and requested guidance into a continuation instruction.
    """
    requested = f"Add {guidance}" if guidance else "Add one small plausible next part"
    return f"{requested} to this partial sketch of {initial}. Keep existing lines and viewpoint. Black outlines on white. Add only a small continuation."  # noqa: E501


def save_result(folder: Path, canvas: np.ndarray, generated: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Save a raw model edit and diagnostic additions without preserving pixels by compositing.

    Args:
        folder (Path): New destination for this generation's artifacts.
        canvas (np.ndarray): Original grayscale sketch.
        generated (np.ndarray): Model output in RGB with values from zero to one.

    Returns:
        tuple[np.ndarray, dict[str, Any]]: Raw BGR output and diagnostic measurements.
    """
    raw = cv2.cvtColor((np.clip(generated, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    existing = np.where(canvas < 128, 255, 0).astype(np.uint8)
    protected = cv2.dilate(existing, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    additions = np.where((gray < 128) & (protected == 0), 255, 0).astype(np.uint8)
    params = LinePartParams()
    parts = group_parts(extract_new_lines(gray, existing, params), params, 4)
    shown = np.maximum.reduce(parts) if parts else np.zeros_like(canvas)
    overlay = build_overlay(canvas, shown)
    folder.mkdir()

    # Retain raw edits before filtering or any preservation compositing, alongside their extracted additions.
    save_image(folder / "raw.png", raw)
    save_image(folder / "additions.png", additions)
    save_image(folder / "unfiltered-overlay.png", build_overlay(canvas, additions))
    save_image(folder / "filtered.png", shown)
    save_image(folder / "overlay.png", overlay)
    measurements = {
        "candidate_pixels": cv2.countNonZero(additions),
        "displayed_pixels": cv2.countNonZero(shown),
        "parts": len(parts),
        "original_stroke_dark_share": float(np.mean(gray[existing > 0] < 128)),
    }
    return raw, measurements


def build_sheet(rows: list[list[np.ndarray]], labels: list[str], output: Path) -> None:
    """
    Save labeled comparison rows as one image sheet.

    Args:
        rows (list[list[np.ndarray]]): BGR panels grouped by comparison row.
        labels (list[str]): Header text for each row.
        output (Path): Image destination.

    Returns:
        None: The comparison sheet is saved locally.
    """
    strips = []
    for panels, label in zip(rows, labels, strict=True):
        strip = np.hstack(panels)
        header = np.full((36, strip.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(header, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        strips.append(np.vstack((header, strip)))

    save_image(output, np.vstack(strips))


def main() -> int:
    """
    Prepare pinned weights or run the isolated multi-seed instruction-editing comparison.

    Returns:
        int: Zero after the requested download or comparison finishes.
    """
    parser = argparse.ArgumentParser(description="Compare InstructPix2Pix continuations using local pinned weights.")
    parser.add_argument("--models-dir", type=Path, default=Path("models/instruct-pix2pix"), help="pinned local model folder")  # noqa: E501
    parser.add_argument("--output", type=Path, help="new output folder under ignored local storage")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42], help="seeds to compare. Defaults to 7 19 42")
    parser.add_argument("--steps", type=int, default=20, help="sampling steps. Defaults to 20")
    parser.add_argument("--neutral", action="store_true", help="also compare continuation without a requested part")
    parser.add_argument("--download-only", action="store_true", help="download pinned weights without running inference")
    args = parser.parse_args()
    if args.download_only:
        download_model(args.models_dir)
        return 0

    if args.output is None:
        parser.error("Pass --output for inference, or --download-only to prepare weights.")

    if args.output.exists():
        parser.error("Output folder already exists. Choose a new folder.")

    if args.steps < 1 or any(seed < 0 for seed in args.seeds):
        parser.error("Steps must be positive and seeds must be nonnegative.")

    # Verify the approved model revision and force offline loading for every inference component.
    downloaded = json.loads((args.models_dir / "download.json").read_text())
    if downloaded["revision"] != MODEL_REVISION:
        parser.error("Local weights do not match the pinned comparison revision.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import diffusers
    import torch

    device = select_device()
    precision = pick_default_precision(device)
    print(f"Runtime: {device}, {precision}", flush=True)
    started = time.perf_counter()
    pipeline = diffusers.StableDiffusionInstructPix2PixPipeline.from_pretrained(
        str(args.models_dir), variant="fp16", dtype=getattr(torch, precision), use_safetensors=True,
        local_files_only=True, safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipeline.scheduler = diffusers.EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config)
    pipeline.to(device)
    runner = DiffusersRunner(pipeline, torch)
    load_seconds = time.perf_counter() - started
    args.output.mkdir(parents=True)
    manifest = {
        "repo_id": "timbrooks/instruct-pix2pix",
        "revision": MODEL_REVISION,
        "device": str(device),
        "precision": str(precision),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "load_seconds": load_seconds,
        "steps": args.steps,
        "guidance_scale": 7.5,
        "image_guidance_scale": 1.5,
        "scheduler": "EulerAncestralDiscreteScheduler",
        "extraction": list_extraction_settings(LinePartParams()),
        "results": [],
    }
    raw_rows, overlay_rows, labels = [], [], []

    # Compare all cases across seeds, with explicit part guidance and optionally a neutral continuation instruction.
    for name, initial, guidance, canvas in build_cases():
        case_folder = args.output / name
        case_folder.mkdir()
        save_image(case_folder / "input.png", canvas)
        for mode in (["guided", "neutral"] if args.neutral else ["guided"]):
            used_guidance = guidance if mode == "guided" else ""
            instruction = build_instruction(initial, used_guidance)
            tokens = len(pipeline.tokenizer(instruction).input_ids)
            if tokens > pipeline.tokenizer.model_max_length:
                raise ValueError("Comparison instruction exceeds the text encoder limit. Shorten it before running.")

            raw_panels = [cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)]
            overlay_panels = [cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)]
            for seed in args.seeds:
                print(f"Running {name}, {mode}, seed {seed}", flush=True)
                started = time.perf_counter()
                generated = runner(seed, prompt=instruction, image=make_image_batch(canvas),
                                   num_inference_steps=args.steps, guidance_scale=7.5, image_guidance_scale=1.5)
                elapsed_seconds = time.perf_counter() - started
                result_folder = case_folder / f"{mode}-{seed}"
                raw, measurements = save_result(result_folder, canvas, generated)
                manifest["results"].append({
                    "case": name,
                    "mode": mode,
                    "seed": seed,
                    "initial_prompt": initial,
                    "guidance_prompt": used_guidance,
                    "instruction": instruction,
                    "tokens": tokens,
                    "generation_seconds": elapsed_seconds,
                    **measurements,
                })
                raw_panels.append(raw)
                overlay_panels.append(cv2.imread(str(result_folder / "overlay.png")))

                # Keep a complete record after each call, so an interrupted experiment retains its finished results.
                (args.output / "comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            raw_rows.append(raw_panels)
            overlay_rows.append(overlay_panels)
            labels.append(f"{name} / {mode}: input, then seeds {args.seeds}")

    build_sheet(raw_rows, labels, args.output / "raw-comparison.png")
    build_sheet(overlay_rows, labels, args.output / "overlay-comparison.png")
    print(f"Comparison saved to {args.output.as_posix()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

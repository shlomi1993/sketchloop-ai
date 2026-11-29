"""
Compare whole-sketch generation and masked continuation locally on synthetic partial sketches.
"""

import argparse
import cv2
import json
import numpy as np
import os
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sketchloop.backends.diffusers import (BASE_MODEL, CONTROLNET_MODEL, MODEL_SOURCES, DiffusersRunner, fuse_lcm_lora,
                                           local_revision, pick_default_precision, require_model_folders, select_device)
from sketchloop.stroke_suggesters.controlnet import NEGATIVE_PROMPT, build_line_drawing_prompt, make_image_batch
from sketchloop.stroke_suggesters.line_parts import LinePartParams, extract_new_lines, group_parts, list_extraction_settings


def build_cases() -> list[tuple[str, str, str, np.ndarray]]:
    """
    Build three synthetic partial sketches with initial and guidance prompts.

    Returns:
        list[tuple[str, str, str, np.ndarray]]: Case names, prompts, and grayscale input canvases.
    """
    cases = []
    for name, initial, guidance in (
        ("car", "a car, side view", "two wheels below the body"),
        ("chair", "a chair, front view", "legs extending below the seat"),
        ("airplane", "an airplane, top view", "wings extending to both sides of the fuselage"),
    ):
        canvas = np.full((360, 512), 255, dtype=np.uint8)

        # Deliberately omit the part named by the guidance, using only synthetic lines.
        if name == "car":
            cv2.rectangle(canvas, (130, 135), (375, 205), 0, 3)
        elif name == "chair":
            cv2.rectangle(canvas, (180, 75), (330, 175), 0, 3)
            cv2.rectangle(canvas, (165, 175), (345, 200), 0, 3)
        else:
            outline = np.array([[256, 45], [274, 100], [274, 270], [256, 300], [238, 270], [238, 100]], np.int32)
            cv2.polylines(canvas, [outline], True, 0, 3)

        cases.append((name, initial, guidance, canvas))

    return cases


def build_edit_mask(canvas: np.ndarray) -> np.ndarray:
    """
    Mark editable pixels near the sketch while protecting existing strokes.

    Args:
        canvas (np.ndarray): Grayscale input sketch.

    Returns:
        np.ndarray: White editable pixels and black protected pixels.
    """
    strokes = (canvas < 128).astype(np.uint8)
    left, top, width, height = cv2.boundingRect(strokes)
    mask = np.zeros_like(canvas)

    # Limit additions to the neighborhood of the drawing and protect a narrow band around original strokes.
    mask[max(0, top - 96):min(canvas.shape[0], top + height + 96),
         max(0, left - 96):min(canvas.shape[1], left + width + 96)] = 255
    protected = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask[protected > 0] = 0
    return mask


def save_image(path: Path, pixels: np.ndarray) -> None:
    """
    Save an image and refuse an unsuccessful encoder write.
    """
    if not cv2.imwrite(str(path), pixels):
        raise RuntimeError(f"Cannot save {path.name}.")


def build_overlay(canvas: np.ndarray, additions: np.ndarray) -> np.ndarray:
    """
    Show candidate additions in green over the original sketch.

    Args:
        canvas (np.ndarray): Grayscale input sketch.
        additions (np.ndarray): Binary mask of candidate additions.

    Returns:
        np.ndarray: BGR diagnostic overlay.
    """
    overlay = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    overlay[additions > 0] = (80, 170, 0)
    return overlay


def run_candidate(runner: DiffusersRunner, canvas: np.ndarray, prompt: str, mask: np.ndarray | None,
                  seed: int, folder: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Generate and save one comparison arm with raw and filtered diagnostics.

    Args:
        runner (DiffusersRunner): Loaded local generation pipeline wrapper.
        canvas (np.ndarray): Grayscale input sketch.
        prompt (str): Effective model prompt.
        mask (np.ndarray | None): Editable region for inpainting, or None for img2img.
        seed (int): Generation seed.
        folder (Path): New folder for this arm's artifacts.

    Returns:
        tuple[np.ndarray, dict[str, Any]]: Filtered overlay and diagnostic measurements.
    """
    settings = {
        "prompt": prompt,
        "negative_prompt": NEGATIVE_PROMPT,
        "image": make_image_batch(canvas),
        "control_image": make_image_batch(255 - canvas),
        "strength": 0.85,
        "num_inference_steps": 5,
        "guidance_scale": 1.5,
        "controlnet_conditioning_scale": 0.8,
        "width": canvas.shape[1],
        "height": canvas.shape[0],
    }
    if mask is not None:
        settings["mask_image"] = mask

    # Preserve the raw model output separately from compositing and the existing extraction filters.
    started = time.perf_counter()
    generated = runner(seed, **settings)
    elapsed_seconds = time.perf_counter() - started
    raw = cv2.cvtColor((np.clip(generated, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    folder.mkdir()
    save_image(folder / "raw.png", raw)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    composite = np.where(mask > 0, gray, canvas).astype(np.uint8) if mask is not None else gray
    save_image(folder / "composite.png", composite)

    # Record both unfiltered candidate additions and the parts the production extractor would display.
    existing = np.where(canvas < 128, 255, 0).astype(np.uint8)
    protected = cv2.dilate(existing, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    additions = np.where((composite < 128) & (protected == 0), 255, 0).astype(np.uint8)
    params = LinePartParams()
    extracted = extract_new_lines(composite, existing, params)
    parts = group_parts(extracted, params, 4)
    shown = np.maximum.reduce(parts) if parts else np.zeros_like(canvas)
    save_image(folder / "additions.png", additions)
    save_image(folder / "filtered.png", shown)
    save_image(folder / "overlay.png", build_overlay(canvas, shown))
    save_image(folder / "unfiltered-overlay.png", build_overlay(canvas, additions))
    outside_changes = int(np.count_nonzero(composite[mask == 0] != canvas[mask == 0])) if mask is not None else None
    record = {
        "prompt": prompt,
        "seed": seed,
        "generation_seconds": elapsed_seconds,
        "candidate_pixels": cv2.countNonZero(additions),
        "displayed_pixels": cv2.countNonZero(shown),
        "parts": len(parts),
        "outside_mask_changed_pixels": outside_changes,
    }
    return build_overlay(canvas, shown), record


def main() -> int:
    """
    Run the local three-arm comparison and save its provenance and image sheet.

    Returns:
        int: Zero after every comparison artifact is saved.
    """
    parser = argparse.ArgumentParser(description="Compare continuation methods with existing local weights and synthetic sketches.")  # noqa: E501
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="local model folder. Defaults to models")
    parser.add_argument("--output", type=Path, default=None, help="new comparison folder. Defaults to data/continuation-prototype with a timestamp")  # noqa: E501
    parser.add_argument("--seed", type=int, default=7, help="shared seed for each comparison. Defaults to 7")
    args = parser.parse_args()
    output = args.output or Path("data/continuation-prototype") / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if output.exists():
        parser.error("Output folder already exists. Choose a new folder.")

    # Keep every inference local, even when a required model file is missing.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    require_model_folders(args.models_dir, MODEL_SOURCES)
    import diffusers
    import torch

    device = select_device()
    precision = pick_default_precision(device)
    print(f"Runtime: {device}, {precision}", flush=True)
    started = time.perf_counter()
    controlnet = diffusers.ControlNetModel.from_pretrained(str(args.models_dir / CONTROLNET_MODEL.folder),
                                                         dtype=getattr(torch, precision), local_files_only=True)
    baseline = diffusers.StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        str(args.models_dir / BASE_MODEL.folder), controlnet=controlnet, dtype=getattr(torch, precision),
        local_files_only=True, safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    baseline.scheduler = diffusers.LCMScheduler.from_config(baseline.scheduler.config)
    fuse_lcm_lora(baseline, args.models_dir)
    baseline.to(device)
    masked = diffusers.StableDiffusionControlNetInpaintPipeline.from_pipe(baseline)
    load_seconds = time.perf_counter() - started
    runners = (DiffusersRunner(baseline, torch), DiffusersRunner(masked, torch))
    output.mkdir(parents=True)
    results, rows = [], []

    # Save inputs and compare the original prompt, combined prompts, and the same combined prompt with masking.
    for name, initial, guidance, canvas in build_cases():
        case_folder = output / name
        case_folder.mkdir()
        save_image(case_folder / "input.png", canvas)
        mask = build_edit_mask(canvas)
        save_image(case_folder / "mask.png", mask)
        initial_prompt, _ = build_line_drawing_prompt(initial)
        combined_prompt, _ = build_line_drawing_prompt(f"{initial}, {guidance}")
        panels = [cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)]
        for method, prompt, edit_mask, runner in (
            ("baseline-initial", initial_prompt, None, runners[0]),
            ("baseline-guided", combined_prompt, None, runners[0]),
            ("masked-guided", combined_prompt, mask, runners[1]),
        ):
            print(f"Running {name}: {method}", flush=True)
            panel, record = run_candidate(runner, canvas, prompt, edit_mask, args.seed, case_folder / method)
            results.append({"case": name, "method": method, "initial_prompt": initial, "guidance_prompt": guidance, **record})
            panels.append(panel)

        strip = np.hstack(panels)
        header = np.full((36, strip.shape[1], 3), 245, dtype=np.uint8)
        for index, label in enumerate((name, "Baseline initial", "Baseline guided", "Masked guided")):
            cv2.putText(header, label, (index * 512 + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1)
        rows.append(np.vstack((header, strip)))

    # Keep provenance and images together without treating pixel counts as a quality metric.
    manifest = {
        "device": str(device),
        "precision": str(precision),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "model_revisions": {model.repo_id: local_revision(args.models_dir / model.folder) for model in MODEL_SOURCES},
        "load_seconds": load_seconds,
        "scheduled_steps": 5,
        "strength": 0.85,
        "guidance_scale": 1.5,
        "conditioning_scale": 0.8,
        "mask_margin_pixels": 96,
        "protected_kernel_pixels": 9,
        "extraction": list_extraction_settings(LinePartParams()),
        "results": results,
    }
    (output / "comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_image(output / "comparison.png", np.vstack(rows))
    print(f"Comparison saved to {output.as_posix()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

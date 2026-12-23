# QA Validation Report

Recorded validation results following [the project validation plan](../VALIDATION-PLAN.md) on Apple M2 Pro (12 logical cores, 16 GiB RAM, macOS, Python 3.14.0). Live-camera and model checks (V2 to V4) are **one-session observations** recorded on 2026-12-21 against the combined pre-PR working tree built on `43c8cf4` (subsequently split into PRs #1 to #11, including PR #2's idempotent `start()` warm-up fix). Raw captures, generated images, and blinded exports remain local under ignored `data/qa-validation/`.

## Summary

| Suite | Status | Scope and provenance | Key observations |
| --- | --- | --- | --- |
| V1. Offline integrity and checks | **PASS** | Automated repo commands | `scripts/check.py --all` passed all 356 offline tests in 23.53 s pytest (~26 s total) with zero privacy, syntax, TOML, link, or Ruff errors |
| V2. Live webcam and paper pipeline | **PASS (one-session)** | Ad-hoc live camera check (10 frames, index 0) | 10 consecutive 1920×1080 frames (`rotation=180`, target `360×512`), 0 px stabilizer jitter, 70.7 ms median canvas time, 1,553 median stroke pixels, 0 false palms on a stationary sheet |
| V3. Real generative models and replay | **PASS (partial automated, partial one-session)** | `pytest -m model` + 1-of-1 CLI rerun + warm-up probe | 3 of 3 non-Hailo `@pytest.mark.model` tests passed (35.72 s); repeated `start()` warmed up once (13.38 s first, 0.00 s second, requires PR #2); `dev run` and `dev rerun` produced 1 of 1 byte-identical output on the same MPS device |
| V4. End-to-end study workflow | **PASS (one-session)** | 1 AI + 1 no-AI drawing via `AppController` + CLI audit/export | 2 quality-mode SD 1.5 candidates (10.04 s, 10.20 s), 0.07 s lasso reveal, Another suggestion, Guidance edit, dismissal, Pause/Reset/Resume, no-AI refusals, 24 of 24 checksums verified by `dev show`, 2 blinded exports by `study export`, `replay_drawing.py` clean |
| V5. Live Chrome browser UI | **BLOCKED** | Chrome DevTools unavailable | `sketchloop start --runs-dir data/qa-validation/ui-runs` booted and shut down cleanly on `127.0.0.1:7862`, and offline `tests/page/` checks passed, but interactive Chrome click-through did not run |

## Detailed Observations

### V1. Offline Checks
- `python scripts/check.py --all`: **356 passed** in **23.53 s** pytest (~26 s including privacy guard, syntax, TOML, Markdown links, and Ruff).
- `python scripts/check.py --staged`: runs sanity tests plus staged test files before commit; pre-push and CI run `--all`.

### V2. Live Webcam and Paper Rectification (Stationary A4 Chair Sketch)
- **Setup:** Webcam index 0, `1920×1080` BGR, `rotation=180`, target portrait canvas `360×512`, physical A4 paper with a perspective chair sketch and no hand in frame.
- **Rectification timing (10 frames):** 70.7 ms median, 98.5 ms max.
- **Geometry stability (10 frames):** `SheetStabilizer` crop jitter **0 px**.
- **Stroke extraction (10 frames):** 1,553 median stroke pixels.
- **Stationary false-palm check (10 frames):** `PalmDetector` with `find_hand_on_sheet` reported **0 false palms**. This does not test real hand movement during sketching (pending the S02 pilot).

### V3. Real Generative Models and Replay
- **Models under local `models/`:** `stable-diffusion-v1-5`, `sd-controlnet-scribble`, and `clip-vit-base-patch32` on Apple MPS.
- **Automated model tests (`python -m pytest -m model`):** `test_diffusers_real_model`, `test_t2i_adapter_real_model`, and `test_clip_b32_real_model` passed in **35.72 s**. The Hailo-10H test skipped because no Hailo module was attached.
- **Warm-up idempotence probe (1 trial, requires PR #2):** First `SketchToImageCandidateGenerator.start()` loaded SD 1.5 plus ControlNet scribble and ran its 2-step warm-up in **13.38 s**. A second `start()` call returned in **0.00 s**.
- **Fixed-condition replay check (`sketchloop dev run` then `sketchloop dev rerun`, 1 trial):** Fast mode (`steps=4`, `float16`, `seed=7`) on the rectified live chair sketch took **3.74 s** (`run`) and **3.45 s** (`rerun`), producing **1 of 1 byte-identical candidate** on the same device and environment. This is a single fixed-seed check, not a general determinism guarantee across hardware, library versions, or unseeded runs.

### V4. End-to-End Study Workflow (1 AI Drawing + 1 No-AI Drawing)
- **AI drawing (`qa_chair_ai`, quality mode, 20 steps on MPS):** 2 candidates generated in **10.04 s** and **10.20 s**; lasso reveal completed in **0.07 s** (alignment 0.02 s, reveal 0.04 s); `reveal_another` completed in **0.15 s**; Guidance edit saved version 2; right-click dismissal recorded `hidden_at`; Pause, Reset, and Resume cleared the pool cleanly.
- **No-AI drawing (`qa_chair_no_ai`):** Refused `reveal_in_lasso`, `reveal_another`, and `dismiss_at` with `SketchLoopError` and finished with 2 captures.
- **CLI audit, export, and replay:** `sketchloop dev show` verified **24 of 24 files** against SHA-256 checksums; `sketchloop study summary` listed both drawings; `sketchloop study export` wrote 2 blinded 6-character PNGs (`drawings/*.png`) with `key.csv` and `export.json` separate; `python scripts/replay_drawing.py` reported 0% false sketching-light activity and 0 false sketch-change resets across tested thresholds on the stationary session.

### V5. Limitations and Pending Work
- **Blocked:** Interactive Chrome click-through on `sketchloop start` and `sketchloop config` could not run because the `chrome_devtools` MCP server was unavailable. Re-run V5 once Chrome remote debugging is attached.
- **Not tested:** Hailo-10H hardware (not attached).
- **Pending:** Packaging V2 and V4's live-camera checks into a reusable script, and running the real user-study pilot with active hand movement and manual follow-rule labeling (S02).

# Project Validation Plan

This plan defines the verification suites for SketchLoop AI before running the user study (R01 to R10, S01 to S05). It separates commands that run reproducibly from a clean checkout today from live hardware and browser checks whose reusable automation harness is still pending. Hardware and model runs store raw captures, generated images, and exports under ignored `data/qa-validation/`.

## 1. Validation Scope and Requirement Traceability

| Suite | Scope | Requirements | Executable Procedure | Status |
| --- | --- | --- | --- | --- |
| V1. Offline integrity and checks | Privacy guard, syntax, TOML, Markdown links, Ruff, Git hooks, and offline tests | R01–R10, S01–S05 | `python scripts/check.py --all`, `python scripts/check.py`, `python scripts/check.py --staged` | Automated in repo |
| V2. Live camera and paper pipeline | Webcam capture of a physical A4 sketch, rotation, paper isolation, stroke extraction, `SheetStabilizer` jitter over 10 frames, and stationary false-palm check | R01, S01 | Manual or ad-hoc session using `sketchloop.capture`, `sketchloop.preprocessing`, and `sketchloop.hands` on camera index 0 | One-session check; reusable script pending |
| V3. Real generative model and replay | Pinned `@pytest.mark.model` tests, idempotent `start()` warm-up (requires PR #2), quality-mode `sketch-to-image` generation, and `dev run`/`dev show`/`dev rerun` | R02, R03, R06, R09 | `python -m pytest -m model`, plus `sketchloop dev run`, `sketchloop dev show`, and `sketchloop dev rerun` against local `models/` | `pytest -m model` and CLI automated; warm-up probe pending script |
| V4. End-to-end study workflow | Live AI drawing (captures, candidate pool, lasso reveal, Another suggestion, right-click dismissal, Guidance edit, Pause/Resume/Reset, finish) and no-AI drawing (AI refused), followed by CLI audit and export | R04, R05, R06, S01–S05 | Drive a With AI and a Without AI drawing via `sketchloop start` or `AppController`, then run `sketchloop dev show`, `sketchloop study summary`, `sketchloop study export`, and `python scripts/replay_drawing.py` | CLI audit/export automated; live-camera controller driver pending |
| V5. Live browser UI and settings editor | Real `sketchloop start` and `sketchloop config` pages in Chrome: sidebar layout, no-AI control hiding, AI controls, settings validation, and clean tab-close shutdown | R07, R08, S03 | Launch `sketchloop start --runs-dir data/qa-validation/ui-runs` and `sketchloop config`, then verify in Chrome | Blocked in headless sessions without Chrome DevTools |

## 2. Prerequisites and Failure Reporting

- **V1 (Offline):** Requires only the installed development environment (`python install.py`). Any privacy, syntax, TOML, Markdown-link, Ruff, or pytest failure exits non-zero and prints the failing check.
- **V2 (Camera):** Requires a connected webcam (index 0) aimed at a physical A4 sheet. This operational smoke check verifies rectification geometry and stationary false-palm behavior only. It does **not** calibrate hand detection or inferred follow under real hand movement, which remain gated on the user-study pilot (S02).
- **V3 and V4 (Models and Study E2E):** Require locally downloaded weights in `models/` (`stable-diffusion-v1-5`, `sd-controlnet-scribble`, `clip-vit-base-patch32`, and optional `palm_detection_mediapipe`). Hailo-10H model tests skip automatically when no Hailo device is attached.
- **V5 (Browser UI):** Requires Chrome with remote debugging enabled or manual browser inspection against the local `127.0.0.1` server.

## 3. Pass / Fail Criteria

- **V1 (Offline):** Zero privacy findings, zero lint or link errors, and 100% of offline tests passing under `python scripts/check.py --all`.
- **V2 (Camera):** Camera opens cleanly; 10 consecutive frames produce valid `360×512` (portrait) or `512×360` (landscape) canvases; stabilizer geometry drift stays within 2 px; strokes extract cleanly; zero false palms on a stationary empty-hand sheet.
- **V3 (Models and Replay):** All non-Hailo `@pytest.mark.model` tests pass; repeated `SketchToImageCandidateGenerator.start()` calls run warm-up only once; `sketchloop dev show` reports zero checksum or schema problems; `sketchloop dev rerun` links cleanly to the parent iteration (without claiming general cross-device determinism).
- **V4 (Study E2E):** Both AI and no-AI drawings finish with zero integrity problems in `sketchloop dev show`; the no-AI drawing refuses all AI calls; `sketchloop study summary` lists both drawings accurately; `sketchloop study export` writes blinded 6-character PNGs with no overlays and keeps `key.csv` separate; `scripts/replay_drawing.py` runs cleanly on the saved drawing.
- **V5 (Browser UI):** Both `sketchloop start` and `sketchloop config` load with zero uncaught console or page errors; a Without AI drawing hides Suggest and Guidance; a With AI drawing shows them; the Settings editor lists, validates, and opens configs cleanly.

## 4. Reporting

Record the exact Git commit or PR set tested, hardware and OS details, commands run, sample counts, effective settings, observed timings, limitations, and whether each check is automated or one-session in [the QA validation report](results/qa-validation-report.md).

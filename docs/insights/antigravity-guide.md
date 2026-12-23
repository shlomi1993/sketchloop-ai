# Approach 7: Antigravity guide (exploratory evaluation)

**Verdict:** In-session exploratory checks showed promising zero-shot SVG placement on a single gridded webcam chair canvas (0.00 px median and 1.00 px max endpoint-to-nearest-ink distance across 10 selected endpoints, `n = 1` turn) and 3 of 3 correct drawing-state classifications on selected frames. However, **no `AntigravityGuide` adapter is shipped in the codebase**: the standalone `agy` headless CLI is not installed on this machine, its current official headless reference does not document `--image` or `--system-prompt` flags for multimodal turns, and a separate probe of Nano Banana hit an HTTP 503 capacity error. Like Claude and Codex, frames leave the machine, so any future Antigravity guide remains debug-only outside the user study (S05).

## Scope and evidence boundaries

This note separates three kinds of evidence so exploratory observations are not confused with verified runtime behavior:

- **Implemented in repository:** Local `sketch-to-image` hidden images (default), `ClaudeGuide` ([ADR 0036](../decisions/0036-experimental-cli-guides.md)), and `CodexGuide` ([ADR 0037](../decisions/0037-continue-with-hidden-images.md)).
- **In-session exploratory observations (2026-12-21, not an adapter run):** Performed directly inside an interactive Antigravity session against the same rectified portrait A4 webcam chair canvas (`360×512`) captured during one-session QA (artifacts kept locally under ignored `data/antigravity-guide-trial/`). No standalone `agy` CLI process or `AppController` loop ran these prompts.
  1. **Single-turn SVG placement (`n = 1`):** Given the `add_coordinate_grid` canvas (`360×512` with 50 px labels), Antigravity produced 18 curved SVG paths in `GuideReply` JSON format, parsed and overlaid with `parse_guide_reply` and `draw_guide_overlay`.
  2. **Drawing-state classification (`n = 3` selected frames):** Blank paper (`away`), active drawing with hand and shadow (`drawing`), and paused chair (`pausing`).
  3. **Separate image-generation tool probe (`n = 1`):** Called Antigravity's built-in `image-generator` tool (Nano Banana) on the `choose_completion_box` crop (`237×237`); this was not wired into any SketchLoop guide adapter.
- **Pending work:** Establishing a supported multimodal headless transport, multi-turn conversation resumption, synchronized cancellation, descendant-process cleanup, and a live multi-turn smoke test before introducing any removable `AntigravityGuide` adapter.

## Comparison against existing guides

| Dimension | Hidden images (`sketch-to-image`, default) | Claude guide (`claude-guide-v2`) | Codex guide (`codex-completion-v4`) | Antigravity (exploratory, no adapter shipped) |
| --- | --- | --- | --- | --- |
| **Local execution / S05** | Local (satisfies S05; pilot and S02 follow calibration still pending) | Remote (Anthropic) / debug only | Remote (OpenAI) / debug only | Remote (Google) / debug only |
| **Suggestion form** | Rendered patch inside lasso | Colored curved SVG strokes (2 px) | Quick SVG preview (1 px) plus native pencil image | Curved SVG strokes tested in-session; 1 px anti-aliased rendering reduced crowding vs 2 px |
| **Latency (measured vs unmeasured)** | 0.07–0.15 s reveal and 10.0–10.2 s background pool fill (one-session M2 Pro, `n = 2`) | 1.1–5.8 s per turn, median 2.3 s (measured in Phase 0) | ~15 s quick outline plus ~47–58 s pencil image (measured in prior trials) | **Unmeasured for a standalone adapter** (interactive session only; Nano Banana tool returned HTTP 503) |
| **Placement observation** | Layout-preserving via ControlNet | Precise on gridded sketches; 2 px lines looked diagrammatic | Outline p90 1.0 px, refined image p90 0.0–2.2 px after warp | 0.00 px median, 0.40 px mean, 1.00 px max endpoint-to-nearest-ink distance across 10 endpoints (`n = 1` turn, no independent joint ground truth) |
| **Drawing-state judgment** | Rule-based stroke diff plus optional MediaPipe palm detector | 13 of 13 in Phase 0 | Reuses Claude turn loop | 3 of 3 on selected blank, hand-shadow, and paused frames (exploratory) |
| **Availability and replay** | Offline; 1 of 1 byte-identical fixed-seed rerun observed on the same M2 Pro device (not a general determinism guarantee) | Requires Anthropic CLI login and network | Requires OpenAI CLI login and network | No verified multimodal headless CLI transport yet; Nano Banana returned HTTP 503 capacity error |

### Endpoint-to-nearest-ink distances on the single chair frame (`360×512`, `n = 1`)

Measured as Euclidean distance from 10 selected attachment endpoints in the single in-session SVG reply to the nearest existing pencil-ink pixel (`find_source_ink`). This metric verifies proximity to nearby ink rather than independently labeled joint-target accuracy, and was computed in an ad-hoc session check rather than a committed benchmark script:

| Selected attachment pair | Distance to nearest ink pixel (px) |
| --- | --- |
| Backrest top-left, top-right | 0.00, 0.00 |
| Seat front-left, front-right | 0.00, 0.00 |
| Left armrest back attachment, right armrest back attachment | 1.00, 0.00 |
| Front-left leg stretcher, back-left leg stretcher | 0.00, 0.00 |
| Front-right leg stretcher, back-right leg stretcher | 1.00, 1.00 |

## Takeaways and next steps

- **Promising spatial reading, unverified transport:** Reading the 50 px coordinate grid yielded clean first-pass SVG attachment proximity on the single test frame, and rendering 1 px anti-aliased strokes avoided double-edge crowding seen at 2 px. Sustained multi-turn behavior and real adapter latency remain unmeasured.
- **Cloud image-generation capacity risk:** The separate Nano Banana tool call failed with `HTTP 503: No capacity available for model gemini-nano-banana-3`, underscoring the availability risk of remote image generation during live sketching.
- **What is needed before adding an adapter:** Do not wire `AntigravityGuide` into the experiment catalog until a versioned, documented multimodal transport (CLI or SDK) is verified locally with image input, multi-turn conversation resumption, synchronized startup cancellation, bounded descendant-process cleanup, and a recorded live two-turn smoke test.
- **Study direction unchanged ([ADR 0037](../decisions/0037-continue-with-hidden-images.md)):** Local `sketch-to-image` hidden images remain the default path for the user study while the real pilot and S02 follow-rule calibration proceed.

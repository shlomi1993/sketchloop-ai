# Codex guide flow review, 2026-12-24

The owner asked for part-by-part guidance, selectable alternatives, stable suggestions while copying, and a full code review. This review builds on the seven-PR stack and its [integration review](codex-pr-integration-review-2026-12-24.md). It covers T09, S01, R03, R07, R08, and R09. The live-session working copy and servers were not changed.

## Findings and changes

| Finding | Resolution |
| --- | --- |
| The prompt instructed Codex to complete the whole product. | `codex-parts-v8` requests one manageable part. Quick vectors and native refinement keep their separate tool permissions and provenance. |
| Guide circles were disabled, circles were refused by the application, and clicks were ignored. | An optional guide focus contract routes existing page gestures into Codex part requests. Claude remains autonomous. |
| Suggest could only request another global concept. | It now targets an alternative for the current part. Failed focused replies retain their selected polygon for retry. The polygon clips display and follows the paper. |
| A removal-only reply could clear a guide during a mistaken pause. | The model can replace the current part only alongside a usable new part. Dismissal and Reset remain explicit immediate actions. |
| Flattening could erase the hand mask before tracking. | Hand detection uses original grayscale with bright-border normalization and filled occluder interiors. Pencil extraction still uses normalized darkness. |
| Covered anchors were treated as lost placement, hiding the whole guide. | Retained ink ignores occluded evidence. An already verified pose can also remain on unchanged paper geometry under a partial occluder. Blank or changed sheets still hide it. Occlusion cannot trigger a pause replacement. |
| Only slow refinement was interrupted by page actions. | A new area request interrupts obsolete quick work too. A request arriving during construction is checked again before transport starts. |
| Background tracking could commit a map calculated for an older frame. | The shared loop checks the observed frame version before accepting tracking results. |
| Concurrent previews could return an overlay for another frame. | The prepared integration fix keeps expensive preprocessing outside the control lock and captures frame commitment and placement together. |

The replacement path delegates age protection to the shared loop, enforces one-part capacity in the actual guide, and validates visible new pixels before replacing anything. Redundant replacement guards and duplicate tracking-cache cleanup loops were removed. Existing gesture validation, rendering, and affine placement are reused.

## Scope checked

- `guide.py`, application suggestion sources, controller routing, and status views, including stale drawings, temporary-debug restrictions, and the optional focus capability.
- Page controls, gesture serialization, CSS affordances, source/orientation handling, Suggest, Guidance, Pause, Reset, and right-click dismissal.
- The shared loop's event scheduling, held feedback, minimum display time, session rotation, construction and close races, tracking worker, final log flush, and overlay composition.
- The Codex prompt, environment isolation, phase-gated arguments, process-group or tree termination, session/artifact collection, native-image binding, source registration, and derived-layer evidence.
- SVG parsing and bounds, source masks, occlusion, current-frame tracking, pose retention, and part clipping. Claude's shared-loop behavior remains covered separately.

## Test value and verification

The earlier mask-call-count and provider-log-key assertions were replaced by concurrent-frame pixel alignment and responsive-control checks. Held feedback now passes through the actual turn handler. A replacement test that used empty shapes now checks drawable guide pixels. New focus regressions exercise the real handler, malformed and empty replies, failed retries, clipping, paper motion, and persisted geometry. Cancellation tests exercise actual local stand-in processes, without a model or network.

All 69 guide and page-handler tests passed. After the final queued-focus movement fix, the complete repository check passed with 411 offline tests and 4 real-model tests skipped, including publication, syntax, TOML, Markdown targets, and Ruff. Four real model tests remain excluded from offline runs. No paid service, participant drawing, real camera capture, or live model call was used.

[ADR 0044](../decisions/0044-codex-part-guidance-and-focus.md) records the behavior and provisional thresholds. Live verification remains necessary for model output quality, latency, and camera sensitivity. The next trial should select a wheel or windshield, request another version, copy part of it under a hand, move the hand away, and check that the remaining guide stays available.

Pylance follow-up, 2026-12-25: `pyproject.toml` now checks active code and explicitly resolves this checkout's `src` in both source and test environments. Build and prototype copies no longer compete with the current `Guide` contract. The platform test follows the command parser's defining module, and affine test matrices use `np.array(..., dtype=np.float32)` so their array types match OpenCV's interface. Pyright 1.1.414 reports zero errors and warnings, and all 59 guide tests pass. No diagnostic rule was disabled and no dependency was added.

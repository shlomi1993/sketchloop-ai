# Codex PR integration review, 2026-12-24

This review covers the seven stacked pull requests addressing the [Codex mode review](codex-mode-review-2026-12-24.md), including the original pause-behavior baseline. It is bounded to T09, S01, R07, R08, and R09. The working copy used for the ongoing live trial was left untouched.

| Pull request | Reviewed behavior and result |
| --- | --- |
| [19](https://github.com/shlomi1993/sketchloop-ai/pull/19) | ADR 0043 retains concepts during drawing, reviews them at a pause, recovers current-frame placement, and moves provider warnings into a dismissible popup. Geometry and pause tests exercise visible results and page routing. |
| [20](https://github.com/shlomi1993/sketchloop-ai/pull/20) | B01, B05, and B06 use continuous darkness changes, preserve small tracking anchors, ignore filled-border seams, and wake a pause review without another camera frame. The seeded-noise and real-stroke cases distinguish sensor jitter from activity. |
| [21](https://github.com/shlomi1993/sketchloop-ai/pull/21) | B02, B03, B04, and B12 separate non-waking feedback, cap refusal retries, release Suggest after an empty reply, and discard ended-turn tracking state. The feedback test needed the integration improvement below. |
| [22](https://github.com/shlomi1993/sketchloop-ai/pull/22) | B07, S01, S02, and S05 consolidate ink masks and OpenCV helpers, cache flattened frames, and move heavy observation outside the control lock. Review found the frame-pairing regression described below. |
| [23](https://github.com/shlomi1993/sketchloop-ai/pull/23) | B08 and B11 cover closing during process construction, waiting for actual thread completion, flushing final dismissals, coarse artifact timestamps, and a non-fatal stderr-log failure. The shutdown test now has bounded waits and releases its constructor barrier on failure. |
| [24](https://github.com/shlomi1993/sketchloop-ai/pull/24) | B09 and B10 remove guide lasso affordances and pool fractions, retain right-click dismissal, explain hidden tracking, skip unused pool pacing validation, and allow an optional model-catalog command with a sanitized environment. The optional catalog argument is an API capability. The settings page still asks for the default catalog. |
| [25](https://github.com/shlomi1993/sketchloop-ai/pull/25) | Q01 and S04 extract neutral loop, SVG, and tracking modules. Claude and Codex independently extend the shared loop, preserve their own transports, and keep existing import compatibility. The shortened v7 prompt retains the phase, image, tool, and reply constraints. |

## Integration improvements

Moving `observe(canvas)` outside `draw_overlay`'s lock allowed this ordering: preview A observes frame A, preview B observes and renders moved frame B, then preview A renders using frame B's placement. An offline reproduction returned an overlay shifted by approximately 40 pixels horizontally and 25 vertically to the caller displaying the original frame.

`CodexGuide._observe_canvas` now prepares shading, masks, and motion outside the condition lock, then commits the supplied frame and captures its overlay in the same critical section. Plain observation uses the same preparation path without rendering. The shared loop also keeps observation and placement atomic for Claude. No public guide interface or persisted format changes.

The replacement regression forces competing previews to interleave before placement and checks actual alpha-pixel coordinates for both callers. It failed on the reviewed code with the original frame's overlay centered at `(326, 124)` instead of `(285, 100)`, then passed after the fix. A separate behavioral check blocks frame preparation and verifies Pause and status can still complete.

The old test counted mask-extraction calls and directly inspected a provider log hook. Those assertions did not protect the visible behavior and were removed. The feedback test also inserted held feedback into the expected queue itself, bypassing the routing defect it claimed to cover. It now sends a reply through `_take_turn` before checking that drawing feedback does not trigger another immediate turn. Existing geometry, request recovery, refusal limits, process lifecycle, artifact provenance, and UI-state tests remain because they cover distinct failure modes.

## Verification and limits

- Both guide test files passed before the final responsiveness addition: 52 tests.
- The complete integrated offline check passed: 405 tests, 4 model tests skipped. This includes the added responsiveness check, publication guard, Python syntax, TOML, Markdown targets, and Ruff.
- The seven original CI runs passed every executed Linux and Windows matrix job. PR 24 also passed both macOS jobs. The other six runs reported cancelled macOS jobs rather than an observed test failure.
- No real CLI model generation, webcam capture, participant data, or paid service was used in this review. Synthetic images and local stand-in commands establish local behavior, not remote model quality or response time.

The optional S03 state-dataclass redesign remains outside these fixes. It is not required to resolve the reviewed failures. Merge the stack in dependency order, preserving ancestry, and repeat the live pause, Suggest, dismissal, and camera-movement trial afterward.

# Whole-source code review

Date: 2026-12-23  
Reviewed source revision: `3ebce7737636cd3377c7148fe890beda692a71ca`  
Scope: all 87 tracked files under `src`, comprising 80 Python modules and seven browser assets. Generated package metadata and bytecode are excluded.  
Disposition: **fix F01 and F02 before collecting participant data, and F03 before relying on research recording pairs for analysis.**  
Status: **resolved on 2026-12-23.** Every finding and follow-up risk is fixed or removed with its code, as the resolution below records.

## Assessment

The project has useful component boundaries, explicit records, and a substantial offline test suite. The review found **six reproducible defects: two P1 and four P2**. They affect termination, the meaning of inferred acceptance, recording consistency, failure recovery, and configuration validation. All six remain unfixed in the reviewed source.

The existing full check passes with **368 tests**. The findings below come from additional synthetic probes that exercise cases the existing suite does not cover. A passing suite therefore does not resolve these findings.

The recommended work consists of focused fixes and regression tests. The architecture does not need a broad rewrite. Preserve readable interfaces and meaningful validation while removing the specific duplication or coupling identified below.

## Resolution

The findings were fixed in this order, each with regression tests, and the full offline suite passed with 393 tests afterwards, with 4 Node tests skipped where Node cannot start.

| Item | Resolution | Commit |
| --- | --- | --- |
| F01 | A mask that fills the whole image is thinned inside a background frame, so `find_skeleton` ends, and every other skeleton is byte-identical | `439ae60` |
| F02 | An image piece is scored against its follow target, the hidden image's eight longest traced lines that the sketch lacks, and a piece with no such lines is decided as undetermined, per [ADR 0042](../decisions/0042-follow-target-for-image-pieces.md). The replay script rescores older pieces | `44be81b`, `bcdfc69` |
| F03 | A research recording's camera frame and sketch view come from one frame | `5e170c8` |
| F04 | A reply shape with a number that is not finite or lies far beyond any canvas is skipped, and any unexpected error in a guide turn fails only that turn | `ab3be41` |
| F05 | A round that fails in evaluation or saving keeps its candidates, effective settings, seeds, and any finished scores, per the amendment to [ADR 0011](../decisions/0011-session-records-and-subcommands.md#amendment-failed-rounds-keep-what-they-generated) | `47f5f05` |
| F06 | Removed with the Hailo backend, whose settings no longer exist, as the amendment to [ADR 0037](../decisions/0037-continue-with-hidden-images.md#amendment-the-hailo-backend-is-removed) records | `8ea0355` |
| Hailo worker without a deadline | Removed with the Hailo backend | `8ea0355` |
| Codex stop on Windows | The turn's whole process tree is stopped with `taskkill`, which a test checks on the Windows CI runner | `e4426e1` |
| Copied start command on Windows | A path with spaces is quoted with double quotes, which cmd, PowerShell, and POSIX shells all read, and a drive letter needs no quotes | `e4426e1` |
| Rotation `0` warning | Switching the sketch source passes the rotation choices, so Gradio accepts 0, and the page and app tests no longer emit it | `8412bb6` |

The three readability opportunities were left for later at the owner's decision, since none is a defect and the page refactor is risky before the study.

## Prioritized findings

P1 means a defect can block a drawing or invalidate a primary study measure. P2 means a concrete workflow loses information, produces inconsistent records, or fails to recover. Experimental-only findings are identified explicitly.

| ID | Priority | Finding | Affected path | Requirements |
| --- | --- | --- | --- | --- |
| F01 | P1 | Full-foreground skeletonization never terminates | Shared image processing and lasso reveal | R01, R07, S01 |
| F02 | P1 | Image-mode acceptance is scored against the lasso area | Default study suggestions and follow decisions | R06, R09, S01, S02 |
| F03 | P2 | A recording can pair different camera and sketch frames | Research recordings under overlapping stream callbacks | R06, S04 |
| F04 | P2 | A malformed numeric guide reply escapes recovery and leaves the guide apparently thinking | Experimental Claude and Codex guides | R07, R08 |
| F05 | P2 | Evaluation failure discards successful generation outputs | Library rounds and development CLI | R06, R08 |
| F06 | P2 | Hailo settings accepted by the editor are rejected at startup | Experimental Hailo configuration | R03, R07, R08 |

### F01 — Make skeletonization terminate for full-foreground masks

**Location:** [preprocessing.py](../../src/sketchloop/preprocessing.py#L939), `find_skeleton`, lines 950–956. The reveal path calls it through [line_parts.py](../../src/sketchloop/line_parts.py#L189) and [drawing.py](../../src/sketchloop/drawing.py#L763).

The loop stops only when erosion removes every foreground pixel. With OpenCV's default erosion border behavior, an image entirely filled with foreground erodes to itself. `remaining` never changes, and the loop runs indefinitely.

This input is reachable. `check_lasso` accepts the four canvas corners. When no pixels are excluded by the visibility mask, image-mode reveal skeletonizes that full rectangle while holding the drawing lock. For example, a black camera frame produces a fallback canvas with no filled pixels. Existing candidates can still be available when that frame arrives. A full-canvas lasso can then block Finish and cause later interval captures to be skipped. The shared helper also accepts full masks directly from library callers.

**Reproduced:** a 64 × 64 mask filled with 255 was unchanged by the first erosion, and `find_skeleton` did not return within a three-second subprocess deadline. Separately, the full-canvas lasso was accepted and a black-frame canvas had zero filled pixels.

Run this from the repository with the project interpreter to reproduce without hanging the calling process:

```python
import subprocess
import sys

code = """
import numpy as np
from sketchloop.preprocessing import find_skeleton
find_skeleton(np.full((64, 64), 255, dtype=np.uint8))
"""
try:
    subprocess.run([sys.executable, "-c", code], check=True, timeout=3)
except subprocess.TimeoutExpired:
    print("Reproduced: full-foreground skeletonization did not terminate")
```

**Recommended fix:** give erosion an explicit zero-valued constant border, or pad the input with background before thinning. Ensure every iteration makes progress. Keep the fix in the shared helper.

**Regression coverage:** empty, all-foreground, one-pixel-wide, and edge-touching masks. Add a reveal test with a full-canvas lasso and no excluded pixels. Protect the termination regression with a deadline so a future failure cannot hang CI.

### F02 — Separate the visible image area from the follow-scoring target

**Location:** [drawing.py](../../src/sketchloop/drawing.py#L762), `_rank_candidates`, lines 762–766, and the saved reveal mask at lines 815–826. [follow.py](../../src/sketchloop/follow.py#L613), `score_part`, interprets that mask as the suggested strokes.

For a layout-preserving image candidate with outlines disabled, `_rank_candidates` replaces the extracted new-line result with `whole_lasso`. It sets:

- `mask` to every visible pixel inside the lasso
- `attached_share` to 1.0
- `usable` to true whenever the lasso has any visible area

This is the default study path. The saved mask represents the selected region, and follow scoring skeletonizes that region to calculate coverage. Precision measures the person's new strokes against the filled region. The generated feature's geometry no longer determines either target. The same override accepts a completely white candidate and bypasses `min_reveal_pixels` and attachment requirements.

**Reproduced:** on a 512 × 360 synthetic canvas, a white candidate and a square lasso from `(250, 80)` to `(450, 280)` produced:

```text
white candidate ranked: [0]
mask pixels: 40401
configured minimum reveal pixels: 100000
attached share: 1.0
usable: true
```

Drawing the returned mask's skeleton over an otherwise unchanged baseline, then running the real `AlignedStrokeFollowDetector` and `PROVISIONAL_RULE`, produced:

```text
result: followed
new stroke pixels: 3569
coverage at 16 px: 1.0
precision at 16 px: 1.0
```

There was no generated feature to follow. This is a target-definition defect independent of provisional threshold calibration. It can also misclassify real suggestions when a feature lies away from the filled region's skeleton.

**Recommended fix:** keep distinct masks for displaying or clicking an image patch and measuring whether its actual features were followed. Derive the scoring target from the candidate's new lines or outlines. Apply reveal-size and attachment checks to that target. A piece without a reliable target needs an explicitly undetermined measurement. Preserve the existing image presentation if desired.

Record the corrected method version and its mask semantics in an ADR. Existing image-mode follow decisions require review or recomputation from retained artifacts before use in analysis. Keep their original recorded decisions available.

**Regression coverage:** white candidates, candidates that only repeat existing ink, a visible feature away from the lasso's center, correct tracing, unrelated strokes inside the same lasso, and both image and outline modes. Verify the size and attachment controls in the default image mode.

### F03 — Record camera and sketch images from one frame snapshot

**Location:** [page/ui.py](../../src/sketchloop/page/ui.py#L1064), `stream_study_preview`, especially lines 1089–1092. Stream callbacks allow unlimited concurrency at lines 1414–1416.

The handler obtains the sketch input from shared `latest_frame`, preprocesses it, and then obtains `latest_frame` again for the camera recording. Another callback can replace the shared frame while preprocessing runs. The resulting recording entry pairs camera frame B with a sketch view computed from frame A.

This can occur when preview processing overlaps the next callback, such as under load or with multiple streaming tabs. The page's extra-tab warning does not serialize the callbacks. Timing and drawing attribution are also read after preview generation, so transitions need the same consistency consideration.

**Reproduced:** a deterministic interleaving replaced the held camera frame during preview generation. The recording call received:

```text
camera pixel level: 200
sketch pixel level: 10
```

The two source frames were uniform synthetic images, making the mismatch unambiguous.

**Recommended fix:** take one immutable frame snapshot with its arrival time and relevant drawing identity, and use that snapshot for both preview generation and recording. Avoid a second shared-frame lookup after preprocessing. Keep any necessary state lock brief and perform image processing outside it.

**Regression coverage:** use events or barriers to interleave two stream callbacks. Assert that each saved pair belongs to one source frame and that a drawing transition cannot attach an earlier drawing's view to a later drawing's recording entry.

### F04 — Reject malformed guide coordinates through the normal error path

**Location:** [claude_guide.py](../../src/sketchloop/experiments/online_guides/claude_guide.py#L337), `clip_line` and `read_shape`, and `_take_turn` at lines 1251–1261. Codex uses the same reply parser.

Shape values are converted with `float`, then `clip_line` rounds them outside `read_shape`'s guarded block. A string such as `"1e309"` becomes infinity and raises `OverflowError`. Non-finite values can also raise `ValueError` during rounding. These exceptions are not converted to `GuideReplyError`.

`_take_turn` handles `GuideError` and `GuideReplyError` only. The exception escapes the guide loop before it clears the thinking state, records the failure, or increments the failure counter. The UI can therefore show a guide that keeps thinking after its worker has exited.

**Reproduced:** a fake process returned this reply, without contacting a provider:

```json
{"sketching":"pausing","show":[{"id":"synthetic","shapes":[{"polyline":[["1e309",2],[3,4]]}]}]}
```

The turn raised `OverflowError`. Its subsequent status reported `thinking=true`, `stopped=false`, `problem=null`, and zero logged turns.

**Recommended fix:** validate finite, reasonably bounded coordinates before curve arithmetic or rounding. Handle malformed numeric shapes within the existing reply-validation path. Ensure a turn always clears its thinking state and records a usable failure status when reply processing fails.

**Regression coverage:** non-finite numbers, overflowing numeric strings, very large finite arc or curve coordinates, and malformed shapes mixed with valid ones. Verify that a later valid turn can still run, or that repeated failures produce the existing explicit stopped state.

**Scope:** these guides are experimental and restricted to temporary trials. This finding does not imply that participant drawings were sent to a remote provider.

### F05 — Retain successful generation artifacts when evaluation fails

**Location:** [session.py](../../src/sketchloop/session.py#L291), `run_round`, generation and evaluation at lines 291–303 and failure handling at lines 313–324.

Generated images are first saved after evaluation succeeds. If evaluator loading, scoring, or score-description collection raises, the failure handler retains only the raw and processed sketches. It records `iteration=None`, so the successful generation's outputs, backend identity, effective settings, and actual seeds are discarded.

A costly real generation can consequently finish successfully and leave no inspectable output after an independent evaluator error. This conflicts with the project's requirement to retain experimental outputs and partial-failure evidence.

**Reproduced:** `FakeGenerator` completed one candidate and an injected evaluator raised `EvaluationError`. The failed attempt kept only `sketch-raw.png` in a raw-input run, and its generation result was absent.

**Recommended fix:** retain generated artifacts and their provenance as partial results of the failed attempt. Keep completion status and iteration lineage explicit. Document any record-contract extension before implementing it. Preserve the existing failure report for the evaluation stage.

**Regression coverage:** fail evaluator loading, scoring, and score-description collection after successful generation. Reload the failed record and verify the retained output checksums and effective settings. Then run another successful round and verify its lineage still loads correctly.

### F06 — Align Hailo settings validation with backend limits

**Location:** [settings/config.py](../../src/sketchloop/settings/config.py#L291), `check_range`, compared with `hailo_image.py`, since removed, the backend's `ControlSpec` defaults.

The settings parser and editor accept Hailo step counts above 50 and strengths below 0.05. The backend rejects those same values during construction because its controls allow 1–50 steps and strength 0.05–1. A file can therefore be presented as usable and saved successfully, yet fail before the drawing page opens.

**Reproduced:** for each of the following values, `check_text` accepted a file choosing `hailo-image`, and `check_form` returned no errors:

```toml
[generator]
backend = "hailo-image"

[generator.hailo]
steps = 51

[candidates]
generator = "sketch-to-image"
```

Backend construction raised `InvalidRecordError` because 51 exceeds 50. A separate file with `strength = 0.01` was likewise accepted, then rejected because it is below 0.05. No Hailo hardware or model execution was needed.

**Recommended fix:** enforce the backend's actual bounds during settings validation and expose matching field errors in the editor. Reuse small shared limits where useful so the two validation paths stay consistent.

**Regression coverage:** both boundaries and values just outside them, through file parsing and editor validation. Valid configuration should reach backend construction successfully without loading hardware.

## Readability and maintainability

These are lower-priority improvements, separate from the confirmed defects.

| Opportunity | Evidence | Focused recommendation |
| --- | --- | --- |
| Name the fields in large UI updates | [page/ui.py](../../src/sketchloop/page/ui.py#L267) builds eight component updates, extends them to twelve, slices them by position, and elsewhere emits twelve skips. The ordering is repeated in event wiring. | Use a small named record or one authoritative ordering helper at these boundaries. Keep conversion to Gradio's ordered outputs at the page edge. This would remove tuple-count bookkeeping and make changes easier to review. |
| Keep geometry units visible | [follow.py](../../src/sketchloop/follow.py#L300) and [line_parts.py](../../src/sketchloop/line_parts.py#L41) both define `make_ellipse`, but one takes a radius and the other a diameter. | Preserve explicit units in names or keyword arguments when touching these helpers. Their similar implementations do not justify merging their different contracts. |
| Measure long-drawing persistence before changing storage | [drawing.py](../../src/sketchloop/drawing.py#L558) repeatedly replaces the full drawing record. [experiments/drawings.py](../../src/sketchloop/experiments/drawings.py#L762) revalidates its accumulated history, and the store rewrites the full JSON. | Profile a synthetic drawing at realistic study lengths. Consider incremental validation or a measured write optimization only if that profile shows a problem. Keep the current store boundary and record compatibility. No performance failure was established in this review. |

Avoid broad renaming, extra inheritance, compressed expressions, or a new framework as part of these fixes. The existing pure scheduling, reveal, and scoring functions are useful places for small regression tests.

## Follow-up risks requiring targeted integration checks

These observations are **not included in the six confirmed defects**:

- Removed with the Hailo backend: `HailoWorker._read` waits on blocking pipe reads without a parent-side deadline, including the startup handshake. Test a worker that remains alive but stops replying, then verify shutdown releases its process and generation lock. The device inference timeout does not by itself bound every protocol wait.
- [CodexProcess._stop_process](../../src/sketchloop/experiments/online_guides/codex_guide.py#L534) terminates a process group on POSIX but only the immediate process on Windows. Test cancellation and timeout with a helper process that inherits output pipes on Windows. A remaining helper could prevent `communicate()` from returning after cancellation.
- [settings.js](../../src/sketchloop/page/static/settings.js#L335) formats copied start commands with POSIX shell quoting. Verify paths containing spaces or apostrophes in the supported Windows shells and provide shell-appropriate commands where needed.

Real camera behavior, model quality, accelerator failure recovery, and acceptance-rule calibration remain integration or research validation work. This review does not establish their performance or accuracy.

## Coverage and verification

Every tracked source file was inspected. The grouping below accounts for all 87 files, including package initializers.

| Area | Files | Review focus |
| --- | ---: | --- |
| Core modules | 15 | Domain validation, capture, preprocessing, generation, evaluation, sessions, drawings, follow decisions, outlines, hand detection, pausing, and guide contract |
| `app/` | 6 | Drawing lifecycle, frame ownership, generator startup, suggestion sources, shutdown, and view records |
| `backends/` | 4 | Fake, ControlNet, and T2I-Adapter engines, effective settings, prompt encoding, and cancellation |
| `candidates/` | 9 | Contracts, all three generators, scheduling, replacement, fitting, deferred reveals, and resets |
| `cli/` | 10 | Argument validation, manual sessions, rerun, benchmarking, startup, settings switching, study summary, and export |
| `evaluators/` | 2 | CLIP loading, score calculation, and score provenance |
| `experiments/` | 21 | Records and legacy compatibility, serialization, file integrity, persistence, replay, export, recording, hardware metadata, Hailo, and both online guides |
| `page/` | 15 | Eight Python modules and seven assets, including handlers, event concurrency, local servers, settings editing, browser gestures, styling, and SVG parsing |
| `settings/` | 5 | Configuration contracts, bounds, file editing, listed settings, and switching |

The requirements, architecture, experiment-record contract, working agreement, and relevant ADRs were used as the review criteria. Tests were consulted to distinguish intentional behavior from missing edge coverage.

| Verification | Result |
| --- | --- |
| Project development environment | Existing project interpreter and development tooling available, Python 3.14.0 |
| `sketchloop-ai-venv/bin/python scripts/check.py --all` | **368 passed** in 33.28 seconds, with publication guard, syntax, TOML, Markdown links, and Ruff passing |
| Final documentation check, `sketchloop-ai-venv/bin/python scripts/check.py` | **290 sanity tests passed** in 12.51 seconds, with publication guard, syntax, TOML, Markdown links, and Ruff passing |
| Initial restricted run | 360 passed, four failed, four setup errors. All eight failures arose from denied local socket binding. The permitted rerun above resolved them. |
| Additional synthetic probes | Reproduced F01–F06 without real model inference or participant artifacts |
| SVG assets | Both parsed successfully, with no script elements |
| Real webcam, GPU model inference, Hailo hardware, and remote-provider turns | Not invoked for this review. Model-marked tests were excluded by the repository's default test selection. |

The passing run emitted one Gradio warning about rotation value `0` being absent from an update object's choices. No functional failure accompanied it. Treat it as a follow-up warning rather than evidence that rotation is broken.

No source fixes, dependency changes, model downloads, commits, or publication were performed. Unrelated staged workflow and documentation work that appeared during the review was preserved.

## Recommended implementation order

1. Fix F01 and add termination coverage in `tests/test_preprocessing.py` and `tests/test_drawing.py`.
2. Correct F02's scoring-mask contract, record the method change, and verify default image mode in `tests/test_drawing.py` and `tests/test_follow.py`. Assess existing recorded decisions before study analysis.
3. Fix F03's frame snapshot ownership and add an interleaving test in `tests/page/test_ui.py`.
4. Preserve partial generation results for F05, with record-loading and lineage coverage in `tests/test_session.py` and `tests/experiments/`.
5. Fix F04's numeric validation and worker status handling in the shared guide path, with tests under `tests/experiments/online_guides/`.
6. Fix F06's configuration bounds and add offline coverage in `tests/settings/` and `tests/experiments/hailo/`.

Run the affected test files directly and the full offline check after each relevant behavior change. For model-facing fixes, follow those checks with an explicitly authorized real integration. Update the call graph and traceability with the fixes under the repository's working agreement.

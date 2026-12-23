# Review of merged PRs 1–6

Review date: 22 December 2026. Repository: `sketchloop-ai`.

## Overall assessment

These PRs make useful, focused improvements. The public generator identity removes a private-method dependency, repeated
warm-up work is avoided, invalid numeric controls are rejected earlier, and drawing identity is checked when finishing
from a browser tab. The frame snapshot and guide dismissal changes also address concrete problems.

Please follow up on four medium-priority findings before treating this hardening work as complete. The camera rotation
change has a layout defect, shutdown still has gaps in worker ownership and completion, and the corner-ordering fix
still accepts an invalid ordering for some detected sheets. The merged snapshot passes all **352 offline tests**, so the
main improvement needed is stronger verification of the boundaries these PRs change.

The findings distinguish new behavior from older defects that remain partly fixed. They do not imply that all four
problems were introduced by these PRs. No high-priority production failure was established in this review.

## Scope and baseline

The review compared the individual merge changes, inspected their callers and tests, and checked the combined result
from `43c8cf4b24aac996e54eec110f35dd950915b0c6` through
`c93290669710bd8fcca221eeaf54f9dfd7fe871f`. The combined change contains 22 unique files, with 431 insertions and
146 deletions. Seventeen files contain implementation or browser assets, and five contain tests.

The local checkout was still at the pre-merge revision. Verification therefore used an isolated archive of the final
merge, with that archive's source first on `PYTHONPATH`, the project interpreter, and a separate Git index for the
publication checks. This avoids testing the older checkout while attributing the result to the merged PRs.

| PR | Change reviewed | Merge commit | Assessment |
| --- | --- | --- | --- |
| [1](https://github.com/shlomi1993/sketchloop-ai/pull/1) | Public `Generator.identity` and typing fixes | `187adb5` | Keep. Document the interface change and add a focused identity contract test. |
| [2](https://github.com/shlomi1993/sketchloop-ai/pull/2) | Idempotent warm-up, waiting-lasso gating, and a second sketch-epoch check | `84172fc` | Keep. Add runner/start-cycle regressions and complete the cancelled macOS CI job described below. |
| [3](https://github.com/shlomi1993/sketchloop-ai/pull/3) | Finite controls, backend cancellation, CLIP import errors, and Hailo cleanup | `1535723` | Keep. Expand boundary tests and consider preserving cancellation through the candidate adapters too. |
| [4](https://github.com/shlomi1993/sketchloop-ai/pull/4) | Shutdown waits, frame snapshots, guide dismissal, and stale-finish checks | `fa8a550` | Follow up on F02 and F03. The shutdown guarantee is incomplete. |
| [5](https://github.com/shlomi1993/sketchloop-ai/pull/5) | Page state, tab cleanup, pause labels, CSS, and camera rotation | `0dc32bf` | Follow up on F01 and add browser coverage for all supported rotations. |
| [6](https://github.com/shlomi1993/sketchloop-ai/pull/6) | Corner ordering, collapsed contours, and tilted-sheet hand coordinates | `c932906` | Follow up on F04. Keep the contour guards and shared tilt transform. |

All six PRs were confirmed merged. Their discussion timelines contained no review comments when inspected. PRs 7–14
are outside this report's scope.

## Prioritized findings

P2 means a correctness issue worth fixing in a focused follow-up. It does not establish a crash, data loss, or a failed
real-model run.

| ID | Priority | Area | Attribution | Evidence |
| --- | --- | --- | --- | --- |
| F01 | P2 | Camera focus-area preview at 90° and 270° | Defect in the new quarter-turn implementation in PR 5 | Reproduced with the merged JavaScript and CSS in headless Chrome. |
| F02 | P2 | Shutdown after Finish or replacing a drawing | Older lifecycle defect left outside PR 4's new waits | Reproduced on the parent and merged code with an injected blocking generator. |
| F03 | P2 | Startup wait completion and thread publication | PR 4's new wait does not fully establish its stated guarantee | Reproduced a timeout return and startup occurring after close. |
| F04 | P2 | Asymmetric perspective geometry | Older failure remains after PR 6's partial fix | Reproduced through the paper detector on a synthetic frame. |

### F01 — The rotated video and focus-area picker use different bounds

Locations: [`attachCamera()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/page/static/settings.js#L444-L461),
the [camera sizing rules](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/page/static/settings.css#L159-L165),
and [pointer normalization](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/page/static/settings.js#L763-L777).

**Trigger:** choose a 90° or 270° rotation while the settings page's camera focus-area picker is active.

The JavaScript swaps the picker's aspect ratio and rotates the video. The stylesheet still sizes the video's unrotated
element to 100% of the already-swapped picker. Rotating that element swaps its bounds again. The focus rectangle and
pointer coordinates continue to use the picker's bounds.

A headless Chrome fixture using the actual merged function and stylesheet, synthetic 640 × 480 video metadata, and a
400 px picker width produced:

| Rotation | Picker bounds | Transformed video element bounds | Bounds agree |
| --- | --- | --- | --- |
| 0° | 400 × 300 | 400 × 300 | Yes |
| 90° | 400 × 533.33 | 533.33 × 400 | No |
| 180° | 400 × 300 | 400 × 300 | Yes |
| 270° | 400 × 533.33 | 533.33 × 400 | No |

Chrome reports `object-fit: contain`, and the picker clips overflow. This creates a mismatch between the camera image's
placement and the overlay's normalized coordinates. A person dragging around the displayed paper can consequently save
a focus area that selects a different region when the application processes the frame.

**Requested change:** size and center the video so that its visible image fills the rotated picker with the intended
aspect ratio. One small solution is to swap the video's dimensions before a quarter turn. Rendering a correctly rotated
frame into a canvas would also work. Keep the overlay and pointer mapping in the same coordinate system.

**Acceptance test:** use a synthetic camera image with distinct markers at the four corners. For 0°, 90°, 180°, and 270°,
drag a rectangle around a known marker, save the configuration, and verify that preprocessing selects that marker.
Include a non-square camera frame. Merely checking for a `rotate(...)` style does not verify the crop.

### F02 — Finishing a drawing discards the source that owns its unfinished workers

Locations: [`_close_suggestions()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/controller.py#L150-L156),
[`finish_drawing()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/controller.py#L653-L664),
[`AppController.close()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/controller.py#L520-L540),
and the [retired-runner waits](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/suggestions.py#L640-L655).

**Trigger:** finish a drawing while its generator is still working, then close the controller or switch settings.

`finish_drawing()` calls `_close_suggestions()`, which sets `self._suggestions` to `None` and signals the source to stop.
It neither joins that source nor retains it for a later join. When `AppController.close()` subsequently runs, the new
wait only covers the source still in `self._suggestions`. The source from the finished drawing has already been lost.
The retired runners added by PR 4 are also owned by that discarded source.

An event-controlled fake generator reproduced this sequence:

1. Start generation and hold it inside `generate()`.
2. Call `finish_drawing(None)` while that work remains held.
3. Call `controller.close()`.
4. Observe that `generator.close()` has run while the candidate worker is still alive.

Observed result: `closed_while_generating = true`, `thread_alive = true`. The same result occurs on the pre-PR parent,
so this is a remaining lifecycle defect rather than a newly introduced regression.

The built-in image adapters provide additional serialization through their own locks. The demonstrated failure is at
the controller's replaceable-component boundary. An injected generator can have its resources released while a worker
still uses them, and the controller's shutdown comment promises stronger ordering than it provides.

**Requested change:** retain ownership of every closed suggestion source until its workers have stopped. Either join at
each drawing transition or collect closed sources in the controller and join them before releasing the shared generator.
Cover Finish, orientation/focus restarts, and replacement by another experiment, as well as Reset Suggestions.

**Acceptance test:** hold generation with an event, finish the drawing, and request controller close on another thread.
Assert that generator teardown happens only after the held worker is released and joined. Repeat with a reset before
Finish and with a newer drawing already open. Release all events in test cleanup.

### F03 — The new startup wait can return before startup has completed

Locations: [`GeneratorStarter.start()` and `wait()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/generator_start.py#L55-L73)
and their [shutdown caller](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/app/controller.py#L535-L540).

Two different interleavings remain:

- **Timeout:** `wait()` joins for up to 30 seconds and returns `None` whether the thread ended or remains alive. The
  controller then proceeds to generator teardown. A held synthetic startup with a 1 ms timeout reproduced a normal
  return while startup was unfinished and its thread was alive. The shorter timeout exercises the same branch without
  making a test wait 30 seconds.
- **Publication:** `start()` publishes `self._thread` under the lock, then calls `Thread.start()` after releasing it.
  Between those operations, `wait()` sees a thread whose `is_alive()` is false and returns immediately. A controlled
  interleaving that paused exactly before `Thread.start()` allowed close to run first, then observed startup after close.

The second reproduction returned `started_after_close = true`. The built-in adapters' locks cannot enforce the intended
order when startup begins after their close method has already returned. This interleaving requires concurrent library
calls. It was not observed during an ordinary browser session.

There is a related existing completion gap in
[`CandidateRunner.wait_until_stopped()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/candidates/runner.py#L342-L347):
it also ignores whether its timed join succeeded. The new suggestion-source wait clears the retired list afterward.

**Requested change:** make thread publication and startup atomic with respect to shutdown, and give the wait operation
an explicit completion result. On timeout, retain ownership and report that shutdown could not complete safely. Release
the model and clear retired handles only after confirmed completion. Starting the thread while holding the publication
lock, then joining after releasing that lock, avoids the specific publication window. A closing state should also
prevent later starts.

**Acceptance tests:** use events to cover startup already running, startup published but not started, successful join,
timeout, and startup failure. Assert resource-release order as well as whether the wait returned. Use short injected
timeouts so the tests remain fast.

### F04 — Four distinct corners can still form a crossed polygon

Location: [`order_corners()`](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/preprocessing.py#L242-L255).

**Trigger:** an asymmetric, strongly foreshortened sheet whose leveled points cannot be divided into the assumed top and
bottom pairs.

PR 6 ensures that each point is selected once. Sorting the top two and bottom two points independently does not ensure
that the resulting order follows the polygon's boundary. A convex sheet can therefore be reordered into a bow tie and
passed to the perspective transform.

This reproduction goes through the real paper detector with a synthetic image:

```python
import cv2
import numpy as np

from sketchloop.preprocessing import find_paper_corners, order_corners

# Render one convex white sheet on a dark table, entirely inside the camera frame.
frame = np.full((480, 640), 40, dtype=np.uint8)
quad = np.array([[584, 201], [599, 417], [57, 128], [474, 38]], dtype=np.int32)
cv2.fillConvexPoly(frame, quad, 240)
detected = find_paper_corners(frame)
assert detected is not None, "The synthetic sheet must have four detected corners"

# A perspective warp requires the corners to retain their cyclic order.
ordered, _ = order_corners(detected)
assert cv2.isContourConvex(ordered), "Corner ordering crossed the sheet's edges"
```

The final assertion fails on the merged code. The detector returns the four distinct points approximately
`[(596, 401), (583, 199), (474, 41), (82, 127)]`. The new ordering becomes
`[(82, 127), (474, 41), (596, 401), (583, 199)]`, which is crossed.

The pre-PR implementation also fails this frame, selecting only three distinct vertices. PR 6 improves its symmetric
test case but does not yet establish valid perspective geometry for this asymmetric case. The added test checks one
exact ordered list and does not check winding, convexity, or a resulting warp.

**Requested change:** preserve the convex contour's cyclic adjacency while choosing its starting corner and direction.
Validate that the chosen polygon has sufficient area and no crossed edges before applying the homography. An invalid
quad should take the existing fallback path.

**Acceptance tests:** include this detector-level frame, the PR's symmetric trapezoid, clockwise and counterclockwise
inputs, steep rotations, and nearly collapsed contours. Check distinct vertices, consistent winding, and preservation
of known ink marks through the warp, using a small geometric tolerance.

## Additional improvements

### Preserve cancellation consistently through candidate adapters

PR 3 correctly re-raises `GenerationCancelled` in the Diffusers backend. The
[`sketch-to-image` wrapper](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/candidates/generators/sketch_to_image.py#L141-L148)
and [`sketch-to-lines` pipeline wrapper](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/src/sketchloop/candidates/generators/sketch_to_lines.py#L237-L246)
still catch it as a general exception. An injected cancelling backend produced
`CandidateGenerationError: The image backend failed: Synthetic stop`, with `GenerationCancelled` only in its cause.

This behavior predates the PRs. The current runner ignores failures after it has closed, which limits the effect in the
normal Reset/Finish flow. As a lower-priority API consistency improvement, preserve the cancellation type through these
adapters and test the complete backend-to-adapter path. For the line adapter, this also avoids attaching a memory-retry
instruction to an intentional stop.

### Document the new public interface and update the call graph

Adding an abstract `Generator.identity` is a sensible change, and it makes existing custom subclasses without that
property fail at construction. Please record the interface decision and a short migration example, including what an
identity reports before model loading and how it relates to the identity stored in a generation result.

None of these six PRs changes documentation. The reviewed
[call graph](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/docs/call-graph.html)
does not describe the new startup wait or paired frame snapshot. Bring the ADR, architecture guidance, call graph,
requirements evidence, and status handoff into agreement with the behavior before the next publication. This follows
the repository's [working agreement](../../AGENTS.md) and the documented component boundary in
[ADR 0015](../decisions/0015-abstract-base-classes-for-components.md).

### Keep verification claims reproducible

The PR descriptions report clean Pyright results for selected files. Those results were not independently reproduced
here, and the repository check does not run Pyright. Record the tool version, selected paths, and exact command when
using that result as acceptance evidence. Introducing a permanent type-checking gate remains a separate repository
decision, as ADR 0015 specifies.

PR 2's removal of repeated warm-up is supported by code inspection and its adjusted test. The reported real-model
latency improvement was not remeasured in this review. A model timing claim should identify mode, dimensions, warm-up
treatment, sample count, and the tested revision.

## Regression coverage to add

The five changed test files add three new test functions and adapt existing tests. The new functions cover a non-finite
control case, the tilted hand check, and the combined corner/contour case. Most new lifecycle and browser branches have
no dedicated regression in these PRs.

The global [candidate-worker cleanup fixture](https://github.com/shlomi1993/sketchloop-ai/blob/c93290669710bd8fcca221eeaf54f9dfd7fe871f/tests/conftest.py#L41-L70)
is useful, but it can clean up a worker that application shutdown failed to join. Tests of shutdown must assert the
application's ordering before fixture teardown.

| PR | Focused tests that would materially improve confidence |
| --- | --- |
| 1 | Verify public identity on the fake and injected real-backend adapters. Check that it agrees with output provenance and remains available without loading weights. Include the inherited T2I adapter. |
| 2 | Test both adapters under repeated and concurrent `start()`, successful close/restart, and failed warm-up/retry. Hold `_fit_pool()` with an event, change the sketch epoch, then assert that no old candidate enters the pool. Test a waiting lasso with strokes while the newest preview has none. |
| 3 | Parametrize NaN, positive infinity, and negative infinity across bounds, defaults, and requested controls. Inject cancellation. Simulate missing CLIP imports and Hailo startup failure without loading models or using hardware. |
| 4 | Cover F02/F03, multiple reset runners, replacing the newest frame while it is being encoded, and one dismissal per click on overlapping guide pieces. Assert that the paired raw frame and encoded frame contain the same synthetic image. |
| 5 | Submit Finish from an old drawing and another experiment, then verify the current drawing's state, prompt, and capture count are unchanged. Check hidden-image clearing, session removal from both tab maps, pause-label refresh after each restart, and the four-rotation browser crop test. |
| 6 | Cover F04 and render a tilted synthetic sheet with hand centers at known paper/table locations. Exercise both tilt signs, focus cropping, and camera rotations. Check resulting geometry rather than only a shared helper's output. |

Use injected clocks, events, fake pipelines, and synthetic images. These cases can remain offline. Keep native camera,
real model, and Hailo verification in their explicitly invoked integration tier.

## Verification performed

| Check | Result and limits |
| --- | --- |
| Full check at merged commit `c932906` | `scripts/check.py --all` passed: publication guard, Python syntax, TOML, Markdown links, Ruff, and 352 offline tests in 22.90 s, using the project interpreter on Python 3.14. |
| Report and handoff check | The normal `scripts/check.py` passed all file checks and 276 sanity tests in 10.44 s on the existing local checkout. The merged-code result above comes from the separate reviewed snapshot. |
| Initial sandbox run | Localhost socket binding was restricted, causing three failures and three setup errors. The rerun with local socket access passed all 352 tests. These initial results are environment restrictions, not reported code findings. |
| Finish followed by close | Event-controlled fake generator reproduced teardown while its worker remained alive, on both the parent and merged code. |
| Startup waits | Reproduced normal return while startup remained held, and a published-but-unstarted worker beginning after close. |
| Geometry | Reproduced an invalid ordering through the actual paper detector. Confirmed that the parent also mishandled the same synthetic frame. |
| Browser rotation | Headless Chrome used the actual merged function and stylesheet in an isolated fixture. Measured all four rotations with synthetic video metadata. This was a layout probe, not a full settings-page or webcam integration. |
| Cancellation | An injected backend confirmed that the image candidate adapter still wraps cancellation. |
| GitHub CI | The PR 1 merge's [push check](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50985093228) was successful. The PR 2 merge's [push check](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50986719231) was marked failed. Its five completed test jobs passed, while its macOS/Python 3.11 job was cancelled with no steps. The log request returned no log artifact. The merge checks for PRs 3–6 were still queued at the final inspection. |
| Hardware and static typing | Real camera/model generation, Hailo hardware, and Pyright were not run. No real-model speed or image-quality conclusion is drawn from the offline tests. |

The review used synthetic artifacts and read-only GitHub requests. It did not send messages to the developer, modify
runtime source, commit, or push changes.

The PR 2 workflow result provides no failing assertion to attribute to the patch. Its cancelled job's cause remains
unresolved. Please obtain a completed macOS/Python 3.11 check, and completed final-merge checks, before claiming the
combined changes passed the full CI matrix. The local Python 3.14 result alone does not establish that matrix.

## Requirements and next actions

| Requirements | Review outcome |
| --- | --- |
| R01, independent capture/preprocessing | F01 and F04 affect the input region and geometric correctness. PR 6's hand-coordinate change is useful but still needs broader integration coverage. |
| R02, R03, R08, replaceable generation and controls | Public identity and finite validation improve the contract. F02/F03 expose lifecycle assumptions that injected components should not have to repair. Cancellation and interface documentation are follow-ups. |
| R06, R07, S01, S04, recorded guided drawing and UI | Drawing-identity guards and consistent frame snapshots improve record integrity. Correct crop coordinates, valid warps, and orderly drawing transitions remain important before the pilot. |
| R09, R10, evaluation and reusable deliverables | The merged offline suite passes. Add the focused regressions and update the durable documentation. Real camera/model confirmation remains separate. |

Suggested order for small follow-up changes:

1. Correct the quarter-turn camera layout and add the marker-based browser regression for F01.
2. Retain closed suggestion sources across drawing transitions and establish confirmed shutdown completion for F02/F03.
3. Preserve corner adjacency and add detector/warp regressions for F04.
4. Complete the contract, cancellation, and remaining regression coverage, then update the ADR, call graph, and handoff.
5. Run the real-camera/model pilot on the resulting revision and record the conditions and remaining limitations.

This report is review evidence and a repair plan. The implementation fixes above remain outstanding.

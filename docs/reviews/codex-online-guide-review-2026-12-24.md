# Codex online guide review

Date: 2026-12-24  
Reviewed baseline: `fb578ce`, with the concurrent warning-popup and shortened provider-warning changes in the worktree.  
Scope: the experimental Codex guide, its shared Claude implementation, controller and page integration, settings, records, and offline tests.  
Disposition: keep it an owner-only experiment and fix visibility, interaction clarity, and lifecycle gaps before treating it as a dependable live guide.

This is a separate, parallel review of the owner's online-guide exploration, a bounded T07 review covering R03, R06 to R09, S01, and S05. The reviewer changed only this report. The live server, browser, camera, and trial artifacts were not used. No real CLI session, remote model, or paid service was started. Concurrent improvements in the main session need their own verification against the findings below.

During this review, the owner explicitly changed the desired behavior: keep the current Codex proposal visible while the person continues drawing, and consider replacement after they pause. Ordinary changes to physical strokes must therefore not cause immediate disappearance. This supersedes that aspect of the earlier hide-on-mismatch decision. The main session is implementing this behavior and tracking changes in parallel. The owner's separate popup-close alignment request and live-server port changes are outside this report's implementation scope.

## Assessment

The component boundary is useful. `GuideSuggestions` adapts a `Guide` to the application, and neither the controller nor the page names Codex. The transport keeps subprocess details out of the drawing loop. Native images and derived overlay masks are distinct artifacts, remote results are explicitly not replayable, and a refused image is not replaced by synthetic output.

The current design is a whole-sketch concept assistant. It is not a region-specific lasso assistant, a real-time observer, or a study-ready replacement for the local hidden-image workflow. Its first response is a vector concept, followed by a slower pencil-image refinement. The existing tests passed, but additional synthetic probes confirmed five defects or workflow inconsistencies. They are experimental-mode issues, not evidence that the default local study path is broken.

## What circling means in this mode

| Control | Actual behavior with Codex | What the person should understand |
| --- | --- | --- |
| Drag a circle on the large sketch | The page still draws a lasso and sends its points. `GuideSuggestions.reveal_in_lasso` refuses it with “The guide suggests on its own when you pause. Press Suggest to ask now.” | The circle does not limit Codex's attention, choose a part, request an edit, or get sent as a region to the model. This affordance should be removed in guide mode. |
| Left click a colored suggestion | The browser presents a pointer/ripple, but `GuideSuggestions.show_next_at` returns `None`. | Unlike hidden-image pieces, a left click does not ask for an alternative. Use Suggest. |
| Right click a colored suggestion | The guide hit-tests its placed lines or mask, removes the whole matching concept, and receives a dismissal event. | This is an explicit dismissal of a proposal, not a finding that it was followed or rejected as a design. |
| “Circle the next part” / `candidates.propose_areas` | Implemented by `HiddenImageSuggestions`, which circles and reveals a part of a hidden image. The settings editor shows it only for the image approach and omits it when saving a guide form. A hand-written guide configuration can retain the key, but the guide does not use it. | This option has no Codex behavior. It should not be described as a guide capability. |
| Drag a rectangle on the camera view | Sets `ui.focus_area`, cropping the camera image before paper extraction. Changing it during an open drawing asks for confirmation, ends that drawing as restarted, and creates a fresh guide for the next drawing. | This selects where the paper is in the camera picture. It is not a design region. The Initial prompt is kept, while the new drawing starts with new guide state and empty Guidance. |

Relevant paths: [GuideSuggestions](../../src/sketchloop/app/suggestions.py#L161), [page gesture handling](../../src/sketchloop/page/ui.py#L952), [lasso browser layer](../../src/sketchloop/page/static/ui.js#L163), [camera focus change](../../src/sketchloop/page/static/ui.js#L527), [drawing restart](../../src/sketchloop/app/controller.py#L236), and [settings approach filtering](../../src/sketchloop/page/static/settings.js#L571).

## The implemented flow

1. `configs/codex.toml` selects `debug.guide = "codex"`. The fake image backend and fake candidate generator in that file are unused image-pipeline scaffolding. They do not replace a failed Codex result with fake AI output.
2. `cli/serve.make_guide_factory` requires temporary runs, finds the registered guide, and builds a factory. An AI drawing receives `GuideSuggestions`; a no-AI drawing receives no guide. The controller also refuses remote guides in AI study drawings unless its caller explicitly enables the temporary-debug exception.
3. The guide receives the extracted paper canvas through `draw_overlay(canvas)`. It normalizes lighting and keeps the newest view. Raw camera frames are not the guide's image input. Initial and Guidance prompts, page events, proposal names and bounds, and carried notes accompany model turns.
4. A **quick** turn sends one full-paper coordinate view, with the optional grid. Image generation and the code-mode host are disabled. The reply supplies curved SVG paths, polylines, or ellipses for a connected concept.
5. A **refine** turn resumes the same Codex session, adds a plain close-up reference, and enables image generation. The prompt requests one native pencil completion of the same concept. The image is normalized and registered against the original pencil anchors, repeated physical ink is subtracted, and the remaining strokes become a colored overlay.
6. **Observe** turns keep or replace a concept from later snapshots without image generation. A new accepted vector concept can queue another refinement. Suggest, Guidance, and Reset request a new quick concept. A new human action invalidates an obsolete turn, with active local cancellation specifically implemented for refinement.
7. In the reviewed baseline, every display verifies placement on the current paper view. A failed fit hides the overlay. Physical ink and occluders are masked out of its displayed pixels. This is display behavior, not an S02 acceptance decision. The new owner requirement above changes the policy for ordinary drawing progress.

The baseline uses `codex-completion-v4`, `codex-image-v3`, and `codex-tracking-v1`. Quick and observe responses use the configured model, whose code default is `gpt-6-sol`, with low reasoning effort. The native image model is not pinned or separately selected by this application. The model catalog is queried by the running application, not verified by this review.

Previously documented trials took about 14.5 to 15.6 seconds for an outline, followed by roughly 47 to 58 seconds for its pencil refinement. Those measurements come from [the existing design note](../design/ai-guided-sketching.md#faster-preview-and-verified-live-placement), not a new measurement in this review. Lowering the guide's idle interval does not make native image generation faster.

## Options and actions

| Option or action | What it actually changes | Limitation or design choice |
| --- | --- | --- |
| Initial prompt | The drawing's fixed design intention, passed to the guide. | It is locked while the drawing is open. A different task needs a new drawing. |
| Guidance + Send | Saves Guidance in the drawing and queues a guide event. | A pending refinement is cancelled locally and its stale result discarded. A pending quick response can still take its remaining time before being discarded. |
| Suggest | Requests another quick concept for the current sketch. | It is global, not attached to a circle. Existing concepts still have the minimum display guard. |
| Reset Suggestions | Removes current proposals and queues a reset event. | It is a visual reset, not a fresh Codex conversation. The CLI session and carried notes remain. It also does not recover a guide that already stopped after repeated failures. |
| Pause Suggestions | Stops subsequent model turns and retains existing proposals. | An already running request can finish and apply its reply. This is the documented shared-guide behavior, distinct from pausing local diffusion at a denoising step. |
| Finish Drawing | Ends the drawing and asks the guide to stop its owned local work. | See G02 and G03 for startup and final-log gaps. Stopping a local process cannot guarantee that already submitted remote work is undone. |
| Camera Stream / Record | Both supply the webcam preview. Record additionally keeps research frame pairs locally. | These are camera/recording controls, not provider-upload controls. They do not change the guide's remote-processing policy. |
| Camera Off or a stale camera | Stops new browser camera frames or makes them unavailable to the preview. | The guide retains its last canvas. Its idle scheduler has no frame-age input and can keep taking turns from that old view. Explicit Pause stops future guide turns. |
| Source, orientation, rotation, focus area | Changes which image becomes the paper canvas and how it is framed. | Orientation and focus-area changes can restart the open drawing. These controls do not select a semantic design part. |
| Paper width and height | Changes the guide's coordinate canvas. | Tracking and extraction tolerances remain hard-coded pixel distances. Behavior at other resolutions was not measured here. |
| `guide_model` / `guide_command` | Selects the subscription model and executable. | Model availability and CLI feature compatibility depend on the actual installation. `list_models` queries `codex` on PATH, even when a custom `guide_command` is configured. |
| `guide_idle_seconds` | Time after a completed turn before an unchanged view is considered again. Default 15 seconds. | It is not a maximum request latency or a camera-staleness deadline. |
| `guide_min_turn_seconds` | Minimum time after a completed turn before another changed-view turn. Default 2 seconds. | Events and queued application notes bypass this wait. |
| `guide_max_suggestions` | Shared cap and prompt parameter. Default 3. | Codex deliberately accepts one coherent replacement concept through `reply.show[:1]`. Values above one do not create several independent alternatives, making `1/3` an unhelpful presentation. |
| `guide_grid` | Adds a coordinate grid to the image the guide receives. | It does not appear in the participant's sketch. |
| Show what the guide sees | Shows a debug composite below the experimenter controls. | `show_latest_turn` actually composites the newest observed canvas, not the exact saved frame sent to the most recent request. The display refreshes on a completed-turn change. Inspect `guide/frame-*.png` for the actual recorded turn input. |
| Sketching light | Shows the last model judgment of drawing/pausing. | It is delayed snapshot judgment, not current hand detection. |
| Suggestions as lines, pool size, batch size, lasso and automatic-circling controls | Hidden-image workflow settings. | They do not tune Codex's concept generation, native-image latency, or live tracking. Some inactive settings still affect validation, as G05 demonstrates. |
| Temporary runs | Keeps SketchLoop's trial records in a directory removed when the server stops. | Codex's session/generated-image files and provider retention are separate. It is not a promise that all copies are deleted. |

## Confirmed findings

P2 here means a reproducible defect or inconsistency in the owner's experimental guide workflow. No participant-study severity is inferred from these examples.

| ID | Priority | Finding | Requirements |
| --- | --- | --- | --- |
| G01 | P2 | Valid thin drawing components disappear from tracking, immediately hiding proposals and delaying refinement | R01, R07, R09, S01 |
| G02 | P2 | Closing during transport construction can allow a request to start after close returns | R07, R08, S05 |
| G03 | P2 | Closing does not flush dismissals, resets, or later tracking changes to the guide log | R06, R09 |
| G04 | P2 | Guide mode exposes a lasso and clickable-piece behavior that it does not implement | R03, R07, S01 |
| G05 | P2 | An inactive candidate-pool constraint rejects an exposed guide camera setting | R03, R07, R08 |

### G01: thin drawing components can make a useful proposal disappear

**Locations:** [find_drawing_ink](../../src/sketchloop/experiments/online_guides/codex_guide.py#L215), [CodexGuide._place](../../src/sketchloop/experiments/online_guides/codex_guide.py#L855), and [phase selection](../../src/sketchloop/experiments/online_guides/codex_guide.py#L807).

`find_drawing_ink` rejects every component whose longest bounding-box side is at least twelve times its shortest side. It applies this test everywhere, including the middle of the paper. A legitimate long horizontal or vertical pencil line is therefore discarded as though it were a page edge. Small changes in apparent line thickness can also cross that boundary.

**Reproduced:** a synthetic interior horizontal line from `(160, 180)` to `(340, 180)` produced zero tracking pixels. A shallow wave through `(180, 150), (210, 142), (240, 150), (270, 142), (300, 150)` produced 349 tracking pixels at an apparent width of two pixels and zero at one pixel. With an accepted vector proposal over those views, the visible overlay alpha changed from 304 pixels to zero immediately. The shape coordinates did not move. `describe().shown` still reported one proposal.

The counter mismatch follows from `shown = len(_suggestions)`, while `_place` can strip all visible geometry. The hidden preview also made `_describe_turn` choose observe while `_refinement_pending` remained true. The person can therefore see no suggestion while the UI still reports an active concept, and an otherwise due pencil refinement can wait for tracking to recover.

This demonstrates a failure mode compatible with flickering suggestions. It does **not** establish the exact cause of the owner's concurrent live report, which the main session is investigating independently.

**Small fix:** distinguish likely page-edge artifacts by their location and supporting geometry rather than rejecting all long, thin interior components. Test stable extraction across small thickness/contrast changes. Under the owner's revised requirement, preserve the current concept during drawing and defer replacement decisions until a pause. Treat ordinary stroke changes as progress, separate from genuine camera movement or loss of the paper. Report hidden/tracking-lost state separately from an active proposal, and keep phase state distinct from transient display masking.

**Regression checks:** interior straight strokes, shallow waves at adjacent apparent widths, stable-paper brightness/sampling changes, genuine paper motion and occlusion, and a pending refinement whose preview temporarily loses placement.

### G02: close can miss a transport that is still being constructed

**Locations:** shared [_ask](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1128), [close](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1366), and [SuggestionSource.wait_until_stopped](../../src/sketchloop/app/suggestions.py#L154).

`_ask` assigns `_process` only after the factory returns. `close` marks the guide closed, samples `_process`, kills it if present, and waits a bounded time for the threads. There is no closed-state recheck between construction and `ask`. `GuideSuggestions` inherits a `wait_until_stopped` implementation that always returns true.

**Reproduced:** a fake transport factory was held on an event. Calling `guide.close(wait_seconds=0.01)` returned while the guide thread was still alive, without a process being killed. `GuideSuggestions.wait_until_stopped(0)` reported true. Releasing the factory then started its fake `ask` with `guide._closed` already true. The probe released all events and joined its threads, and started no CLI or HTTP server.

The normal Codex constructor probes `--version`, so construction is a real interruptible phase, not only a test seam. A Finish or drawing restart at that point can leave old work running after the application considers that source stopped.

**Small fix:** synchronize transport registration and close, recheck closed/cancelled state after construction and before asking, and close a newly constructed transport instead of starting a late request. Expose actual worker completion through `GuideSuggestions.wait_until_stopped`. Keep native waits outside the page's long-held locks.

**Regression checks:** close during a blocked constructor, close immediately before transport execution, and controller cleanup retaining a guide handle while its worker remains alive.

### G03: final interaction evidence can remain only in memory

**Locations:** [_end_suggestion](../../src/sketchloop/experiments/online_guides/claude_guide.py#L968), [_save_log](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1215), and [close](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1366).

The guide writes `guide.json` after model turns. Right-click dismissal, Reset, and tracking visibility transitions update the in-memory log, but close does not write a final copy. A paused guide, or Finish before another completed turn, can therefore retain an earlier record of what was displayed and dismissed.

**Reproduced:** a synthetic proposal was saved, the guide was paused, the proposal was dismissed by a hit at `(240, 200)`, and the guide was closed. Memory recorded `removed_reason = "dismissed"`. The saved proposal still had no removal reason and `removed_at_seconds = null`. This was a temporary synthetic drawing, not an inspection of trial data.

**Small fix:** atomically flush the final log after worker termination, including removals and tracking changes. If page-action timestamps are later needed for analysis, record them as explicit events when they occur, rather than relying only on their text appearing in a future model turn.

**Regression checks:** paused dismissal followed by Finish, paused Reset followed by Finish, and a final tracking-visibility change with no subsequent model turn.

### G04: the large-sketch lasso is a misleading guide-mode affordance

**Locations:** [build_study_drawing_outputs](../../src/sketchloop/page/ui.py#L267), [syncLassoLayer](../../src/sketchloop/page/static/ui.js#L163), [GuideSuggestions](../../src/sketchloop/app/suggestions.py#L207), and [reveal_calmly](../../src/sketchloop/page/ui.py#L920).

The page marks every open AI sketch with the lasso class, including guide mode. The browser then installs the same pointer canvas, crosshair, drag path, and click feedback used for hidden-image reveals. The guide rejects lassos and ignores left-click replacement. Its refusal becomes participant-status text, which is normally hidden behind the help popup. The person can perform a convincing-looking region operation without receiving a region-specific result or an obvious explanation.

**Reproduced:** constructing page outputs for an AI drawing with `CandidateStatusView(guided=True)` yielded `sketch_view.elem_classes == ["lasso"]`. The existing shared guide integration test also passed its explicit check that the controller rejects a lasso with `GUIDE_LASSO_MESSAGE`. Browser listener installation and hidden-status presentation were confirmed by source inspection, without opening a browser.

**Small fix:** distinguish guide interaction from lasso interaction in the shared page contract. Keep right-click dismissal for guides, but disable left-drag lasso construction and misleading left-click replacement/ripple behavior. Retain clear Suggest and Guidance instructions. Implementing actual region-guided Codex requests would be a separate feature and decision, not a relabeling of the camera crop.

### G05: inactive pool validation rejects guide camera pacing

**Locations:** [check_candidate_settings](../../src/sketchloop/settings/config.py#L324), [relevant settings](../../src/sketchloop/settings/files.py#L160), and [listed guide settings](../../src/sketchloop/settings/listed.py#L66).

The guide settings editor exposes `ui.capture_interval_seconds`, but hides candidate-pool settling controls. Startup and settings-file validation nevertheless require `candidates.settle_seconds >= ui.capture_interval_seconds`, even when `debug.guide` replaces the pool completely.

**Reproduced:** guide settings with temporary runs and a two-second camera interval were rejected with `candidates.settle_seconds must be at least ui.capture_interval_seconds (2.0), got 1.75`. The rejected settling value was the inactive default. This is reachable through the guide form because only settings relevant to its method are written.

**Small fix:** apply pool relationships only when hidden-image suggestions are selected. Continue validating the type and shape of configuration, and preserve the same settling constraint in image mode.

**Regression checks:** loading and round-tripping a guide form with a two-second camera interval succeeds, while the corresponding hidden-image configuration still requires a sufficient settling interval.

## Design choices and open risks

These points are important for deciding the next iteration, but are not additional reproduced defects in the table above.

- **Whole concept versus incremental coaching:** Codex deliberately completes several coordinated parts so the slow image is worth waiting for. That is the owner's debug exploration in [ADR 0036](../decisions/0036-experimental-cli-guides.md), not proof that a full-object overlay satisfies the study's desired interaction. Evaluate inspiration, fidelity, and whether the person retains meaningful choice separately.
- **Snapshot judgment versus live activity:** the model judges the frame sent at the start of a turn. A fifty-second refinement cannot know that drawing began after submission. The baseline `_apply_reply` uses the returned judgment, not an independent current-activity signal. Pixel masking helps preserve actual ink, but does not establish that a new concept is timely. The revised owner requirement calls for retaining the current proposal through drawing and deciding on replacement at a pause. Record input age and check late replies against that current activity state.
- **Refusal budget:** image-alignment refusals are successful parsed replies with held notes. They can queue another refine turn immediately and do not increment the three-failure stop counter. Decide a bounded repair budget per concept, then keep the usable outline and wait for Suggest or Guidance rather than repeatedly spending long turns without a visible change.
- **Visibility needs an explanation:** the baseline ten-second minimum protects a stored concept from replacement, but does not guarantee ten seconds of visible pixels when placement fails. The owner now requires stronger persistence during drawing. Separate that persistence policy from genuine placement failure, and show quick/refine/observe and elapsed input age separately from a misleading capacity fraction.
- **Current-frame privacy controls:** the launch guard, temporary-debug requirement, provider notice, disabled shell/browser/app features, and removal of API-key variables are valuable. They do not establish provider retention, prove remote work was cancelled, or make the native image generator reproducible. Camera Off, Pause Suggestions, Finish, local recording, and deletion have different meanings that should remain explicit.
- **CLI compatibility:** the implementation depends on Codex JSON event shapes, feature flags, session resume, and generated-image directories rather than a pinned public Python API. The fake command tests argument construction and parsing, not continued compatibility with every new CLI version or subscription model. Keep a small explicitly invoked real integration check when changing that contract.
- **Extending to other OpenAI models:** the current seam swaps a Codex CLI model, not the native image provider independently. A direct API transport, another image model, streaming tokens, or a new regional guide would need an explicit transport/capability contract and a separate privacy, credential, cost, and provenance decision. No new provider or dependency is needed for the five fixes above.
- **Research records:** `guide.json` is deliberately separate from `drawing.json`, and guide artifact files are not part of `list_drawing_images` checksum validation. The model's removal reasons and the person's dismissal are not the local hidden-image follow detector. Do not include them as interchangeable S02 measures or claim exact replay.
- **Inheritance:** `CodexGuide` reuses scheduling, reply parsing, event handling, and tracking hooks from `ClaudeGuide`. This kept the experiment small. It also means shared fixes affect both providers, and deleting Claude's implementation removes Codex. Extract a neutral shared loop only if additional implementations or independent maintenance justify it.

## Verification and next action

The complete existing guide suites passed offline:

```sh
sketchloop-ai-venv/bin/python -m pytest -n 2 tests/experiments/online_guides/test_codex_guide.py tests/experiments/online_guides/test_claude_guide.py
```

Result: **42 passed**. Those suites use fake commands and synthetic fixtures. They did not open a browser, request a camera, or start a web server. Additional in-process probes reproduced G01 to G05 as described above. The publication guard passed and all 24 local Markdown link targets exist. The full repository suite was not repeated during the live trial because it includes server/browser tests, which are outside this isolated review's allowed execution scope. No runtime fixes or new committed regression tests are included in this report.

For a compact reproduction of the tracking-map discontinuity:

```python
import cv2
import numpy as np

from sketchloop.experiments.online_guides.codex_guide import find_drawing_ink

points = np.array([[180, 150], [210, 142], [240, 150], [270, 142], [300, 150]], np.int32)
for thickness in (2, 1):
    canvas = np.full((360, 512), 255, np.uint8)
    cv2.polylines(canvas, [points], False, 70, thickness)
    print(thickness, np.count_nonzero(find_drawing_ink(canvas)))
```

Baseline result: `2 349`, then `1 0`. The main session is independently implementing the owner's persistence requirement and investigating the live disappearance report. Re-run this probe against its proposed fix before considering G01 resolved. Check sustained visibility during drawing, a pause before replacement, and genuine loss of placement as separate cases.

**Exact next action:** finish the bounded persistence and visibility fix in the main session, checking thin-stroke stability, continued drawing, pause-based replacement, and genuine paper movement separately. Then remove the guide-mode lasso affordance. Follow with separate small fixes for transport shutdown, final log flush, and inactive settings validation. Update the call graph and decisions for any durable interface change, and obtain the repository's fresh commit approval only when a concrete commit sequence is ready. The review itself requires no server restart or interruption of the live trial.

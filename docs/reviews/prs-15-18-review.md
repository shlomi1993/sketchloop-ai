# Review of PRs 15–18

Review date: 23 December 2026. All four PRs were open at the final inspection.

## Recommendation

PRs 15, 17, and 18 address the earlier camera-layout, corner-ordering, and cancellation findings. Their focused tests
passed independently, and the combined changes passed the full repository check with **357 offline tests**.

**Request one further change to PR 16 before merging it:** propagate its new shutdown failure result through the CLI.
The controller now correctly retains workers and keeps the generator open on timeout, but the CLI ignores that result,
deletes temporary runs, and proceeds to start another controller when settings are switched. This leaves the timeout
case incomplete in the actual application flow.

The remaining recommendations concern regression coverage and documentation. They are distinguished from the runtime
finding below. GitHub CI was still queued for all four reviewed heads, so the local checks do not establish completion
of the cross-platform matrix.

## Reviewed revisions

Each PR targets the same base, `c93290669710bd8fcca221eeaf54f9dfd7fe871f`. Individual checks used separate snapshots of
that base with only the named PR applied. The combined check applied all four patches in numerical order. They applied
cleanly. A final metadata refresh confirmed that none of the four heads changed during review.

| PR | Reviewed head | Assessment |
| --- | --- | --- |
| [15 — camera quarter turns](https://github.com/shlomi1993/sketchloop-ai/pull/15) | `5f77a5d8cb253400f353d910393c4146a1de62d3` | Accept the implementation, subject to CI. Tighten the saved-rotation regression as described below. |
| [16 — shutdown ownership](https://github.com/shlomi1993/sketchloop-ai/pull/16) | `57d065d77932a5ce66a651f419bf73dbed5bf856` | Request changes for F01. Keep the new worker ownership and explicit completion results. |
| [17 — convex corner ordering](https://github.com/shlomi1993/sketchloop-ai/pull/17) | `b381cc435a6cf39fccede13b49dfb79b0b57be49` | Accept, subject to CI. The earlier asymmetric detector frame is now covered. |
| [18 — cancellation and contracts](https://github.com/shlomi1993/sketchloop-ai/pull/18) | `e3d272a28e64a43c6359942a288383d80baa791f` | Accept the cancellation changes, subject to CI. Coordinate the shutdown documentation with PR 16 and strengthen the identity assertion. |

## F01 — P2 — The CLI ignores an unsuccessful controller shutdown

Relevant code:

- [`AppController.close()` returns a completion result](https://github.com/shlomi1993/sketchloop-ai/blob/57d065d77932a5ce66a651f419bf73dbed5bf856/src/sketchloop/app/controller.py#L523-L554).
- [`serve_drawing_page()` ignores that result and removes temporary runs](https://github.com/shlomi1993/sketchloop-ai/blob/57d065d77932a5ce66a651f419bf73dbed5bf856/src/sketchloop/cli/serve.py#L216-L225).
- [`launch_ui()` continues the settings-switch loop](https://github.com/shlomi1993/sketchloop-ai/blob/57d065d77932a5ce66a651f419bf73dbed5bf856/src/sketchloop/cli/serve.py#L247-L254).

**Trigger:** a settings switch occurs while startup or generation outlasts the controller's shutdown wait.

PR 16 makes `close()` return `False` when a worker remains alive. In that case it deliberately retains the source and
skips `candidate_generator.close()`. This is the correct protection at the controller boundary.

The existing CLI caller still treats every return as successful shutdown:

1. `serve_drawing_page()` calls `controller.close()` without inspecting its result.
2. It removes the temporary runs directory when that mode is enabled.
3. It returns normally to `launch_ui()`.
4. A pending settings request triggers `free_device_memory()` and another `serve_drawing_page()` call.

No retry or cleanup owner is registered for the old controller. The replacement can therefore start while the old
backend or device worker remains open. Cache cleanup does not substitute for closing that backend. The new warning
in `close()` informs the terminal but does not control the application's next action.

### Reproduction performed

A probe executed the real `launch_ui()` and `serve_drawing_page()` functions with a fake page entry point, one pending
settings switch, temporary runs enabled, and fake controllers returning `False` then `True` from `close()`.

Observed results:

```text
first_close_result: false
launches: 2
first_temporary_root_exists: false
free_memory_calls: 1
```

The new controller test separately establishes that a held worker can produce the `False` result. Together, these
checks expose the missing caller handling. The CLI probe used fake controllers and did not run a real model.

### Requested fix

Carry unsuccessful shutdown through `serve_drawing_page()` and `launch_ui()`. A failed close must prevent starting the
replacement controller until the previous generator is safely closed. Keep an explicit owner for unfinished cleanup
and preserve temporary storage until cleanup completes. Define whether the command waits again or exits with a clear
failure, and ensure that resources eventually receive their close call.

The existing observer executor is already shut down when `close()` returns `False`, so resuming ordinary work on that
controller would also need an explicit lifecycle policy.

### Acceptance tests

- Make the first controller return `False` during a settings switch. Assert that no replacement controller is made and
  no success-path cache cleanup occurs before confirmed teardown.
- Enable temporary runs and assert that their directory remains available while cleanup is outstanding.
- Release an event-controlled worker, complete cleanup, and assert exactly one generator teardown before replacement.
- Update the existing CLI close mock to return `True` on the successful path. It currently records a call and returns
  `None`, which cannot verify the new boolean contract.

This is a remaining integration gap in PR 16's fix. The controller-level ownership improvement should be retained.

## Assessment of the earlier findings

The previous [PRs 1–6 report](prs-1-6-review.md) remains historical evidence for the reviewed merged revision. These new
PRs address its findings as follows:

| Earlier finding | Follow-up | Review result |
| --- | --- | --- |
| F01, quarter-turn camera bounds | PR 15 | The new layout swaps the video dimensions before rotating and centers it within the picker. The four-rotation marker test passed in headless Chrome. |
| F02, discarded workers after Finish/reset | PR 16 | Closed sources are retained by the controller. Its event-controlled regression covers reset, Finish, a newer drawing, timeout, and successful later teardown. The component-level failure is addressed. |
| F03, startup publication and ambiguous waits | PR 16 | Startup is published under the lock after the thread starts. Waits return explicit completion and keep outstanding handles. Startup timeout, failure, and post-close refusal tests passed. F01 above covers the remaining caller obligation. |
| F04, crossed asymmetric corners | PR 17 | Cyclic sorting preserves boundary adjacency. The earlier detector-level synthetic frame, reversed input, steep rotations, convexity checks, and an ink-mark warp check pass. |
| Cancellation wrapped by candidate adapters | PR 18 | Both adapters now re-raise `GenerationCancelled` before their general error handler. The focused suites preserve both cancellation and ordinary backend-error behavior. |
| Identity and call-graph documentation | PR 18 | The public identity contract and paired frame snapshot are described. The shutdown description depends on PR 16 and should include its timeout outcome. |

## Further improvements

### PR 15 — Persist and read back the rotation in the crop regression

The browser regression is useful, but its current scope is narrower than the PR's end-to-end description. It extracts
`layoutCamera()`, `findPointer()`, and `findDraggedArea()`, then uses a proxy element to locate the marker. It does not
exercise `attachCamera()` reading the draft's rotation.

More importantly, the [save/crop loop](https://github.com/shlomi1993/sketchloop-ai/blob/5f77a5d8cb253400f353d910393c4146a1de62d3/tests/page/test_settings.py#L202-L216)
saves only `focus_area`. It then rotates the source image using the loop's `rotation` variable instead of the saved
configuration. A failure to persist `ui.rotation` would therefore be invisible to this test.

Set the rotation in the submitted form, assert its saved value, and drive preprocessing from that read-back value.
Also exercise the draft-to-layout path at least once, including changing between a quarter turn and 0°/180°. Keep the
current fast layout test as component coverage. A synthetic video source with visible corner markers can provide
broader coverage without a physical camera.

No remaining defect in the new layout function was established during this review.

### PR 16 — Replace the fixed sleep in the shutdown regression

The [new controller test](https://github.com/shlomi1993/sketchloop-ai/blob/57d065d77932a5ce66a651f419bf73dbed5bf856/tests/app/test_controller.py#L606-L618)
starts a close thread, sleeps for 50 ms, checks the event list, and releases generation. On a slow runner the close
thread might not have reached its wait when the assertion runs, so the assertion can pass without checking the intended
interleaving.

Signal an event when close reaches the relevant join boundary, then release the generator only after that event is
observed. Check the result of the generator's own `release.wait(...)` too, so an expired test deadline becomes an explicit
failure. Keep the existing final ordering assertions and cleanup block.

Add a focused concurrent start/wait test around the publication lock. The implementation addresses that window, but
the newly added startup tests cover already-running startup and calls made after shutdown begins.

### PR 18 — Verify output provenance in the identity test

The [identity test](https://github.com/shlomi1993/sketchloop-ai/blob/e3d272a28e64a43c6359942a288383d80baa791f/tests/candidates/generators/test_sketch_to_image.py#L128-L140)
checks that the wrapper forwards the backend's identity and that the adapter name is nonempty. Its docstring also
claims agreement with output provenance, but the test never generates an output.

Use the existing recording pipeline to generate one result and compare `result.backend` with the public identity.
Instrument the loader or inspect recording calls to assert that merely reading identity performs no model load or
generation. This gives the architecture's new contract direct behavioral coverage for fake, Diffusers, and T2I-Adapter
implementations without downloading weights.

### PRs 16 and 18 — Record the completion contract and coordinate documentation

PR 16 changes public close/wait return values, timeout handling, and worker ownership. Record that durable decision in
an ADR using the repository template, including caller obligations on `False`, the per-worker timeout meaning, and the
retry/cleanup policy chosen for F01. Include the small identity migration example requested in the earlier review.

PR 18's call graph describes PR 16's retained-source behavior even though both PRs independently target the old main.
Merge that documentation after the corrected PR 16, or make its dependency explicit. Update the CLI path in the graph
to show how an unsuccessful close stops or defers a settings switch. The current sentence saying close stops everything
safely omits that outcome.

## Verification

The development extra was already installed in the project interpreter. No dependency or environment change was
needed for this review.

| Scope | Checks | Result |
| --- | --- | --- |
| PR 15 alone | `pytest -q tests/page/test_settings.py` | 4 passed in 1.51 s, including headless Chrome at all four rotations. |
| PR 16 alone | Startup, suggestion-source, controller, and candidate-runner test files | 26 passed in 30.96 s. |
| PR 17 alone | Preprocessing and hand-detection test files | 20 passed in 0.75 s. |
| PR 18 alone | Both changed candidate-generator test files | 7 passed in 0.29 s. |
| Combined PRs 15–18 | `scripts/check.py --all` | Publication guard, syntax, TOML, Markdown links, Ruff, and 357 offline tests passed in 28.28 s. |
| Report and handoff in the combined snapshot | Normal `scripts/check.py` | All file checks and 282 sanity tests passed in 7.17 s. |
| CLI timeout probe | Real CLI control flow with fake controllers and one settings switch | Reproduced F01: the second controller launched after the first returned unsuccessful shutdown. |

The full and focused checks used isolated snapshots and the project interpreter on Python 3.14. Local socket access
and headless Chrome were enabled for the browser/server checks. Real camera capture, model inference, Hailo hardware,
and participant data were outside this review.

During final report validation, additional source and test edits appeared in the shared checkout. Its normal check
passed the file/publication checks but stopped at five undefined-name lint errors in the locally changed
`tests/candidates/generators/test_sketch_to_image.py`. Those errors are absent from the reviewed PR 18 head. The edits
were preserved, and report validation was moved to the isolated combined snapshot so these two states remain distinct.

At the final inspection, these GitHub checks remained queued:
[PR 15](https://github.com/shlomi1993/sketchloop-ai/actions/runs/51263825200),
[PR 16](https://github.com/shlomi1993/sketchloop-ai/actions/runs/51263834141),
[PR 17](https://github.com/shlomi1993/sketchloop-ai/actions/runs/51263840114), and
[PR 18](https://github.com/shlomi1993/sketchloop-ai/actions/runs/51263846832).
Require their completed matrix results before treating cross-platform verification as finished.

## Requirements and handoff

| Requirements | Outcome |
| --- | --- |
| R01, R07, correct capture geometry and UI | PRs 15 and 17 pass the focused synthetic regressions for the earlier failures. Saved-rotation coverage can be tightened. |
| R02, R08, replaceable generation and lifecycle | PRs 16 and 18 improve cancellation and component contracts. F01 remains necessary to carry the shutdown contract through the CLI. |
| R06, S01, S04, guided drawing records | Closed drawing workers remain owned at the controller level. Resolve temporary-storage and restart behavior on timeout before claiming complete application cleanup. |
| R09, R10, verification and reusable deliverables | Independent and combined offline checks pass. Complete CI, strengthen the noted assertions, and record the durable interface decision. |

Next action: fix F01 in PR 16 with a CLI-level timeout regression, then complete CI and coordinate PR 18's documentation
with the corrected lifecycle. The review changes only this report and the status handoff. Runtime fixes remain with
the PR author, and the existing reports are preserved.

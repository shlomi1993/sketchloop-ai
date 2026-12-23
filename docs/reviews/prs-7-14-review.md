# Review of pull requests 7–14

Reviewed on 2026-12-22, with a revision cutoff at 06:28 UTC. Prepared for the developer who authored these pull requests. This report applies to the heads listed below. Newer commits need separate revalidation.

## Recommendation

Request changes on PRs **9, 10, 12, 13, and 14**. PRs **7, 8, and 11** are reasonable to merge, with the focused test additions described below recommended as follow-up work. The small fixes in those three PRs behaved correctly in this review.

The combined changes apply cleanly to current `origin/main`, and **all 357 offline tests pass**. That result does not cover several important boundaries. Additional probes reproduced incomplete fixes in PRs 9 and 10, a missed regression in PR 12's push tier, and cancellation and timeout defects in PR 14.

There are ten actionable findings below. **P2** means a condition-specific correctness problem or a material validation gap that should be addressed before accepting the affected change. Findings distinguish reproduced behavior, source review, and evidence that still needs a real integration run.

## Scope and review baseline

All eight PRs were open and not drafts when inspected. Their branches share merge base `43c8cf4b24aac996e54eec110f35dd950915b0c6` with remote `main`, `c93290669710bd8fcca221eeaf54f9dfd7fe871f`, which contains merged PRs 1–6. PRs 7–9 were updated during review and their new heads were rechecked. PRs 10–14 retained the earlier reviewed heads. The owner's local `main` remained at `43c8cf4` throughout the review.

| PR | Reviewed head | Scope | GitHub CI observed | Recommendation |
| --- | --- | --- | --- | --- |
| [7](https://github.com/shlomi1993/sketchloop-ai/pull/7) | `f6f559bf92e9` | Empty masks in follow scoring and outlines | [Queued](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50988905231) | Accept, subject to completed CI |
| [8](https://github.com/shlomi1993/sketchloop-ai/pull/8) | `f60803aa2877` | Frame validation and dismissal rollback | [Queued](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50989976785) | Accept, retain rollback coverage and complete CI |
| [9](https://github.com/shlomi1993/sketchloop-ai/pull/9) | `eef8dd1fb9d8` | Claude rotation and Codex refinement | [Queued](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50990243329) | Fix F01 |
| [10](https://github.com/shlomi1993/sketchloop-ai/pull/10) | `b46d36bca70a` | CLI cleanup, prompt display, and export | [Failure status](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50879681601) | Fix F02 |
| [11](https://github.com/shlomi1993/sketchloop-ai/pull/11) | `42a8c7d1d6f` | Labeling keys and atomic downloads | [Success](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50879690684) | Accept |
| [12](https://github.com/shlomi1993/sketchloop-ai/pull/12) | `4011f1b0b66` | Faster commit and push check tiers | [Success](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50883428040) | Fix F03–F04 and resolve the check-policy change |
| [13](https://github.com/shlomi1993/sketchloop-ai/pull/13) | `4cacfe690246` | Validation plan and hardware QA report | [Success](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50883438247) | Revise F05 |
| [14](https://github.com/shlomi1993/sketchloop-ai/pull/14) | `1aa7a83f7586` | Antigravity guide and comparison | [Success](https://github.com/shlomi1993/sketchloop-ai/actions/runs/50883446070) | Fix F06–F10 before treating it as a working integration |

PRs 7–9 had new CI runs queued at the revision cutoff. PR 9's earlier run and PR 10's listed run each had five successful matrix jobs and a cancelled macOS/Python 3.12 job. The run-level failure status alone does not establish a failing assertion. Obtain completed green matrices before merging. There were no existing reviews, inline review threads, or conversation comments on these eight PRs when inspected.

Each complete PR diff was inspected, together with affected callers, tests, and relevant project decisions. Individual PR tests ran in disposable checkouts of the stated revisions. A separate disposable checkout started at remote `main` and received all eight patches in number order. The refreshed combined tree had 35 changed files, 725 insertions, and 86 deletions. No merge conflict occurred.

## Findings

### F01 — P2 — PR 9: the fast refinement still cannot replace a young preview atomically

**Location:** [`CodexGuide._apply_reply`, lines 907–931](https://github.com/shlomi1993/sketchloop-ai/blob/eef8dd1fb9d84e9f15c2ab5018b56556283f1682/src/sketchloop/experiments/online_guides/codex_guide.py#L907).

**Evidence: reproduced at the PR head.** The new `refining_preview` condition bypasses the Codex-specific age check, but the inherited `ClaudeGuide._apply_reply` separately refuses to remove an `outdated` suggestion before ten seconds. Calling the superclass therefore preserves the preview that the subclass intended to replace.

A probe showed a preview at time zero and supplied a valid raster refinement at five seconds:

| Suggestion limit | Actual suggestions afterward | Other observed behavior |
| --- | --- | --- |
| 1 | `preview` | The raster was dropped because the slot remained occupied. `_refinement_pending` became false. |
| 3, the default | `preview`, `refined` | The preview and refinement remained together. `_refinement_pending` became false. |

The superclass's held messages explain the problem: it kept the preview because of the ten-second minimum, then, with a limit of one, dropped the refinement because the display was full. These messages are returned in `held`, so checking only `reply.refused` also incorrectly marks the refused refinement complete.

The existing refinement test advances its clock to 20 seconds before completion. All 30 Claude/Codex tests passed, so they do not verify the behavior introduced by this PR.

**Requested fix:** make preview-to-refinement replacement an explicit atomic operation that bypasses the age guard only for that same concept. Clear the pending state only after the refinement is accepted. Preserve ordinary minimum-display behavior for a competing concept. Do not record a preview as followed merely to bypass the guard.

**Acceptance:** at an age below ten seconds, a valid refinement leaves exactly one raster suggestion with limits of both one and three. A refused raster leaves exactly the preview and remains eligible for retry. Verify removal provenance and the existing drawing-state guard.

### F02 — P2 — PR 10: exporting to `.` still fails at the final rename

**Location:** [`export_study_drawings`, lines 434–450](https://github.com/shlomi1993/sketchloop-ai/blob/b46d36bca70af29bab4b97d126725d8ce8483eff/src/sketchloop/experiments/study_export.py#L434).

**Evidence: reproduced at the PR head with a synthetic, completed no-AI drawing.** Resolving the path fixes the temporary folder's name, but the final operation still uses the original `output`. When it is `Path('.')`, `output.rmdir()` attempts to remove the special current-directory entry and fails.

The probe created an empty output directory outside the runs folder, changed into it, and called `export_study_drawings(runs, Path('.'))`. It raised:

```text
ExportError: Cannot write the export while renaming the folder: Invalid argument.
```

The destination remained empty and the partial folder was cleaned up. Thus the failure is contained, but the advertised fix does not deliver an export.

**Requested fix:** define and implement current-directory output consistently through validation, staging, and finalization. Account for Windows, where removing a process's current directory is also problematic. If atomic replacement of the current directory is intentionally unsupported, refuse it before writing and correct the PR's claim.

**Acceptance:** add a real export regression using an empty current directory and a usable synthetic study session. Verify exported PNGs, the key, metadata, and cleanup. Keep refusal of nonempty destinations and destinations inside the runs folder.

### F03 — P2 — PR 12: the fast push tier omits the test of a changed module

**Locations:** [`build_pytest_command`, lines 151–159](https://github.com/shlomi1993/sketchloop-ai/blob/4011f1b0b66a86623d206afa201ea73a7cc6d6ff/scripts/check.py#L151), [`find_test_file`, lines 56–71](https://github.com/shlomi1993/sketchloop-ai/blob/4011f1b0b66a86623d206afa201ea73a7cc6d6ff/scripts/check.py#L56), and the new `slow` marker on [`test_last_tab_disconnect_stops_server_after_reload_grace`](https://github.com/shlomi1993/sketchloop-ai/blob/4011f1b0b66a86623d206afa201ea73a7cc6d6ff/tests/page/test_ui.py#L33).

**Evidence: reproduced with a deliberate mutation confined to a disposable PR 12 checkout.** A change to `src/sketchloop/page/tabs.py` maps to no test file. Its actual lifecycle coverage lives in `tests/page/test_ui.py`, and this PR newly marks that test slow. The push command therefore receives `--push ''` and excludes the relevant test.

To verify the consequence, the probe changed only `TabTracker.is_last_closed_long_ago()` to return `False`, simulating a server that never shuts down after its last tab closes. Using the push command built for that changed path produced:

```text
339 passed in 14.10s
```

Running the omitted lifecycle test directly failed with:

```text
AssertionError: The server must stop after the last tab's grace period
```

The mutation was then removed. It is not part of any PR or the owner's worktree.

**Requested fix:** retain full pre-push coverage, or make the selective mode conservative for modules whose coverage is elsewhere. Cover page helpers and shared guide implementations explicitly, or escalate unknown mappings. A source file lacking a mirrored test file must not silently mean that no slow test applies.

**Policy issue:** the working agreement explicitly requires every offline test before a push. This PR replaces that guarantee and also removes the global sanity suite from `--staged`. Updating only `docs/DEVELOPMENT.md` leaves the agreement and status handoff inconsistent. Keep the existing hook policy unless the owner approves changing it, then record the decision and update its documentation together.

**Acceptance:** test actual collection as well as command construction. A change to `page/tabs.py` must select the lifecycle regression or escalate to all offline tests. Verify a shared Claude-loop change also receives the applicable Codex integration coverage.

### F04 — P2 — PR 12: inferred push ranges can be wrong, and an unknown range can crash

**Location:** [`find_pushed_changed_files`, lines 83–95](https://github.com/shlomi1993/sketchloop-ai/blob/4011f1b0b66a86623d206afa201ea73a7cc6d6ff/scripts/check.py#L83).

**Evidence: two local Git probes reproduced the boundary failures without contacting a remote.**

1. With `work` checked out, `git push origin feature` may push a different local branch. The function always inspects `HEAD`. In the probe it inferred `[]`, while the pushed feature changed `src/sketchloop/domain.py`. Full-suite escalation was false despite a change to an explicitly designated core file. Multiple-ref pushes have the same underlying problem.
2. A resolvable `origin/main` does not guarantee a merge base with `HEAD`, as can happen with incomplete history. A synthetic repository with unrelated tips raised `CalledProcessError` with exit code 128 and `fatal: origin/main...HEAD: no merge base`. It never returned `None`, so the promised conservative fallback never ran.

The hook already receives the actual ref updates, but `identity_check.py --pushed` consumes that input before the check tier runs.

**Requested fix:** if selective pre-push remains, retain the hook's update list and derive coverage from the actual pushed refs. Fall back to the full suite when the range cannot be determined. Decide explicitly how to handle a pushed ref that does not match the checked-out source, since selecting its files alone still tests the current checkout.

**Acceptance:** use temporary Git repositories to cover an ordinary push, another branch, multiple refs, a new branch, and missing merge-base history. Unknown coverage should run the full tier or produce an intentional, actionable refusal, rather than a traceback.

### F05 — P2 — PR 13: the claimed reproducible hardware QA lacks its executable procedure and tested revision

**Locations:** [`VALIDATION-PLAN.md`, lines 3–12 and 25–27](https://github.com/shlomi1993/sketchloop-ai/blob/4cacfe69024620f15e6a53a2b1646f9d3da9eeae/docs/VALIDATION-PLAN.md#L3), and [`qa-validation-report.md`](https://github.com/shlomi1993/sketchloop-ai/blob/4cacfe69024620f15e6a53a2b1646f9d3da9eeae/docs/results/qa-validation-report.md#L3).

**Evidence: documentation and repository inspection.** The plan says every check is automated and reproducible. V2, part of V3, and V4 rely on an unnamed QA harness or script that is not included or linked. The report provides measurements but no exact harness commands, tested commit or patch set, or sufficiently specific configuration and model provenance to repeat those runs.

There is also an undeclared dependency on PR 12. At PR 13's own head, `scripts/check.py` does not accept the documented `--push` flag. PR 13's plan cannot be executed as written from that checkout. Its reported warm-up fix also depends on changes outside its diff.

This does not establish that the reported runs did not occur. It means the PR does not supply the evidence needed to reproduce or attribute them. Private captures can and should remain ignored. A sanitized harness and portable instructions do not require publishing those captures.

**Requested fix:** identify the exact tested revision or combined patch set and prerequisite PRs. Include or link the reusable harness, its commands, effective settings, model revisions, run counts, measurement definitions, and expected outputs. Keep local artifacts private, with a relative manifest or log reference where appropriate. Until that exists, describe these as recorded one-session observations and mark reproducibility pending.

**Acceptance:** another developer can follow the document from a clean checkout and identify exactly what will run, what hardware or weights it needs, how a failure is reported, and where local evidence is saved. Preserve the explicit blocked V5 and unavailable Hailo limitations.

### F06 — P2 — PR 14: the real Antigravity transport contract has not been established

**Location:** [`AntigravityProcess.ask`, lines 107–132](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L107).

**Evidence: upstream contract review and test inspection, not a live CLI execution.** The adapter invokes `agy` with `--system-prompt <file>` and `--image <file>`. Neither flag appears in the current official [CLI flag reference](https://antigravity.google/docs/cli/reference/). Official [headless documentation](https://antigravity.google/docs/cli/headless/) documents `--prompt`, JSON output, and conversation resumption, and currently limits streaming content blocks to text.

The PR's fake CLI simply accepts these arguments. It does not verify that a real CLI can accept the flags, load the actual instructions rather than a path string, or receive the image. The PR's own report says the CLI was not installed. No real `agy` was available during this review either, so rejection by a particular binary version is not claimed as a reproduced result.

**Requested fix:** verify a supported, versioned transport for multimodal input and instructions. Add a contract fixture based on actual CLI input/output, then perform an explicitly invoked live smoke test before describing the adapter as ready to run after installation. Apply the tool and configuration restrictions appropriate to this debug guide, as the existing CLI adapters do. If no supported transport is available, retain this as a proposed experiment rather than an offered working guide.

**Acceptance:** a recorded CLI version receives the intended paper image and instructions, returns one parsable guide reply, and handles authentication and malformed output with an actionable error. Default tests remain offline and use no paid calls.

### F07 — P2 — PR 14: successive guide turns do not share a conversation

**Location:** [`AntigravityProcess.ask`, lines 107–132](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L107).

**Evidence: source-confirmed transport behavior.** Every `ask()` launches a new process. It does not retain or supply a conversation ID, request continuation, keep a persistent input stream, or send the previous conversation. The inherited Claude loop nevertheless treats this process object as a continuing session and normally carries notes only when starting or rotating that session.

Consequently, merely retaining the `AntigravityProcess` Python object does not retain the remote conversation. Later turns receive the current frame and current page-event summary but lose earlier notes and decisions once those are no longer in that summary. This undermines the repeated coaching behavior that reusing the shared session loop is intended to preserve. Google documents explicit [headless conversation resumption](https://antigravity.google/docs/cli/headless/#continue-a-conversation).

**Requested fix:** preserve a drawing-specific conversation using the verified transport, or deliberately implement stateless turns that carry sufficient prior state every time. Make session rotation match that choice.

**Acceptance:** a two-turn contract test proves that the second turn resumes the first session or receives its explicitly carried history. Verify rotation, recovery after a failed turn, and separation between drawings. A live two-turn check remains necessary after F06 is resolved.

### F08 — P2 — PR 14: cancellation can be lost while a turn starts

**Locations:** [`ask`, lines 110–118](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L110), and [`kill`, lines 134–142](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L134).

**Evidence: reproduced with an event-gated process factory.** A process starts before it is registered in `_active`. If `kill()` runs in that interval, it sets `is_cancelled` but sees no process to kill. `ask()` then registers the new process and starts waiting for it without checking the cancellation flag.

The controlled probe cancelled during process creation, then released creation. It observed `is_cancelled=True`, `process_was_killed=False`, and `communicate_started_after_cancel=True`. The real CLI was not invoked.

**Requested fix:** synchronize cancellation state and process registration. Check cancellation before launch and again when registering a process that has just started. Ensure a turn cancelled during startup cannot continue after Finish or guide closure.

**Acceptance:** use events or barriers to cancel before creation, between creation and registration, and during an active reply. In each case owned work ends and the guide thread returns within a bounded deadline.

### F09 — P2 — PR 14: timeout and close do not terminate owned descendants

**Locations:** [`ask`, lines 119–121](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L119), and [`kill`/`close`, lines 134–149](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/src/sketchloop/experiments/online_guides/antigravity_guide.py#L134).

**Evidence: reproduced on POSIX with a synthetic command.** The command spawned a helper inheriting its output pipes, then waited. After the requested timeout, the adapter killed only the parent and called `communicate()` again without a timeout. That call waited for the surviving helper to close the inherited pipes.

With a 0.1-second timeout and a helper lasting 1.5 seconds, the call returned after **1.58 seconds**. Its exception still reported the requested timeout. A longer-lived descendant can extend the wait by its full lifetime. `close()` uses the same parent-only kill and does not wait for process termination before removing the folder.

**Requested fix:** terminate and reap all owned work using an appropriate platform strategy, with bounded cleanup waits. The existing Codex transport has relevant descendant-process handling and tests to consult. Preserve clear ownership so unrelated processes are never targeted.

**Acceptance:** verify a child retaining stdout/stderr, cancellation during child startup, timeout, and normal close. Assert a bounded return and no surviving owned child. Provide the intended Windows behavior as well as POSIX coverage.

### F10 — P2 — PR 14: the comparison overstates what its evidence establishes

**Location:** [`antigravity-guide.md`, particularly lines 3, 17–27, and 39–43](https://github.com/shlomi1993/sketchloop-ai/blob/1aa7a83f75865789f345a9900ce4734413860aad/docs/insights/antigravity-guide.md#L3).

**Evidence: report and implementation review.** The document contains useful exploratory observations, but several conclusions extend beyond them:

- Distance from a chosen SVG endpoint to the nearest ink pixel measures proximity to some ink. It does not independently establish that the endpoint reaches the intended chair joint. No independently labeled joint targets or reproducible measurement script are supplied. The metric should retain its precise, limited name.
- One in-session vector response, estimated latency, and three selected drawing-state images do not establish sustained adapter performance. The report acknowledges the standalone CLI was not used. Keep in-session model observations separate from adapter integration results and measured timings separate from estimates.
- The table calls the local generator deterministic on the same device. The evidence cited elsewhere is a successful one-of-one fixed-condition rerun, and the normal workflow can use different seeds. This is not a general determinism guarantee. The project explicitly requires qualified replay claims.
- The table labels the default study-ready while the status and study-readiness plan still require the pilot and follow-rule calibration. Local execution supports S05, but it does not complete those other gates.
- A Nano Banana attempt through a separate image-generation tool does not verify an image-completion path in this new adapter, which currently implements vector replies through the Claude guide loop.

**Requested fix:** rewrite the comparison around the actual procedure, sample size, source of each measurement, and known limitations. Link portable measurement code and local evidence manifests where available. Describe the guide as an offline-tested prototype until its real transport has passed. Qualify replay and study-readiness statements.

**Acceptance:** every quantitative claim identifies its inputs, method, sample count, and whether it was measured or estimated. The document clearly separates implemented behavior, independently verified behavior, exploratory observations, and pending work.

## Assessment of each PR

### PR 7 — accept

Both guards are small and correctly placed. An empty part no longer grows into a top-left box, and an empty object mask no longer reaches a reduction requiring pixels. All 31 follow and outline tests passed at the refreshed head.

Add a direct regression using nonzero `edges` with an empty object mask and verify they remain unchanged. The refreshed PR retains the new `grow_box` test but no longer adds a test of the outline guard. This is a test-quality improvement, not an observed implementation defect.

### PR 8 — accept, retain a dismissal regression

Pre-validating shape, dtype, size, and channel count avoids the reported OpenCV boundary failures. The 18 capture and drawing tests passed at the refreshed head. An additional injected `StoreError` during dismissal restored both the record and pending file bytes, and a retry saved exactly one new capture with `hidden_at` set.

The rollback fix is useful, but the PR adds only frame-encoding coverage. Commit a focused dismissal failure-and-retry regression in `tests/test_drawing.py`. Also retain coverage for replacing a piece already in `_hiding`, since the PR changes that state separately. Broader array-shape parametrization would make the advertised validation contract clearer.

### PR 9 — request changes

The Claude rotation-note condition addresses the stated rotation path, and the synchronization changes are narrow. All 30 existing Claude/Codex tests passed. F01 still defeats the specific fast-refinement behavior the PR advertises.

Add the sub-ten-second tests and an explicit carried-note test across a session rotation. Correct the PR's reproduction command to `sketchloop start --config configs/claude.toml` or the corresponding Codex file. `sketchloop serve` is not a supported command in this repository.

### PR 10 — request changes

Moving startup into the cleanup scope works for an injected controller-construction failure. The temporary runs folder was removed. The empty prompt-version guard is also appropriately small. All 20 serve, show, and export tests passed after permitting the tests' local HTTP listeners.

F02 remains. Add the current-directory export test and startup-failure cleanup tests before considering the claims complete. The PR description also uses old command names. Current commands are `sketchloop start`, `sketchloop dev show`, and `sketchloop study export` with their documented arguments.

### PR 11 — accept

Unknown labeling keys now stay on the current reveal, explicit skip advances, and the test covers the revised navigation sequence. All four labeling tests passed. Mocked download probes confirmed that a failed download leaves neither a final PDF nor an `.part` file, while success promotes the complete bytes and removes the partial file.

Retain those downloader success/failure probes as offline tests. Test `show_in_window` by mocking `waitKey` to return a negative value. Actual GUI window-close behavior can vary by OpenCV platform and was not exercised in this review. A hard interruption may still leave an `.part` file, although it no longer leaves a truncated final PDF that a future run would treat as complete.

### PR 12 — request changes

The privacy-cache change retains a byte comparison before reusing findings, which is the right condition. The 37 check-selection, privacy, and Git-hook tests passed. The speed goal is understandable, but the existing tests mostly verify command construction and the declared marker policy. F03 and F04 expose missing behavioral coverage.

First resolve whether the owner wants to change the mandatory pre-push guarantee. If the selective mode remains, fix dependency coverage and ref-range handling and test actual selection. Do not use a passing reduced suite as evidence that it covers the same behavior as `--all`.

### PR 13 — request documentation revisions

The V1–V5 structure and explicit browser limitation are useful. Keeping captures and exports in ignored storage is appropriate. F05 prevents another developer from reproducing the described automation or attributing the results to a particular reviewed tree.

Mark this PR as dependent on the implementation it evaluated, or provide a baseline that does not require unmerged commands. Keep operational smoke checks separate from pilot evidence for S02 and the wider study. A stationary sheet with no palms does not measure detection during real hand movement.

### PR 14 — request changes and retain experimental status

Registration follows the removable experiment pattern, and the crisp vector rendering is a bounded change. All three new tests passed, including the AppController fake-command integration. The debug configuration retains the temporary-runs safeguard and warns that frames leave the machine.

Those tests do not establish a real transport, conversation continuity, reliable cancellation, descendant cleanup, or the reported research conclusions. Address F06–F10. The test module's opening description mentions crisp placement, but no dedicated pixel/geometry assertion tests the changed line rendering. Add a focused rendering test if this distinction remains part of the experiment's claimed behavior. Correct its launch instructions to `sketchloop start --config configs/antigravity.toml`.

## Verification performed

The existing project interpreter and installed development dependencies were reused. `PYTHONPATH` selected each disposable checkout's `src/`, so tests exercised the reviewed source rather than the owner's older local checkout.

| Target | Command after `python -m pytest` | Result |
| --- | --- | --- |
| PR 7 | `tests/test_follow.py tests/test_outlines.py -q` | 31 passed |
| PR 8 | `tests/test_capture.py tests/test_drawing.py -q` | 18 passed |
| PR 9 | `tests/experiments/online_guides/test_claude_guide.py tests/experiments/online_guides/test_codex_guide.py -q` | 30 passed |
| PR 10 | `tests/cli/test_serve.py tests/cli/test_show.py tests/experiments/test_study_export.py -q` | 20 passed |
| PR 11 | `tests/scripts/test_label_reveals.py -q` | 4 passed |
| PR 12 | `tests/scripts/test_check.py tests/scripts/test_privacy_check.py tests/test_git_hooks.py -q` | 37 passed |
| PR 14 | `tests/experiments/online_guides/test_antigravity_guide.py -q` | 3 passed |
| Remote main plus the refreshed PRs 7–14 | `python scripts/check.py --all` | Publication guard, syntax, TOML, Markdown targets, Ruff, and 357 offline tests passed. Pytest took 24.46 s. |
| Owner's local main plus this report | `python scripts/check.py` | Publication guard, syntax, TOML, Markdown targets, Ruff, and 276 sanity tests passed. |

Additional synthetic probes verified dismissal rollback and retry, startup-failure cleanup, downloader promotion and cleanup, the fast-refinement failure, the current-directory export failure, test-selection omissions, push-range failures, cancellation during process registration, and descendant-induced timeout extension.

The first PR 10 run hit sandbox restrictions on local HTTP binding and reported three failures. The same suite passed with loopback access allowed. Those environment failures are not counted as PR defects. The deliberate PR 12 mutation and its direct failing lifecycle test are separate from the clean combined run.

No camera, real model, Hailo device, or live provider was invoked during this review. No participant artifacts were read. Existing hardware and model claims in PRs 13 and 14 were reviewed as supplied evidence, not independently repeated. No remote comments, approvals, merges, commits, or pushes were made.

## Requirements and handoff

| Requirement or decision | Relevant findings or remaining work |
| --- | --- |
| R01, capture boundaries | PRs 7 and 8 passed focused offline coverage. Latest real hand and camera behavior still needs the pilot. |
| R06, record integrity and reconstruction | PR 8 rollback probe passed. F01 must preserve honest removal provenance. F02 and F05 affect export and reproducibility evidence. |
| R07 and R08, reliable UI and replaceable components | F01 and F03 affect visible behavior and regression protection. F06–F09 affect the new guide's transport and lifecycle. |
| R09 and R10, evaluation and reusable deliverables | F03–F05 and F10 affect check guarantees, reproducible QA, and the accuracy of documentation. |
| S01 and S02, guided sketching and inferred follow | A passing mechanics check does not calibrate the follow rule. Keep the real pilot and hand labeling pending. |
| S03–S05, study conditions, exports, and local data | Preserve no-AI refusals, blinded export, and remote-guide debug restrictions. F02 needs an export regression. |
| ADR 0036 and ADR 0037 | Keep online guides isolated and experimental. Establish the real transport before integration claims. |
| Working agreement and call graph | Resolve the tier-policy change. Update the status handoff and traceability with fixes, and check the call graph against each behavior change before requesting commit approval. |

Please address the findings in small, reviewable changes. Preserve the existing good fixes and add tests at the boundaries that failed here. Re-run the affected complete test files, then the full offline check on the final combined tree. Complete the cancelled CI jobs and identify the exact revision for any hardware evidence.

The next development action is to fix F01's young-preview replacement and add its focused regression. F02 is independently actionable. PRs 12–14 need the validation and integration work above before acceptance. After these reviews are resolved, resume the real study pilot and threshold calibration already identified in the project status.

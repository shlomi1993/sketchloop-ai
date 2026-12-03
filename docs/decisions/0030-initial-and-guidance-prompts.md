# ADR 0030: Initial and guidance prompts with one-click Finish

Status: superseded by [ADR 0031](0031-hidden-candidates-and-klein-worker.md), which merges the two prompts into one Prompt. [ADR 0032](0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md) restores the two prompts for hidden candidates, with a required Initial prompt

## Context

The owner requested a frozen Initial prompt, an editable Guidance prompt during drawing, removal of prompt suggestions, and one-click Finish. This bounded T09/T10 workflow slice serves R07, S01, and S04. It supersedes the page prompt-suggestion and two-press Finish decisions in ADR 0026. Neither continuation trial established a dependable method, so the existing stroke suggester remains until a separate method is selected.

## Decision

Initial prompt is optional and saved verbatim at Start, then shown gray and read-only while the drawing is open. Guidance prompt appears after Start and is editable in either study condition. Edits are saved atomically and restored on page reload. A failed edit save rolls back the in-memory value and reports an error. Edits and Finish are bound to the drawing shown in the tab, so stale tabs cannot mutate a later experiment.

Drawing records add optional `initial_prompt` and `guidance_prompt` fields within schema version 1. Older drawings load with null initial text and empty guidance, without inventing an initial prompt from older final prompts. The server uses the saved Initial prompt and current Guidance prompt for stroke suggestions. When both have content the combined request uses explicit Initial prompt and Guidance prompt labels, otherwise the nonempty field is used alone. Each suggestion retains the exact combined model input. The existing final prompt field records final guidance. The latest guidance is retained, rather than a keystroke history.

The page removes Suggest a prompt, its state and handlers, its settings card, the launch flag, and Florence-2 construction and warm-up at startup. Existing library adapters, configuration parsing, and historical prompt-suggestion records remain compatible. No additional model downloads or dependencies are needed.

Finish captures and saves the final sketch on the first click. Missing frames or failed saves leave the drawing open for retry. The confirmation state and timer are removed. Orientation remains locked until Finish succeeds.

## Consequences

Initial and guidance text remain distinct in study data and the UI. Finished text is available in records, and the Initial prompt field becomes editable for the next drawing. Other tabs follow drawing transitions, and reload restores saved prompts. Concurrent guidance editing across tabs is unsupported, so the study still uses one participant tab.

Existing tests are adapted without adding test functions. Validation covers both conditions, prompt round-tripping, reloads, stale edits, one-click Finish, missing final frames, and storage failure recovery. This change does not establish useful sketch continuations or real-camera/model performance.

Superseded by [ADR 0031](0031-hidden-candidates-and-klein-worker.md): the Initial and Guidance prompts become one editable Prompt recorded as numbered versions. Atomic saving, stale-tab refusal, and one-click Finish stay, and drawings with initial and guidance prompts still load.

Restored by [ADR 0032](0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md) for hidden candidates: the Initial prompt is required before Start and fixed, and the Guidance prompt is edited during the drawing in numbered versions that steer the candidates.

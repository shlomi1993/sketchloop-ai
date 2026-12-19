# ADR 0032: Initial and Guidance prompts with a rolling candidate pool

Status: accepted. Amends [ADR 0031](0031-hidden-candidates-and-klein-worker.md) and restores the two prompts of [ADR 0030](0030-initial-and-guidance-prompts.md) for the hidden-candidate flow.

## Context

T09b serves S01, S02, and S04 in [PROJECT.md](../PROJECT.md), with records under R06 and the page under R07. ADR 0031 merged the Initial and Guidance prompts into one editable Prompt and cleaned the candidate pool by dropping misaligned, old-Prompt, and surplus candidates.

Facts from the owner's test sessions on the M2 Pro with that flow:

- **Prompt edits emptied the pool:** in one session, Prompt edits dropped 5 of 7 candidates as `old_prompt`, so the pool kept refilling while the person refined the Prompt.
- **Misalignment emptied the pool:** in another, all 6 candidates were dropped as `misaligned` against the settled sketch, so every lasso found nothing and waited for new candidates.
- **Dropping gained nothing at a lasso:** `GuidedDrawing.reveal` refits every pooled candidate to the lasso's own capture and keeps only those within `max_alignment_cost_pixels`, so a candidate misaligned at one settle could still align at a later lasso.
- **One field mixed two meanings:** the instruction used the whole Prompt as the subject, "this partial sketch of {prompt}", so a mid-drawing request such as "two round wheels" replaced the description of the object.

The owner decided: "Split the prompt to mandatory initial prompt for pre drawing, and optional guidance prompt for mid drawing", and asked "Why not keep always 6 in round?"

Assumption to verify in the pilot: a Guidance prompt that names a part steers Klein candidates toward that part. The hidden-candidate trial used only the empty-guidance wording.

## Decision

The owner decided the two prompts and the full pool. The architect specified the rest, as implemented in the working tree:

- **Initial prompt:** required, typed before Start, and naming what will be drawn, such as "a car, side view". It is fixed for the drawing and shown gray and read-only while the drawing is open. `AppController.start_drawing(name, condition, *, initial_prompt)` refuses a blank one with one line before anything is created.
- **Guidance prompt:** optional, typed during the drawing in either condition, and naming a part to add. `AppController.save_guidance_prompt(guidance_prompt, experiment, drawing_number)` calls `GuidedDrawing.save_guidance_prompt`, which coalesces edits within `prompt_settle_seconds` into one numbered version as ADR 0031 did, and hands the version to `CandidateRunner.adopt_prompt` in an AI drawing. A settled newer version queues a batch. `AppController.finish_drawing(..., guidance_prompt=...)` records the Guidance prompt at Finish as `final_prompt`.
- **Instruction:** `build_instruction(initial_prompt, guidance_prompt)` in `candidates.py` writes "Add {guidance} to this partial sketch of {initial}. Keep existing lines and viewpoint. Black outlines on white. Add only a small continuation." An empty Guidance prompt becomes "one small plausible next part", and an empty Initial prompt drops "of {initial}". `INSTRUCTION_TEMPLATE` is `continuation-v2`. With an empty Guidance prompt the wording equals `continuation-v1` with the Initial prompt as the subject. `CandidateRequest.prompt` holds the Initial prompt and `CandidateRequest.guidance` the Guidance version's text.
- **Rolling pool:** the pool keeps up to `pool_size` candidates at all times. No candidate is dropped for misalignment or an older Guidance version alone. A new candidate that overfills the pool replaces the oldest misaligned candidate, then the oldest from an older Guidance version, then the oldest, recorded as `misaligned`, `old_prompt`, or `oldest`. The pure `find_stale_reason`, `count_stale`, `choose_replaced`, and `add_to_pool` in `candidate_pool.py` replace `prune_pool`. Misalignment is judged against the fits to the latest settled frame, so a candidate added after that fit is not misaligned until the next one.
- **Top-up:** `CandidateScheduler.take_job(at, *, pool_count, stale_count)` tops up one candidate at a time while the sketch is settled with strokes and the pool holds fewer than `pool_size` candidates or any stale one.
- **Ranking:** `rank_reveals(reveals, prompt_versions)` prefers the newer Guidance version, then the higher score, and ties go to the newer candidate. A candidate from an older version still serves a lasso when no newer one gives a usable reveal.
- **Records, within schema version 1:**
  - `candidate_method` is version 2 of `hidden-candidates`.
  - `prompt_versions` hold Guidance versions, with an empty version 1 at 0 s.
  - `initial_prompt` holds the Initial prompt and `guidance_prompt` the latest saved Guidance text.
  - `final_prompt` holds the Guidance prompt at Finish.
  - Each candidate's `prompt` is its Guidance version's text.
  - `DropReason` gains `oldest`, and `pool_full` stays for drawings saved before replacement.
- **Reader rule:** a drawing with `prompt_versions` whose version 1 text differs from `initial_prompt` holds Guidance versions. Otherwise its versions are ADR 0031's single Prompt, whose version 1 was the Prompt at Start. `cli/show.py` applies this rule in `print_prompt_versions`.

Alternatives considered:

- **Keep one Prompt and only stop dropping old-Prompt candidates:** this fixes the empty pool but not the instruction, which still treats a requested part as the subject.
- **Drop stale candidates and refill, as ADR 0031 did:** a lasso then meets an empty or small pool for up to about 85 s of idle time, which the sessions above showed.
- **Keep every candidate and never replace:** a full pool would never take candidates from a new Guidance version.

An explicit record field would make the reader rule more robust. The rule holds for page drawings, since the controller refuses a blank Initial prompt, so version 1 always differs. It misreads a drawing that a library caller started with an empty Initial prompt through `SketchSession.start_drawing` or `GuidedDrawing`, which both accept one, and it breaks if version 1 is ever seeded differently. `candidate_method` version 2 identifies AI drawings, but no-AI drawings have no method. The proposed fix, which is not implemented, adds an optional `prompt_versions_kind` key written as `"guidance"` by new drawings and null in older ones, with readers falling back to the rule above when it is null. A cheaper alternative moves the blank check from `AppController` into `GuidedDrawing`, which makes the rule exact for every new drawing without a new key but keeps the meaning implicit.

## Consequences

- **Endless top-up:** misaligned candidates count as stale. When no candidate fits the settled sketch within `max_alignment_cost_pixels`, each new candidate is misaligned too, so `stale_count` never reaches zero. Top-up then runs back to back while the person is idle, about 14 to 16 s each on the M2 Pro, replacing the oldest misaligned candidate every time. It stops when the person draws again, at Finish, or after three failures in a row. Correctness is unaffected, but the generator stays busy, so a lasso can wait behind a running top-up. Each top-up also adds a `generated` and a `dropped` event to `drawing.json`, and the Mac draws GPU power throughout. Bounds such as one turnover of `pool_size` top-ups per settled frame are options for the pilot to decide, not decided here.
- **Bounded turnover after a Guidance edit:** the batch and later top-ups replace old-version candidates one per job, so the pool holds only the newest version after at most `pool_size` jobs, about 85 s of idle time.
- **Revealed pieces from older Guidance:** ranking prefers the newest version but falls back to older ones. Each revealed candidate records its `prompt_version`, so analysis can tell which Guidance produced it.
- **Worker restarts:** the Klein worker serves one instruction, so each adopted Guidance version restarts it, at about 1.2 s plus one encode, recorded as `worker_restarted`. The Initial prompt never changes mid-drawing.
- **Guidance wording:** the template puts the Guidance text after "Add", so it reads well only when it names a part, such as "two round wheels". A style request such as "make it sportier" gives an ungrammatical instruction. [The study guide](../STUDY-GUIDE.md) asks participants to name a part.
- **Study conditions:** Guidance versions are saved in both conditions, and only an AI drawing has a runner that uses them. The system is still never told the task, and the Initial prompt is the participant's own description.
- **Compatibility:** drawings saved under ADR 0031, with method version 1, and under ADR 0030 load unchanged. `dev show` labels ADR 0031 versions "Prompt" and new ones "Guidance" after the Initial prompt. ADR 0030 made the Initial prompt optional, and this ADR makes it required on the page.
- **Validation:** the scheduler, pool, ranking, instruction, and runner changes have offline tests. Whether named-part guidance helps, how often top-up runs without end, and whether older-version reveals confuse participants stay unverified until the pilot.

## Amendment: reset when the sketch changes

The rolling pool kept candidates made from a sketch the person had since erased, redrawn, or swapped for a new sheet, so lassos showed pieces of the old drawing until replacement wore them out. On each settle the runner now compares the previous settled sketch with the new one, outside hands and shadows. When at least `reset_change_share` of the strokes changed, 0.5 by default under `[candidates]`, and at least `change_threshold_pixels` stroke pixels, the runner drops every hidden candidate as `sketch_changed`, including one still generating, and starts a fresh batch from the new sketch. Revealed pieces stay, since the person already saw them. The drawing records one `sketch_changed` event with `change_share` per reset.

- **Measure:** stroke pixels farther than 8 px from the other sketch's strokes, both ways, as a share of the larger visible drawing. A phase-correlation shift of up to 60 px is tried too, and the smaller change is kept, so a nudged sheet is not a new sketch. Aligning the whole canvas with ECC was rejected, since it failed on 5 of 12 recorded pauses and each failure looked like a full change.
- **Pairs of pauses:** the comparison is between consecutive pauses, not against the sketch the pool came from, so ordinary drawing never accumulates into a reset.
- **Evidence:** replayed through the runner on three recorded webcam drawings, it reset only where the sheet was taken away and where a new sheet replaced it. The largest change between ordinary pauses was 0.49, on a tiny squiggle, and noisy frames from a moving camera stayed under the 400-pixel floor. The threshold rests on one webcam and one person, so the pilot should check it.

## Amendment: piece lifetimes and proposed loops

Status: accepted on 2026-12-18 with the owner, as part of [the study readiness plan](../design/study-readiness.md).

Pieces used to stay until a right click, so lassos piled up, and a right click ended the window, so a part drawn from memory after hiding counted for nothing. With `[candidates] propose_areas`, the system also circles and reveals a part on its own once the strokes have been still for `[candidates] proposal_pause_seconds`, 4 s by default, and records the loop with `proposed` set.

- **Replacement:** the next system loop replaces the previous system loop, and the person's next lasso replaces the previous lasso piece, each ending the earlier window as `replaced`. At most one system loop and one lasso piece show at a time. Another suggestion still replaces the piece in its own lasso.
- **Right click:** it hides the piece at once and records `hidden_at`, while the window goes on until the piece would have been replaced.
- **Changed sketch:** the reset for a changed sketch also ends every piece's window as `sketch_changed`, and a waiting lasso keeps waiting for candidates of the new sketch.
- **Top-up:** a full pool replaces stale candidates only until it has turned over once since the latest batch.
- **Consequences:** follow decisions in drawings saved before this amendment were made under the older windows, so the study's analysis keeps them apart by date or by the presence of `hidden_at` and `proposed`.

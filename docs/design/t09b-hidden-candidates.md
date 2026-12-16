# T09b design: hidden candidates revealed by a lasso

Status: implemented and tested offline, with real webcam runs on the M2 Pro recorded in [the results](../results/t09b-hidden-candidates.md). [ADR 0031](../decisions/0031-hidden-candidates-and-klein-worker.md) fixed the flow and [ADR 0032](../decisions/0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md) amended it with the Initial and Guidance prompts and the rolling pool. The Klein worker that ADR 0031 chose was later removed, and Stable Diffusion 1.5 candidates replaced it. It refines T09 for S01, S02, and S04 in [PROJECT.md](../PROJECT.md), with records under R06, the page under R07, the replaceable generator under R08, and timings under R09. Where the code differs from this note, the code and [ARCHITECTURE.md](../ARCHITECTURE.md) are authoritative.

Runnable increment: on the M2 Pro, `sketchloop start --config study.toml` lets the experimenter type the participant's Initial prompt before Start. In an AI drawing, the participant can type an optional Guidance prompt, circle an area of the live sketch with the mouse, and see the matching part of a hidden candidate inside it. `sketchloop dev show` lists every lasso, reveal, dismissal, and follow decision.

Impact: High. T09b added a candidate generation boundary, a pure scheduling module, a pure reveal module, a background thread per AI drawing, new record lists in `drawing.json`, and new page interactions, and it removed "Suggest next strokes". `SCHEMA_VERSION` stays 1.

## Evidence

From [the hidden candidate trial](../research/hidden-candidate-reveal.md), the [Klein trial](../research/klein-continuation-trial.md), and [the results](../results/t09b-hidden-candidates.md):

- **Alignment matters for free-placed objects:** a candidate model that draws a whole object anywhere on the page needs a chamfer search over scale and shift before a lasso can reveal a part at the right place.
- **Layout-preserving candidates need no search:** an SD 1.5 image conditioned on the sketch through ControlNet scribble keeps the strokes' layout, so it lies over the sketch as it is.
- **The gate ranks but does not prove:** attachment and pixel counts order candidates, while visual review and the pilot decide usefulness.

## Components and boundaries

| Module | Kind | Responsibility |
| --- | --- | --- |
| `sketchloop/candidates.py` | Contract | `CandidateGenerator` base class, `CandidateRequest`, `GeneratedCandidate`, `CandidateGenerationError`, and PNG helpers |
| `sketchloop/candidate_generators/sd_image.py` | Adapter | `SketchImageCandidateGenerator`, which wraps the page's own image `Generator` |
| `sketchloop/candidate_generators/controlnet.py` | Adapter | `ControlNetCandidateGenerator`, SD 1.5 line drawings by img2img with LCM-LoRA, in process |
| `sketchloop/candidate_generators/fake.py` | Adapter | `FakeCandidateGenerator`, a labeled deterministic fake for tests |
| `sketchloop/reveal.py` | Pure | Lasso checks and fill, candidate fitting, new-line reveal, ranking, and the click hit test |
| `sketchloop/candidate_pool.py` | Pure | `CandidateScheduler`, `PoolPolicy`, `JobKind`, `DropReason`, `PooledCandidate`, and replacement in the full pool |
| `sketchloop/candidate_runner.py` | Orchestration | `CandidateRunner`, one background thread per open AI drawing |
| `sketchloop/line_parts.py` | Pure | `extract_new_lines` and `drop_specks`, with OpenCV only |
| `sketchloop/drawing.py` | Orchestration | Reveal captures, lassos, reveals, dismissals, Guidance versions, reveal scoring, and the overlay |
| `sketchloop/app.py` | Orchestration | Page-facing operations and status views |
| `sketchloop/experiments/drawings.py` | Records | Record types, serialization, load checks, and `decide_reveal` |

The UI never imports a generator, the pool, or OpenCV. A generator never sees the pool, the lasso, or the records. Only `GuidedDrawing` writes `drawing.json`.

## Contracts

### Candidate generator (`sketchloop.candidates`)

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateRequest:
    strokes: ImageRef  # Paper-frame strokes, black on white, mode L, at the drawing's canvas size
    prompt: str  # Initial prompt exactly as typed, the subject
    seed: int  # Seed drawn by the runner, from 0 to 2**31 - 1
    guidance: str = ""  # Guidance prompt version exactly as typed, possibly empty


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedCandidate:
    generator: BackendIdentity  # Adapter, version, execution kind, and model ID with revision
    effective: EffectiveSettings  # prompt holds the exact model prompt, controls every setting used
    seed: int  # Seed actually used
    model_input: ImageRef  # Image the model received, path "input.png"
    output: ImageRef  # Output as kept, path "output.png"
    canvas_box: tuple[int, int, int, int]  # Left, top, width, and height of the canvas inside output
    timings_seconds: Mapping[str, float]  # At least "generation"
    peak_memory_bytes: int | Unavailable  # Peak model memory of this call, when the backend reports it
    payloads: Mapping[str, bytes]  # Bytes of input.png and output.png, checked against their checksums
    preserves_layout: bool = False  # Whether the canvas inside output keeps the strokes' layout, so it needs no alignment


class CandidateGenerator(ABC):
    @property
    @abstractmethod
    def identity(self) -> BackendIdentity: ...

    @abstractmethod
    def describe(self) -> str: ...  # One sentence for the page's settings card

    def start(self) -> None: ...  # Load the model, idempotent, no-op by default

    @abstractmethod
    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate: ...

    def close(self) -> None: ...  # Release resources, idempotent, no-op by default
```

Invariants: `canvas_box` lies inside `output` and has the request's canvas size, the payload checksums match, and `effective.controls` holds at least `instruction_template`, `steps`, `guidance`, `width`, and `height`. A generator raises `CandidateGenerationError` with one line when a request fails.

### Generators (`sketchloop.candidate_generators`)

`components.CANDIDATE_GENERATORS` registers each by the name `[candidates] generator` uses.

- **`sd-image`, used by `study.toml` and `debug.toml`:** `SketchImageCandidateGenerator` sends each request through the page's image backend, `[generator] backend`, in its quality mode or `--mode fast`, the way a Generate press did. It scales the whole paper so its long side is 512 px on the latent grid, generates one image from the Initial prompt joined with the Guidance prompt, and scales the image back to the paper, so a lasso anywhere on the paper, beside the drawing too, has content. Until `sketch-image-v4` it cropped to the strokes' box, which left white paper around the drawing. Since `sketch-image-v5` it asks for the object alone, adding "a single complete object, product design rendering, isolated on a plain white background" to the prompt and, in quality mode, a negative prompt against rooms, floors, and scenery, since `v4` images put the object in a room or a landscape. It also loosens the ControlNet to `conditioning_scale` 0.7 for the first 80% of the steps, the diffusers backend's new `control_end` control, so the model completes and adds parts beyond the strokes. On a chair sketch this kept the chair on the strokes in every seed and completed its legs and seat, while 0.6 moved and resized it, and no setting added the armrests the prompt asked for. A trial of a second pass that repainted the area around the object with ControlNet inpainting added armrests in 2 of 3 seeds, at about 21 s per image instead of 9 s, and was not kept. Since `sketch-image-v6` it also turns on the diffusers backend's new `white_surroundings` control, which starts the paper around the drawing from a noised white page while the drawing and a margin beside it start from plain noise, and it adds shadows, water, and roads to the negative prompt, since `v5` backgrounds were never white on the study objects ([the comparison](../results/t09b-object-focused-images.md)). Its controls add `instruction_template` `sketch-image-v6` and `preserves_layout`, its identity is the image backend's, and its peak memory is unavailable.
- **`controlnet`:** `ControlNetCandidateGenerator` draws SD 1.5 line drawings over the strokes by img2img with ControlNet scribble and LCM-LoRA, with the `sd-line-drawing-v1` prompt template. `start` loads it and runs once per canvas size, since the first call at a new size was slower on the Apple GPU. Its candidates preserve the layout.
- **`fake`, the built-in default:** `FakeCandidateGenerator` redraws the strokes at a seed-derived scale and shift on a padded white image and adds a ring and a line, so tests can check that alignment recovers the transform. It takes optional `delay_seconds` and `fail_on_seeds`.

### Reveal (`sketchloop.reveal`)

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class RevealParams:
    min_scale: float = 0.35  # Smallest candidate scale searched
    max_scale: float = 2.2  # Largest candidate scale searched
    scale_count: int = 33  # Scales searched, spaced geometrically
    distance_cap_pixels: float = 30.0  # Chamfer distances are capped at this
    max_alignment_cost_pixels: float = 4.0  # A searched candidate whose best mean distance exceeds this does not align
    attach_distance_pixels: int = 8  # A revealed component this close to a stroke attaches to the sketch
    min_component_pixels: int = 30  # Smaller revealed components are not counted for attachment
    min_reveal_pixels: int = 150  # Fewer revealed pixels is not a usable reveal
    min_attached_share: float = 0.5  # Share of revealed component pixels that must attach
    min_lasso_area_pixels: int = 100  # Smaller loops are refused
    max_lasso_points: int = 1000  # The page simplifies longer paths
    dismiss_reach_pixels: int = 6  # A click this close to a revealed piece hits it
    max_stroke_width_pixels: int = 11  # Thicker marks, such as a clip or a filled area, are not strokes for alignment
    outline_width_pixels: int = 2  # A revealed area thicker than a line is shown as an outline this wide
    lines: LinePartParams = LinePartParams()  # Extraction of new lines
```

`REVEAL_METHOD` names the method and its version, bumped whenever results change.

- **Lasso:** `check_lasso` needs at least 3 distinct points, clamps them into the canvas, allows at most `max_lasso_points`, and needs a filled area of at least `min_lasso_area_pixels`. Otherwise it raises `InvalidLassoError` with one line asking for a larger, closed area. `fill_lasso` fills it.
- **Fit:** `fit_to_sketch` places a layout-preserving candidate as it is through `fit_in_place`, whose cost only reports how well its lines cover the strokes. Any other candidate goes through `fit_candidate`, a chamfer search over `scale_count` scales from `min_scale` to `max_scale` and every shift, against the strokes `keep_thin_strokes` leaves. With no strokes the search returns None. The 2.2 bound comes from the owner's session in [the results](../results/t09b-hidden-candidates.md).
- **Reveal:** `reveal_lines` extracts the placed candidate's new lines against every sketch stroke, thick ones included, shows a thick new area as its outline, keeps what lies inside the lasso, and drops specks. `GuidedDrawing` first removes from the lasso everything within `attach_distance_pixels` of `find_hidden_area`, so strokes under a hand or arm are never revealed as new lines. `score = pixel_count * attached_share`, and a reveal is usable when it meets `min_reveal_pixels` and `min_attached_share`. `[candidates] require_attachment = false` sets the attachment share to 0.
- **Display:** a layout-preserving candidate shows its own image pixels inside the lasso. Any other candidate shows its revealed lines tinted in the reveal's color.
- **Ranking:** `rank_reveals` orders usable reveals by the candidate's Guidance version, newer first, then by score, and ties go to the newer candidate.
- **Hit test:** `find_dismissed` returns the newest visible piece whose mask, grown by `dismiss_reach_pixels`, holds the click.

### Scheduler and pool (`sketchloop.candidate_pool`)

`CandidateScheduler` is a pure state machine driven by events with times from the caller's monotonic clock. It knows nothing about images.

| Name | Values |
| --- | --- |
| `JobKind` | `batch` from Start, a Guidance change, or a settled change, `top_up` while idle, and `lasso` for a lasso with no usable candidate |
| `DropReason` | `misaligned`, `old_prompt`, and `oldest` when a new candidate replaces one in the full pool, `finished` at the drawing's end, `reset` when the person resets suggestions, `sketch_changed` when the sketch changed too much between two pauses, and `pool_full` only in drawings saved before replacement |
| `PoolPolicy` | `pool_size` 10, `batch_size` 2, `change_threshold_pixels` 400, `settle_seconds` 1.75, `prompt_settle_seconds` 1.5, `lasso_wait_candidates` 2, `reset_change_share` 0.5, and the constants `retry_delay_seconds` 5 and `max_consecutive_failures` 3 |

Rules, in priority order:

1. **One job at a time.** No job starts while one runs, during the retry delay after a failure, or after three failures in a row, which makes the runner unavailable for the rest of the drawing.
2. **Waiting lasso first.** A waiting lasso takes the next job as `lasso`. After `lasso_wait_candidates` lasso jobs without a usable reveal, it stops waiting and is recorded as `no_candidate`.
3. **Batches.** A batch of `batch_size` jobs is queued at Start, when an adopted Guidance version is newer than the last batch's, and when a settle shows at least `change_threshold_pixels` new stroke pixels. A new batch replaces unstarted batch jobs. Batch jobs run even while the person draws.
4. **Top-up.** Once strokes exist and no batch jobs are left, one at a time, while the pool holds fewer than `pool_size` or any stale candidate, even while the person draws. It used to wait until the sketch settled, but a real webcam's noise and an arm's shadow on the paper kept the sketch from ever settling, so the pool stopped at the Start batch.
5. **Strokes first.** The runner takes no job until a frame with strokes has arrived, so no candidate comes from a blank page and the prompt alone. The Start batch then runs on the first such frame.
6. **Settling.** An observation is active when more than 40 stroke pixels lie over 2 px from the previous observation's strokes, counted both ways, outside the occluders that `follow.find_occluders` finds in either observation, such as a hand or a sharp shadow. Each part of a dark blob is judged by its nearest edge: beside an edge that fades over 13 px or more, measured within 14 px and with strokes closed away, it is a soft cast shadow, not an occluder. One verdict per blob used to mask a whole shadow that touched the sheet's edge, which dropped over half of the strokes in 52 of 153 captures of a real drawing, so the images followed only specks. Now none of them loses half. An occluder on its own is not activity, since on a real webcam an arm's shadow lay on the paper in every frame and strokes appeared and vanished at its moving edge, so the sketch never settled. The sketch is settled once no active observation has occurred for `settle_seconds` and at least two observations fall in that time.
7. **Guidance adoption.** A Guidance version is used once `prompt_settle_seconds` have passed since its last edit.
8. **Sketch change reset.** On each settle, the runner compares the previous settled sketch with the new one. When at least `reset_change_share` of the larger stroke drawing changed, and at least `change_threshold_pixels` stroke pixels, every hidden candidate is dropped as `sketch_changed` and a fresh batch starts from the new sketch. Revealed pieces stay on the page.

The pool runs oldest first. `find_stale_reason` calls a searched candidate `misaligned` when its latest fit is None or above `max_alignment_cost_pixels`, never a layout-preserving one, then `old_prompt` when its Guidance version is older than the scheduler's. `add_to_pool` appends the new candidate and, while the pool holds more than `pool_size`, removes the one `choose_replaced` names: the oldest misaligned one, then the oldest old-prompt one, then the oldest. Nothing leaves the pool for being stale alone, so a lasso always meets up to `pool_size` candidates.

### Candidate runner (`sketchloop.candidate_runner`)

`CandidateRunner(generator, drawing, policy, params, follow_detector, *, clock, draw_seed, take_frame)` exposes `start_thread`, `step`, `observe`, `adopt_prompt`, `set_paused`, `snapshot`, `wait_for_lasso`, `describe`, `list_finish_drops`, and `close(reason)`. `RunnerState` is `starting`, `idle`, `generating`, or `unavailable`.

- **Observation:** `observe` takes each 0.5 s preview canvas, computes activity, and on a settle measures new strokes since the last batch's source with `FollowDetector.align`, falling back to a stroke-mask difference when alignment fails.
- **Sketch change:** `measure_sketch_change` counts stroke pixels of either settled sketch farther than 8 px from the other's strokes, outside the occluders of both, as a share of the larger one's visible strokes. It also tries the shift that phase correlation finds between the two stroke masks, up to 60 px, and keeps the smaller change, so a sheet nudged on the table is not a new sketch. Pauses are compared in pairs, not against the first sketch, so slow drawing never builds up to a reset. A reset logs a `sketch_changed` event with `change_share`, drops the pool with that reason, and raises the sketch epoch, so a candidate still generating from the old sketch is dropped as `sketch_changed` when it finishes. The page prints one terminal line per reset. `CandidateStatusView.suggestion_resets` counts the drawing's resets by the button and by a changed sketch, and ui.js plays one animation on the Suggest button whenever the count grows, the same for both causes.
- **A step:** take a job under the runner lock, build the request from the latest settled canvas, or the lasso's canvas for a lasso job, with the Initial prompt and the job's Guidance text, release the lock, generate, fit the pool to the latest settled canvas with no lock held, then add the result with `add_to_pool` and queue the generated and dropped events under the lock. A waiting lasso then gets a deferred reveal on a fresh capture of the newest frame from `take_frame`.
- **Pause:** `set_paused` stops new jobs and keeps the ready candidates. A candidate being generated is held at its next denoising step and goes on from there on Resume, through `pausing.gate_steps`, which the runner opens around `generate` and the Diffusers runner passes as `callback_on_step_end`. A held image comes out byte-identical to one never paused, and its recorded `generation_seconds` and the progress on the Suggest button leave the pause out. Closing the runner, at Reset Suggestions or Finish, stops a held or running image at its next step with `GenerationCancelled`, so the model is free at once.
- **Closing:** `close` stops the loop, cancels a waiting lasso, discards a result still running, and returns one dropped event per kept candidate with the given reason.

### Drawing (`sketchloop.drawing`)

`GuidedDrawing` gains these operations, each under the drawing lock except `compose_preview`:

- **Prompts:** the constructor saves `initial_prompt` and writes an empty Guidance version 1 at 0 s. `save_guidance_prompt` adds a version, or replaces the previous one's text when edited within `prompt_settle_seconds`, except version 1, and restores the previous record when a save fails.
- **Captures and lassos:** `take_reveal_capture` takes a PNG `reveal` capture scored against every open reveal. `record_lasso` and `set_lasso_status` keep the lasso.
- **Reveal:** `reveal(lasso, *, request, baseline_capture, canvas, candidates)` fits each candidate to the baseline canvas, keeps the aligned ones, reveals inside the lasso, ranks, and returns None when nothing is usable. The winner's files are saved once under `candidates/candidate-<n>/`, its mask under `reveals/reveal-<k>/revealed.png`. For `another`, the lasso's visible piece ends as `replaced`.
- **Pieces:** `find_piece_at` hit-tests a click. `dismiss` takes a `dismiss` capture only on a hit, ends that window as `dismissed`, and decides it. `hide_piece_at` takes a piece off the overlay first, so a right click shows at once while `dismiss` still scores the piece in its capture, and `show_hidden_pieces` puts it back if the dismissal fails. `clear_reveals` ends every visible piece as `reset` and cancels a waiting lasso.
- **Events and finish:** `log_candidate_events` keeps events for the next save. `finish` records the Guidance prompt as `final_prompt`, ends every open window, and cancels a pending lasso in one atomic save, and it also takes `end`, such as `restarted`.
- **Overlay:** `compose_preview` blends every visible piece and a thin outline of a waiting lasso.

### Controller (`sketchloop.app`)

Every operation that changes a drawing takes the `experiment` and `drawing_number` the tab shows and refuses a mismatch with "This drawing is no longer open. Reload the page."

- **Start:** `start_drawing(name, condition, *, initial_prompt)` refuses a blank Initial prompt before claiming the name and starts a `CandidateRunner` only in an AI drawing. `start_candidate_generator` starts the generator in the background as the page opens, and `generator_readiness` and `generator_problem` report it.
- **Prompts:** `save_guidance_prompt` saves a Guidance version in either condition and hands it to the runner in an AI drawing. `finish_drawing` records the Guidance prompt at Finish as the final prompt and closes the runner only after the save succeeds.
- **Lasso:** `reveal_in_lasso` checks the lasso, takes a `reveal` capture, records the lasso, and reveals from a pool snapshot. With nothing usable it records the lasso as `pending`, asks the runner to wait, and returns `RevealOutcome.PREPARING`. An unavailable runner gives `UNAVAILABLE` and the status `failed`.
- **Pieces:** `show_next_at` reveals the next candidate in the lasso of the piece under a left click through `reveal_another`, and `dismiss_at` hides the piece under a right click. The page's `stream_gesture` calls `hide_piece_at` first and answers with the view without the piece before the dismissal is saved. Dismissing the latest lasso's piece clears the latest lasso, so Another suggestion turns gray until a new lasso shows a piece. The Another suggestion button calls `reveal_another` for the latest lasso.
- **Reset and pause:** `reset_suggestions` clears the visible pieces, closes the runner with `reset` drops, and starts a fresh runner. `set_generation_paused` pauses or resumes generation for this drawing and the ones after it.
- **Orientation:** `set_canvas_orientation` during an open drawing ends it as `restarted` and opens the next drawing of the same experiment with the same condition and Initial prompt. The page asks for confirmation first, and the study export skips restarted drawings.
- **Status:** `describe_candidates` returns a `CandidateStatusView` with the runner state, job kind and time, pool count and size, the latest lasso and its outcome, visible pieces, and a one-line problem for the experimenter.
- **Preview and shutdown:** `preview_guided_sketch` also feeds the runner's `observe`. `close` closes any runner and the generator.

## Records

All additions are optional within schema version 1. New drawings write every key, with empty lists in a no-AI drawing, and older drawings load each new key as null.

| `drawing.json` key | Contents |
| --- | --- |
| `prompt_versions` | `[{"number", "text", "first_edit_seconds", "last_edit_seconds"}]`, the Guidance versions, version 1 being the empty Guidance prompt at 0 s. In drawings saved under ADR 0031, version 1 was the single Prompt at Start. |
| `candidate_method` | `{"name": "hidden-candidates", "version": ..., "params": {...}}` in the `FollowMethod` shape, with every `PoolPolicy` and `RevealParams` value, the activity thresholds, and `REVEAL_METHOD`. Null without AI. |
| `candidate_generator` | The generator's `BackendIdentity`, null without AI. `suggester` holds the generator's class name. |
| `candidates` | Revealed candidates only, in order of first reveal. |
| `lassos` | Every lasso. |
| `reveals` | Every reveal, with its window and decision. |
| `candidate_events` | One event per generated, failed, or dropped candidate, and one `sketch_changed` event with `change_share` per automatic reset. Drawings saved with the Klein worker may also hold `worker_restarted` events. |
| `captures[].trigger` | Adds `reveal` and `dismiss`. |
| `captures[].reveal_scores` | One entry per open reveal in the `CaptureScores` shape with `reveal` in place of `suggestion` and one part. |

`end` adds `restarted`. `initial_prompt` keeps the Initial prompt, `guidance_prompt` the latest Guidance text, and `final_prompt` the Guidance prompt at Finish.

```json
{
  "candidates": [{
    "number": 1, "id": "9f2c...", "job": "batch", "prompt_version": 2, "prompt": "two round wheels", "seed": 1873215,
    "source_seconds": 41.2, "after_capture": 20, "generated_seconds": 49.0,
    "generator": {"adapter": "sketchloop.diffusers", "adapter_version": "1", "execution": "in_process", "model_id": "..."},
    "effective": {"prompt": "a car, side view, two round wheels", "negative_prompt": "...",
                  "controls": {"instruction_template": "sketch-image-v3", "preserves_layout": true, "crop_box": "96,80,320,200",
                               "steps": "...", "guidance": "...", "width": 512, "height": 360}},
    "canvas_box": [0, 0, 512, 360],
    "input": {"path": "candidates/candidate-1/input.png", "...": "ImageRef"},
    "output": {"path": "candidates/candidate-1/output.png", "...": "ImageRef"},
    "timings_seconds": {"generation": "..."},
    "peak_memory_bytes": {"unavailable": "the image backend does not report it"}
  }],
  "lassos": [{"number": 1, "at": "...", "seconds_since_start": 61.4, "capture": 23,
              "points": [[210, 230], [260, 228], [280, 280], [220, 290]], "status": "revealed"}],
  "reveals": [{
    "number": 1, "id": "51ab...", "lasso": 1, "request": "lasso", "requested_at": "...", "shown_at": "...",
    "baseline_capture": 23, "candidate": 1, "fit": {"scale": 1.0, "shift_x": 0.0, "shift_y": 0.0, "cost_pixels": 3.1},
    "mask": {"path": "reveals/reveal-1/revealed.png", "...": "ImageRef"},
    "pixel_count": 812, "skeleton_pixels": 301, "attached_share": 0.91, "score": 738.9,
    "rank": 1, "usable_candidates": 2, "aligned_candidates": 4, "pool_candidates": 10, "color": "#0072B2",
    "timings_seconds": {"capture": 0.02, "alignment": 0.3, "reveal": 0.04, "saving": 0.03},
    "window": {"ended_at": "...", "end": "dismissed", "last_capture": 31},
    "decision": {"method": "...", "rule": {}, "result": "followed", "parts": []}
  }]
}
```

- **Lasso status:** `pending`, `revealed`, `no_candidate`, `cancelled` when a newer lasso replaced it or the drawing ended while it waited, and `failed` when the generator was unavailable.
- **Reveal request:** `lasso` or `another`. A deferred reveal has `requested_at` at the lasso and `shown_at` when the candidate arrived, and its baseline is a fresh `reveal` capture taken just before the piece is shown, so strokes drawn while the lasso waited do not count as following it.
- **Windows:** `WindowEnd` adds `dismissed`, `replaced`, and `reset`. A window runs from `shown_at` until the piece is hidden, replaced, reset, or the drawing ends, so several windows can be open at once.
- **Decisions:** `decide_reveal` calls `decide_follow` with the window's scores and one part under the drawing's `rule`, still `PROVISIONAL_RULE`. A dismissal is a window end, not a selection or a rejection, since a person may hide a piece they just drew.
- **Events:** `failed` events carry the error class and sanitized first line in `message`. Dropped candidates leave no files.

Load checks refuse gaps in candidate, lasso, reveal, and Guidance numbering, a reveal naming a missing lasso or candidate, a lasso or baseline capture that is not a `reveal` capture, masks not mode L at the canvas size, lasso points outside the canvas, reveal scores outside a shown and open window, a decision without an ended window or the reverse, and any candidate record in a no-AI drawing. `list_drawing_images` adds candidate inputs, outputs, and masks, so `load_session` verifies their checksums.

## Failure types and recovery

| Failure | Raised as | Recovery and record |
| --- | --- | --- |
| Generator cannot start | Error from `start` | The server keeps serving, the experimenter panel shows the one-line reason, and the runner turns unavailable after its failure limit. No-AI drawings are unaffected. |
| Model error on one request | `CandidateGenerationError` | `failed` event, a 5 s pause, and unavailable after three in a row. |
| Empty pool or no usable reveal at a lasso | Not an error | `PREPARING`, a `lasso` job, a deferred reveal, or `NONE` after `lasso_wait_candidates`. |
| Stale candidates | Not an error | Refit at every reveal and upkeep, replaced only by a new candidate, each replacement a `dropped` event. A result that arrives after Finish is discarded. |
| Invalid lasso | `InvalidLassoError` | The page shows its one line. Nothing is recorded. |
| Canvas cannot be made at a lasso | `InvalidSketchError` | The capture is kept with its failure, and the lasso is not recorded. |
| Saving fails | `StoreError` | Files from a failed save are retried with the next save. A reveal whose save failed is removed from the overlay and the record. |

Failed runs stay visible: every generation attempt is an event, and a retry is a new job with a new seed rather than an overwrite.

## Threading

| Thread | Work | Locks taken |
| --- | --- | --- |
| Gradio `session` handlers, limit 1 | Start, Finish, Guidance edits, lasso, clicks, reset | Drawing lock, then briefly the runner lock, never both at once |
| Gradio `drawing-capture` group | Interval captures, skipped while the drawing lock is held | Controller capture lock, drawing lock with `blocking=False` |
| Frame timer, every 0.5 s | Preview, plus `CandidateRunner.observe` | Runner observation lock with `blocking=False`, then the runner lock briefly |
| One runner thread per open AI drawing | `step` in a loop | Runner lock for scheduling and pool changes, released before `generate` and before any drawing call |

No code holds two of the drawing lock, the runner lock, and a generator's call lock at once. `cli/serve.py` registers `faulthandler` on SIGUSR1, so the signal prints every thread's stack without stopping the server. The generator is shared across drawings, so a generation still running when the next drawing starts finishes first.

## Settings

```toml
[candidates]
generator = "fake"                # fake, sd-image, or controlnet
pool_size = 10                    # 1 to 20
batch_size = 2                    # 1 to pool_size
change_threshold_pixels = 400     # at least 1
settle_seconds = 1.75             # at least ui.capture_interval_seconds
prompt_settle_seconds = 1.5       # at least 0
lasso_wait_candidates = 2         # at least 1
reset_change_share = 0.5          # above 0 to 1
min_reveal_pixels = 150           # at least 1, study.toml uses 25
require_attachment = true         # study.toml shows any lines inside the lasso
```

`components` builds `PoolPolicy` and `RevealParams` from `[candidates]`, so the controller never reads TOML. `[ui]` sets the page's starting source, webcam autostart, orientation, rotation, experiment, condition, and Initial prompt. `[debug]` holds `temporary_runs`, `show_hidden_images`, and `show_sketching_light`, which `debug.toml` turns on and `study.toml` leaves off.

## Page

The `frontend-developer` owns these details, and the `ux-reviewer` checks them.

- **Prompts:** the Initial prompt is required before Start and gray and read-only during the drawing. The Guidance prompt appears after Start in both conditions and saves on input. A reload restores both.
- **Lasso and clicks:** in an open AI drawing, `static/ui.js` draws the lasso over the sketch view and sends its points in canvas pixels. A left click on a piece shows the next suggestion in its lasso, and a right click hides it.
- **Buttons:** Another suggestion for the latest lasso, shown only in an open AI drawing, and Reset Suggestions and Pause or Resume Suggestions in one row of the experimenter column. A drawing without AI has nothing to reset, which the controller explains.
- **Orientation:** changing it during a drawing asks for confirmation, then restarts the drawing.
- **Status:** a timer reads `describe_candidates` for the participant's status line and the experimenter's alert, while the overlay arrives with each preview.
- **Debug view:** with `show_hidden_images`, the open drawing's hidden images show below the experimenter controls. With `show_sketching_light`, a round light under the sketch view's help icon turns green while the camera sees strokes change or a palm on the sheet, and goes out about a second after both stop. A palm detector finds hands by shape, so shadows do not light it ([ADR 0035](../decisions/0035-palm-detection-for-the-sketching-light.md)).

Touch input is out of scope, and the overlay uses pointer events so it can be added later without a contract change.

## Out of scope

Touch input, continuous generation from every frame, sharing candidates across drawings, a GPU or memory scheduler shared with the image backend, changing the follow rule, telling the system the task, and showing whole candidates to participants.

## Behaviors and failure paths to test

- **Contract and generators (S01, R08):** request validation, checksum and `canvas_box` refusals, the fake's determinism and known transform, and the `sd-image` crop, resize, and placement back onto the canvas with a stub image backend.
- **Reveal (S01):** the search recovers the fake's scale and shift, a layout-preserving candidate is placed as it is, a blank sketch gives no searched fit, lines appear only inside the lasso and never on existing strokes, a detached shape is unusable unless attachment is off, ranking prefers the newer Guidance version and then the score, lasso refusals, and the hit test.
- **Scheduler and pool (S01, R06):** no job before a frame with strokes, settling and activity with a fake clock, batch triggers at and below the threshold, top-up whenever strokes exist, one job at a time, the waiting lasso first, Guidance adoption after it rests, the retry delay and failure limit, replacement order, and a layout-preserving candidate never misaligned.
- **Drawing and runner (S01, S02, S04):** a reveal saves only the winner, once, captures are scored against open reveals only, a click hides one piece with one capture, the next suggestion ends the previous piece as `replaced`, reset ends pieces as `reset` and drops the pool as `reset`, pause keeps the pool and stops jobs, Finish closes every window, and a failed save leaves no reveal.
- **Controller (R07, S03):** a no-AI drawing refuses every reveal call and starts no runner, a stale tab is refused, a blank Initial prompt is refused, a deferred reveal reports `PREPARING` then `REVEALED`, and an orientation change ends the drawing as `restarted` and reopens it with the same condition and Initial prompt.
- **Records and export (S02, S04, R06):** round trips, older drawings loading unchanged, every load check, `decide_reveal` matching `decide_follow`, and the study export skipping restarted drawings.

## Open questions for the owner

1. **Dismissal and following:** should hiding a piece end its follow window, as now, or should the window continue for a fixed time so a part drawn from memory still counts?
2. **Waiting at a lasso:** is waiting for up to two new candidates acceptable before the page says there is no suggestion for this area?
3. **Bounding top-up:** a sketch that no searched candidate fits keeps top-up running while the person is idle. Should it stop after one turnover of `pool_size` jobs on the same settled sketch?
4. **Reader rule:** should drawings record an explicit `prompt_versions_kind`, as [ADR 0032](../decisions/0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md) proposes, so readers need not compare version 1 with `initial_prompt`?

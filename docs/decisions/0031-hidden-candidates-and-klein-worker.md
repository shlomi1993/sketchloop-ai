# ADR 0031: Hidden Klein candidates revealed by a lasso, with one Prompt

Status: accepted, amended by [ADR 0032](0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md) (Initial and Guidance prompts, rolling candidate pool). The Klein worker, its environment, installer option, download, and settings were later removed, and Stable Diffusion 1.5 candidates from the `sd-image` and `controlnet` generators replaced it, as [the T09b design](../design/t09b-hidden-candidates.md) describes. The lasso reveal, records, and failure handling below still hold. Supersedes [ADR 0030](0030-initial-and-guidance-prompts.md) and amends [ADR 0024](0024-next-stroke-suggestions-and-follow-detection.md) and [ADR 0025](0025-drawings-as-the-unit-of-guided-sketching.md).

## Context

T09 serves S01, S02, and S04 in [PROJECT.md](../PROJECT.md), with records under R06, the page under R07, a replaceable component under R08, and timings under R09. The owner judged the strokes from "Suggest next strokes" unhelpful. ControlNet, InstructPix2Pix, and Klein as a local raster editor all failed the local-edit gate, including with region steering ([Klein trial](../research/klein-continuation-trial.md)).

Facts from [the hidden candidate trial](../research/hidden-candidate-reveal.md):

- **Klein output:** FLUX.2 Klein 4B draws clean, complete objects.
- **Alignment:** after a chamfer search over scale and shift, two of six candidates put the owner's webcam wave on a wheel arch, and the reveal under the left arch was a recognizable wheel. Unaligned, Klein drew the car elsewhere.
- **ControlNet:** aligned ControlNet and T2I-Adapter candidates stayed poor, because their lines form scenes rather than one object.
- **Runtime:** Klein runs on Apple silicon only through MLX, about 14 s per candidate with 3.2 to 4.9 GB peak MLX allocation, in a separate environment with MFLUX 0.24.0 and MLX 0.32.5 pinned by [the trial requirements](../research/klein-trial-requirements.txt). The weights, revision `860e87183ceb29e39627c0612ebd66d8ea66e68c` of `mlx-community/flux2-klein-4b-4bit`, are already downloaded. A fresh process per call cost about 3 s.
- **License:** the model repository labels FLUX.2 Klein 4B Apache 2.0, reported as metadata and not as a legal assessment.

Assumptions to verify in the pilot: a pool of about six candidates usually holds one that aligns where a participant draws a lasso, the provisional alignment cost limit separates useful from misaligned candidates, and the follow rule from ADR 0024 transfers to single revealed pieces.

## Decision

The owner decided:

- **One Prompt:** the Initial and Guidance prompts become one field labelled "Prompt", editable during a drawing in both conditions. Edits are coalesced into numbered versions, one per pause in typing, and a settled edit triggers fresh candidates. This supersedes ADR 0030's two fields, while its atomic saving, stale-tab refusal, and one-click Finish stay.
- **Hidden candidates:** whole Klein candidates are generated in the background from the current sketch and the Prompt, kept in memory, and never shown whole. The system is still never told the task.
- **Triggers:** a batch at Start, a new batch when the sketch has changed enough and then settled, and idle top-up one candidate at a time until the pool is full. Top-up pauses when drawing resumes. Only one generation runs at a time, and the latest sketch wins. Thresholds are settings tuned in the pilot.
- **Lasso reveal:** the participant draws a freeform lasso with the mouse. Every candidate is aligned to the current sketch by scale and shift, and only the new lines of the best-attached candidate inside the lasso are revealed. "Another suggestion" reveals from the next candidate for the same lasso. With no usable candidate, the page says it is preparing one and one is generated at once.
- **Pieces:** a revealed piece stays until the participant clicks it, and several can show at once.
- **Pool cleanup:** misaligned, old-Prompt, and surplus candidates are dropped, and the pool is cleared on Finish.
- **Records:** only revealed candidates are saved, with their source, Prompt, seed, alignment, and timings. Every lasso polygon, revealed mask, and dismissal time is saved. Each revealed piece is scored and decided by the follow detector like a suggested part. Dropped candidates appear only as events. Schema version stays 1.
- **Removal:** "Suggest next strokes", its settings card, its settings, and the ControlNet stroke suggester are removed.
- **Hardware:** the study runs Klein on the M2 Pro. The no-AI condition generates nothing, and default checks stay offline.

The architect adds, as detailed in [the T09b design](../design/t09b-hidden-candidates.md):

- **Worker:** Klein runs in a long-lived worker process under its own interpreter, `sketchloop-klein-venv`, created by `install.py --klein` from `requirements/klein-worker.txt`. It speaks one JSON object per line over stdin and stdout and keeps the model loaded. The parent side, `KleinCandidateGenerator`, uses only the standard library, OpenCV, and NumPy. The worker script imports no `sketchloop` code. A long-lived subprocess was chosen over a local HTTP server, which adds a port and readiness handling for one caller, and over `multiprocessing`, which would need `sketchloop` inside the Klein environment.
- **Component:** a `CandidateGenerator` base class in `candidates.py` with a labeled fake and the Klein adapter, chosen by `[candidates] generator`. `ExecutionKind` gains `local_worker`.
- **Pure parts:** the trigger policy is a pure `CandidateScheduler` in `candidate_pool.py`, and alignment, reveal, ranking, and dismissal are pure functions in `reveal.py`. Alignment and reveal reuse the trial's chamfer search and `extract_new_lines`.
- **Runner:** one `CandidateRunner` thread per open AI drawing runs jobs and keeps the pool. It never holds its lock while generating or calling the drawing.
- **Observations:** the 0.5 s preview canvas feeds the runner. Activity is detected by stroke change and the existing occluder mask, and change since the last batch by the existing follow detector's alignment.
- **Records:** `drawing.json` gains `prompt_versions`, `candidate_method`, `candidate_generator`, `candidates`, `lassos`, `reveals`, `candidate_events`, the capture triggers `reveal` and `dismiss`, and per-capture `reveal_scores`. Older drawings load each as null, and older initial, guidance, and suggestion records load unchanged.
- **Follow windows:** each reveal has its own baseline capture and window, from when it is shown until it is dismissed, replaced by Another suggestion, or the drawing ends. Each capture is scored against every open reveal, and the pure `decide_reveal` applies `decide_follow` with one part under the provisional rule. Dismissal is recorded as a window end, not as a selection or a rejection.
- **Legacy code:** the ControlNet suggester, the fake stroke suggester, the `StrokeSuggester` base class, and the live suggestion path are deleted. Reading old drawings needs only the stroke suggestion record types, which stay.

## Consequences

- **Compatibility:** `[stroke_suggester]` becomes an unknown settings section, so local study settings files need `[candidates]` instead. `line_parts.py` moves to the package root when the suggesters are deleted.
- **Platforms:** Windows and Linux keep installing and running with the fake generator. `klein` is refused off macOS arm64 with one line.
- **Memory and latency:** the page process no longer loads an SD 1.5 pipeline for suggestions. The worker adds its MLX allocation and about 1.9 GB process memory. A lasso with nothing usable waits about 15 to 30 s, and filling a pool of six takes about 85 s of idle time. Both are measured in the integration slice.
- **Dependencies:** a second environment with 61 pinned packages is maintained beside the application's. Its pins lack hashes until a later hardening step. The worker verifies the weights' revision and sizes at start, and the downloader hashes every file.
- **Research validity:** whether candidates align where participants draw, the cost limit, and the follow threshold on single pieces stay unverified until the pilot. Inferred following remains a research signal separate from explicit choices.
- **Open questions:** the design lists them for the owner. They cover generating before the first strokes exist, whether Another suggestion replaces the previous piece, whether dismissal ends the follow window, and the acceptable wait at a lasso.

Amended by [ADR 0032](0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md): the One Prompt decision is reversed. A required Initial prompt is typed before Start and fixed, and an optional Guidance prompt is edited during the drawing in numbered versions. The Pool cleanup decision is also reversed. The pool keeps up to `pool_size` candidates at all times, and a new candidate replaces the oldest misaligned one, then the oldest from an older Guidance version, then the oldest. Top-up continues while any candidate is stale, and ranking prefers the newer Guidance version. The other decisions stand.

Later amendment: the Worker decision and the Klein parts of Component, Hardware, Platforms, and Dependencies no longer apply. The Klein worker, `sketchloop-klein-venv`, `install.py --klein`, the Klein download, `[candidates.klein]`, and the worker pins were removed. `[candidates] generator` now chooses `sd-image`, which generates full SD 1.5 images through the page's image backend from a tight crop of the sketch, `controlnet`, which draws SD 1.5 line drawings by img2img, or the labeled `fake`. Both SD generators keep the sketch's layout, so their candidates need no alignment search. [The results](../results/t09b-hidden-candidates.md) keep the Klein measurements as history.

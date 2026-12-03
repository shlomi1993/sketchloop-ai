# Hidden candidate reveal trial

## Question

The owner proposed generating whole candidates in the background, keeping them hidden, and revealing only the new lines inside an area the person selects (S01). Before building the candidate pool, the triggers, and the lasso, this trial checks the assumption the design rests on. A hidden candidate must place a useful part where the person selects, attached to their strokes. It also measures how few denoising steps are fast enough.

## Method

The trial script, `compare_hidden_candidates.py`, is kept locally in the ignored `data/trial-scripts/` folder. It drives the existing `ControlNetStrokeSuggester`, which runs Stable Diffusion 1.5 with ControlNet scribble and LCM-LoRA on MPS in float16. It uses the Initial prompt only and runs on the synthetic car, chair, and airplane and a fresh webcam capture of the wavy car underside. Each candidate's new lines, found with the existing `extract_new_lines`, are revealed only inside the case's marked region. The selection stands in for a lasso. The reveal is scored with the earlier gate, and the pool keeps the best-attached candidate. Outputs stay in ignored storage under `data/continuation-prototype/hidden-0N/`.

- **hidden-01, steps:** 1 to 4 executed steps at strength 0.85 and 1.0, two seeds per pool.
- **hidden-02, conditioning:** sketch conditioning 1.2 and 1.6 and guidance 3.0 at strength 1.0, six seeds per pool.
- **hidden-03, zoom:** as hidden-02, but generating on a window where the drawing spans 60% of the width, then placing the result back.

Run it from the repository root with `sketchloop-ai-venv/bin/python data/trial-scripts/compare_hidden_candidates.py --output <new folder> --camera-sketch <strokes PNG>`, adding `--configs conditioning`, `--seeds`, and `--zoom 0.6` as needed.

## Results

Speed is not the problem. After a 19 to 36 s load, one candidate at 512x360 took about 1.0 s with one executed step, 1.6 s with two, 2.1 s with three, and 2.7 s with four. A pool of six fills in about 15 s of idle time.

Alignment is the problem. Visual review of all 232 candidates found:

- **Few steps:** with one or two executed steps the candidates are blurred gray scenes, with stripes, horizons, and frames rather than line drawings.
- **Strength 0.85:** the candidates mostly redraw the sketch with little added, such as two short ticks under the car.
- **Strength 1.0 and four steps:** these give real objects, but the model treats the sketch as a fragment of a larger scene. It places the car's wheels at the canvas edges, or turns the camera wave into a window or roof detail with the car drawn around it.
- **Stronger conditioning:** this keeps the sketch but adds less around it.
- **Zoom:** this helped the camera sketch. The wave became the car's own outline in several candidates, and some drew wheels below it. Those wheels sat outside the selected arch, and the reveals inside it were mostly ground lines.

The gate passed some reveals that are not useful parts, such as horizon lines in the airplane region, so visual review decides. On that basis, one of 24 zoomed camera candidates revealed part of a wheel under the selected arch. No configuration gave the requested part in most pools.

## Follow-up: other generators and alignment

The owner chose to improve generation before building the interaction.

- **T2I-Adapter, hidden-04:** the existing T2I-Adapter sketch model with LCM-LoRA took 1.9 to 2.8 s per candidate. It was zoomed on a window covering the drawing and the selection, with `--generator adapter --configs adapter --zoom 0.6 --zoom-on selection`. It turned the sketches into striped textures, plants, and signs, and the reveals were hatching. It is worse than ControlNet.
- **Saved Klein outputs:** FLUX.2 Klein 4B from the earlier trials draws clean, complete objects. Revealed in place, its candidates passed the gate in 8 of 12 car, 12 of 12 chair, and 9 of 12 airplane pools. Visually, the car reveals were mostly wheel fragments, and Klein ignored the position of the sparse curve and drew the car elsewhere.
- **Alignment:** `align_hidden_candidates.py`, kept locally beside it, shifts and scales each candidate so its lines best cover the person's strokes. It searches 28 scales from 0.35 to 1.6 and every shift by chamfer distance, then reveals. On the sparse curve this put the curve onto a car's wheel arch in two of nine candidates, revealing a wheel under it. Aligned ControlNet candidates stayed poor, because their lines are scenes rather than one object.
- **Klein on the camera sketch:** the pinned Klein environment was recreated from [the trial requirements](klein-trial-requirements.txt) with MFLUX 0.24.0 and MLX 0.32.5, using weights already on disk. Six candidates with the existing continuation instruction and the prompt "a car, side view" took 13.9 to 15.4 s each, with 3.2 to 4.5 GB peak MLX allocation. Every candidate was a clean side-view car. After alignment, two of six put the wave on a wheel arch, and the reveal under the left arch was a recognizable spoked wheel. The others matched the wave to door or sill lines and revealed little. Outputs stay under `data/continuation-prototype/klein-camera-01/`.

The alignment search takes well under a second per candidate. The automatic gate under-counts these wheels because the extraction removes a band along long straight lines and the hand-placed region clips the wheel, so visual review decides.

## Decision

The combination that works is Klein candidates aligned to the sketch before revealing. It needs Klein's separate MLX runtime as an isolated worker process on Apple silicon, about 14 s per candidate, and a pool large enough that one candidate aligns at the selected place. That is a dependency and architecture decision for the owner and an ADR.

## Alignment cost

Slice 2 of the [T09b design](../design/t09b-hidden-candidates.md) measured `fit_candidate` costs, the mean capped distance from the sketch's strokes to the placed candidate's lines, with strokes from `find_sketch_strokes`. The six Klein camera candidates cost 0.15 to 0.50 px. Seeds 101 and 19, which put the wave on a wheel arch, cost 0.50 and 0.37 px, while seeds 42, 61, 7, and 88, which did not, cost 0.15, 0.27, 0.38, and 0.49 px. The 36 saved synthetic Klein outputs fitted to their own car, chair, airplane, and sparse-curve sketches cost 0.02 to 2.24 px. Fitting each sketch to the other objects' candidates cost 0.11 to 13.85 px, and a sparse sketch such as the camera wave fitted every object at 1.24 px or less. Each fit took 0.16 to 0.41 s on the M2 Pro.

The cost does not separate useful from misaligned candidates. A short stroke lies on some line of almost any object, so a low cost says only that the candidate can cover the strokes, not that the revealed part will help. The default `max_alignment_cost_pixels` is therefore a conservative 4.0 px, about 1.8 times the highest same-object cost, which keeps every measured same-object candidate and drops only candidates that cannot cover the strokes. Ranking by attached reveal pixels and the pilot's visual review decide usefulness.


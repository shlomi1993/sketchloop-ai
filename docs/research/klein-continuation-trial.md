# Quantized Klein continuation trial

## Scope

The owner approved a separate FLUX.2 Klein 4B comparison after reviewing the failed ControlNet and InstructPix2Pix continuations. The trial uses synthetic sketches only. The application, its dependencies, and its component registry are unchanged. No new test functions are added.

Downloaded 11 selected files totaling about 4.62 GB from `mlx-community/flux2-klein-4b-4bit`, pinned to revision `860e87183ceb29e39627c0612ebd66d8ea66e68c`. Every file was checked against its upstream LFS SHA-256 or Git blob hash, and the local manifest additionally records a SHA-256 for each file. Model loading is offline, using the explicit local folder and the Klein 4B base configuration.

A separate environment uses MFLUX 0.24.0 and MLX 0.32.5. Its 61 installed packages are pinned in [the trial requirements](klein-trial-requirements.txt). Exact wheel hashes and the environment record remain with ignored local artifacts. This lock targets CPython 3.14 on macOS arm64 and is not a new application requirement. The published release has a different entry-point API from the current source branch, so the runner uses the installed release's parser and model constructor.

## Protocol

The script, now kept locally in `data/trial-scripts/`, reuses the earlier synthetic car, chair, and airplane sketches. It adds a synthetic sparse curve to probe ambiguity without copying the owner's screenshot. For every case, guided and neutral instructions are compared at seeds 7, 19, and 42, giving 24 outputs. Both original prompt fields and the composed instruction are recorded.

The model receives a 512x384 image padded below the original 512x360 canvas. The inspected release leaves this reference size unchanged. Diagnostics crop off the padding without moving or stretching the sketch. Inference uses four steps, guidance 1.0, four-bit weights, float16 attention/feed-forward computation, the normal residual stream, low-memory callbacks, and a 1 GB MLX cache limit. No small encoder, alternate decoder, LoRA, or extra weights are used.

MLX GPU execution was verified before downloading weights. These are Metal runs, unlike the earlier CPU trials. Each call runs in a fresh process. The manifest records model setup, generation and wall times, peak MLX allocation, and sampled peak process RSS. MLX allocation is not total system memory, and RSS is not added to it. A memory-pressure guard terminates the trial process instead of a running application.

For each call, retain the unmodified padded edit and its metadata, cropped raw output, unfiltered candidate additions, production-filtered additions, both overlays, a worker log, and runtime measurements. The comparison manifest is written after each call. A composite over the original input does not demonstrate preservation in the raw edit, so review both separately.

## Reproduce

Use the isolated interpreter after creating an environment and installing the trial requirements. For example:

```sh
sketchloop-ai-venv/bin/python -m venv data/continuation-prototype/klein-env
data/continuation-prototype/klein-env/bin/python -m pip install -r docs/research/klein-trial-requirements.txt
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python data/trial-scripts/compare_klein_continuations.py --download-only
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python data/trial-scripts/compare_klein_continuations.py --output data/continuation-prototype/klein-new
```

An existing output folder is refused. GPU access must be available to the process. Missing weights fail offline rather than silently fetching another checkpoint. Raw generated metadata and logs can contain local paths and remain ignored with the images.

## Review gate

Judge requested-part relevance, attachment and placement, preservation, unnecessary edits, and usefulness as a small next drawing action. A complete replacement object or a requested part in the wrong place fails. Require useful guided additions in at least two of three seeds for each recognizable object before proposing integration. Evaluate sparse-curve ambiguity and neutral requests separately. Pixel preservation shares and part counts are diagnostics, not quality scores.

## Results

All 24 calls completed on MLX Metal, with no CPU fallback, inference failure, or memory-pressure termination. Model setup took 1.19 to 1.43 s per fresh process. Generation took 14.33 to 18.24 s per call, totaling 354.66 s. Measured subprocess wall time was 17.61 to 22.14 s per call, totaling 440.64 s. Peak MLX allocation ranged from 3.23 to 3.80 GB, and sampled peak process RSS ranged from 1.43 to 1.87 GB. These overlapping memory measures are not added together. No controlled cold-cache benchmark or application integration was performed.

All raw edits and filtered overlays were visually reviewed. The table records agent visual judgments, not participant acceptance or a user-study result.

| Case | Guided seeds 7, 19, 42 | Neutral requests | Assessment |
| --- | --- | --- | --- |
| Car | All three replace the rectangle with a detailed complete car, including roof, windows, and body changes | All three produce complete cars | 0/3 meet the small-addition and preservation gate |
| Chair | All three add two legs in sensible positions beneath the seat, keeping the original rectangles recognizable | All three also add legs, sometimes with doubled outlines or a shifted seat | 3/3 guided outputs are plausible continuations in this narrow example |
| Airplane | All three add recognizable wings but reshape the fuselage and add an unrequested tail, with irregular wing details | Whole-plane completions, including an asymmetric result | 0/3 meet the strict local-edit gate |
| Sparse curve | Two replace the curve with a full car. Seed 42 preserves the curve and adds one nearby wheel | A tiny complete car, no meaningful change, and a small whole-car outline | One potentially useful local guided example, with inconsistent behavior across seeds |

The chair is a meaningful improvement over the earlier InstructPix2Pix trial, which added no legs. The sparse-curve wheel also shows that the model can sometimes make a local edit. Neither observation establishes general reliability. The requested goal can still dominate the current geometry and turn a continuation request into whole-object completion.

Production extraction does not fix that behavior. Car overlays retain fragments of an entire replacement car around the original rectangle. Airplane overlays include tails and incomplete wing boundaries. Guided chair overlays mostly isolate the two legs, with small gaps next to protected input strokes. The sparse local wheel survives extraction, while the two full-car results leave large unrelated outlines.

**Decision:** do not integrate this configuration as the replacement suggester. It fails the prespecified gate on the car and airplane. Hardware feasibility passed for this isolated 512x384 run, and some part generation improved, but useful continuation quality did not pass across objects. Do not equate these timings with the earlier CPU trials or claim that all Klein editing configurations fail.

**Initial next action:** compare stricter instructions with the same weights. That follow-up is completed below. The first 24-output matrix remains the fixed baseline.

Artifacts remain under ignored `data/continuation-prototype/klein-01/`, with raw and overlay sheets for the complete matrix and for each case. Runtime metadata and source/download provenance remain local. No main application behavior or dependencies changed. Full repository checks passed with 243 tests and 4 model tests deselected. The isolated environment also passed `pip check`, and no new test functions were added.

## Stricter-instruction follow-up

After committing the first trial, the owner approved continuing with the same weights. The follow-up compares the same four sketches and seeds 7, 19, and 42 under guided requests only, giving 12 additional outputs paired against the original 12 guided outputs. Model revision, quantization, precision, resolution, padding, sampler, and step count are unchanged. There are no downloads, installs, or application changes in this follow-up.

One generic strict wrapper separates design context from the immediate edit. It requests only the named part, the fewest simple outline strokes, attachment to the input sketch, and preservation of all existing lines and other image regions. It explicitly asks against whole-object redraw or completion. It does not contain case-specific geometry, masks, or extraction rules. The full instruction is recorded per call.

```sh
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python data/trial-scripts/compare_klein_continuations.py --output data/continuation-prototype/klein-strict-new --instruction-style strict --guided-only
```

All 12 follow-up calls completed on MLX Metal without new weights or dependencies. Generation time ranged from 14.13 to 55.79 s, with a median of 14.84 s and a total of 260.86 s. Subprocess wall time ranged from 17.61 to 61.93 s. Peak MLX allocation ranged from 3.23 to 4.76 GB. No inference call or memory guard failed. Timing outliers were retained, and their cause was not isolated, so this is not a performance comparison against the first run.

| Case | First guided trial | Stricter instructions | Change in useful continuation |
| --- | --- | --- | --- |
| Car | 0/3 local edits | 0/3, all complete replacement cars | No demonstrated improvement |
| Chair | 3/3 plausible leg additions | 3/3 plausible leg additions, one with doubled rear-leg outlines | Narrow success retained |
| Airplane | 0/3 local edits | 0/3, wings plus a reshaped fuselage and unwanted tail | Cleaner wing shapes in some outputs, but still whole-object completion |
| Sparse curve | One local wheel and two complete cars | Three complete cars | The earlier local-wheel example did not repeat |

All 12 raw edits and their filtered overlays were visually reviewed. Paired raw and overlay sheets compare the original and strict guided results at the same seeds under ignored `data/continuation-prototype/klein-strict-01/`. These are agent judgments, not participant acceptance scores. The first trial and all artifacts remain intact.

**Decision:** do not integrate the strict wrapper. It still fails the same local-edit gate, and filtered overlays retain unrelated body, roof, and tail fragments. This comparison does not prove that every prompt or every model configuration fails. It provides no basis for adopting stronger wording as the quality fix.

**Next action:** review the paired results with the owner and select a prototype with explicit control over the added region or stroke geometry. Do not launch another broad prompt sweep or integrate the raster editor without a new bounded plan. Any additional weights or dependencies need their own approval. Full repository checks passed with 243 tests and 4 model tests deselected, with no new test functions. The region follow-up below completed this action.

## Region-steered follow-up

The owner approved a bounded test of user-marked edit regions with the same weights, environment, and strict wrapper. The region script, `compare_klein_regions.py`, kept locally in the ignored `data/trial-scripts/` folder, gives each case one hand-placed region where the requested part belongs and compares two ways of steering the model there, since the installed Klein edit pipeline accepts reference images but no mask:

- **Crop:** a window about twice the region's size, at least 192 px wide, is cut from the sketch, scaled to 512x384, and edited with a note that the image is a close-up of where the part belongs. The whole edited window is pasted back, unclipped, so changes anywhere in the close-up are scored.
- **Cue:** the paper pixels inside the region are tinted pale red on the full sketch, and the instruction asks for the part only inside the marked area.

The cases are the synthetic car with one wheel under the left end of the body, the chair with legs below the seat, and the airplane with one left wing. A fourth case came from the owner's webcam: a wavy pen line with two humps, preprocessed through the page's paper-canvas and stroke-extraction steps without rotation and read as a car underside with wheel arches. The sheet's corners were not found, so the clipboard clip also appeared as a stroke. The script keeps only the widest stroke for this case. The request was one wheel under the left arch. Each case and arm ran at seeds 7, 19, and 42, giving 24 calls, 6 more than first planned because of the camera case.

Every call is measured against a gate fixed before the run. New ink is dark output pixels more than about four pixels from original strokes. A call passes when at least 150 new-ink pixels fall inside the region, at least 80% of new ink is inside it, at least half the in-region new-ink components of 30 or more pixels lie within 8 px of original strokes, and at least 95% of original stroke pixels outside the region remain dark within a one-pixel shift. An arm passes a case only when two of three seeds pass and the visual review finds the part plausible.

```sh
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python data/trial-scripts/compare_klein_regions.py --output data/continuation-prototype/klein-region-new --camera-sketch PATH_TO_512x360_STROKE_CANVAS
```

All 24 calls completed on MLX Metal. Generation took 13.72 to 16.69 s, median 13.81 s, and subprocess wall time 16.60 to 20.66 s. Peak MLX allocation ranged from 3.23 to 4.87 GB. No call or memory guard failed.

| Case | Crop | Cue | Visual review |
| --- | --- | --- | --- |
| Car | 0/3, 22-27% of new ink inside the region | 0/3, 10-18% inside | Both arms draw complete cars. The crop draws a whole small car inside the close-up, ignoring the body rectangle. |
| Chair | 0/3, 72-78% inside, all attached | 3/3, 100% inside, all attached | Plausible legs in every output. Crop legs only failed because they extend past the bottom of the marked box. |
| Airplane | 0/3, 5-6% of outside strokes preserved | 0/3, 26-36% inside | The crop draws a whole separate airplane beside the fuselage. The cue redraws the airplane with both wings and a tail. |
| Camera curve | 0/3, 3-6% inside | 0/3, 1-4% inside | Every output is a complete car. The wavy line is treated as a roof or waist line, not as wheel arches, and no wheel lands under the marked arch. |

All raw, placed, and overlay images were visually reviewed. These are agent judgments, not participant acceptance scores.

**Decision:** region steering does not fix whole-object completion. Neither arm passes the car, the airplane, or the real camera sketch, and the chair already passed without a region. Cropping removes the context that would anchor the part, so the model completes a new object in the close-up. A visible region cue is mostly ignored. The agreed stopping rule therefore applies: stop pursuing raster instruction editors as the continuation method. This does not show that every editor or masked inpainting model fails. It shows that this Klein configuration, with prompt or region steering, does not deliver local continuations.

Artifacts remain under ignored `data/continuation-prototype/klein-region-01/`, with the camera capture and its canvases under `data/continuation-prototype/camera-01/`. No application behavior, weights, or dependencies changed, and no test functions were added.

## Sources

- [Original Klein 4B model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [quantized package](https://huggingface.co/mlx-community/flux2-klein-4b-4bit).
- [MFLUX 0.24.0](https://pypi.org/project/mflux/0.24.0/) and [upstream editing documentation](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md).
- Installed MFLUX 0.24.0 source inspected for parsing, explicit local loading, reference dimensions, compute precision, and memory callbacks. This is the implementation used for the recorded run, rather than an assumption that the current upstream branch matches the release.

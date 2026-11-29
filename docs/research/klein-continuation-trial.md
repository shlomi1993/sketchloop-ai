# Quantized Klein continuation trial

## Scope

The owner approved a separate FLUX.2 Klein 4B comparison after reviewing the failed ControlNet and InstructPix2Pix continuations. The trial uses synthetic sketches only. The application, its dependencies, and its component registry are unchanged. No new test functions are added.

Downloaded 11 selected files totaling about 4.62 GB from `mlx-community/flux2-klein-4b-4bit`, pinned to revision `860e87183ceb29e39627c0612ebd66d8ea66e68c`. Every file was checked against its upstream LFS SHA-256 or Git blob hash, and the local manifest additionally records a SHA-256 for each file. Model loading is offline, using the explicit local folder and the Klein 4B base configuration.

A separate environment uses MFLUX 0.24.0 and MLX 0.32.5. Its 61 installed packages are pinned in [the trial requirements](klein-trial-requirements.txt). Exact wheel hashes and the environment record remain with ignored local artifacts. This lock targets CPython 3.14 on macOS arm64 and is not a new application requirement. The published release has a different entry-point API from the current source branch, so the runner uses the installed release's parser and model constructor.

## Protocol

[The script](../../scripts/compare_klein_continuations.py) reuses the earlier synthetic car, chair, and airplane sketches. It adds a synthetic sparse curve to probe ambiguity without copying the owner's screenshot. For every case, guided and neutral instructions are compared at seeds 7, 19, and 42, giving 24 outputs. Both original prompt fields and the composed instruction are recorded.

The model receives a 512x384 image padded below the original 512x360 canvas. The inspected release leaves this reference size unchanged. Diagnostics crop off the padding without moving or stretching the sketch. Inference uses four steps, guidance 1.0, four-bit weights, float16 attention/feed-forward computation, the normal residual stream, low-memory callbacks, and a 1 GB MLX cache limit. No small encoder, alternate decoder, LoRA, or extra weights are used.

MLX GPU execution was verified before downloading weights. These are Metal runs, unlike the earlier CPU trials. Each call runs in a fresh process. The manifest records model setup, generation and wall times, peak MLX allocation, and sampled peak process RSS. MLX allocation is not total system memory, and RSS is not added to it. A memory-pressure guard terminates the trial process instead of a running application.

For each call, retain the unmodified padded edit and its metadata, cropped raw output, unfiltered candidate additions, production-filtered additions, both overlays, a worker log, and runtime measurements. The comparison manifest is written after each call. A composite over the original input does not demonstrate preservation in the raw edit, so review both separately.

## Reproduce

Use the isolated interpreter after creating an environment and installing the trial requirements. For example:

```sh
sketchloop-ai-venv/bin/python -m venv data/continuation-prototype/klein-env
data/continuation-prototype/klein-env/bin/python -m pip install -r docs/research/klein-trial-requirements.txt
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python scripts/compare_klein_continuations.py --download-only
PYTHONPATH=src data/continuation-prototype/klein-env/bin/python scripts/compare_klein_continuations.py --output data/continuation-prototype/klein-new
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

**Next action:** review these successes and failures with the owner, then propose a small stricter-instruction comparison using the already downloaded weights. Separate the intended design context from the immediate edit, ask for only the requested part, and compare against this fixed baseline. This next comparison is proposed, not performed. No further model download is needed for that direction.

Artifacts remain under ignored `data/continuation-prototype/klein-01/`, with raw and overlay sheets for the complete matrix and for each case. Runtime metadata and source/download provenance remain local. No main application behavior or dependencies changed. Full repository checks passed with 243 tests and 4 model tests deselected. The isolated environment also passed `pip check`, and no new test functions were added.

## Sources

- [Original Klein 4B model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [quantized package](https://huggingface.co/mlx-community/flux2-klein-4b-4bit).
- [MFLUX 0.24.0](https://pypi.org/project/mflux/0.24.0/) and [upstream editing documentation](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md).
- Installed MFLUX 0.24.0 source inspected for parsing, explicit local loading, reference dimensions, compute precision, and memory callbacks. This is the implementation used for the recorded run, rather than an assumption that the current upstream branch matches the release.

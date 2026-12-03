# Continuation comparison prototype

## Purpose

The owner reported that next-stroke suggestions were not useful and requested one continuation action driven by the current sketch, an immutable Initial prompt, and an editable Guidance prompt. Before changing the application, compare generation failures with extraction failures on synthetic partial sketches. This is an isolated research script, not a replacement backend or a completed workflow.

## Run

```sh
sketchloop-ai-venv/bin/python data/trial-scripts/compare_continuations.py
```

The script requires the existing pinned SD 1.5, scribble ControlNet, and LCM-LoRA weights. It forces Hugging Face offline mode, loads one set of model components, and shares those components with the installed `StableDiffusionControlNetInpaintPipeline.from_pipe` implementation. It creates a new folder under ignored `data/continuation-prototype/`. It does not load Florence, start a camera, change the application, or download weights. Do not run it as a default repository check.

`--models-dir`, `--output`, and `--seed` override the model folder, new output folder, and seed. An existing output folder is refused. If generation fails, the process fails rather than substituting synthetic model output. Inputs are synthetic, but model outputs are real.

## Comparison

Three synthetic cases omit a requested continuation: a car body without wheels, a chair without legs, and an airplane fuselage without wings. Each case runs three arms with the same seed and sampling settings:

1. **Baseline initial:** existing whole-sketch img2img with the Initial prompt alone.
2. **Baseline guided:** the same pipeline with Initial prompt and Guidance prompt joined by a comma inside the existing line-drawing template.
3. **Masked guided:** the same combined text and model components through the inpainting pipeline, with additions restricted to the sketch neighborhood.

The mask covers the drawing's bounding box grown by 96 px, excluding a band protected by a 9 px elliptical dilation of existing strokes. It is an automatic geometric region, not a semantic selection of the requested part. Pixels outside the mask are restored directly from the input after generation. This guarantees their preservation in the composite, not in the raw model output. It does not establish semantic correctness or prevent artifacts within the editable region.

Every arm uses 5 scheduled LCM steps, strength 0.85, guidance 1.5, and ControlNet scale 0.8. The script records the actual generation time per arm, but includes first-call overhead and does no warm-up, so the timings are not a controlled latency benchmark.

## Inspect

Each case saves its input and mask. Each arm saves:

- `raw.png`: untouched model output.
- `composite.png`: model output with protected input pixels restored in the masked arm.
- `additions.png` and `unfiltered-overlay.png`: candidate dark additions before production extraction.
- `filtered.png` and `overlay.png`: additions surviving the current extraction and part grouping.

`comparison.png` shows inputs and the three filtered overlays. `comparison.json` records prompts, seeds, model revisions, runtime versions, settings, timings, part counts, and candidate/displayed pixel counts. Counts are diagnostic, not quality scores. The thresholded candidate mask differs from the production extractor, so the counts are not a strict filter-retention ratio.

## Technical basis

The installed Diffusers inpainting pipeline has a four-channel UNet path that blends original image latents into protected regions during sampling. This allows the prototype to reuse the existing SD 1.5 weights. Pixel compositing is still explicit because decoded output can change protected pixels. See the [official inpainting guide](https://huggingface.co/docs/diffusers/using-diffusers/inpaint) and [ControlNet pipeline API](https://huggingface.co/docs/diffusers/api/pipelines/controlnet).

A better mask alone cannot make SD 1.5 an instruction-following editor. Combining the two prompts here is a controlled input comparison, not a validated prompt-composition strategy. Results on three synthetic drawings and one seed do not establish usefulness on participants' physical sketches.

## Observed run

Ran all nine real model calls with seed 7, CPU float32, PyTorch 2.14.1, and Diffusers 0.40.0. MPS was not selected by the runtime, so this is not an Apple GPU validation. Model setup took 17.9 s and individual generation calls took 13.4 to 21.0 s. No warm-up or repeated seeds were used. Local outputs are under `data/continuation-prototype/comparison-01/`.

Visual inspection of raw output, unfiltered additions, and filtered overlays found:

| Case | Baseline initial | Baseline guided | Masked guided |
| --- | --- | --- | --- |
| Car | Wheel-like shapes and disconnected diagonals, with poor placement relative to the body | Guidance changes shapes but does not place two useful wheels under the body | Preserves the input, but leaves an incomplete wheel and disconnected diagonals |
| Chair | No added legs | No added legs, despite the explicit guidance | No added legs |
| Airplane | Two wing-like lines extending from near the fuselage | Nearly the same additions as the initial-only arm | Shorter additions clipped to the editable neighborhood |

The masked composites had zero changed pixels outside their masks, as expected from explicit compositing. This says nothing about whether the added geometry is useful. Generation itself is a limiting factor in these examples, since misplaced additions and absent chair legs are visible before extraction. Filtering also changes displayed lines, but cannot recover geometry the model never generated.

**Decision for this prototype:** do not integrate masked continuation as a quality fix. It demonstrates preservation, not improved usefulness. The fixed geometric mask can prevent desirable extensions, and simple concatenation of Initial and Guidance prompts is not reliably interpreted as an editing instruction. This does not establish that all masked methods fail, or that a different model, mask, sampler, prompt, or seed cannot improve results.

**Next action:** review these images with the owner, then compare an instruction-conditioned continuation method before changing the production suggester. A candidate must demonstrate relevant additions, useful placement, and preservation on more varied partial sketches. Any new model download or dependency should be proposed separately. The requested two-prompt UI, removal of prompt suggestions, and one-click Finish remain pending application changes.

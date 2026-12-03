# InstructPix2Pix continuation trial

## Scope and reproduction

The owner approved downloading InstructPix2Pix and evaluating it separately on the same synthetic sketches with multiple seeds. The main application and its component registry are unchanged. No dependency was installed and no test function was added.

Downloaded 12 selected files totaling 2.134 GB from `timbrooks/instruct-pix2pix` at revision `31519b5cb02a7fd89b906d88731cd4d6a7bbf88d`. The selected files are float16 safetensors for the UNet, text encoder, and VAE, with the required model index, scheduler, tokenizer, and component configurations. The download omits duplicate formats and the original monolithic checkpoint. Weights and the download manifest are in ignored `models/instruct-pix2pix/`. Inference requires this local manifest to match the pinned revision and forces offline model loading.

```sh
sketchloop-ai-venv/bin/python data/trial-scripts/compare_instruct_continuations.py --download-only
sketchloop-ai-venv/bin/python data/trial-scripts/compare_instruct_continuations.py --output data/continuation-prototype/instruct-01 --neutral
```

An existing output folder is refused. The script reuses only the synthetic cases and image-saving helpers from [the first comparison](continuation-prototype.md). It does not reuse that model's pipeline, ControlNet, LCM-LoRA, or inpainting mask.

## Design

Use the same 512×360 partial car, chair, and airplane sketches. Each receives seeds 7, 19, and 42 under two conditions, giving 18 real generations:

- **Guided:** the Initial prompt identifies the intended object and view. The Guidance prompt requests wheels, legs, or wings.
- **Neutral:** the same Initial prompt, with an instruction to add one small plausible next part instead of a specified component.

The instruction includes context, the requested addition, preservation of existing lines and viewpoint, and black outlines on white. This is an experimental composition, not a validated translation of arbitrary user prompts. Token counts are recorded and an instruction exceeding the model limit is refused instead of silently truncated.

Use `StableDiffusionInstructPix2PixPipeline` with Euler ancestral sampling, 20 steps, text guidance 7.5, and image guidance 1.5. No ControlNet or LCM settings are applied. The current environment selects CPU float32, loading from the float16 files into float32. Device and precision are printed before inference and recorded. This is not an M2 Pro GPU performance validation. There is no warm-up, so timings include first-call overhead.

Inspect raw edits before filtering or preservation compositing. Each generation saves raw RGB output, thresholded additions, an unfiltered overlay, production-filtered additions, and their overlay. Sheet outputs show the input and each seed separately. The JSON manifest is updated after each completed call so an interrupted run retains its finished results.

Part counts, pixel counts, and the share of original stroke pixels still dark in the raw output are diagnostics. The preservation share is measured without realignment and does not demonstrate exact preservation or usefulness. The overlay always starts from the original input, so inspect raw output to see redraws or deletions. A visually plausible part generated in the wrong place is not a successful continuation.

## Sources

- [Author model release](https://huggingface.co/timbrooks/instruct-pix2pix).
- [Diffusers InstructPix2Pix API](https://huggingface.co/docs/diffusers/api/pipelines/pix2pix).
- [Author guidance tips](https://github.com/timothybrooks/instruct-pix2pix#tips).
- File metadata read at the exact revision immediately before download, with a 2.3 GB selection limit.

## Results

Completed all 18 real generations on CPU float32 with Diffusers 0.40.0 and PyTorch 2.14.1. Pipeline setup took 11.91 s. Generation took 34.93 to 39.01 s per call, totaling 651.4 s across calls. There was no warm-up. These are CPU observations, not M2 Pro GPU latency measurements.

Outputs are under ignored `data/continuation-prototype/instruct-01/`, including `raw-comparison.png`, `overlay-comparison.png`, per-call images, and `comparison.json` with complete prompts and settings.

Visual review across seeds 7, 19, and 42 found:

| Input | Guided instruction | Neutral continuation |
| --- | --- | --- |
| Car body | Seeds 7 and 42 redraw a complete car at different scales and positions. Seed 19 keeps the rectangle with no wheels. | Seeds 7 and 19 keep the rectangle. Seed 42 redraws a complete car. |
| Chair back and seat | All three leave essentially the same geometry, without legs. | All three make essentially no addition. |
| Airplane fuselage | No attached wings. Seed 7 alters the outline. Seeds 19 and 42 add tiny separate airplanes elsewhere. | Similar behavior: outline changes or separate miniature airplanes, without useful attached parts. |

The filtered car overlays retain the original rectangle but surround it with parts of a differently scaled complete car. This is not a useful additive continuation of that rectangle. Chair filters cannot recover legs the model never drew. Airplane filters can retain a miniature airplane as a new part, demonstrating that nonempty extraction is not evidence of a useful suggestion.

**Outcome:** do not integrate this tested configuration. Instruction training alone did not produce dependable small additions on these sparse sketches. It sometimes gives more coherent whole-object images than the previous baseline, but that does not meet the continuation requirement.

This is a bounded negative result at 20 steps, text guidance 7.5, image guidance 1.5, one instruction template, three synthetic sketches, and three seeds. It does not establish failure under every parameter setting or on actual participants' sketches. Exact preservation is not guaranteed, and MPS operation remains untested.

**Next action:** review the comparison with the owner before choosing a larger instruction editor or a different continuation method. FLUX.2 Klein remains a source-reviewed candidate requiring its own memory plan and approval before download. The two-prompt UI, removal of prompt suggestions, and one-click Finish are still pending. Do not replace a real failed method with fake output.

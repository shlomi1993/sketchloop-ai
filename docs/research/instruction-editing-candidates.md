# Local instruction-based editing candidates

Checked 2026-11-28. This source review preceded model execution. At the time of review, no candidate weights were downloaded, dependencies installed, or application behavior changed. The subsequently approved [InstructPix2Pix trial](instructpix2pix-continuation-trial.md) completed 18 calls without demonstrating a dependable continuation method. The existing [continuation prototype](continuation-prototype.md) and its local outputs remain separate from the application.

## Recommendation

Updated 2026-11-29 after the owner confirmed that the current app's strokes remain unhelpful. The two-prompt workflow and layout were checked by the owner. InstructPix2Pix has already failed the small continuation comparison, so do not repeat it as the next candidate.

The owner approved the separate 4-bit FLUX.2 Klein 4B trial, and [all 24 calls completed](klein-continuation-trial.md). Guided chair legs improved, but car and airplane edits failed the small-addition and preservation gate. Do not integrate this configuration. The completed 12-output stricter-instruction follow-up also failed the local-edit gate. Next, review explicit region or stroke control as a separate bounded prototype.

## Candidates at the initial source review

| Candidate | Verified capabilities and integration | Main limitation for this project |
| --- | --- | --- |
| InstructPix2Pix | Trained from SD 1.5 to edit an input image from a text instruction. `StableDiffusionInstructPix2PixPipeline` imports with the existing Diffusers 0.40.0 installation. Selected float16 safetensors total about 2.13 GB for the UNet, text encoder, and VAE, before small configs and tokenizer files. | Spatially correct additions and preservation on partial sketches are unverified. Image/text guidance trades preservation against edits. It is not a stroke planner and may redraw the sketch. |
| FLUX.2 Klein 4B distilled | Native image editing and multi-reference conditioning, Apache 2.0, four-step sampling. `Flux2KleinPipeline` imports with the existing installation. MFLUX documents an Apple MLX implementation with editing and quantization. | Official transformer files total 7.75 GB and text encoder files 8.05 GB, before the VAE and activations. These are file sizes, not measured peak RAM. Full residency is a poor fit for 16 GB shared memory. Quantized MPS/MLX execution, download size, and sketch quality remain unverified. |
| Qwen-Image-Edit 2509/2511 | Instruction-based image editing. The 2511 model card reports improvements in consistency and geometric reasoning. `QwenImageEditPlusPipeline` imports locally. | The 2509 model is listed at 20B parameters in BF16, about 40 GB for those weights alone by arithmetic. Quantized variants may reduce this, but are outside the first low-effort test. No local quality or MPS measurement. |
| FLUX.1 Kontext dev | 12B instruction-based editor with iterative-editing support. `FluxKontextPipeline` imports locally. | About 24 GB for 12B parameters at two bytes each, before other components. The upstream checkpoint is gated and uses a non-commercial license. No reason to start here on this machine when the smaller Klein candidate exists. |
| InstructPix2Pix MagicBrush | Fine-tuned for fine-grained real-image edits. | The authors explicitly warn about large-region edits. The primary release uses checkpoint files and a separate original-code workflow. No evidence that it improves partial-sketch completion. Defer. |

Model repository license labels are reported as metadata, not a legal assessment. The InstructPix2Pix repository labels its release MIT. Its upstream training is based on SD 1.5, so review the actual downloaded artifact terms if adopting it rather than assuming one label settles all component licensing.

## Apple feasibility

The repository already measured SD 1.5 in float16 on the M2 Pro, but that does not validate another model. InstructPix2Pix has the closest architecture and the smallest verified download in this shortlist, which motivates testing it first. Its original project's >18 GB GPU setup is not a minimum claim for the optimized Diffusers pipeline.

The FLUX.2 model card advertises around 13 GB VRAM and the official inference README also mentions around 8 GB under unspecified conditions. Neither is a demonstrated fit or timing for a 16 GB M2 Pro. The actual full component files are a stronger reason to require quantization or staged loading before a Mac trial. NVIDIA CPU offloading examples do not establish an MPS path. MFLUX supports quantization and image-conditioned editing, but would add MLX and platform-specific implementation work if adopted. During the initial review, the generic prequantized-repository pattern was found but an exact 4-bit Klein repository was not verified. The approved experiment below subsequently pinned a package and measured its isolated GPU memory use.

The previous prototype selected CPU float32 in the available execution environment. Future runs must print and record their actual device before inference and must not be reported as MPS validation unless MPS is used.

## Approved Klein experiment design

### Download and environment

Public model metadata checked on 2026-11-29 identifies `mlx-community/flux2-klein-4b-4bit` at revision `860e87183ceb29e39627c0612ebd66d8ea66e68c`. The complete repository totals 4,619,708,452 bytes. Selected transformer, text encoder, VAE, index, and tokenizer files total 4,619,700,117 bytes, about 4.62 GB. Omit the README, Git attributes, and unrelated desktop metadata. File sizes are download sizes, not peak RAM.

Use an ignored, separate environment with `mflux==0.24.0`, then record its resolved dependency versions and hashes. Its published requirements include MLX 0.32.x on macOS and Pillow >=13, whereas the app pins Pillow 12.3.0. Do not install it into the application environment or add it to application dependencies. Package downloads are additional to the model size and must be recorded. Neither MFLUX nor MLX was installed at planning time. The completed trial installed both in a separate environment.

The current MFLUX source supports image-conditioned editing and an explicit local model path. Supply the pinned local package, base-model identity, and offline loading so absent files fail instead of fetching original full-precision weights. Verify the installed release's behavior before inference, since the reviewed source branch can differ from a released wheel. No small encoder, alternative decoder, LoRA, or additional model is part of this trial.

### Hardware and run protocol

The study machine has 16 GB shared memory. Upstream measurements on other Apple machines do not establish its editing peak or latency. Use four-bit weights, low-memory loading, and one model process at a time. Check actual MLX GPU availability before downloading weights. A read-only PyTorch probe found MPS unavailable inside the sandbox but available outside it. The subsequent MLX probe passed before the approved download. Previous trials remain CPU measurements.

1. After approval, resolve the isolated environment and verify Metal execution. Refuse a CPU-only run.
2. Download only the selected files at the pinned revision into ignored storage, validate sizes and checksums, then disable network loading.
3. Reuse the three synthetic car, chair, and airplane inputs. Add a synthetic sparse curve to examine ambiguity like the owner's current example, without copying the screenshot into the repository. Pad 512x360 canvases to 512x384 rather than stretching them, and record any further model-side resizing.
4. Compare guided and neutral continuation instructions for seeds 7, 19, and 42, giving 24 outputs. Preserve both original prompts and the exact composed instruction. Use four steps and distilled guidance 1.0. Start with one feasibility call, then complete the fixed matrix if execution is viable.
5. Save untouched edits before thresholding or filtering. Save diagnostic addition masks and overlays separately. Record actual device, precision, versions, model revision, timings, peak memory, and failures after each call.

### Review and adoption gate

For each output, inspect requested-part relevance, attachment and placement, existing-stroke preservation, unnecessary edits, and whether a person can draw the proposed continuation. A generated wheel elsewhere on the page fails. A finished replacement car fails. A sparse curve may support several interpretations, so assess ambiguity separately from recognizable partial objects.

Require useful guided additions on at least two of three seeds for each recognizable object before proposing integration. This is an owner-review gate, not a statistical quality claim. Review neutral guidance separately. Good preservation diagnostics alone do not pass. Stop on unsupported hardware, unsafe memory pressure, or unexpected downloads and report the failure.

If the trial passes, separately design additive extraction and the single Suggest continuation action. It must preserve the physical sketch, use both prompts, and show no unrelated fragments from a failed edit. If it fails, retain the evidence and reconsider the method rather than renaming the existing strokes as a quality improvement.

The source review itself made no environment or app changes. The subsequently approved isolated trial installed its own tools, downloaded the pinned package, and completed the matrix. The [trial report](klein-continuation-trial.md) records actual measurements and limitations. No application dependency or behavior changed, and no new test functions were added.

## Sources

Primary sources checked on the date above:

- [InstructPix2Pix model card](https://huggingface.co/timbrooks/instruct-pix2pix), [author implementation and guidance tips](https://github.com/timothybrooks/instruct-pix2pix), and [Diffusers pipeline documentation](https://huggingface.co/docs/diffusers/api/pipelines/pix2pix).
- InstructPix2Pix file metadata: [UNet](https://huggingface.co/timbrooks/instruct-pix2pix/tree/main/unet), [text encoder](https://huggingface.co/timbrooks/instruct-pix2pix/tree/main/text_encoder), and [VAE](https://huggingface.co/timbrooks/instruct-pix2pix/tree/main/vae). Selected FP16 safetensors are 1.72 GB, 246 MB, and 167 MB respectively.
- [FLUX.2 Klein 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [official inference implementation](https://github.com/black-forest-labs/flux2), [transformer files](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/main/transformer), [text encoder files](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/main/text_encoder), and [Diffusers API](https://huggingface.co/docs/diffusers/api/pipelines/flux2).
- MFLUX's [FLUX.2 editing implementation](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md) and [quantization documentation](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/common/README.md).
- [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511).
- [FLUX.1 Kontext dev model card](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev).
- [MagicBrush author checkpoint and limitations](https://huggingface.co/osunlp/InstructPix2Pix-MagicBrush).
- Local read-only import checks against the installed Diffusers 0.40.0. Import availability is not runtime or model validation.

Updated primary sources for the next trial:

- [Prequantized MLX model](https://huggingface.co/mlx-community/flux2-klein-4b-4bit) and [pinned file metadata](https://huggingface.co/api/models/mlx-community/flux2-klein-4b-4bit/revision/860e87183ceb29e39627c0612ebd66d8ea66e68c?blobs=true).
- [MFLUX 0.24.0 package metadata](https://pypi.org/pypi/mflux/0.24.0/json) and [published package](https://pypi.org/project/mflux/0.24.0/).
- [FLUX.2 editing and memory options](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md), [editing command implementation](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/cli/flux2_edit_generate.py), and [explicit path resolution](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/common/resolution/prequantized_resolution.py).

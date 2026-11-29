# Local instruction-based editing candidates

Checked 2026-11-28. This source review preceded model execution. At the time of review, no candidate weights were downloaded, dependencies installed, or application behavior changed. The subsequently approved [InstructPix2Pix trial](instructpix2pix-continuation-trial.md) completed 18 calls without demonstrating a dependable continuation method. The existing [continuation prototype](continuation-prototype.md) and its local outputs remain separate from the application.

## Recommendation

Start with an isolated InstructPix2Pix comparison because its pipeline is already available in the installed Diffusers version and its selected float16 weights are much smaller than the newer editors. This is the cheapest way to test whether an instruction-trained editor follows requests like adding chair legs. It is not a claim that it will solve sketch continuation.

Keep FLUX.2 Klein 4B as the next candidate if InstructPix2Pix does not improve usefulness. Its native editing and short sampling schedule are promising, but unquantized weights leave too little headroom on the study machine's 16 GB shared memory. Quantization and its Apple execution path need their own measured prototype. Do not add a second inference framework to the application before quality is demonstrated.

## Candidates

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

The FLUX.2 model card advertises around 13 GB VRAM and the official inference README also mentions around 8 GB under unspecified conditions. Neither is a demonstrated fit or timing for a 16 GB M2 Pro. The actual full component files are a stronger reason to require quantization or staged loading before a Mac trial. NVIDIA CPU offloading examples do not establish an MPS path. MFLUX supports quantization and image-conditioned editing, but would add MLX and platform-specific implementation work if adopted. Its generic prequantized-repository pattern was found, but the exact 4-bit Klein repository could not be verified during this review. Do not promise a download size or memory footprint for it yet.

The previous prototype selected CPU float32 in the available execution environment. Future runs must print and record their actual device before inference and must not be reported as MPS validation unless MPS is used.

## Proposed next experiment, pending owner approval

1. Download only the selected InstructPix2Pix safetensors and required small files into ignored local model storage, with an exact revision pinned. Budget roughly 2.2 GB for the float16 set. Verify file metadata immediately before download.
2. Extend the isolated comparison script rather than the application. Run one model at a time. Preserve the current baseline artifacts for comparison.
3. Express the Initial prompt as context and the Guidance prompt as an edit request. Record both original fields and the composed instruction. Explicitly ask for a small continuation, consistent viewpoint and line style, and preservation of existing strokes. This prompt format is proposed, not validated.
4. Compare at least three seeds on the existing car, chair, and airplane inputs. Include a neutral continuation request without explicit part guidance, to check whether useful suggestions require the participant to specify the exact addition. Inspect raw output before any masking or filtering.
5. Judge requested additions, their placement, line style, preservation, unnecessary changes, and usefulness as something a person can draw next. Record timings and actual device. Pixel counts and similarity are diagnostics, not usefulness scores.
6. Show the owner representative successes and failures. Adopt no backend and change no main UI until the outputs justify it. If quality remains poor, evaluate quantized Klein separately rather than treating instruction training alone as a solution.

All candidates produce edited raster images rather than additive strokes with an exact preservation guarantee. A successful prototype still needs an addition-extraction and overlay design. Local inference avoids transmitting participant drawings to a service. The requested two-prompt UI, removal of prompt suggestions, and one-click Finish remain pending.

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

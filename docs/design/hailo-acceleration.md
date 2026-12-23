# Hailo-10H acceleration

This is the plan and the trial's results. The backend was later kept as a removable experiment with tracked settings in `configs/hailo.toml`, then removed from the code on 2026-12-23. [The insight note](../insights/hailo-accelerator.md) describes what was built and how to restore it.

Status: Phase 0 done on 2026-12-11, and it failed its gate. Nothing is built in the application.

## Idea

The owner's Hailo-10H M.2 module now works on the M2 Pro through a local macOS build of HailoRT 5.5.0 and its PCIe driver, in a Thunderbolt enclosure. The question is whether a model already compiled by Hailo can help this project, so that images or guidance run on the accelerator instead of the Apple GPU or a remote service. Compiling a model ourselves is out of scope for now.

## What exists

### The device on this Mac

- `hailortcli scan` finds the module, and `fw-control identify` reports a Hailo-10H with firmware 5.5.0.
- The local Python binding, `hailo_platform` 5.5.0, is built for Python 3.12 and linked to the local HailoRT build. It includes the `hailo_platform.genai` module. The project's environment runs Python 3.14, so the binding cannot be imported there today.
- Measured speeds stay outside this repository, as the port's notes ask for numbers from Hailo's firmware.

### Hailo's GenAI Model Zoo

The [GenAI Model Zoo](https://github.com/hailo-ai/hailo_model_zoo_genai) for HailoRT 5.5.0 lists [these models](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst), under an MIT repository license with each model under its own license:

| Type | Models | Hailo's published speed |
| --- | --- | --- |
| LLM | Qwen2, Qwen2.5, Qwen3 1.7B and 4B, Llama 3.2 1B, DeepSeek-R1 distill 1.5B, Gemma 4 E2B | 2 to 10 tokens/s |
| VLM | Qwen2-VL-2B, Qwen3-VL-2B, Qwen3-VL-4B | 7.1, 4.9, and 2.3 tokens/s, with 1.0 to 3.6 s to the first token |
| Speech | Whisper Tiny to Medium | |

There is no image generation model for 5.5.0. The [Qwen3-VL-2B page](https://hailo.ai/products/hailo-software/model-explorer/generative-ai/qwen3-vl-2b-instruct/) gives a 512×288 image input, 144 vision tokens per frame, and a 2048-token context. The [apps repository](https://github.com/hailo-ai/hailo-apps) has LLM, VLM, and Whisper examples through `hailo_platform.genai`, and no image generation app.

### Stable Diffusion 1.5 from HailoRT 5.0

- **Package:** Hailo shipped Stable Diffusion 1.5 only with HailoRT 5.0.0 and 5.0.1 and removed it in 5.1.1, according to [the changelog](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/CHANGELOG.rst). Its package, `https://dev-public.hailo.ai/v5.0.1/blob/Stable-Diffusion-1.5.zip`, is still online at 906 MB.
- **Contents:** it holds three HEFs:
  - `clip_vit_l_14_text_encoder.hef`, taking and returning 77×768 token embeddings;
  - `sd_1_5_unet.hef`, taking the 64×64×4 latent, the 320-value sinusoidal timestep embedding, and the 77×768 text embeddings, with no ControlNet or IP-Adapter inputs;
  - `ip_adapter_faces_sd1_5_decoder.hef`, the image decoder, from a 64×64×4 latent to a 512×512 RGB image.
- **Pipeline:** the HailoRT 5.0.1 source, under MIT, shows the pipeline. It encodes the prompts, then runs the UNet for 20 steps on the positive and negative prompts as one batch, with classifier-free guidance at 7.5 and an Euler discrete or DDIM scheduler, then decodes the image.
- **What it lacks:** the pipeline is text to image only. It has an IP-Adapter for faces and a hook for setting the initial noise, but no ControlNet, no image encoder, and no img2img.
- **Version check:** HailoRT 5.0.1 ran this pipeline as a server on the device. Firmware 5.5.0 no longer has that server, so the host would drive each HEF itself through HailoRT's `InferModel` API. On this Mac, the text encoder and the image decoder, compiled for 5.0, load and run on HailoRT and firmware 5.5.0.

### Compiling a model ourselves

The Dataflow Compiler that turns ONNX models into HEFs is Hailo's closed, licensed package for x86-64 Linux, so it cannot be ported to macOS. A compile would run on an x86-64 Linux machine or in an emulated container. A ControlNet scribble model joined to the SD 1.5 UNet is the model this project would want. Hailo publishes no recipe for compiling Stable Diffusion, and the UNet alone needed Hailo's own multi-context flow. So this is a large, uncertain job, which this plan does not take on.

## Options

1. **SD 1.5 sketch images on the Hailo:**
   - **Method:** to keep the sketch's layout without ControlNet, encode the paper canvas into a latent with the SD 1.5 VAE encoder on the Apple GPU or the CPU. Add noise to a set strength, run the remaining steps on the Hailo UNet, and decode the image on the Hailo or the Apple GPU. This is SDEdit image-to-image.
   - **Value:** a second image generator that runs beside the Apple GPU, so the hidden-image pool fills about twice as fast, and the GPU stays free.
   - **Risks:**
     - Earlier image-to-image trials kept the layout loosely and drew weak continuations.
     - The image decoder belongs to a faces IP-Adapter package, so it may be fine-tuned.
2. **A local VLM guide:**
   - **Method:** Qwen3-VL-2B or Qwen2-VL-2B on the Hailo takes the place of Claude in the AI-guided mode.
   - **Value:** frames never leave the machine, which removes the mode's privacy limit (S05).
   - **Risks:** the earlier local Qwen3-VL 8B stroke trial passed only the chair, and a 2B model at 5 to 7 tokens/s needs about 30 s for a stroke suggestion. A realistic job for it is judging whether the person draws, pauses, or is away, which needs only a few tokens.
3. **ControlNet compiled by us:** this fits the hidden images best. It needs an x86-64 Linux machine with the Dataflow Compiler, which this plan defers, as above.

## Recommended approach

### Phase 0: checks, after approving the download

Download the 906 MB SD 1.5 package into ignored `models/hailo/` and read the UNet's inputs. Then a trial script in ignored `data/trial-scripts/` runs in a Python 3.12 environment with the local `hailo_platform`. It runs on the hidden-image comparison sketches, a chair and a car, and drives the three HEFs through `InferModel`, with the scheduler from `diffusers`:

1. Text to image for one prompt, to confirm the pipeline makes sensible images.
2. SDEdit from each sketch at strengths 0.5, 0.65, and 0.8, with 20 steps and three seeds.
3. The same sketches through the current `sketch-to-image` generator on the Apple GPU, for comparison.
4. Time per image on the Hailo alone and with the Apple GPU generating at the same time.

Continue to Phase 1 if a strength keeps the sketch's layout well enough for a lasso to reveal parts of the object where they belong, and the Hailo adds images without slowing the Apple GPU's. Otherwise, stop. Option 2 can be checked next with a 3.2 GB Qwen3-VL-2B download.

### Phase 1: a `hailo-image` generator, if Phase 0 passes

- **Worker:** a worker process runs in the Python 3.12 environment and speaks JSON lines over its standard input and output. The binding is built for Python 3.12 and linked to the local HailoRT build, and a separate process keeps it out of the project's environment, as the Klein worker did in [ADR 0031](../decisions/0031-hidden-candidates-and-klein-worker.md).
- **Generator:** a `hailo-image` candidate generator sends the sketch and prompts to the worker and places the returned image on the canvas, as `sketch-to-image` does. It records the HEF hashes, the strength, the steps, and the seed.
- **Settings:** a `[hailo]` section names the worker's Python and the HEF folder. `configs/hailo.toml` turns it on.
- **Tests:** the offline checks use a fake worker. A separate hardware test needs the module.
- **Decision record:** an ADR records the accelerator and the worker, since study mode could use the generator, as it runs locally.

## Phase 0 results

The owner approved the download on 2026-12-11. A local trial script drove the HEFs from the Mac through `InferModel`, in a worker process with the Python 3.12 binding. The measured speeds and images stay in ignored `data/hailo-sd/`.

- **Fit on the device:** the UNet and the image decoder fit on the module together, but adding the text encoder exhausted its resources. So the trial ran the CLIP text encoder on the Mac's CPU, which takes milliseconds per prompt.
- **Accuracy:** the Hailo UNet's noise prediction matched the PyTorch SD 1.5 UNet at cosine similarity 0.994 on the same inputs. The decoder matched PyTorch's at 0.998, and it expects the latent before dividing by 0.18215, so it holds the standard SD 1.5 decoder with that scale built in.
- **Text to image:** 20 Euler steps with guidance 7.5 made clean product photos of a chair.
- **Speed:** each guided step and each decode took long enough that an image was not faster than the Apple GPU's current ControlNet image.
- **Sketch to image:** SDEdit from a car and a chair sketch at strengths 0.5, 0.65, and 0.8, with three seeds each:
  - At 0.5 and 0.65, the image repeated the sketch on a textured background and added almost nothing.
  - At 0.8, the images added parts, but mostly moved or rescaled the object. Only one car seed put wheels in the arches, and one chair seed roughly kept the seat while adding a back.

**Conclusion:** without ControlNet, the Hailo's SD 1.5 either keeps the sketch and adds nothing, or adds parts in the wrong place, and it is not faster than the Apple GPU. It fails the gate, so Phase 1 is not started. A ControlNet compiled for the Hailo remains the only way to make it useful for hidden images. The local VLM guide in option 2 is the next check if the owner wants one, and it needs the 3.2 GB Qwen3-VL-2B download.

## Options 1 and 2, first attempts

The owner asked to test both the local VLM guide and a compiled ControlNet on 2026-12-11.

- **Local VLM guide:**
  - Qwen3-VL-2B for HailoRT 5.5.0, a 3.2 GB HEF, was downloaded to ignored `models/hailo/`. A local trial script scores it on the scripted car drawing from the Claude guide's Phase 0: judging drawing, pausing, and away from two views, and placing a missing part as a box and outline.
  - Loading it failed. HailoRT streams the HEF to the module, and the module closed the connection after about 2.4 GB, which points to a module with 4 GB of memory.
  - Hailo's model table says such modules need `optimize_memory_on_device`, which moves tokenization to the host. The local macOS build of HailoRT was configured without that client tokenizer. Turning it on needs Rust's `cargo` and `rustup` and a rebuild of libhailort and its Python binding.
- **Compiled ControlNet:**
  - The Dataflow Compiler for Hailo-10H, version 5, comes only from Hailo's Developer Zone after a free registration. It runs only on x86-64 Ubuntu, best with an NVIDIA GPU.
  - Hailo publishes no recipe for compiling Stable Diffusion, and large graphs are known to compile for many hours.
  - Before the compiler, the model can be prepared on the Mac: an ONNX graph joining the ControlNet scribble model and the SD 1.5 UNet, cut where Hailo's UNet is cut. Its inputs would be the latent, the 320-value timestep embedding, the text embeddings, and the sketch, and it can be checked against PyTorch with ONNX Runtime.

## Local VLM guide results

With the owner's approval, Rust was installed with Homebrew, and HailoRT 5.5.0 was rebuilt with `HAILO_BUILD_CLIENT_TOKENIZER=ON` in a separate build folder of the local port. The current build was left as it was. The Python binding was built against the new library into ignored `data/hailo-venv/`, and Qwen3-VL-2B then loaded with `optimize_memory_on_device`. The trial used greedy decoding and a fresh context for each question, on the scripted car drawing from the Claude guide's Phase 0. Speeds and outputs stay in ignored `data/hailo-vlm/`.

- **Drawing state:** given the earlier and the current view, it answered right in 5 of 13 frames, saying "drawing" almost every time.
- **Shadow:** asked only whether a shadow covers the paper, it answered right in 8 of 13 frames, close to chance.
- **Next part:** asked for a missing part's box and outline, it named the window each time. Its coordinates repeated one point or left the image, and none overlapped a missing part.
- **Finding drawn parts:** asked to find the two drawn wheel arches, it returned one box in the wrong place on both frames.

**Conclusion:** Qwen3-VL-2B as quantized for the Hailo cannot judge the drawing or place parts on these sketches, so it fails as a local guide. The larger Qwen3-VL-4B needs a module with 8 GB. The remaining Hailo option is the compiled ControlNet, which the owner keeps for later.

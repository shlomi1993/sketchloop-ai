# Approach 6: Hailo-10H accelerator

**Verdict:** removed. Without a ControlNet, Hailo's SD 1.5 either repeats the sketch or moves the object, and it is not faster than the Apple GPU. Its small local VLM cannot guide either. The backend was kept as a removable experiment for two weeks, then removed from the code on 2026-12-23, so the core no longer carries its settings. This note records the experiment in enough detail to repeat it or restore the code. A ControlNet compiled for the Hailo remains the only way found to make the device useful for hidden images.

## What it was

The owner's Hailo-10H M.2 module, with 4 GB of memory, works on the M2 Pro in a Thunderbolt enclosure through a local macOS port of HailoRT 5.5.0 and its PCIe driver. The idea was to make hidden images on the accelerator, beside or instead of the Apple GPU, or to run a local guide there instead of Claude or Codex, so frames never leave the machine ([the plan](../design/hailo-acceleration.md)).

Hailo's GenAI Model Zoo for 5.5.0 has no image generator, only LLMs, small VLMs, and Whisper. Hailo shipped Stable Diffusion 1.5 only with HailoRT 5.0.0 and 5.0.1, as a 906 MB package of three compiled models (HEFs):

| HEF | Input | Output |
| --- | --- | --- |
| `clip_vit_l_14_text_encoder.hef` | 77×768 token embeddings | 77×768 text embeddings |
| `sd_1_5_unet.hef` | The 64×64×4 latent, the 320-value sinusoidal timestep embedding, and the text embeddings, with a batch of two | The predicted noise |
| `ip_adapter_faces_sd1_5_decoder.hef` | A 64×64×4 latent, before dividing by 0.18215 | A 512×512 RGB image from -1 to 1 |

The package has no image encoder, no ControlNet, and no image-to-image. Its pipeline in the HailoRT 5.0.1 source, under MIT, is text to image with 20 Euler or DDIM steps and classifier-free guidance at 7.5, run as a server on the device. Firmware 5.5.0 no longer has that server, so the host drives each HEF itself through HailoRT's `InferModel` API. The HEFs compiled for 5.0 load and run on HailoRT and firmware 5.5.0.

## What was built

The `hailo-image` backend made one hidden image from the sketch by SDEdit, the only way to start from the sketch without an image encoder or ControlNet on the device. The `sketch-to-image` candidate generator drove it like the SD 1.5 backends, so the rest of the app did not change.

### Pipeline

1. **Prompts:** the CLIP tokenizer and text encoder from the local SD 1.5 weights ran on the host CPU, since only the UNet and the decoder fit on the device together. The negative and positive prompts were encoded as one batch, cut at 77 tokens, since the compiled UNet fixes the text length. Each image recorded `prompt_truncated`, and the settings page warned that only about the first 40 words were read.
2. **Sketch:** the grayscale paper canvas was centered on white paper at 512×512, the UNet's fixed latent size, and a larger canvas was refused. The PyTorch SD 1.5 VAE encoder on the host turned it into a latent scaled by 0.18215.
3. **Noise:** an `EulerDiscreteScheduler` from the same weights set the steps, and the latent was noised to the timestep where the last `strength` share of the steps begins, from a seeded torch generator.
4. **Denoising:** each remaining step sent the scaled latent, as two NHWC frames, the timestep embedding with cosine first, and the two text embeddings to the device UNet. The host combined the two predictions with the guidance scale and stepped the scheduler. Pause held the image between steps through `pausing.pass_step`, as with the other backends.
5. **Decoding:** the device decoder turned the final latent, without dividing by 0.18215, into a 512×512 image, which was cropped back to the sketch's size and saved as the candidate's PNG.

### Device worker

The HailoRT Python binding was built for Python 3.12 and linked to the local HailoRT build, while the project runs Python 3.14, so the device ran in a worker process with its own Python in ignored `data/hailo-venv/`. The worker imported only numpy and `hailo_platform`.

- **Start:** the backend started `hailo_image_worker.py <HEF folder>` with the configured Python on its first image. The worker created a `VDevice` with round-robin scheduling and configured the UNet at batch 2 and the decoder at batch 1, with float32 inputs and outputs, where they stayed until it ended. It then sent `load_seconds`.
- **Messages:** each message in both directions was a little-endian 8-byte length followed by an npz archive, read without pickles. A request named its model under `kind`, `unet` or `decode`, and held one array per input with the frames on the first axis, matched to the HEF's input streams by the last part of their names. The reply held the stacked `output` and the device `seconds`, with a 60 s device timeout per batch.
- **End:** closing the worker's input ended it, and the backend killed it after 10 s, so the device was free for the next server.

### Settings and records

- `configs/hailo.toml` chose `[generator] backend = "hailo-image"` with `sketch-to-image` as the candidate generator, a webcam, temporary runs, and a chair drawing already open.
- `[generator.hailo]` held `worker_python`, resolved against the settings file's folder, `steps` (20, at least 1), and `strength` (0.65, above 0 and at most 1). The backend also took `guidance_scale` (7.5) as a control, with steps from 1 to 50 and strength from 0.05 to 1.
- The settings page listed the three options under Hidden images when the Hailo engine was chosen, and refused a canvas side above 512 px for it, through two hooks on `ExperimentalGenerator` that only this backend used, `settings_table` and `max_side_pixels`.
- Each round recorded the adapter `sketchloop.hailo-image` version 1 as a `local_worker`, the model as the local SD 1.5 revision plus "Hailo SD 1.5 HEFs (HailoRT 5.0.1)", and the scheduler, resolution, seed, `device = "hailo-10h"`, `text_encoder_device = "cpu"`, and `prompt_truncated`. Records that name this adapter still load, since records keep the adapter as text.
- One test, marked `model`, made a 360×512 chair image on the device with 8 steps and skipped when the worker's Python was missing.

## What was measured

Measured device speeds and outputs stay in ignored `data/hailo-sd/` and `data/hailo-vlm/`, following the port's notes, which ask for numbers from Hailo's firmware.

- **Fit on the device:** the UNet and the decoder fit together, but adding the text encoder exhausted the module, so the text encoder ran on the CPU in milliseconds per prompt.
- **SD 1.5 accuracy:** the Hailo UNet's noise prediction matched PyTorch's SD 1.5 UNet at cosine similarity 0.994 on the same inputs, and the decoder matched PyTorch's at 0.998. The decoder holds the standard SD 1.5 decoder with the latent scale built in, despite its faces IP-Adapter name.
- **Text to image:** 20 Euler steps at guidance 7.5 made clean product photos of a chair.
- **Sketch to image:** on a car and a chair sketch at strengths 0.5, 0.65, and 0.8, with three seeds each, the images at 0.5 and 0.65 repeated the sketch on a textured background and added almost nothing. At 0.8 they added parts but mostly moved or rescaled the object. Only one car seed put wheels in the arches, and one chair seed roughly kept the seat while adding a back.
- **Speed:** a guided image was not faster than the Apple GPU's current ControlNet image.
- **Local VLM guide:** the 3.2 GB Qwen3-VL-2B HEF stopped loading after about 2.4 GB until HailoRT was rebuilt with its client tokenizer (`HAILO_BUILD_CLIENT_TOKENIZER=ON`, which needs Rust) and loaded with `optimize_memory_on_device`. On the Claude guide's scripted 13-frame car drawing, with greedy decoding and a fresh context per question, it judged the drawing state right in 5 of 13 frames, saying "drawing" almost every time. It detected shadows in 8 of 13, near chance, named the window as the next part every time with coordinates that repeated a point or left the image, and returned one misplaced box when asked for the two drawn wheel arches. Qwen3-VL-4B needs a module with 8 GB.

## What it taught

- **Layout control matters more than speed.** The UNet ran correctly on the device, but without ControlNet the image cannot follow the strokes, which hidden images depend on.
- **An accelerator does not help if the model is missing.** The model zoo targets language models, and compiling SD with ControlNet needs Hailo's Dataflow Compiler on an x86-64 Ubuntu machine, with no published recipe.
- **Small local VLMs cannot guide yet.** A 2B model quantized for the device could not judge drawing from frames or place parts, while Claude did both in every scripted turn.
- **A parked experiment still costs the core.** Its settings table, three settings-page fields, range checks, and two engine hooks stayed in the core and its tests while nothing used them, which is why the code was removed rather than kept.

## What a ControlNet port would need

A useful Hailo backend needs the ControlNet scribble model joined to the SD 1.5 UNet and compiled as one HEF:

1. On the Mac, export one ONNX graph that joins ControlNet scribble and the SD 1.5 UNet, cut where Hailo's UNet is cut. Its inputs would be the latent, the 320-value timestep embedding, the text embeddings, and the sketch. Check it against PyTorch with ONNX Runtime.
2. On an x86-64 Ubuntu machine, best with an NVIDIA GPU, compile it with the Dataflow Compiler for Hailo-10H version 5, which Hailo's Developer Zone offers after a free registration. Large graphs are known to compile for many hours, and the UNet alone needed Hailo's multi-context flow.
3. Check that it fits beside the decoder in 4 GB, then restore the backend below and replace SDEdit with the ControlNet input.

## Restoring the code

The code was removed in one commit, right after `c2b7a50`, the last commit that holds it. Find the removal commit with `git log --oneline --grep "Hailo-10H experiment"`, then restore everything with `git revert <commit>`, which brings back the files and the settings in one step. To read the files without restoring them, use `git show c2b7a50:<path>`. The commit holds:

| Part | Where it was |
| --- | --- |
| Backend and worker | `src/sketchloop/experiments/hailo/hailo_image.py` and `hailo_image_worker.py` |
| Device test | `tests/experiments/hailo/test_hailo_image.py` |
| Settings file | `configs/hailo.toml`, listed in `configs/README.md` |
| Catalog line | `HailoImageGenerator` in `src/sketchloop/experiments/catalog.py` |
| Settings | `HailoSettings` and `GeneratorSettings.hailo` in `settings/config.py`, with the steps minimum and the strength range, its export in `settings/__init__.py`, and `generator.hailo` in the table order of `settings/files.py` |
| Settings page | The three `generator.hailo` fields in `settings/listed.py`, with the `list_engines` branch for an experiment's own table, and the canvas size check in `check_listed` in `settings/files.py` |
| Engine hooks | `settings_table` and `max_side_pixels` on `ExperimentalGenerator` in `components.py` |

To run it after restoring, connect the module, build the macOS HailoRT port with its client tokenizer, create a Python 3.12 environment with its `hailo_platform` in ignored `data/hailo-venv/`, unpack Hailo's SD 1.5 package from `https://dev-public.hailo.ai/v5.0.1/blob/Stable-Diffusion-1.5.zip` into ignored `models/hailo/stable-diffusion-1.5/`, and fetch the SD 1.5 weights with `scripts/download_models.py`. Then `scripts/restart_server.sh configs/hailo.toml` makes the hidden images on the device, and `pytest -m model tests/experiments/hailo/test_hailo_image.py` checks one image.

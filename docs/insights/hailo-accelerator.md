# Approach 6: Hailo-10H accelerator

**Verdict:** parked. Without a ControlNet, Hailo's SD 1.5 either repeats the sketch or moves the object, and it is not faster than the Apple GPU. Its small local VLM cannot guide either. A ControlNet compiled for the Hailo is kept as an option for later.

## What it was

The owner's Hailo-10H module works on the M2 Pro through a local macOS port of HailoRT 5.5.0. The idea was to make hidden images on the accelerator, or to run a local guide there instead of Claude or Codex ([the plan](../design/hailo-acceleration.md)). Hailo's GenAI Model Zoo for 5.5.0 has no image generator, only LLMs, small VLMs, and Whisper. An older SD 1.5 package from HailoRT 5.0.1 has a text encoder, a UNet, and an image decoder, but no image encoder and no ControlNet.

## What was measured

Measured device speeds and outputs stay in ignored `data/hailo-sd/` and `data/hailo-vlm/`, following the port's notes.

- **SD 1.5 accuracy:** the Hailo UNet matched PyTorch's at cosine similarity 0.994 on the same inputs, and the decoder at 0.998. Only the UNet and decoder fit on the device together, so the text encoder ran on the CPU.
- **Sketch to image:** without ControlNet, the sketch could only start the image, as SDEdit. At strengths 0.5 and 0.65 the images repeated the sketch and added almost nothing. At 0.8 they added parts but mostly moved or rescaled the object, and only one car seed put wheels in the arches.
- **Speed:** a guided image was not faster than the Apple GPU's current ControlNet image.
- **Local VLM guide:** Qwen3-VL-2B loaded only after rebuilding the local HailoRT with its client tokenizer, since the module has 4 GB. On the Claude guide's scripted car drawing it judged the drawing state right in 5 of 13 frames, saying "drawing" almost every time, detected shadows near chance, and placed no missing part on the drawing.

## What it taught

- **Layout control matters more than speed.** The UNet ran correctly on the device, but without ControlNet the image cannot follow the strokes, which hidden images depend on.
- **An accelerator does not help if the model is missing.** The model zoo targets language models, and compiling SD with ControlNet needs Hailo's Dataflow Compiler on an x86-64 Ubuntu machine, with no published recipe.
- **Small local VLMs cannot guide yet.** A 2B model quantized for the device could not judge drawing from frames or place parts, while Claude did both in every scripted turn.

## How to run it

The experiment needs the module connected, the macOS HailoRT build, a Python 3.12 environment with its `hailo_platform` in ignored `data/hailo-venv/`, Hailo's SD 1.5 HEFs in ignored `models/hailo/stable-diffusion-1.5/`, and the SD 1.5 weights from `scripts/download_models.py`. Then `scripts/restart_server.sh configs/hailo.toml` makes the hidden images with the `hailo-image` backend, and `pytest -m model tests/experiments/hailo/test_hailo_image.py` checks one image on the device. The backend is `src/sketchloop/experiments/hailo/hailo_image.py`, and the device runs in `hailo_image_worker.py` beside it. A ControlNet would be prepared on the Mac as one ONNX graph joining the ControlNet scribble model and the SD 1.5 UNet, cut where Hailo's UNet is cut, and then compiled on an x86-64 Linux machine.

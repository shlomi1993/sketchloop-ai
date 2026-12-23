<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sketchloop-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/sketchloop-logo-light.svg">
    <img src="assets/sketchloop-logo-light.svg" alt="SketchLoop AI" width="720">
  </picture>
</p>

<p align="center">
  <b>Draw on paper. Let AI suggest what comes next. Keep drawing.</b><br><br>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="https://docs.pytest.org"><img src="https://img.shields.io/badge/Tested%20with-Pytest-0A9EDC?logo=pytest&logoColor=white" alt="Tested with Pytest"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/shlomi1993/sketchloop-ai/actions/workflows/checks.yml"><img src="https://github.com/shlomi1993/sketchloop-ai/actions/workflows/checks.yml/badge.svg" alt="CI tests"></a>
  <br>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/docs/diffusers"><img src="https://img.shields.io/badge/Diffusers-FFD21E?logo=huggingface&logoColor=black" alt="Diffusers"></a>
  <a href="https://www.gradio.app"><img src="https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white" alt="Gradio"></a>
  <a href="https://opencv.org"><img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"></a>
  <a href="https://huggingface.co/lllyasviel/control_v11p_sd15_scribble"><img src="https://img.shields.io/badge/Stable%20Diffusion%201.5-ControlNet-8A2BE2" alt="Stable Diffusion 1.5 with ControlNet"></a>
</p>

# SketchLoop AI

SketchLoop is a Python research library and local browser page for designing with a pencil, a webcam, and generative AI. A webcam watches the paper. With AI on, the person circles an area of the sketch on screen and sees a suggestion of how to continue there. SketchLoop records each drawing, so you can later check whether the person followed each suggestion, and can record the camera and the sketch view once a second for research.

```mermaid
flowchart LR
    draw["✏️ Draw on paper"] --> cam["📷 Webcam"] --> ai["✨ Hidden AI images"] --> circle["🖱️ Circle an area"] --> show["Suggestion appears"] --> draw
    show -.-> rec[("Recorded: followed or not")]
```

## Quick start

You need Python 3.11 or newer and git. A webcam is optional, and a GPU makes generation faster.

**1. Download and install**

```sh
git clone https://github.com/shlomi1993/sketchloop-ai.git
cd sketchloop-ai
python3 install.py
```

**2. Activate the environment**

| macOS and Linux | Windows |
| --- | --- |
| `. sketchloop-ai-venv/bin/activate` | `sketchloop-ai-venv\Scripts\Activate.ps1` |

On Windows, install with `py -3 install.py`.

**3. Try it without models**

```sh
sketchloop start
```

Open <http://127.0.0.1:7860>. Fake models make labeled test images, so the whole flow works in seconds.

**4. Use the real models**

```sh
python scripts/download_models.py --config configs/study.toml   # once, about 6 GB
sketchloop start --config configs/study.toml
```

## Using the page

The sketch fills the screen, and every control sits in the sidebar beside it.

<p align="center">
  <img src="assets/study-page.png" alt="The SketchLoop page with a webcam sketch of a chair, a revealed seat suggestion, and numbered notes on each control">
</p>

1. **Experimenter:** type an experiment name such as `participant1_car`, choose With AI or Without AI, type an Initial prompt, and press **Start drawing**.
2. **Participant:** draws on paper. With AI, they circle an area on screen to see a suggestion there.
   - **✦ Suggest** shows another suggestion in the latest circle. The button fills up as the next suggestion is prepared.
   - A left click on a piece shows the next suggestion in its place, and a right click hides it.
   - The **Guidance prompt** steers the next suggestions once they press **Send** in its corner.
3. **Finish:** press **Finish Drawing** to save the final sketch.

The **Camera** control under the camera view chooses **Off**, **Stream**, which shows the sketch, or **Record**, which also saves a camera frame and the sketch view each second into `runs/recordings/` while a red REC timer runs. The page saves the sketch every second while a drawing is open. The **?** icon on the sketch shows the current status, **System messages** in the sidebar names the drawing and its state, and problems appear in a red popup. Everything runs on your machine and is served only to 127.0.0.1. See [the study guide](docs/STUDY-GUIDE.md) for the full procedure.

## Commands

| Command | What it does |
| --- | --- |
| `sketchloop start` | Open the browser page, also the default with no command |
| `sketchloop config` | Create, change, and delete settings files in the browser |
| `sketchloop study summary` | List the study drawings |
| `sketchloop study export` | Export the final drawings under blind codes, keeping the key local |
| `sketchloop dev run SKETCH --prompt TEXT` | Generate images from a sketch file in the terminal |
| `sketchloop dev show runs/SESSION` | Print a saved session and check its files |
| `sketchloop dev rerun runs/SESSION --round N` | Repeat a saved round |
| `sketchloop dev benchmark SKETCH --prompt TEXT` | Time each stage over repeated rounds |

Add `--help` to any command for its options.

## Configuration

Settings live in TOML files passed with `--config`. Flags override the file, and nothing is read without `--config`.

Run `sketchloop config` to edit them in the browser. It shows only the settings that apply to what you choose, takes back any unsaved change, resets a section or the whole file to the defaults, and saves only files the app accepts.

<p align="center">
  <img src="assets/settings-page.png" alt="The settings page with the study file open, showing the suggestion approach and the hidden images settings">
</p>

While the app runs, **Settings** at the top of its page opens the same settings page, and loads another file without going back to the terminal. Loading starts SketchLoop again with that file, and the open tab comes back by itself. Flags given at the start still win.

| File | Use it for |
| --- | --- |
| [configs/study.toml](configs/study.toml) | The user study, with the real models and the webcam |
| [configs/debug.toml](configs/debug.toml) | Trying the page, with a drawing already open and nothing kept |
| [configs/example.toml](configs/example.toml) | Learning the settings, with the options beside each. It needs no webcam |

[configs/README.md](configs/README.md) explains every settings file.

## Use it as a library

Each part sits behind a base class, so you can replace it without touching the rest: `Generator`, `Preprocessor`, `Evaluator`, `ExperimentStore`, and `CaptureSource`.

```python
from pathlib import Path

from sketchloop.backends.fake import FakeGenerator
from sketchloop.capture import load_sketch_file
from sketchloop.domain import Guidance, SketchSource
from sketchloop.experiments.stores import FolderStore
from sketchloop.session import SketchSession

session = SketchSession(FakeGenerator(), FolderStore(Path("runs")))
sketch, payload = load_sketch_file(Path("sketch-examples/sketch-photo.jpg"))
outcome = session.run_round(sketch, payload, Guidance(prompt="modern chair"), source=SketchSource.FILE, n_candidates=2)
print(outcome.folder)
```

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) and the [call graph](docs/call-graph.html) for how the parts fit together.

## Models

| Model | Role | License |
| --- | --- | --- |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | Image generator | CreativeML OpenRAIL-M |
| [ControlNet scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble) | Keeps images on the sketch's lines | CreativeML OpenRAIL-M |
| [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) | 4-step `fast` mode | OpenRAIL++ |
| [T2I-Adapter sketch](https://huggingface.co/TencentARC/t2iadapter_sketch_sd15v2) | Optional second backend | Apache 2.0 |
| [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | Optional prompt-match scores | MIT |

## Experiments

Seven ways of guiding a sketch were tried before the study settled on hidden images. [The insights](docs/insights/README.md) record what each one taught.

| # | Approach | Outcome |
| --- | --- | --- |
| 1 | [Image suggestions on click](docs/insights/image-suggestions-on-click.md) | Too slow, and it designed for the person |
| 2 | [Stroke suggestions on click](docs/insights/stroke-suggestions-on-click.md) | Faster, but the parts were rarely useful |
| 3 | [Hidden images](docs/insights/hidden-images.md) | **Used for the study** |
| 4 | [Claude guide](docs/insights/claude-guide.md) | Kept as a debug-only experiment, since frames go to Anthropic |
| 5 | [Codex guide](docs/insights/codex-guide.md) | Kept as a debug-only experiment, since frames go to OpenAI |
| 6 | [Hailo-10H accelerator](docs/insights/hailo-accelerator.md) | Removed from the code, see below |
| 7 | [Antigravity guide](docs/insights/antigravity-guide.md) | Tried by hand, with no adapter |

**Hailo-10H accelerator.** This experiment made hidden images on a Hailo-10H AI accelerator attached to the Mac, so the Apple GPU stayed free and nothing left the machine. Hailo offers Stable Diffusion 1.5 for the device, but without ControlNet. So the sketch could only serve as the starting point of each image. At low strength the images repeated the sketch, and at high strength they moved the object away from the strokes, so a lasso showed the wrong place. The device was also not faster than the Apple GPU, and its small local vision model could not judge the drawing or place parts. The backend was removed in commit [`8ea0355`](https://github.com/shlomi1993/sketchloop-ai/commit/8ea0355), and the last code is in [`c2b7a50`](https://github.com/shlomi1993/sketchloop-ai/tree/c2b7a50/src/sketchloop/experiments/hailo). [Its note](docs/insights/hailo-accelerator.md) explains the design, the measurements, how to restore it, and what a ControlNet compiled for the device would need.

## Development

The installer also installs the development tools and turns on the Git hooks, which check every commit and push.

**Layout**

| Folder | Holds |
| --- | --- |
| `src/sketchloop/` | The library, with the controller in `app/`, the hidden images in `candidates/`, the browser page in `page/`, settings in `settings/`, and records and set-aside approaches in `experiments/` |
| `tests/` | Offline tests that mirror `src/` |
| `configs/` | Settings files for the study, debugging, and examples |
| `scripts/` | The check script, the model download, and research tools |
| `docs/` | Requirements, architecture, decisions, and the current status |

**Making a change**

Pick a task from the [roadmap](docs/ROADMAP.md), write the smallest complete change with its tests, and follow the code style in [AGENTS.md](AGENTS.md), which coding agents also start from. Record a lasting design choice as a [decision](docs/decisions/), and never commit what [PRIVACY.md](docs/PRIVACY.md) lists.

**Checks**

```sh
python scripts/check.py           # lint, privacy guard, and quick tests
python scripts/check.py --staged  # tests of staged files only, before each commit
python scripts/check.py --all     # every offline test, before each push and in CI
python -m pytest -m model         # real-model tests, after the download
```

The checks need no camera, GPU, network, or model weights. CI runs them on Windows, macOS, and Ubuntu with Python 3.11 and 3.12, and a [manual workflow](docs/DEVELOPMENT.md#windows-model-check) runs the real model on GitHub's Windows runner. [The development guide](docs/DEVELOPMENT.md) has the details.

## Documentation

1. [Status](docs/STATUS.md)
2. [Roadmap](docs/ROADMAP.md)
3. [Requirements](docs/PROJECT.md)
4. [Architecture](docs/ARCHITECTURE.md)
5. [Experiment records](docs/EXPERIMENTS.md)
6. [Study guide](docs/STUDY-GUIDE.md)
7. [Development](docs/DEVELOPMENT.md)
8. [Decisions](docs/decisions/)
9. [References](docs/REFERENCES.md)

## Troubleshooting

- **Conda's `(base)` shows too:** run `conda deactivate`, then activate again.
- **Wrong Python:** `python -c "import sys; print(sys.prefix)"` should print `sketchloop-ai-venv`.
- **Slow generation:** use `--mode fast`, and close memory-heavy apps on a 16 GB Mac.
- **`python3` opens the Microsoft Store on Windows:** use `py -3`, or `sketchloop-ai-venv\Scripts\python.exe` after installing.
- **A model is missing:** run `python scripts/download_models.py --config` with the same settings file you start with.
- **No camera picture:** choose Stream in the Camera control under the camera, and allow camera access in the browser.
- **The sketch is tilted or cut off:** keep all four corners of the paper in the camera's view.
- **"An experiment named ... already exists":** each name is used once, so choose a new one. `recordings` is reserved for recordings.
- **Port 7860 is busy:** start with `GRADIO_SERVER_PORT=7870 sketchloop start`, or set the variable first on Windows.
- **The server stopped by itself:** it stops about 8 seconds after the last tab closes. Run `sketchloop start` again, and an open drawing is still on disk.
- **A commit or push is refused:** the Git hooks need a GitHub noreply email, set with `git config user.email <id>+<user>@users.noreply.github.com`.

## License

No license has been chosen yet, so all rights are reserved.

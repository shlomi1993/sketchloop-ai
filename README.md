<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sketchloop-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/sketchloop-logo-light.svg">
    <img src="assets/sketchloop-logo-light.svg" alt="SketchLoop AI" width="720">
  </picture>
</p>

# SketchLoop AI

[![Repository checks](https://github.com/shlomi1993/sketchloop-ai/actions/workflows/checks.yml/badge.svg)](https://github.com/shlomi1993/sketchloop-ai/actions/workflows/checks.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**Draw on paper, get AI alternatives, pick what you like, and draw again.**

SketchLoop is a modular Python research library, with a browser page and a command line, for iterative design with physical sketches and generative AI. A camera or image file supplies the sketch, Stable Diffusion with ControlNet generates candidates that follow its lines, and the person explicitly chooses among them before the next round. Every round is recorded, so a session can be reopened, inspected, and rerun later.

```mermaid
flowchart LR
    draw["Draw on paper"] --> capture["Capture"] --> pre["Preprocess"] --> gen["Generate candidates"] --> pick["Pick"] --> revise["Revise sketch or prompt"] --> capture
    pick -.-> runs[("Recorded session")]
```

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Using the browser page](#using-the-browser-page)
- [Using the command line](#using-the-command-line)
- [Configuration](#configuration)
- [Using it as a library](#using-it-as-a-library)
- [Architecture](#architecture)
- [Development](#development)
- [Project status](#project-status)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)

## Features

- **Sketch input:** a live webcam, an uploaded image, or a PNG or JPEG file.
- **Preprocessing:** finds the paper, corrects perspective and tilt, crops to the strokes, normalizes contrast, and resizes to 512 px. A `minimal` preprocessor only converts, rotates, and resizes, for clean scans and digital drawings. The raw image is always kept.
- **Real generation:** Stable Diffusion 1.5 with ControlNet scribble, in a `fast` mode (LCM-LoRA, 4 steps) or a `quality` mode (20 steps), on CUDA, Apple MPS, or the CPU.
- **Offline prompt suggestions:** a local Florence-2 model names the sketched object and proposes style prompts. No cloud service is involved.
- **Human choice:** candidates are only suggestions. The person records an explicit selection, or none, each round.
- **Experiment records:** each round saves its sketches, candidates, prompt, effective settings, seeds, checksums, stage timings, hardware, and selection, linked to the previous round.
- **Replay:** reopen a saved session and rerun a round as a new linked session, with an honest report of what came out identical.
- **Replaceable parts:** capture, preprocessing, generation, evaluation, and storage sit behind abstract base classes and are chosen in a settings file.
- **Offline tests:** the default checks need no camera, GPU, network, or model weights, thanks to a labeled fake backend.

## Quick start

### Requirements

- Python 3.11 or newer.
- Network access for the first install, and about 6 GB of disk for the real models.
- Optional: a webcam, and a GPU (NVIDIA or Apple Silicon) for faster generation.

### 1. Install

```sh
git clone https://github.com/shlomi1993/sketchloop-ai.git
cd sketchloop-ai
python3 install.py && . sketchloop-ai-venv/bin/activate
```

On Windows, run `py -3 install.py` and then `sketchloop-ai-venv\Scripts\Activate.ps1`.

The installer creates or reuses `sketchloop-ai-venv`, installs the package with its development tools, runs `pip check`, and runs a quick readiness test. It cannot activate the environment in your terminal by itself, which is why the command above chains the activation.

### 2. Try it without a model

```sh
sketchloop start
```

This opens a local page, usually at <http://127.0.0.1:7860>, with the fake backend and the fake candidate generator. They make clearly labeled noise images and test shapes, so you can explore the whole workflow in seconds before downloading anything.

### 3. Use the real models

```sh
python scripts/download_models.py --models sd15
sketchloop start --backend diffusers
```

By default the download script fetches only the models the settings need. The built-in defaults use stand-ins and need none, so the command above names `sd15`. `--models` accepts `sd15`, `t2i-adapter`, `florence`, `clip-b32`, and `clip-l14`, places them in the git-ignored `models/` folder, and skips files already present. To keep your own choices, copy [examples/sketchloop.toml](examples/sketchloop.toml) to `sketchloop.toml`, and launch with `sketchloop start --config sketchloop.toml`. For the user study, `sketchloop start --config study.toml` uses the committed [study.toml](study.toml), as described in [the study guide](docs/STUDY-GUIDE.md).

Lasso suggestions on the study page are hidden Stable Diffusion 1.5 images made from the sketch and the prompts by the same image backend, so `python scripts/download_models.py --config study.toml` fetches everything the study needs.

## Using the browser page

Run `sketchloop`, which is short for `sketchloop start`. The page's Source, Sketch orientation, Clockwise rotation, Experiment name, Condition, and Initial prompt start from the `[ui]` settings or the matching `start` flags. Drag a rectangle on the Camera view to look for the sheet only inside it, or set it with `[ui] focus_area` or `--focus-area x,y,width,height`, and right-click the camera view to clear it and use the whole frame again. When the experiment name, condition, and Initial prompt are all given, the drawing opens at launch. For a quick try, `sketchloop start --config study.toml --experiment debug --condition ai --initial-prompt "a wooden chair, side view" --temporary-runs` opens a With AI drawing at once and deletes its files when the server stops. The page is served on 127.0.0.1 only, with no share link and Gradio analytics off. Use Light or Dark in the header to change the whole page. The browser remembers your choice and uses the system preference until you choose.

The page is for guided drawing. The experimenter types an experiment name such as `participant1_car`, chooses With AI or Without AI, and presses Start. The name becomes the session folder, as in `runs/participant1_car/`. While the drawing is open, the page saves the sketch every 2 s. With AI, suggestion candidates are generated in the background, and the participant circles an area on the screen with the mouse to reveal a candidate's new lines there, in color over the live sketch. Each revealed piece is checked against what is drawn next and recorded as followed, not followed, or undetermined. The participant never sees these decisions, and `sketchloop dev show` prints them. Image generation stays available from the command line with `sketchloop dev run`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend` | `fake` | `fake`, `diffusers` for ControlNet scribble, or `t2i-adapter` for the T2I-Adapter sketch model |
| `--mode` | `fast` on CPU, `quality` on a GPU | Diffusers sampling mode |
| `--precision` | `float16` on a GPU, `float32` on CPU | Diffusers precision, and the CPU cannot use float16 |
| `--capture-interval` | 0.5 | Seconds between the webcam frames the page keeps |
| `--runs-dir` | `runs` | Where sessions are saved |
| `--config` | None | Explicit settings file |

**The page:** the command prints a warning for each stand-in, the fake candidate generator, since a study needs real suggestions. `sketchloop start --config study.toml` chooses the real candidate model, and [the study guide](docs/STUDY-GUIDE.md) has the full procedure.

- **Participant view:** the sketch view, the Prompt, and a status line shown in both conditions. In an open drawing with AI, the status line says how to circle an area on the screen with the mouse, counts the seconds while a suggestion is prepared, and **Suggest** replaces the latest circle's piece with another suggestion. Clicking a piece hides it. Image generation is not part of study mode.
- **Experimenter panel:** on the right, holding the experiment name, the condition (With AI or Without AI, no default), the Prompt, Start, Finish, and an alert line, with the camera and its settings below the sketch. Start needs a name and a condition and clears both, so nothing carries over to the next experiment.
- **Prompt:** one Prompt, typed before Start and editable during the drawing in both conditions. Every edit is saved, and the box is empty again after Finish.
- **Finish:** press once to save the final frame and Prompt. If the camera or saving fails, the drawing stays open so you can retry.
- **Alert:** the panel says whether the suggestion model is starting or ready. When saving fails, the webcam stops sending frames during a drawing, or the model fails, the panel gets a colored edge, the cause shows in red, and the terminal prints one line, then another when it works again. A cleared problem stays as a gray line until the next Start. The participant sees no alarm.
- **One tab:** use Start and Finish in the participant's tab, since each tab keeps its own prompt. Other tabs follow the drawing's state within a few seconds.
- **Records:** each drawing records its condition, every Prompt version, and each circle, revealed piece, hidden piece, and follow decision, with the final Prompt in the final prompt field. Older drawings with stroke and prompt suggestions remain readable.

### Export the study drawings

```sh
sketchloop study export [--runs-dir runs] [--output DIR] [--match "p3_*"]
sketchloop study summary [--runs-dir runs] [--match "p3_*"]
```

`study export` writes each study drawing's final canvas as `drawings/<CODE>.png` under a random code, plus `key.csv`, which maps codes to experiments and conditions, and `export.json`. The default folder is `data/study-exports/export-<time>/`, which Git ignores. Hand over only `drawings/`, and keep `key.csv` and `export.json` local. `study summary` prints one row per study drawing with its condition, length, captures, suggestions and their results, prompt origins, and whether it has a final drawing.

## Using the command line

`start` launches the browser page, `study` manages study exports and summaries, and `dev` groups development and research tools. Run `sketchloop dev --help` to list them. The old `ui` and top-level `run`, `show`, `rerun`, and `benchmark` commands are no longer accepted.

| Command | What it does |
| --- | --- |
| `sketchloop dev run SKETCH --prompt TEXT` | Run rounds in the terminal from an image file |
| `sketchloop dev run --camera --prompt TEXT` | Same, capturing from a webcam |
| `sketchloop dev show runs/SESSION` | Print a saved session and check its files, without loading a model |
| `sketchloop dev rerun runs/SESSION --round N` | Repeat a round as a new linked session |
| `sketchloop dev benchmark SKETCH --prompt TEXT` | Time repeated rounds and report statistics per stage |
| `sketchloop start` | Open the browser page, also the default with no command |
| `sketchloop study export` | Export blinded final drawings for expert evaluation |
| `sketchloop study summary` | Print one row per study drawing |

Run any command with `--help` for all its options. `dev run`, `start`, and `dev benchmark` share `--backend`, `--mode`, `--precision`, and `--runs-dir`, and `dev run` and `dev benchmark` also take `--seed` and `--candidates`.

### Run rounds in the terminal

```sh
sketchloop dev run examples/sketch-photo.jpg --prompt "modern chair"
```

This generates four candidates by default and asks you to pick some by number. Add `--raw` to generate from the unprocessed image, or `--rotate 90` to turn it first. With `--camera`, a preview window opens, Space captures, and Esc cancels, and `--camera-index 1` picks a second camera.

After each pick, a menu starts the next round with the model still loaded:

| Key | Action |
| --- | --- |
| Enter | Repeat with the same sketch and prompt |
| `p` | Enter a new prompt |
| `c` | Recapture from the camera, with `--camera` |
| `f PATH` | Load another sketch file |
| `q` | Quit and print a summary |

Each round prints how long every stage took (capture, preprocessing, model load, generation, evaluation, and saving), the total, and the CPU, cores, and memory it ran on.

### Inspect and rerun a session

```sh
sketchloop dev show runs/<session>
sketchloop dev rerun runs/<session> --round 1
```

`show` prints the records and lists missing or changed files. For a guided drawing it prints the experiment name, the study condition, the drawing's length and captures, the suggester and the rule, each prompt suggestion, the final prompt, and for each suggestion its prompt as typed and how it came about, parts, timings, and whether each part was followed. Records saved before a value was recorded say "not recorded". `rerun` recreates the backend and settings from the recorded round, generates from the stored `sketch.png`, and reports which candidates came out byte-identical and what changed in the environment. It never claims exact replay when the backend cannot guarantee it.

### Benchmark

```sh
sketchloop dev benchmark examples/sketch-photo.jpg --prompt "modern chair" --rounds 5 --warmup 1
```

The benchmark runs the warm-up rounds and then the measured rounds with one loaded backend, records no selection, and prints the median, p95, minimum, and maximum of every stage and the total. It uses seed 0 unless one is given. With fewer than 20 measured rounds, the p95 is only indicative. See [the latency baseline](docs/results/t08-latency-baseline.md) for measured numbers.

### What a session folder holds

```text
runs/<session>/
├── session.json        # Environment, package versions, hardware, and generator setup time
└── round-1/
    ├── round.json      # Request, effective settings, seeds, checksums, timings, and selection
    ├── sketch-raw.jpg  # The original file or capture
    ├── sketch.png      # The preprocessed sketch the model received
    └── candidates/     # One image per candidate
```

The full record contract is in [EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Configuration

Settings live in TOML files, so you do not have to repeat flags. A command-line flag overrides the file, and the file overrides the built-in default. Two files are used:

| File | In Git | Read by | Use it for |
| --- | --- | --- | --- |
| `sketchloop.toml` in the folder you run from | No, it is ignored | Commands given `--config sketchloop.toml` | Your own everyday settings. Start from [examples/sketchloop.toml](examples/sketchloop.toml), which lists every key with its options |
| [study.toml](study.toml) at the repository root | Yes | Commands given `--config study.toml` | The user study, with the real stroke model, the webcam, and the study page |

```sh
cp examples/sketchloop.toml sketchloop.toml   # once, then edit it
sketchloop start --config sketchloop.toml      # reads your settings
sketchloop start --config study.toml             # reads study.toml instead
```

`--config PATH` works with `dev run`, `start`, `dev rerun`, `dev benchmark`, and `study`. No file is discovered automatically. Without `--config`, the built-in defaults use the fake backend and the fake candidate generator, which need no model.

- **Scope:** the file chooses the backend, mode, and precision, the image source for `dev run`, the preprocessor, the evaluator, the store and its runs folder, and the default candidates and seed for `dev run` and `start`.
- **Paths:** a relative `runs_dir` or `[models] dir` is relative to the file's folder. Run `scripts/download_models.py` with the same file, so it downloads where the backend looks.
- **Feedback:** a command that uses a file first prints `Settings:` with its path, and a bad value exits with one line naming the key.
- **Rerun:** `rerun` takes only the store and models folder from the file, and everything else from the recorded round. It scores with the evaluator the round recorded, and uses the file's evaluator only when the recorded one cannot be recreated, saying so.
- **Legacy prompt settings:** `[prompt_suggester]` remains readable for older configurations and library callers. The page has no prompt suggestion feature and does not construct or warm up Florence-2.
- **Study export:** `[storage] export_dir` is where the study export creates its folders, `data/study-exports` by default and relative to the file.
- **Guided sketching:** `[candidates]` names the hidden-candidate generator, `fake`, the default, which draws test shapes, `sketch-to-image`, which makes full SD 1.5 images through the `[generator]` backend as the study does, or `sketch-to-lines`, which draws SD 1.5 line drawings, and sets the candidate pool, and `[drawing]` sets the paper canvas size, 512x360 by default, and the seconds between saved captures, 2 by default. A canvas side must be a multiple of 8 from 256 to 1024.
- **Evaluator:** `none`, the default, gives no scores. `clip-b32` (CLIP ViT-B/32, about 0.6 GB) and `clip-l14` (CLIP ViT-L/14, about 1.7 GB) score each candidate by the cosine similarity between its image and the prompt, from -1 to 1. They load from the models folder before the first round's scoring, which adds a few seconds to that round's model load time. The score says how well the image matches the words, not how good the design is, and each round records the CLIP model and revision that produced it.

## Using it as a library

The workflow does not depend on the UI. This runs one round with the fake backend and records a choice:

```python
from pathlib import Path

from sketchloop.backends.fake import FakeGenerator
from sketchloop.capture import load_sketch_file
from sketchloop.domain import Guidance, SelectionEvent, SketchSource
from sketchloop.experiments.stores import FolderStore
from sketchloop.session import SketchSession

session = SketchSession(FakeGenerator(), FolderStore(Path("runs")))
raw_sketch, payload = load_sketch_file(Path("examples/sketch-photo.jpg"))
outcome = session.run_round(raw_sketch, payload, Guidance(prompt="modern chair"), source=SketchSource.FILE, n_candidates=2)
candidates = outcome.iteration.result.candidates
session.record_selection(SelectionEvent(iteration_id=outcome.iteration.id, selected_candidate_ids=(candidates[0].id,)))
print(outcome.folder)
```

Replace any part by subclassing its base class: `Generator`, `Preprocessor`, `Evaluator`, `ExperimentStore`, or `CaptureSource`. See [ARCHITECTURE.md](docs/ARCHITECTURE.md) and [ADR 0014](docs/decisions/0014-replaceable-components-and-settings.md).

## Architecture

Each layer calls only the one below it. The page never touches the model or the files, and the session knows only the base classes, whose implementations the settings file picks.

```mermaid
flowchart TD
    page["Browser page<br/>webcam, prompt, Generate, choice"] --> ui["ui.py<br/>SketchPage, the only Gradio importer"]
    ui --> app["app.py<br/>AppController"]
    app --> session["session.py<br/>SketchSession, times each stage"]
    app -. preview and suggestions .-> pre
    app -. Suggest a prompt .-> suggester["PromptSuggester<br/>Florence-2 or fixed templates"]
    session --> pre["Preprocessor<br/>StrokePreprocessor"]
    session --> gen["Generator<br/>DiffusersSketchGenerator or FakeGenerator"]
    session --> eval["Evaluator<br/>NoOpEvaluator or ClipEvaluator"]
    session --> store["ExperimentStore<br/>FolderStore or MemoryStore"]
    gen --> models[("models/")]
    suggester --> models
    eval --> models
    store --> runs[("runs/session folders")]
    cli["cli package<br/>run, rerun, show, benchmark"] --> session
```

The [full call graph](docs/call-graph.html) shows every handler and method. Open it in a browser after cloning.

### Models

| Model | Role | License |
| --- | --- | --- |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | Base image generator | CreativeML OpenRAIL-M |
| [ControlNet scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble) | Makes the image follow the sketch's lines | CreativeML OpenRAIL-M |
| [T2I-Adapter sketch](https://huggingface.co/TencentARC/t2iadapter_sketch_sd15v2) | Follows the sketch's lines in the `t2i-adapter` backend, converted once to safetensors by the download script | Apache 2.0 |
| [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) | Cuts sampling to 4 steps in `fast` mode | OpenRAIL++ |
| [Florence-2-base](https://huggingface.co/florence-community/Florence-2-base) | Names the sketched object for prompt suggestions | MIT |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) and [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | Optional `clip-b32` and `clip-l14` evaluators that score how well each candidate matches the prompt, downloaded only on request, with ViT-B/32 converted once to safetensors | MIT |

The choices are explained in [ADR 0009](docs/decisions/0009-diffusers-backend.md), [ADR 0019](docs/decisions/0019-offline-prompt-suggestions.md), and the [CLIP note](docs/research/model-clip.md). On an Apple M2 Pro in float16, a 2-candidate round takes about 5 s in `fast` mode and 23 s in `quality` mode. On a laptop CPU, one fast image takes about 100 s.

### Repository layout

```text
src/sketchloop/   Library: domain records, capture, preprocessing, backends, evaluators, session, experiments, cli, app, ui
tests/            Offline pytest suite, mirroring src/
scripts/          check.py, download_models.py, and the privacy guard
examples/         Sample sketches and a settings file with every key
docs/             Specification, architecture, roadmap, status, ADRs, research notes, and results
models/, runs/    Downloaded weights and saved sessions, both git-ignored
```

## Development

| Command | Purpose |
| --- | --- |
| `python scripts/check.py` | Full offline check: privacy guard, syntax, TOML, Markdown links, Ruff, and pytest |
| `python -m pytest` | Offline tests only |
| `python -m pytest -m model` | Real-model test, which needs the downloaded weights |

CI runs the full check on Python 3.11 and 3.12 for every push and pull request, with CPU-only torch and no model weights. The [development guide](docs/DEVELOPMENT.md) covers the installer, checks, and conventions in depth.

### Working with coding agents

[AGENTS.md](AGENTS.md) is the working agreement for every coding agent, covering invariants, code style, and the commit process. Claude Code loads it through [CLAUDE.md](CLAUDE.md), which adds role subagents in `.claude/agents/` and skills such as `/start-task` and `/handoff`. Agents start each session from [docs/STATUS.md](docs/STATUS.md).

### Privacy

The original research proposal is private and deliberately excluded from Git. Everything needed to develop the project is in `docs/`. Read [PRIVACY.md](docs/PRIVACY.md) before committing, and never commit captured sketches, participant data, or credentials.

## Project status

| Task | Description | Status |
| --- | --- | --- |
| T01 | Set up the environment and agents, design the architecture | ✅ Done |
| T02 | Develop webcam capture and sketch preprocessing | ✅ Done |
| T03 | Integrate a sketch-conditioned image generation model | ✅ Done |
| T04 | Support repeated generate-and-select rounds per session | ✅ Done |
| T05 | Add experiment records, inspection, and replay | ✅ Done |
| T06 | Develop a local browser user interface | ✅ Done |
| T07 | Make components replaceable through a settings file | ✅ Done, tested offline |
| T08 | Measure performance and evaluate the whole system | ✅ Done |
| T09 | Develop next-stroke suggestions with implicit acceptance | ⬜ Planned |
| T10 | Develop a study mode with data export | ⬜ Planned |
| T11 | Conduct the user study with participants | ⬜ Planned |
| T12 | Write the final project documentation | ⬜ Planned |
| T13 | Reserve time for delayed or unfinished work | ⬜ Planned |

After the first supervisor meeting, T09 to T11 come first. See the [meeting notes](docs/meetings/2026-11-supervisor-meeting-1.md) and the [roadmap](docs/ROADMAP.md), which also tracks page improvements U1 to U4. The current state and next action are in [STATUS.md](docs/STATUS.md).

## Documentation

| Document | Contents |
| --- | --- |
| [PROJECT.md](docs/PROJECT.md) | Requirements R01 to R10 and acceptance criteria |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, boundaries, and interfaces |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | The experiment record contract |
| [ROADMAP.md](docs/ROADMAP.md) | Tasks, their evidence, and open decisions |
| [STATUS.md](docs/STATUS.md) | Current state and the next action |
| [STUDY-GUIDE.md](docs/STUDY-GUIDE.md) | Step-by-step procedure for running the user study |
| [decisions/](docs/decisions/) | Architecture decision records |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | Setup, checks, and conventions |
| [REFERENCES.md](docs/REFERENCES.md) | Research papers and citations |
| [PRIVACY.md](docs/PRIVACY.md) | Publication rules |

## Troubleshooting

**Conda's `(base)` is active.** Leave Conda before activating the project environment, so the prompts do not stack:

```sh
conda deactivate
. sketchloop-ai-venv/bin/activate
```

If both `(sketchloop-ai)` and `(base)` show, run `deactivate`, then `conda deactivate`, then activate again. To stop Conda from activating `base` in new terminals, run `conda config --set auto_activate_base false`.

**Not sure which Python is active.** Run `python -c "import sys; print(sys.prefix)"`, which should print this repository's `sketchloop-ai-venv`. Rerunning the installer refreshes an existing environment without removing its packages.

**Generation is slow.** On the CPU, use `--mode fast`. A GPU is picked automatically, CUDA first and then Apple MPS. Close memory-heavy apps on a 16 GB Mac, since a model paged to swap can make a round take minutes.

## License

No license has been chosen yet, so all rights are reserved for now.

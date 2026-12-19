# Settings files

Run `sketchloop config` from the repository folder to create, change, duplicate, or delete these files in the browser. A new file starts with every setting at its default. The page takes back any unsaved change, resets a section or the whole file to the defaults, hides the ones that do not apply to your choices, and keeps the comments in a file. It listens only on your machine.

Pass a file with `--config`, from the repository folder. Nothing is read without it, and command-line flags override its values. A key a file leaves out keeps its built-in default.

```sh
sketchloop start --config configs/study.toml
scripts/restart_server.sh configs/debug.toml   # stops the server started with the same file first
```

| File | Use it for | Needs |
| --- | --- | --- |
| `study.toml` | The user study: hidden images from the real model in quality mode, with runs kept | The models and a webcam |
| `debug.toml` | Developing the page: the study's settings with a chair drawing already open, temporary runs, the hidden images in view, and the sketching light | The models and a webcam |
| `example.toml` | Learning the settings: almost every one for hidden images, with its options and with values the other files do not use. Duplicate it to start your own | The models, without a webcam |

## Experiments

These try other approaches in place of the study's hidden images or the Apple GPU, with temporary runs. [The insights](../docs/insights/README.md) record what each one showed and how to remove it.

| File | Use it for | Needs |
| --- | --- | --- |
| `claude.toml` | A Claude Code session watches the paper and suggests strokes. **Frames are sent to Anthropic** | Claude Code, logged in, and a webcam |
| `codex.toml` | A Codex session suggests an outline, then a pencil image. **Frames are sent to OpenAI** | Codex CLI, logged in, and a webcam |
| `hailo.toml` | Hidden images made on a Hailo-10H accelerator, all on this machine | The Hailo-10H with its software and models, and a webcam |

Use the Claude and Codex files only for your own test drawings, never for a participant's. SketchLoop deletes its own copies when the server stops, but the CLI and the provider may keep what they received.

## Settings the page does not show

These still work when written by hand, and the page keeps them when it saves:

| Setting | Meaning |
| --- | --- |
| `models.dir` | Folder of the downloaded models, also for `scripts/download_models.py` |
| `storage.export_dir` | Where `sketchloop study export` creates its folder |
| `debug.guide_command` | Command of the AI guide's CLI when it is not found by itself |
| `capture.source`, `capture.camera_index` | `file` or `camera`, and which camera, for `sketchloop dev run` |
| `preprocessing.name`, `preprocessing.rotation`, `preprocessing.raw` | `strokes` or `minimal`, and for the `dev` commands the turn in degrees and whether to skip preprocessing |
| `evaluator.name` | `none`, `clip-b32`, or `clip-l14`, for the `dev` commands |
| `run.candidates`, `run.seed` | Images per round and the base seed, for the `dev` commands |

## Paths

A relative path written in a file is resolved from this folder, so `../models` is the repository's `models` folder. A path left out uses its default in the folder you run from. Keep `runs_dir` and `export_dir` in folders that Git ignores, since they hold participants' drawings.

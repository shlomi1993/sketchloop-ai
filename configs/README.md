# Settings files

Pass one with `--config`, from the repository folder. Nothing is read without it, and command-line flags override its values. A key a file leaves out keeps its built-in default.

```sh
sketchloop start --config configs/study.toml
scripts/restart_server.sh configs/debug.toml   # stops the server started with the same file first
```

| File | Use it for | Needs |
| --- | --- | --- |
| `study.toml` | The user study: hidden images from the real model, with runs kept | The models and a webcam |
| `debug.toml` | Developing the page: the study's settings with a chair drawing already open, temporary runs, the hidden images in view, and the sketching light | The models and a webcam |
| `example.toml` | Reference of the settings with their options. Copy it to `local.toml`, which Git ignores, to start your own | The models for the backend it names |

## Experiments

These try other approaches in place of the study's hidden images or the Apple GPU, with temporary runs. [The insights](../docs/insights/README.md) record what each one showed and how to remove it.

| File | Use it for | Needs |
| --- | --- | --- |
| `claude.toml` | A Claude Code session watches the paper and suggests strokes. **Frames are sent to Anthropic** | Claude Code, logged in, and a webcam |
| `codex.toml` | A Codex session suggests an outline, then a pencil image. **Frames are sent to OpenAI** | Codex CLI, logged in, and a webcam |
| `hailo.toml` | Hidden images made on a Hailo-10H accelerator, all on this machine | The Hailo-10H with its software and models, and a webcam |

Use the Claude and Codex files only for your own test drawings, never for a participant's. SketchLoop deletes its own copies when the server stops, but the CLI and the provider may keep what they received.

## Paths

A relative path written in a file is resolved from this folder, so `../models` is the repository's `models` folder. A path left out uses its default in the folder you run from. Keep `runs_dir` and `export_dir` in folders that Git ignores, since they hold participants' drawings.

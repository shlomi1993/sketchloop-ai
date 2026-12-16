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

## Paths

A relative path written in a file is resolved from this folder, so `../models` is the repository's `models` folder. A path left out uses its default in the folder you run from. Keep `runs_dir` and `export_dir` in folders that Git ignores, since they hold participants' drawings.

# ADR 0037: Continue with hidden images and keep other approaches as removable experiments

Status: accepted

## Context

The study in [ADR 0021](0021-guided-sketching-and-user-study.md) needs guided sketching (S01) with inferred acceptance (S02), on the owner's M2 Pro, with participant data kept local (S05), and it runs in December. Six approaches were built or tried, and [the insights](../insights/README.md) record each one:

1. Image suggestions on click took about 23 s per two-image round and showed finished designs.
2. Stroke suggestions on click took about 3 s, but neither the line parts nor any of six continuation methods were reliably useful.
3. Hidden images make full ControlNet images of the paper in the background and reveal a piece inside a lasso in about 0.6 s. A pilot dry run passed with intact records.
4. The Claude guide judged the drawing well and placed strokes precisely, but its strokes looked simple, and it sends frames to Anthropic.
5. The Codex guide gave rich pencil concepts, but took about a minute per image and sends frames to OpenAI.
6. The Hailo-10H has no ControlNet, so its SD 1.5 either repeated the sketch or moved the object, it was not faster than the Apple GPU, and its 2B VLM could not guide.

The owner has ruled out sending study sketches to a model over an API. The remote guides and the Hailo backend are still worth repeating later, and the owner asked that each be easy to remove or restore.

## Decision

- The study and its pilot use hidden images from `sketch-to-image`, as `configs/study.toml` sets. No further approach is explored before the pilot.
- The Claude and Codex guides stay debug-only. They need `[debug] temporary_runs`, and the controller refuses them in study drawings.
- The Hailo-10H is parked. A ControlNet compiled for the Hailo stays an option for later, since it is the only way found to make the device useful for hidden images.
- Each experimental approach lives in its own subpackage of `src/sketchloop/experiments/`, `online_guides/` for the Claude and Codex guides and `hailo/` for the Hailo backend, with a tracked settings file in `configs/` that names no path on one person's machine. The app, the page, the settings, and the components never name an experiment:
  - `experiments.approaches.Approach` registers every subclass that sets its own `key`, and `list_approaches(base)` gives the registered classes of one base by key.
  - `sketchloop.guide` defines the `Guide` base class and its `GuideStatus`. `debug.guide` holds a guide's key, and `find_guide_class` finds it among the registered guides. `Guide.prepare` finds the guide's command and returns its factory, so `cli/serve.py` and `AppController` know no provider.
  - `components.ExperimentalGenerator` is the base of generation backends that are experiments. `make_generator` builds one by its key in `[generator] backend` through its `from_settings`.
  - `experiments/catalog.py` imports each experiment's class by name, and the CLI imports the catalog, so the classes register before the settings are checked. It is the one place outside an experiment's own files that names it.
- The guide settings are shared in `[debug]`: `guide`, `guide_command` and `guide_model`, which default to each guide's own command and model, and the pacing values. The Hailo backend's options are in `[generator.hailo]`.

Alternatives considered: a StrEnum of guide names in the core was rejected, because the core would then know every experiment. Importing a module by a name built from the setting was rejected as fragile and hard to follow, so the catalog imports the classes statically. Discovering experiment modules by scanning the folder was rejected for the same reason. Experiment-owned settings sections were rejected for now, because the settings loader rejects unknown sections and the shared keys are few.

## Consequences

- The study's path is unchanged, and the remaining work is the pilot with real drawing and the study.
- Removing an experiment means deleting its module or subpackage, its tests, its settings file, and its line in the catalog, and restoring it means bringing them back. A settings file that still names a removed experiment fails at startup with a message listing the registered choices. Deleting `claude_guide.py` also removes the Codex guide, which reuses its turn loop.
- `[generator.hailo]` and the shared `[debug]` guide keys stay in the core when an experiment is deleted. They are harmless, and they let a restored experiment work without other edits.
- The experiments' tests stay in the default checks, with fake commands, and the Hailo test needs the device and is marked `model`. This decision amends [ADR 0036](0036-experimental-cli-guides.md), whose `codex_guide_command` and `codex_guide_model` become `guide_command` and `guide_model`.

## Amendment: the Hailo backend is removed

On 2026-12-23 the owner chose to remove the parked Hailo-10H backend from the code rather than keep it as an experiment. Its subpackage, test, settings file, and catalog line are gone, and so are `[generator.hailo]` and the two `ExperimentalGenerator` hooks only it used, `settings_table` and `max_side_pixels`, since they cost the core settings, page fields, and checks while nothing used them. This replaces the consequence that `[generator.hailo]` stays in the core. A settings file that still holds `[generator.hailo]` now fails at startup as an unknown section. [The insight note](../insights/hailo-accelerator.md) records the design, the measurements, and how to restore the code from one commit. The Claude and Codex guides stay as removable experiments, as decided above.

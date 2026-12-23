# Insights from the guided-sketching approaches

The study in [ADR 0021](../decisions/0021-guided-sketching-and-user-study.md) needs a system that guides a person's paper sketch without drawing the design for them (S01), on the owner's M2 Pro, with participant data kept local (S05). Six approaches were built or tried between October and December 2026, and a seventh was tried by hand without an adapter. This folder records what each one taught, so the choice to continue with hidden images can be traced and the experiments can be repeated or picked up later.

| # | Approach | How suggestions appear | Time to a suggestion | Runs locally | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | [Image suggestions on click](image-suggestions-on-click.md) | Press Generate, pick from full SD 1.5 images | About 23 s for two images, or 5 s in fast mode | Yes | Too slow, and it designs for the person |
| 2 | [Stroke suggestions on click](stroke-suggestions-on-click.md) | Press Suggest, colored line parts over the sketch | About 3 s, after a 20 to 30 s load | Yes | Faster, but the parts were rarely useful |
| 3 | [Hidden images](hidden-images.md) | A lasso reveals part of an image made in the background | About 0.6 s for a reveal, images ready ahead | Yes | The current best, used for the study |
| 4 | [Claude guide](claude-guide.md) | A Claude Code session suggests curved strokes on its own | 1 to 6 s per turn | No, frames go to Anthropic | Good judgment and placement, simple strokes, debug only |
| 5 | [Codex guide](codex-guide.md) | A Codex session previews a concept, then a pencil image | About 15 s to an outline, about 60 s to the image | No, frames go to OpenAI | Rich concepts, too slow and remote, debug only |
| 6 | [Hailo-10H accelerator](hailo-accelerator.md) | Hidden images or a local guide on the Hailo-10H | Not faster than the Apple GPU | Yes | Parked until a ControlNet is compiled for it |
| 7 | [Antigravity guide](antigravity-guide.md) | Curved strokes from an Antigravity session, tried by hand with no adapter | Not measured | No, frames go to Google | Placement looked close on one frame, no verified transport, no adapter |

## What the approaches taught

- **Waiting kills guidance.** A suggestion that arrives after the person has moved on is ignored. Approach 1 lost the person's flow at every press, and approach 5's pencil image arrived about a minute later. Hidden images hide the wait by generating before the person asks.
- **The model must keep the person's layout.** Image editors and text-only models replaced or moved the drawing (approaches 2 and 6). ControlNet conditioning on the sketch keeps the drawing in place, which is what makes a lasso reveal line up with the strokes (approach 3).
- **Judgment and drawing are different skills.** Claude judged drawing, pausing, and away correctly in every scripted turn and placed parts precisely, but its vector strokes looked simple (approach 4). Codex produced inspiring concepts but needed a minute and careful registration (approach 5). Local models judged badly (approaches 2 and 6).
- **Remote models break the study's privacy boundary.** Sending participants' paper to a provider conflicts with S05 and with the owner's decision that study sketches stay off APIs, so remote guides stay behind a temporary debug option.
- **The person keeps the initiative with hidden images.** Nothing appears until the person circles an area, so the system guides where the person looks rather than presenting a design.

## Decision

The study continues with hidden images from `sketch-to-image`, as recorded in [ADR 0037](../decisions/0037-continue-with-hidden-images.md). The Claude and Codex guides stay as debug-only experiments, and the Hailo-10H is parked, with a ControlNet compiled for it kept as an option for later.

## Running, removing, and restoring an experiment

Each experiment lives under `src/sketchloop/experiments/`, the guides in `online_guides/` and the Hailo backend in `hailo/`, has a settings file in `configs/`, and has one line in `experiments/catalog.py`, which imports its class so that it registers by its key. The app, the page, and the settings never name an experiment, so it can be removed by deleting its module, its tests, its settings file, and its catalog line, and restored by bringing them back. A settings file that names a removed experiment fails at startup with the registered choices.

| Experiment | Settings file | Modules under `experiments/` | Chosen by |
| --- | --- | --- | --- |
| Claude guide | `configs/claude.toml` | `online_guides/claude_guide.py` | `[debug] guide = "claude"` |
| Codex guide | `configs/codex.toml` | `online_guides/codex_guide.py`, which builds on `claude_guide.py` | `[debug] guide = "codex"` |
| Hailo-10H images | `configs/hailo.toml` | `hailo/hailo_image.py` and `hailo/hailo_image_worker.py` | `[generator] backend = "hailo-image"` |

Run one with `scripts/restart_server.sh <settings file>`. The tests mirror these folders under `tests/experiments/`, and no core test names an experiment. Deleting the Claude guide also removes the Codex guide, which reuses its turn loop. The trial scripts, raw outputs, and measured device speeds stay in ignored `data/` folders, as the [privacy policy](../PRIVACY.md) requires.

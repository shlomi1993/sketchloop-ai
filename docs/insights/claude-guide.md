# Approach 4: Claude guide

**Verdict:** the best judgment of when and where to suggest, but its vector strokes looked simple, and it sends the paper to Anthropic, so it stays a debug-only experiment.

## What it was

The owner proposed a mode in which a separate Claude session watches the paper and decides alone when the person draws, when and what to suggest, and when to remove a suggestion ([the design](../design/ai-guided-sketching.md)). Each AI drawing gets one headless Claude Code process with streamed JSON, no tools, and the guide's own instructions. It receives the flattened paper with a labeled pixel grid and the page events, and replies with its judgment and suggestions as SVG paths, which the page draws over the sketch. The app keeps each suggestion at least 10 s, holds new ones while the person draws, and tracks the drawing so suggestions stay on it when the paper or camera moves.

## What was measured

- **Feasibility:** headless one-shot calls took about 11 s with Opus and 10 s with Haiku, plus about 6 s for the CLI's start, so the process stays open for the whole drawing.
- **Phase 0:** a scripted 13-frame car drawing with arm shadows was played to one open session. Opus judged drawing, pausing, and away right in all 13 turns, suggested only on pauses and Suggest, removed each wheel as followed once drawn, and placed every stroke on the drawing. Turns took 1.1 to 5.8 s with about 9,500 tokens of context. Sonnet answered in about 1.2 s with less precise placement.
- **First live trial:** the owner found the strokes too simple, suggestions redrawn while Claude thought, and a wrong sketching light in poorer light. The second version coaches toward a product-level design with curved paths and no text, keeps suggestions steady, and turns the sketching light off. No recorded trial assessed the second version before the owner moved on to the Codex guide for richer images.

## What it taught

- **A large multimodal model can run the interaction.** Judging the person's state from frames, waiting through shadows, and removing followed suggestions worked without hand-tuned rules.
- **Vector strokes limit what it can show.** Even with curves and thickness, a few paths read as a diagram, not as a designer's sketch, which motivated the Codex guide's images.
- **Placement needs tracking, not just coordinates.** Claude placed strokes precisely on the frame it saw, but the paper moves while it thinks, so tracking and a minimum display time were needed to stop suggestions jumping and flickering.
- **It cannot run in the study.** Frames leave the machine, which conflicts with S05, so the guide is refused for study drawings and needs `[debug] temporary_runs`.

## How to run it

`scripts/restart_server.sh configs/claude.toml` starts the page with the guide. The command is found on the PATH or in the VS Code extension, and `[debug] guide_command` can name another. The module is `src/sketchloop/experiments/online_guides/claude_guide.py`, its tests are in `tests/experiments/online_guides/test_claude_guide.py`, and each drawing's `guide.json` logs every turn ([ADR 0036](../decisions/0036-experimental-cli-guides.md)).

# Approach 5: Codex guide

**Verdict:** the richest, most inspiring suggestions, but about a minute per pencil image and frames sent to OpenAI, so it stays a debug-only experiment.

## What it was

The owner wanted Claude's turn loop with better image generation, so a Codex CLI session on the owner's ChatGPT subscription replaced the Claude process ([ADR 0036](../decisions/0036-experimental-cli-guides.md), [the design](../design/ai-guided-sketching.md#codex-guide)). `CodexGuide` reuses the Claude guide's scheduling, guards, events, and tracking. Each turn resumes one session per drawing. A quick turn returns a curved-vector concept of the whole design, shown lightly at once. One refine turn then generates a pencil image of the same concept from a close-up of the sketch. The app registers that image onto the paper by the original strokes, keeps only the new strokes, and shows them only while their placement on the current frame is verified.

## What was measured

- **Image turns:** the first three image turns took 31.6 to 34.6 s, and each returned a complete edited image rather than a layer of new strokes, so registration and subtraction were needed.
- **Completions:** two saved-paper checks produced connected chair structures in 52.74 and 59.86 s.
- **Two stages:** the live page showed a complete outline in about 14.5 to 15.6 s and its pencil refinement about 47 to 58 s later, so about a minute in total.
- **Placement:** the live log verified the outline at p90 1.0 px and the refinement at 0 px on first display, hid the layer when later views exceeded 2.5 px, and recovered it about half a second later. A replay of 17 saved views held p90 within 0 to 2.2 px.

## What it taught

- **Native image generation gives design-level ideas.** The pencil completions showed considered parts, thickness, and perspective that vector strokes could not, which matches what the owner wanted from a guide.
- **Generated images do not keep the sketch's layout.** Every image redrew the whole object at a slightly different place or scale, so a registration step with strict checks is needed before anything is shown, and some images are refused.
- **A quick preview helps but does not fix the wait.** The outline arrives in about 15 s, yet the image the person would follow still takes about a minute, during which the drawing moves on.
- **Cancelling stale work matters.** A new Suggest, Guidance edit, Reset, or dismissal must stop an obsolete refinement, or old images overwrite the person's latest request.
- **It cannot run in the study.** Like the Claude guide, it sends frames to a provider and is refused for study drawings.

## How to run it

`scripts/restart_server.sh configs/codex.toml` starts the page with the guide, using `codex` on the PATH unless `[debug] guide_command` names another. The module is `src/sketchloop/experiments/online_guides/codex_guide.py`, which builds on `claude_guide.py`, and its tests are in `tests/experiments/online_guides/test_codex_guide.py`. Each drawing's `guide.json` and `guide/` folder keep every generated image, stroke mask, and placement check.

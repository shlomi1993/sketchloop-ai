# Approach 1: image suggestions on click

**Verdict:** too slow for guidance, and it shows the person a finished design instead of guiding their own.

## What it was

The first working system (T01 to T08) followed the proposal's loop. The person drew on paper, the camera captured the sheet, and pressing Generate sent the preprocessed sketch and a prompt to SD 1.5 with ControlNet scribble. The page showed the candidates in a gallery, the person chose one, and the next round started from a changed sketch or prompt ([ADR 0009](../decisions/0009-diffusers-backend.md), [ADR 0012](../decisions/0012-gradio-ui-and-input-source.md)).

## What was measured

- [The T08 baseline](../results/t08-latency-baseline.md) on the M2 Pro measured about 26 s per two-image round in quality mode and about 7 s in fast mode with LCM-LoRA. Generation took over 99% of each round.
- With float16 on the Apple GPU, rounds took 23.3 s in quality mode and 5.2 s in fast mode ([ADR 0018](../decisions/0018-float16-on-the-apple-gpu.md)). On the Windows laptop's CPU, one fast image took about 100 s.
- With ordinary apps open, the float32 model was paged to swap and fast rounds took up to 217 s.
- Records, timings, and replay worked, and real rounds reran byte-identical on the Apple GPU ([T08 evaluation](../results/t08-evaluation.md)).

## What it taught

- **The person waits with nothing to do.** Even fast mode stopped the drawing for several seconds per press, and quality mode for half a minute. Fast images were visibly weaker.
- **A gallery of finished images replaces the person's design.** The first supervisor meeting redirected the project from producing designs to guiding the person's own sketch, so a chosen image no longer fits the study ([meeting notes](../meetings/2026-11-supervisor-meeting-1.md)).
- **The infrastructure carried over.** Capture, preprocessing, the ControlNet backend, records, and replay became the base of every later approach. The `sketch-to-image` hidden images reuse this backend.

## Where it lives now

The Generate page was removed when guided drawings replaced it. The rounds still run through `SketchSession` from `sketchloop dev run`, `rerun`, and `benchmark`.

# Approach 2: stroke suggestions on click

**Verdict:** much faster than whole images, but the suggested parts were rarely useful, and no tried method made them reliably useful.

## What it was

After the first supervisor meeting, T09 built next-stroke suggestions ([ADR 0024](../decisions/0024-next-stroke-suggestions-and-follow-detection.md), [the T09 design](../design/t09-guided-sketching.md)). Pressing "Suggest next strokes" made a ControlNet image-to-image line drawing from the person's sketch with LCM-LoRA. The new lines were cut into up to four colored parts and overlaid on the live sketch. Later captures were aligned to the suggestion's baseline with hands masked, and each part was decided as followed, not followed, or undetermined (S02).

## What was measured

- About 3 s per suggestion on the M2 Pro after a 20 to 30 s model load.
- One end-to-end run with the real suggester recorded a followed part.
- Known limits: a nearly finished sketch usually got no suggestion, and a long straight new stroke that touched the drawing only at its ends could be filtered out.

## Methods tried to make the parts useful

Each trial used synthetic car, chair, and airplane sketches, and some a real webcam sketch. Their notes are in `docs/research/`.

| Method | Speed per suggestion | Result |
| --- | --- | --- |
| [Masked and prompt-guided img2img](../research/continuation-prototype.md) | CPU only | Masking protected the sketch but did not fix misplaced car parts or missing chair legs |
| [InstructPix2Pix](../research/instructpix2pix-continuation-trial.md) | CPU only | Cars redrawn or unchanged, no chair legs, extra miniature airplanes |
| [FLUX.2 Klein edits](../research/klein-continuation-trial.md) | 14 to 18 s | Chair legs plausible in all seeds, cars and airplanes replaced by complete objects |
| [Klein with a marked region](../research/klein-continuation-trial.md#region-steered-follow-up) | 14 to 17 s | Only the chair passed, others became complete objects |
| [Local Qwen3-VL strokes](../research/sketchagent-stroke-continuation.md#local-qwen3-vl-trial) | 110 to 589 s | Only the chair passed, wheels came out as fragments |
| [A library of line parts ranked by CLIP](../research/part-library-continuation.md) | 0.01 to 0.84 s | Placement worked, but CLIP rarely ranked the right part first |

## What it taught

- **Speed alone is not enough.** At about 3 s a suggestion arrived in time, but parts cut from a line drawing were often fragments, repeated existing lines, or sat where nothing was missing.
- **Instruction editors replace the drawing.** Every raster editor tended to redraw a complete object, which breaks "guide, do not replace" in S01.
- **Placing a part is easier than choosing it.** Fitting a generic part into a region always attached it, but a local model could not tell which part the drawing needed.
- **The follow detection is reusable.** Aligning captures, masking hands, and scoring what was drawn carried over to the hidden images' reveals.

## Where it lives now

T09b removed the stroke suggester, its settings, and its page button. Only its record types remain in `experiments.drawings`, so older drawings still load. The trial scripts stay in ignored `data/trial-scripts/`.

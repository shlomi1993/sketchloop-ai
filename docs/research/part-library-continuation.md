# Part library continuation trial

## Question

Can a small library of simple line parts, fitted into a region the person marks and ranked by a local CLIP model, give a useful continuation (S01) where raster editors and a local vision-language model did not? The owner ruled out sending sketches to a model over an API, so every method here runs on the machine.

## Method

The trial script, `compare_part_continuations.py`, is kept locally in the ignored `data/trial-scripts/` folder. It uses the same four cases, marked regions, and gate as the [Klein region follow-up](klein-continuation-trial.md#region-steered-follow-up) and the [stroke trial](sketchagent-stroke-continuation.md#local-qwen3-vl-trial), including the retrace share of at most 0.2.

- **Placement:** the script finds the side of the existing ink with the most free space inside the region and traces the ink edge facing it. Each part starts on that edge and grows into the free space, so it always attaches and stays inside the region.
- **Library:** eight generic parts, each in three sizes. They are a wheel drawn as an arc below the edge, a round knob, two legs at the ends of the ink, a single post, a swept wing, a triangular fin, a rectangular panel, and a curved handle.
- **Label arm:** CLIP ViT-B/32 compares the Guidance prompt with each part's label, such as "a wheel", and uses the middle size.
- **Image arm:** CLIP compares each composite of sketch and part with "a simple line drawing of {Initial prompt}, {Guidance prompt}" across all 24 candidates.
- **Pass rule, fixed before the run:** the method is deterministic, so the top candidate replaces the 2-of-3 repeat rule. It must pass the gate and read as the requested part, in at least three of the four cases, in under 3 s per suggestion.

Run it from that folder with the application environment: `../../sketchloop-ai-venv/bin/python compare_part_continuations.py --output <new folder> --camera-sketch <strokes PNG>`. Outputs stay in ignored storage under `data/continuation-prototype/parts-01/`.

## Results

CLIP loaded in under a second, and each suggestion took 0.01 to 0.84 s on the M2 Pro. Every synthetic placement passed the gate, because placement is geometric.

| Case | Label arm, top three | Image arm, top three | Top candidate reads as the part |
| --- | --- | --- | --- |
| Car, wheel | two legs, wheel, post | knob, knob, wheel | No for labels, borderline for the image arm's small circle |
| Chair, legs | post, two legs, handle | wheel arc, wheel arc, two legs | No in either arm |
| Airplane, wing | wing, fin, handle | wing, wing, wheel | Yes in both arms |
| Camera curve, wheel | wheel, post, handle | fin, knob, panel | No, and nothing passed the gate |

Neither arm meets the pass rule, but the failures have clear causes. The requested part was among the top three for every synthetic case in at least one arm. Placement worked, and ranking failed:

- The label arm matched "two wheels below the body" to "two legs", because CLIP weighs the shared word "two" over the object noun.
- The image arm cannot tell line drawings apart well, with scores within 0.04 of each other.
- The camera region is only about 45 px square and sits on a wavy line, so every part is tiny and most of its ink lies near the existing strokes. The label arm's wheel arc looks plausible under the arch, but its retrace share was 0.45.

## Decision and next step

The stroke format, local placement, and speed all work. Ranking with CLIP does not. A next trial could replace CLIP with a fixed vocabulary that maps prompt words and synonyms to parts and show the top three parts for the person to choose. It could also keep a minimum region size relative to stroke width. The vocabulary would cover only the parts it lists, so the four study tasks would need to be known first.

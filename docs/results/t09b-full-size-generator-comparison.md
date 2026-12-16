# T09b generator comparison on full-size sketches

This note compares the two hidden-candidate generators, `sketch-to-image` and `sketch-to-lines`, on full-size sketches of the four study objects, and picks the study default (S01, R02, R09). It replaces the generator comparison in [the pilot dry run](t09b-pilot-dry-run.md#generator-comparison), which ran before `sketch-to-image` covered the whole paper and before its object-focused prompt, `sketch-image-v5`.

## Decision

`sketch-to-image` stays the study default, as `configs/study.toml` already sets. It showed the expected part in 52 of 80 places, against 17 of 80 for `sketch-to-lines`, and it led on every object. Its weak object is the ship, at 4 of 20.

## Setup

- **Sketches:** synthetic pencil drawings with hand-like wobble on an unevenly lit 512x360 paper canvas, each about 430 px wide. No usable hand-drawn captures of the study objects existed. Each object has an early sketch, such as a car's outline, and a late one that lacks one main part, such as a detailed car without wheels.
- **Prompts:** the Initial prompt was "a car, side view" and its equivalents. Early sketches had no Guidance prompt, and late ones named the missing part, such as "two round wheels".
- **Lassos:** two fixed ellipses per sketch, each where a named part belongs. The table lists them.
- **Generation:** seeds 7, 19, 42, 101, and 2024, so 40 images and 80 pieces per generator, on the owner's M2 Pro with the candidate settings of `study.toml`. `sketch-to-image` ran in quality mode at 20 steps.
- **App code:** strokes, the reveal check, and the overlay came from the app's own functions.
- **Judging:** one AI reviewer, not blinded, counted a piece when the expected part was recognizable inside the lasso. The two kinds of image look too different to judge blindly.

The script and images are kept locally under ignored `data/`.

## Pieces showing the expected part

Each cell is out of five seeds.

| Sketch | Lasso | `sketch-to-image` | `sketch-to-lines` |
| --- | --- | --- | --- |
| Car, early | Front wheel | 5 | 3 |
| Car, early | Windows | 4 | 3 |
| Car, late | Front wheel | 5 | 3 |
| Car, late | Rear wheel | 5 | 3 |
| Motorcycle, early | Tank and seat | 5 | 3 |
| Motorcycle, early | Engine | 4 | 0 |
| Motorcycle, late | Engine | 4 | 0 |
| Motorcycle, late | Exhaust | 0 | 0 |
| Ship, early | Cabin | 3 | 0 |
| Ship, early | Mast at the bow | 0 | 1 |
| Ship, late | Funnel | 1 | 1 |
| Ship, late | Mast at the bow | 0 | 0 |
| Airplane, early | Tail fin | 4 | 0 |
| Airplane, early | Wing | 3 | 0 |
| Airplane, late | Wing | 5 | 0 |
| Airplane, late | Tailplane | 4 | 0 |
| **Total** | | **52 of 80** | **17 of 80** |

The `sketch-to-lines` count is generous. For example, a single line where a seat belongs counts as a seat.

## Other differences

| Measure | `sketch-to-image` | `sketch-to-lines` |
| --- | --- | --- |
| Look of a piece | Photographic part in color, often on a gray or tinted background that shows as a patch | Black lines that resemble a drawing, on an off-white patch |
| Mean distance from the strokes to the image's lines, median over images | 2.9 px, at most 11.8 px | 0.1 px, at most 0.3 px |
| Pieces the reveal check accepts | 63 of 80 | 42 of 80 |
| Seconds per image | 9.0 at best, about 16 for most | 3.7 at best, 4.0 median |

- **`sketch-to-lines` mostly repeats a detailed sketch.** Nearly every late motorcycle and airplane came back with no new part, so a lasso showed a blank patch. It never drew a recognizable wing, even when the Guidance asked for one.
- **Timings are upper bounds.** Another model trial used the GPU during the run, and one `sketch-to-image` image took 508 s.

## Findings for the study

- **The reveal check drops some good photographic pieces.** It looks for drawn lines and removes long straight ones, which suits line drawings but not dark photographic areas. Four of the 52 good pieces had no accepted lines, so the page would skip them: a car wheel, a motorcycle engine, and two ship cabins. Another candidate in the pool may fill the gap.
- **Ships need care.** `sketch-to-image` often drew one tower or mast rather than a cabin across the deck or a funnel, and left the bow empty.
- **The plain white background is not reliable.** Most images had a gray background, and some had stripes or a purple one, despite the prompt.

## Limitations

- The sketches are synthetic, so this does not show how either generator handles participants' lines or the webcam. Repeating it with hand-drawn sheets of each object would test the choice.
- The counts come from one unblinded reviewer with fixed lassos. The exhaust lasso sat mostly below where the images drew the pipe.
- It measures whether a piece shows the right part, not whether people find it useful or follow it.

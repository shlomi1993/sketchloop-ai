# T09b parts near the sketch

This note compares ways to make `sketch-to-image` hidden images add parts beside the drawing that the person has not drawn yet, such as a chair's armrests, on the owner's Apple M2 Pro in December 2026 (S01, R07). White paper far from the drawing is wanted and was kept.

## Cause

The scribble ControlNet reads blank paper as "no lines here", not as "free", so near the strokes it holds back parts the prompt asks for. A free ring could let the model add them there, while the paper further away keeps starting white.

## Setup

- **Sketches:** the webcam chair from the pilot, a real capture with no armrests, and synthetic early side views of a car, a motorcycle, a ship, and an airplane, each missing parts. Circles were drawn where those parts belong.
- **Images:** `sketch-image-v6` in quality mode with seeds 7, 19, and 42, judged by eye.
- **Stroke fit:** the share of stroke pixels within 4 px of an edge in the image, so a low value means the object left the sketch.

## Methods

| Method | What changes |
| --- | --- |
| Current | `sketch-image-v6` as it is. |
| Free ring, fine | The ControlNet's output is set to zero in a ring up to 25% of the drawing's longer side around its convex hull, apart from 3% beside each stroke. A coarse layer keeps control in every cell that holds a stroke, so only the finer layers are free. |
| Free ring, all | The same ring, averaged into every layer, so the coarse layers are free too. |
| Second pass | The current image, then an inpainting pass of the same models over the blank paper in that ring. |

## Results

| Method | Stroke fit | Seconds per image, median | What the circles showed |
| --- | --- | --- | --- |
| Current | 0.87 | 10.7 | Wheels, windows, tank, seat, engine, cabin, and most tail fins and wing engines. Armrests in 2 of 3 chairs. |
| Free ring, fine | 0.87 | 10.6 | Much the same. The airplane's wing with its engine was clearer in all three, and armrests were no more frequent. |
| Free ring, all | 0.77, chair 0.52 | 10.5 | Armrests in 2 of 3, but the chair grew and moved off the strokes, so a lasso would reveal the wrong place. |
| Second pass | 0.88 | 20.1 | No clear gain over the current method, at twice the time. |

The ship's mast at the bow was missing with every method, and some ships kept a strip of sea.

## Longer prompts

The prompts above were longer Initial prompts that name the missing parts, for example "a mid-century wooden lounge chair with two wide wooden armrests on both sides, a tall curved backrest with a padded cushion, a thick upholstered seat, and four slim tapered legs". With the short prompts of the earlier comparisons, such as "a wooden chair with comfortable armrests", the current method drew armrests in 1 of 3 chairs. Over 10 further seeds on the chair, the short prompt gave armrests in about 4 and the long one in about 7. Both prompts sometimes added part of a second chair at the paper's edge. The motorcycle's engine also became a clear engine with the long prompt rather than a fairing.

## Decision

The generation is unchanged. The free ring in the finer layers made no reliable difference, freeing every layer broke the alignment the lasso relies on, and the second pass doubled the time. Naming the wanted parts in a longer Initial prompt helped most and needs no code. The other study prompts tried were:

- **Car:** "a sporty two-door coupe, side view, with two large round wheels with silver alloy rims and black tires, tinted side windows, a door with a handle, round headlights and red taillights"
- **Motorcycle:** "a classic cafe racer motorcycle, side view, with a teardrop fuel tank, a flat leather seat, a chrome engine with cooling fins below the tank, an exhaust pipe running to the rear wheel, and low handlebars"
- **Ship:** "a small passenger ship, side view, with a white two-deck cabin with round portholes, a tall red funnel with a black top, a mast with flags at the bow, and a lifeboat on the deck"
- **Airplane:** "a twin-engine passenger airliner, side view, with a long swept wing under the fuselage carrying a jet engine, a tall vertical tail fin, a small horizontal tailplane, a row of round windows, and a cockpit"

## Limitations

- **Evidence:** one real chair capture and four synthetic sketches, three seeds per method, and 10 more seeds for the chair prompts, all judged by eye by one reviewer.
- **The study:** a detailed Initial prompt tells the model the parts that the study asks the participant to design, so whether the experimenter may write one is a study decision.
- **Kept locally:** the trial scripts and images are in ignored `data/`.

# T09b object-focused hidden images

This note compares the backgrounds of `sketch-to-image` hidden images before and after the `white_surroundings` control, on the owner's Apple M2 Pro in December 2026 (S01, R07, R09). A lasso beside the drawing shows whatever the image holds there, so a room, a wall, or a shadow is revealed as if it were a suggestion.

## Setup

- **Sketches:** synthetic partial side views of a car, a motorcycle, a ship, and an airplane, a chair, and the car and the ship at 60% size. No real pencil drawing or camera was used.
- **Images:** three seeds per sketch, Stable Diffusion 1.5 with the scribble ControlNet, quality mode unless noted.
- **Edge:** the share of pixels darker than 225 in any channel in the outer 6% of the paper, which the object rarely reaches, so it measures the environment.
- **Stroke fit:** the share of sketch stroke pixels within 4 px of an edge in the image.

## Cause

`sketch-image-v5` asked for a plain white background, yet every background was a gray gradient, horizontal slats, or a colored field. Stable Diffusion 1.5 was trained with a noise schedule whose last step still holds a trace of the image, so starting from plain noise tells it that the image is mid-gray on average, and the prompt cannot overrule that.

## Variants

| Starting noise | Edge | What the images showed |
| --- | --- | --- |
| Plain noise, `v5` | 0.99 | An environment or a gray studio in all 21 images. |
| Noised white page everywhere | 0.006 | White paper, but pale objects. One ship vanished and one airplane nearly did. |
| Noised white page everywhere, at half strength | 0.156 | Slats and gray fields came back. |
| White around the drawing at the schedule's strength, plain noise over it | 0.009 | White paper and objects in full color. Chosen. |
| White around the drawing at 1.5 times the strength | 0.165 | Gray gradients under the ships. |

The first two rows cover seven and four sketches, and the others the car, ship, and airplane. The white fades in over 15% of the drawing's longer side, starting at its convex hull.

## Chosen settings

`sketch-image-v6` starts white around the drawing and adds shadows, reflections, water, roads, and ground to the negative prompt.

| Images | Edge | Stroke fit |
| --- | --- | --- |
| `v5`, all seven sketches, seeds 7, 19, 42 | 0.99 | 0.88 |
| `v6`, the same sketches and seeds, from the trial script | 0.008 | 0.87 |
| `v6`, all seven sketches, new seeds 1, 2, 3 | 0.017 | Not measured |
| `v6` without the added negative words, new seeds | 0.031 | Not measured |
| `v5`, airplane and both ships, new seeds | 0.996 | 0.87 |
| `v6`, airplane and both ships, new seeds | Not measured apart | 0.77 |

- **Suggestions:** every car had wheels. In the first set, two of three motorcycles were complete and two of three chairs gained an armrest, though none of the chairs with the new seeds did.
- **Time:** about 9 s per image, as before.
- **Replay:** the same seed gave byte-identical images twice in a row.
- **T2I-Adapter:** two images with the same control also had white edges.

## Limitations

- **Contact shadows:** a short shadow under the object remains in many images, despite the negative prompt. In a later check on another synthetic chair sketch, with three seeds and a short and a long prompt each, one seed also cast a long soft shadow beside the chair with both prompts, so a lasso there can still reveal a shadow.
- **Longer objects:** airplanes and ships sometimes run past the drawn outline, more often than with `v5`, as the stroke fit shows.
- **Fast mode:** it takes no negative prompt. Its backgrounds were pale rather than white, with an edge of 0.23 on the new seeds, and the full-size ships kept a sea and a sky.
- **Evidence:** synthetic sketches, judged by eye on three to six seeds. Real pencil drawings through the camera are still to be checked.

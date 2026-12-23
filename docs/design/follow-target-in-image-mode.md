# Follow target in image mode

Status: implemented, per [ADR 0042](../decisions/0042-follow-target-for-image-pieces.md), with the owner's answers below. It fixes F02 in [the source review](../reviews/source-code-review-2026-12-23.md#f02--separate-the-visible-image-area-from-the-follow-scoring-target) (S01, S02, R06, R09).

## Problem

In image mode, which the study uses, a lasso shows the hidden image's own pixels in the whole circled area. `_rank_candidates` in [drawing.py](../../src/sketchloop/drawing.py) then stands in a mask of the whole visible lasso for the revealed lines. That one mask is saved as `reveals/reveal-N/revealed.png`, is used to draw and click the piece, and is the part the follow detector scores. So the detector asks whether the person drew along the lasso area's skeleton, not along what the image added. A white image is followed as easily as a wheel, and a wheel away from the lasso's middle can be missed. The suggestion still looks right on screen. Only the inferred acceptance is wrong.

Outline mode already scores the right thing, since its mask is the image's new lines.

## Proposal

Keep the piece's look, and give it a separate follow target.

1. **Target lines.** For a candidate that keeps the sketch's layout, the target is the image's traced outlines inside the visible lasso that the sketch does not have yet. `draw_new_outlines` in [outlines.py](../../src/sketchloop/outlines.py) already finds them for outline mode, from outlines traced once when the image is made. The target uses the same rule, the eight longest new lines, so both modes score the same kind of target.
2. **Display unchanged.** The whole-lasso mask still draws the image patch and takes clicks, and the ranking still picks the newest layout-keeping candidate. What the participant sees does not change.
3. **Scoring.** `VisibleReveal` gains the target's PNG bytes, and `_score_reveals` passes the target to the detector instead of the display mask. In outline mode the two are the same mask.
4. **No target.** When the target has fewer pixels than `min_reveal_pixels`, the piece still shows, and its decision is undetermined with the reason `no_target`, so a blank or repeated patch is never counted as followed or not followed.
5. **Record.** `RevealRecord` gains an optional `target` image, saved as `reveals/reveal-N/target.png`, with its pixel and skeleton counts. Older drawings load with no target, which means their revealed mask was the scored part. The record format change is additive.
6. **Method version.** The reveal method becomes `aligned-lasso-reveal` 5, since what a piece is scored against changed. The follow detector stays at version 5, since its scores for the same inputs do not change.
7. **Existing drawings.** Their recorded decisions stay as they are. `scripts/replay_drawing.py` gains a way to rescore image-mode pieces with the new target, by tracing the saved `candidates/candidate-N/output.png`, and reports both results side by side. The pilot drawings are the first check.
8. **Records and docs.** An ADR records the target's meaning and the version change, and ARCHITECTURE, EXPERIMENTS, the study guide, STATUS, and the call graph follow.

## Tests

- A white candidate shows its patch but has no target, and its piece is undetermined as `no_target`.
- A candidate that only repeats the sketch's strokes has no target.
- A wheel away from the lasso's middle is the target, and tracing it is followed.
- Strokes elsewhere in the same lasso are not followed.
- Outline mode scores as before, with its mask as the target.
- A drawing saved before the change loads, with its revealed mask as the scored part.
- The replay script rescores a saved image-mode piece from its candidate image.

## Owner's answers

1. The target is the eight longest new lines, as in outline mode.
2. A piece with no target is still shown and decided as undetermined.
3. The pilot was rescored at once. pilot_car's only "not followed" piece and four undetermined ones became undetermined for lack of lines, and pilot_car_b's followed piece stayed followed.

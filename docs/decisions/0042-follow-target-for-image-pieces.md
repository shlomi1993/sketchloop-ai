# ADR 0042: Follow target for image pieces

Status: accepted

## Context

S02 asks that each suggestion be recorded as followed, not followed, or undetermined, inferred from the strokes drawn after it. In image mode, which the study uses, a lasso shows a layout-preserving hidden image's own pixels in the whole visible lasso. Before this decision, the same whole-lasso mask was saved as the piece and scored by the follow detector, so following was judged against the lasso area's skeleton rather than against what the image added. A white image was as easy to follow as a wheel, and a wheel away from the lasso's middle could be missed. F02 in [the source review](../reviews/source-code-review-2026-12-23.md) reproduced both, and the pilot's one "not followed" piece came from an image with nothing inside its lasso.

## Decision

- An image piece keeps its look and its click area, the whole visible lasso, and gains a separate follow target: the image's eight longest traced lines in the visible lasso that the sketch lacks, found by `outlines.draw_new_outlines`, the same lines the outline mode shows. The owner chose eight lines over every new line so both modes score the same kind of target.
- Every layout-preserving candidate is now traced when it is made, not only when outlines or proposed loops are on, at about 0.04 s per image.
- The target is saved as `reveals/reveal-<k>/target.png` with `target_pixels`. A target with fewer than `min_reveal_pixels` pixels is saved blank with `target_pixels` 0. The owner chose to keep showing such a piece, whose captures are then not scored and whose decision is undetermined with the reason `no new lines to follow`, rather than skipping it in the ranking, so what the participant sees does not change.
- An outline piece has no separate target, since its mask is already lines and is scored itself.
- The reveal method `aligned-lasso-reveal` becomes version 5, since what a piece is scored against changed. The follow detector `aligned-strokes` stays at version 5, since it gives the same scores for the same inputs.

Alternatives considered: deriving the target from `line_parts.extract_new_lines` on the image was rejected, since photographic images give few drawn lines there, while the outline tracer was tuned on them. Skipping an image piece without lines in the ranking was rejected by the owner, as above.

## Consequences

- Drawings saved before reveal method 5 keep their recorded decisions and load with no target. `scripts/replay_drawing.py` rescores their ended image pieces against line targets traced from each saved `candidates/candidate-<n>/output.png`, beside the recorded result. On the pilot, pilot_car's only "not followed" piece and four undetermined ones became undetermined for lack of lines, and pilot_car_b's one followed piece stayed followed.
- The target depends on the outline tracer, so a gap where a wheel meets the ground or an odd object in an image can shape the target, as in the outline mode.
- The follow threshold stays provisional, and the rule's calibration is unchanged by this decision.

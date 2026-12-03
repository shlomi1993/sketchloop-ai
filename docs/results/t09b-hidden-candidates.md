# T09b hidden candidates on the M2 Pro

This note records the real integration of hidden Klein candidates revealed by a lasso ([ADR 0031](../decisions/0031-hidden-candidates-and-klein-worker.md), [design](../design/t09b-hidden-candidates.md)) on the owner's Apple M2 Pro in November 2026 (S01, S02, S04, R09). It covers timings, memory, what the real camera changed in the code, and how useful the reveals were. It is evidence from one pencil sketch of a car, not a study result.

Klein was later dropped in favor of Stable Diffusion 1.5 candidates from the `sd-image` and `controlnet` generators, and the Klein worker, its environment, and `install.py --klein` were removed. The Klein timings and memory below are history, while the camera fixes, the 2.2 scale bound, and the shadow rule still hold.

## Setup

- **Model:** FLUX.2 Klein 4B, 4-bit MLX weights at the pinned revision, 4 steps at 512×384, in the separate Klein environment that `python install.py --klein` then created.
- **Application:** `study.toml` settings, driven through `AppController` the way the page drives it. A script read the laptop webcam every 0.5 s, called the preview and interval-capture operations, drew elliptical lassos, pressed Another suggestion, waited idle, and dismissed a piece.
- **Sheet:** a white A4 sheet in landscape under ordinary room light, holding a rough car body with two wheel arches and an open roof, about a fifth of the sheet wide. Earlier runs used the same wave on a clipboard.
- **Model test:** `pytest -m model` passed, including one real Klein candidate through the worker.

## Timings and memory

| Measure | Result |
| --- | --- |
| Worker ready after launch | 4 to 16 s |
| One candidate, worker round trip | 14.4 to 15.9 s |
| First pool of two after Start | about 30 s |
| Lasso answered from the pool, alignment and reveal | 0.7 to 1.1 s for four to six candidates |
| Lasso that waits for new candidates | 31 to 55 s, two candidates, longer behind a running batch |
| Peak MLX allocation per candidate, from the worker | 5.0 to 6.0 GB |
| Worker process peak resident memory | 1.6 to 2.6 GB |
| Page process peak resident memory | 0.4 to 0.5 GB |

A lasso drawn while a batch is generating waits for that batch before its own two candidates start, which gave the longest waits.

## What the real camera changed

Three problems appeared only with the real webcam and were fixed, each covered by an existing test function:

- **Solid marks:** the ends of a clipboard clip were extracted as strokes and pulled the alignment off the drawing. Marks thicker than `max_stroke_width_pixels` (11 px) are now removed from the strokes used for alignment, keeping the thin lines that touch them. A later review kept every stroke, thick or thin, as existing lines for revealing and for activity, so a candidate cannot reveal the participant's own thick marks back. Real pencil lines extract at about 9 to 10 px, and a sweep showed 9 to 13 px leaves them whole.
- **Filled pieces:** a candidate's dark tire was revealed as a solid patch. A revealed area thicker than a line is now shown as its outline, hollowed before the lasso cuts it so the cut adds no edge.
- **Activity:** stroke edges flicker by 100 to 1000 pixels between still frames, which exceeded the 40-pixel activity threshold, so the runner never saw the sketch settle and never topped up. Activity now counts only stroke pixels more than 2 px from the other frame's strokes. Across 18 still frame pairs the median became 11 px, with 2 pairs over 40.

Setup findings, now in [the study guide](../STUDY-GUIDE.md):

- **Clipboard:** its thin wire still reads as a line after the fix, and Klein copies it into candidates made from the sketch. The sheet should be taped down with nothing else on it.
- **Light:** dim, uneven light let webcam auto-exposure turn the clip and the sheet's lower edge into occluders from frame to frame, which also blocked the settle detection. The final run, with a clean sheet, had no such problems.

## Did the reveals help?

The mechanics worked in the final run. The pool filled while idle, both arches and the roof got answers, Another suggestion revealed a different candidate, and a click dismissed a piece. Usefulness was weak:

- **Fit at the scale bound:** three of six candidates were complete large cars. The best one-sided chamfer fit placed the whole small sketch on one of their wheel arches at scale 1.43 to 1.6, the upper bound, because dense wheel spokes lie near any stroke. Their reveals were fragments of a large wheel rather than a wheel for the sketch. A two-sided cost was tried offline on the saved candidates and did not separate these fits from good ones, so it is not adopted.
- **Good fits reveal too little:** the best candidate redrew the sketch with small wheels and windows and aligned at scale 1.08. Its wheels lie almost entirely within 13 px of the arches, the zone around existing strokes that is never revealed, so the arch lassos showed 35 px or nothing, under the 150 px minimum. The roof lasso revealed its windows.
- **Copies:** two candidates made for a waiting lasso redrew the sketch almost unchanged, so they revealed only a few roof lines.
- **Flicker in decisions:** the same candidate was unusable for the left arch when the lasso was drawn and usable a second later for Another suggestion. Attachment of a small revealed piece can change with stroke-edge noise between frames.

A rerun after the review fixes, on the same sheet with the reveal method at version 2, again completed every step. The worker was ready in 4.5 s, a waiting lasso got its piece 13 s later from a fresh capture, and the worker peaked at 1.8 GB. The sheet sat about 35 px lower on the canvas than in the earlier run, so the fixed lassos covered the area above the body, where they revealed window and roof lines attached to it.

In the owner's own session on a clean sheet, four lassos found no usable piece among nine candidates. Regenerating six candidates from the last lasso's capture showed why. Klein drew the car smaller than the sketch, so the fit stopped at the 1.6 scale bound. With the bound at 2.2, five of six fits placed the drawn wave on the car's lower body line at lower cost, and three revealed the wheel under the lasso. At 3.0, fits snapped to wrong lines again. The bound is now 2.2, and the reveal method is version 3. A reveal also excludes everything within 8 px of an area the camera cannot see, after an arm across the sketch made hidden strokes read as new lines.

Cast shadows were then separated from hands. On the owner's captures, a head or arm shadow darkens the paper by 37 to 41 levels with an edge that fades over 31 to 42 px, while sharp marks fade over 6 to 21 px. A dark blob whose edge fades over 28 px or more is now a shadow, so strokes under it stay visible to alignment, reveals, and follow scores, and the follow detector is version 4. The server also prints every thread's stack on SIGUSR1, after the page once stayed on Waiting with two queued events and no error.

Earlier runs with the clipboard showed the same pattern. The best reveal came from a candidate whose wheel arch matched the drawn wave, which put a recognizable wheel under the lasso.

## Limitations and next checks

- One small sketch of one object. The motorcycle, ship, and airplane tasks are untested.
- The pixel thresholds assume a drawing that fills much of the sheet. A sketch about a fifth of the sheet wide leaves added parts inside the hidden zone around strokes. The next run should use a drawing across most of the sheet before any threshold is changed.
- The follow decisions were all undetermined because nothing was drawn after each reveal. The follow rule for revealed pieces is still unverified.
- The page itself was not used with a real mouse. The dashed lasso against pencil, the pointer over pieces, and the alert colors need the owner's check.

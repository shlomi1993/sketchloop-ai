# Approach 3: hidden images

**Verdict:** the current best, and the approach the study uses ([ADR 0037](../decisions/0037-continue-with-hidden-images.md)).

## What it is

The owner proposed it after the stroke trials ([ADR 0031](../decisions/0031-hidden-candidates-and-klein-worker.md), [ADR 0032](../decisions/0032-initial-and-guidance-prompts-with-a-rolling-candidate-pool.md), [the T09b design](../design/t09b-hidden-candidates.md)). In an AI drawing, a rolling pool of up to 10 images fills in the background once the camera sees strokes. Each image is a full SD 1.5 ControlNet scribble image of the whole paper, from the sketch, the Initial prompt, and the Guidance prompt, so it keeps the drawing's layout. The person sees none of them until they circle an area with the mouse. The lasso then shows only that image's content inside the circle, over the live sketch. A left click shows the next image's piece, a right click hides it, and a changed sketch replaces the pool.

## What was measured

- **Speed:** with attention slicing, one 512 px image took about 13 s in quality mode and 2.9 s in fast mode on the M2 Pro, and the object-focused settings about 9 s. Images are made while the person draws, so a lasso usually finds one ready. A lasso with eight visible pieces took 0.57 s.
- **Content:** with the whole paper in each image, wheels appeared on a car in all three seeds and a funnel or masts above a ship in every seed. Asking for a single object on a plain white background removed rooms and floors from every seed of a chair comparison, and the chair stayed on the strokes ([the T09b results](../results/t09b-hidden-candidates.md)). The study objects still got gray, striped, or shadowed backgrounds until the paper around the drawing started from white, which left 1 to 2% of the paper's edge non-white instead of 99% ([the comparison](../results/t09b-object-focused-images.md)).
- **Mechanics:** an unattended pilot dry run drove the study page with the real webcam and model through AI and no-AI drawings, lassos, Suggest, piece clicks, a Guidance edit, a reload, a stopped camera, Pause, Reset, Finish, `study summary`, and `study export`, with intact records. Real-model images reran byte-identical ([the pilot dry run](../results/t09b-pilot-dry-run.md)).
- **Weak spots:** on a small sketch, reveals were weak, and armrests appeared on the chair in only some images. Settings looser than a ControlNet scale of 0.7 moved and resized the object, which would break the lasso.

## What it taught

- **Generating ahead hides the latency.** The slow model runs while the person is busy drawing, so the wait that sank approaches 1 and 5 disappears from the person's view.
- **The person stays in charge.** Nothing appears until the person asks for a specific area, and only a piece of an image is shown, so the system suggests parts rather than presenting a finished design (S01).
- **Layout-preserving images make reveals line up.** ControlNet keeps the sketch in place, so a lasso shows the image's own pixels with no alignment search.
- **It stays local.** The model runs on the M2 Pro with no network, which keeps participants' drawings on the machine (S05).

## Where it lives

`candidate_generators/sketch_to_image.py`, the candidate runner and pool, and the reveal code, chosen by `[candidates] generator = "sketch-to-image"` in `configs/study.toml` and `configs/debug.toml`. The next step is the pilot with real drawing, as the [study guide](../STUDY-GUIDE.md) describes.

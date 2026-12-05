# T09b pilot dry run, generator comparison, and replay check

This note records an unattended dry run of the study pilot on the owner's Apple M2 Pro in December 2026, with the real webcam and the real model, plus a comparison of the candidate generators and a replay check (S01 to S05, R06, R07, R09). No person drew during the run, so it checks the mechanics, records, and timings, not participants' use or the follow rule.

## Setup

- **Page:** `sketchloop start --config study.toml --orientation portrait`, so `sketch-to-image` candidates in quality mode, with runs in temporary storage.
- **Browser:** headless Chrome driven through the DevTools protocol. It used the real webcam, typed with key events, drew lassos and clicked with mouse events, and pressed the page's buttons.
- **Sheet:** a white A4 sheet in portrait under room light, holding a finished side-view chair drawn in pen, about a fifth of the sheet tall.

## Pilot steps and results

One AI drawing and one no-AI drawing ran end to end twice, before and after the fixes below.

| Step | Result |
| --- | --- |
| Page load, webcam start, sheet rectification | Worked. The sketch view showed the rectified chair within seconds. |
| Start with AI | The drawing opened at once. The first hidden candidate was ready about 13 s after Start. |
| Lasso below the seat and around the back | Both revealed a piece from the pool within 0.4 s. |
| Suggest, left click on a piece, right click | Suggest showed another candidate in the latest lasso, a left click showed the next one in that piece's lasso, and a right click hid it. |
| Guidance prompt, then a page reload | The edit was saved as Guidance version 2 and restored after the reload. Visible pieces stayed. |
| Webcam stopped mid-drawing | The red problem popup appeared within 6 s and cleared within 1 s of pressing Record. |
| Pause, Resume, Reset Suggestions | Worked. Reset emptied the pool and the sketch view. |
| Finish, then a no-AI drawing | Both drawings finished, and the no-AI drawing showed no AI controls. |
| `dev show`, `study summary`, `study export` | All 200 files matched their checksums. The export wrote two blinded drawings with no suggestion overlays, and kept the key separate. |

Candidates took 9.8 to 11.9 s each while the page ran, against about 5 s in the generator comparison below, which ran without the page.

## Fixes made

- **Problem popup:** it sat at the bottom right and covered Finish Drawing. It now shows at the top right, clear of Finish and the camera's Record button.
- **Webcam message:** "Open this panel and restart it" referred to the removed alert panel. It now says "Press Record under the camera."
- **Study summary:** the table had 13 columns, five of them for the removed stroke and prompt suggestions, and was unreadable in an ordinary terminal. Those five columns now show only when a listed drawing has stroke or prompt suggestions, and experiment names no longer wrap.
- **Help text:** `start --capture-interval` no longer mentions the removed Generate button.

## Findings for the owner

- **Photo pieces:** `sketch-to-image` reveals pieces of a full photographic image, such as wood grain over the seat or a floor patch under the legs, not lines that continue the pencil drawing.
- **Crop limit:** `sketch-to-image` generates only inside the strokes' own box plus a 5% margin, so a lasso beyond the drawing shows white paper. Missing parts usually lie beyond the drawing, so this matters, as the comparison below shows.
- **Lighting in the export:** the exported final drawing keeps the camera's light and shadow gradient, which experts will see. Flattening it would change the exported bytes, so it needs a decision.

## Generator comparison

Each arm generated three seeds (7, 19, 42) for five partial sketches with the Guidance prompt naming the missing part. The sketches were synthetic full-size side views of a car without wheels, a motorcycle without wheels, a ship without a funnel, and an airplane without a wing, plus the pilot's real chair capture with "with armrests". The reveal was the candidate's own pixels inside a circle where the part belongs, as the page shows a lasso. The script and images are kept locally under ignored `data/`.

| Arm | Seconds per candidate, median | What the circles showed |
| --- | --- | --- |
| `sketch-to-image`, quality, 5% crop margin (study default) | 5.2 | Car: a wheel inside the arch in all three, cut off at the body line. Motorcycle: a texture patch. Ship and airplane: a thin sliver at the drawing's edge, since the circles lie mostly outside the crop. |
| `sketch-to-image`, fast, 5% margin | 1.3 | As quality, with rougher images. |
| `sketch-to-lines` | 2.2 | Car: a wheel in one of three. Ship: a funnel or a mast in two of three. Motorcycle and airplane: nothing. Lines match the pencil drawing, and each circle shows a faint gray disc from the image's off-white background. |
| `sketch-to-image`, quality, 30% margin | about 5 | Car: a clear wheel in all three. Ship and airplane: sky, water, or scenery rather than the part. Motorcycle: textures. |
| `sketch-to-image`, fast, 30% margin | about 1.3 | Car: a clear wheel in all three. Others as the quality arm. |

No arm drew an armrest beside the real chair. The models loaded in 12 to 16 s per arm.

Neither generator reliably supplies the missing part where it belongs. A wider crop is a small change that makes `sketch-to-image` useful for wheels. `sketch-to-lines` is the only arm whose pieces look like pencil lines, and it is the only one that drew a funnel or a mast. Choosing the study default stays with the owner, ideally after hand-drawn full-size sketches of each study object.

## Replay check

| Session | Rerun result |
| --- | --- |
| Fake backend, two rounds | Round 2 byte-identical, no environment differences. |
| `diffusers`, fast mode, Apple GPU, seed 3, two candidates | Both candidates byte-identical. Model load 15.1 s, generation 4.4 s. |
| `diffusers`, quality mode, Apple GPU, seed 3, two candidates | Both candidates byte-identical. Generation 18.5 s. |
| A copied session with one changed and one missing file | `show` named both files, and `rerun` refused the round, naming `show`. |

## Limitations

- Nobody drew during the pilot, so every reveal was undetermined, and the follow rule is still unchecked against hand labels.
- The comparison sketches are synthetic apart from the chair, with one circle each, and the judgments are by eye on three seeds.
- Replay was checked on one machine with the pinned library versions only.

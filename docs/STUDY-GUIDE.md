# Study guide

This guide explains how to run the user study. Five participants each draw four tasks, once with AI and once without, for 40 drawings in total.

## Before the study

1. Download the models once with `python scripts/download_models.py --config study.toml`.
2. Mount the webcam above the desk, facing down at an A4 sheet in landscape. Tape the sheet down rather than using a clipboard, and keep pens, clips, and other objects off the sheet, because the system aligns suggestions to every dark mark it sees on the paper.
3. If the camera also sees other light objects, such as a screen or a second sheet, drag a rectangle around the sheet on the Camera view, leaving some desk visible around it. The system then looks for the sheet only inside that focus area. To use the whole frame again, right-click the camera view to clear it. Set it before the first drawing, since changing it during a drawing finishes that drawing and starts a new one.
4. Give each participant a code such as `p1`. Never type real names into the system.
5. Alternate between participants which condition comes first.
6. Connect an external mouse. Participants circle areas on the screen with it, which is hard on a trackpad.
7. Run a pilot with one AI drawing and one no-AI drawing.

## Start the page

```sh
sketchloop start --config study.toml
```

Wait until the terminal prints the page address, which can take a little while. Open it if the browser did not. Fix any yellow warning before you start. The Experimenter panel says when the suggestion model is ready, and an AI drawing should start only after that.

## Each drawing

1. Give the participant a fresh sheet and tell them the task.
2. Open the Experimenter panel and check that the camera shows the whole sheet.
3. Enter a name such as `p1_car_ai` and choose With AI or Without AI. Ask the participant what they will draw, type their answer in their own words as the Initial prompt, such as "a car, side view", and press Start. The Initial prompt is required, so Start refuses an empty one. It turns gray and read-only while the drawing is open. Both prompt boxes are empty after every Finish, so nothing carries over to the next participant.
4. The participant draws. In an AI drawing they may type an optional Guidance prompt that names a part to add, such as "two round wheels", which steers the suggestions made after a short pause in typing. A drawing without AI has no Guidance box. Before their first AI drawing, read them the script below.
5. When they are done, press Finish once to save the final frame and the Guidance prompt. A failed capture or save leaves the drawing open for retry.

Use one browser tab only, and close tabs left from earlier sessions, since extra tabs slow the sketch and the lasso. The Experimenter panel warns when more than one tab is open. Reloading the page within eight seconds is safe. Closing the last tab stops the server after an eight-second grace period. Finish the drawing first to save its final frame. With temporary runs enabled, stopping the server deletes those runs. If a red alert appears in the Experimenter panel, fix its cause before continuing. Once it clears, a gray line names it until the next Start.

For correct drawing proportions, keep all four paper corners visible inside the camera focus area and choose the matching Portrait or Landscape orientation. The perspective correction uses the configured canvas proportions, which approximate A4 by default. For another paper format, set `drawing.canvas_width` and `drawing.canvas_height` to matching proportions. Without visible or previously detected corners, the page can level and crop the sheet but cannot remove camera foreshortening.

## Lasso script for AI drawings

Read this to the participant before their first AI drawing, and show it once with the mouse on a blank sheet:

> While you draw, you can ask for a suggestion. With the mouse, circle an area on the screen, never on the paper. The circle stays dashed on the screen while a suggestion is prepared, which can take about half a minute, so keep drawing meanwhile. Suggested lines then appear inside the circle. You can copy them onto your paper, change them, or ignore them. Click a suggestion on the screen to see a different one for the same area, or right-click it to hide it.
>
> If you want help with a particular part, type it in the Guidance box, such as "two round wheels". Name the part you want added rather than a style. Suggestions follow it about half a minute later, and you can change it or leave it empty at any time.

## After the study

1. Run `sketchloop study summary` and check that all drawings are finished.
2. Run `sketchloop study export`. It writes the final drawings under random codes to `data/study-exports/`.
3. Send the experts only the `drawings/` folder. Keep `key.csv` private, because it maps the codes back to participants and conditions.

## Sketch orientation

Before starting a drawing, choose Landscape or Portrait beside the camera controls. This swaps the configured canvas side lengths, such as 512×360 and 360×512, and does not turn the camera. Clockwise rotation remains a separate control. Orientation is locked until the drawing finishes, and each drawing retains its recorded dimensions.

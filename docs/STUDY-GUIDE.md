# Study guide

This guide explains how to run the user study. Five participants each draw four tasks, once with AI and once without, for 40 drawings in total.

## Before the study

1. Install once with `python -m pip install -e ".[dev]" -c configs/study-constraints.txt`, which gives every package the exact version of the study machine ([ADR 0039](decisions/0039-study-settings-freeze.md)), and download the models with `python scripts/download_models.py --config configs/study.toml`. Do not upgrade any package until the study ends.
2. Mount the webcam above the desk, facing down at an A4 sheet in landscape. Tape the sheet down rather than using a clipboard, and keep pens, clips, and other objects off the sheet, because the system aligns suggestions to every dark mark it sees on the paper.
3. If the camera also sees other light objects, such as a screen or a second sheet, drag a rectangle around the sheet on the Camera view, leaving some desk visible around it. The system then looks for the sheet only inside that focus area. To use the whole frame again, right-click the camera view to clear it. Set it before the first drawing, since changing it during a drawing finishes that drawing and starts a new one.
4. Give each participant a code such as `p1`. Never type real names into the system.
5. Alternate between participants which condition comes first.
6. Connect an external mouse. Participants circle areas on the screen with it, which is hard on a trackpad.
7. Run a pilot with one AI drawing and one no-AI drawing. Then compare the sketching light, the reset, and the follow rule at other values with `python scripts/replay_drawing.py runs/<session>`.

## Start the page

```sh
sketchloop start --config configs/study.toml
```

Wait until the terminal prints the page address, which can take a little while. Open it if the browser did not. Fix any yellow warning before you start. The first suggestions of a session take a little longer while the suggestion model loads.

## Each drawing

Every control is in the sidebar on the left, including Suggest and the Guidance prompt in an AI drawing, and the large sketch fills the rest of the screen.

1. Give the participant a fresh sheet and tell them the task.
2. In the Experimenter sidebar, check that the camera shows the whole sheet. The Camera control under it is on Stream, which shows the sketch. Choose Record to also save a camera frame and the sketch view each second for research, which a red REC timer on the camera confirms, and Stream again to stop saving.
3. Enter a name such as `p1_car` and choose With AI or Without AI. You or the participant type what they will draw as the Initial prompt, in your own words, such as "a car, side view", then press Start. The Initial prompt is required, so Start refuses an empty one, and it turns gray and read-only while the drawing is open.
4. The participant draws. In an AI drawing, read them the script below before their first drawing. They may type a Guidance prompt that names a part to add, such as "two round wheels", and press Send in its corner, which steers the suggestions made from then on. A drawing without AI has no Suggest button and no Guidance box.
5. When they are done, press Finish once to save the final frame and the Guidance prompt. A failed capture or save leaves the drawing open for retry. Both prompt boxes are empty after every Finish, so nothing carries over to the next participant.

Two sidebar buttons control the suggestions of an AI drawing, and participants should not need them. Reset Suggestions removes every suggestion on the screen and starts making new ones from the sketch as it is, for example after a participant turned the sheet. Pause Suggestions stops making new ones until Resume or the end of the drawing, for example while you talk to the participant. The system also starts over by itself when most of the sketch changes, such as on a fresh sheet.

Use one browser tab only, and close tabs left from earlier sessions, since extra tabs slow the sketch and the lasso. A red popup warns when more than one tab is open. Reloading the page within eight seconds is safe. Closing the last tab stops the server after an eight-second grace period. Finish the drawing first to save its final frame. With temporary runs enabled, stopping the server deletes those runs. If a red popup appears at the bottom right, fix its cause before continuing. It closes by itself once the problem clears.

For correct drawing proportions, keep all four paper corners visible inside the camera focus area and choose the matching Portrait or Landscape orientation. The perspective correction uses the configured canvas proportions, which approximate A4 by default. For another paper format, choose the paper size under Sketch in `sketchloop config`, or Custom with matching proportions. Without visible or previously detected corners, the page can level and crop the sheet but cannot remove camera foreshortening.

## Lasso script for AI drawings

Read this to the participant before their first AI drawing, and show it once with the mouse on a blank sheet:

> While you draw, you can ask for a suggestion. With the mouse, circle an area on the screen, never on the paper. The circle stays dashed on the screen while a suggestion is prepared, which can take about half a minute, so keep drawing meanwhile. Suggested lines then appear inside the circle. You can copy them onto your paper, change them, or ignore them. Click a suggestion on the screen to see a different one for the same area, or right-click it to hide it. A new circle replaces your previous one.
>
> If you want help with a particular part, type it in the Guidance box, such as "two round wheels". Name the part you want added rather than a style. Suggestions follow it about half a minute later, and you can change it or leave it empty at any time.

If the server stops during a drawing, start it again and continue on the same sheet in a new experiment whose name adds a letter, such as `p1_car_b`, since the old name stays taken. The summary lists the interrupted drawing as not finished, and the export leaves it out.

## Research recordings

Each recording is a folder in the runs folder, `recordings/recording-<UTC time>/`. `frames.jsonl` lists one line per second with the time, the camera and sketch file names, and the open drawing, if any, and `camera/` and `sketch/` hold the images. The sketch images are the sketch view as shown, with revealed pieces, but without the lasso outline the browser draws. Recordings are participant data, so keep them in the runs folder and share them only as the study allows. The study export leaves them out. See [the design](design/research-recording.md).

## After the study

1. Run `sketchloop study summary` and check that every drawing is finished or restarted, and that it names no problem with a file. A restarted drawing, after a new orientation or focus area, continues in the next drawing of the same experiment, which the export uses.
2. Run `sketchloop study export`. It writes the final drawings under random codes to `data/study-exports/`.
3. Send the experts only the `drawings/` folder. Keep `key.csv` private, because it maps the codes back to participants and conditions.

## Sketch orientation

Before starting a drawing, choose Landscape or Portrait beside the camera controls. This swaps the configured canvas side lengths, such as 512×360 and 360×512, and does not turn the camera. Clockwise rotation remains a separate control. Orientation is locked until the drawing finishes, and each drawing retains its recorded dimensions.

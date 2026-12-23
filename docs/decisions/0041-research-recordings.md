# ADR 0041: Research recordings of the camera and the sketch view

Status: accepted

## Context

S04 asks that each drawing be captured over time, and drawings already save the raw frame and the clean sketch every second between Start and Finish. After the pilot, the owner chose to keep research data as a plain timestamped sequence of the camera and sketch feeds, which any later analysis, including an AI model, can read without the app. Hand labeling of revealed pieces was dropped. The owner also asked to replace Gradio's camera Record button, whose name clashed with research recording, by one control for the camera's state.

## Decision

- A three-way Camera control, Off, Stream, and Record, replaces Gradio's Record and Stop button, which stays hidden and is pressed by `page/static/ui.js`. Record includes streaming, and choosing it from Off starts the stream. The design is in [the research recording design](../design/research-recording.md).
- A recording is a folder `recordings/recording-<UTC time>/` in the runs folder, with `recording.json`, an append-only `frames.jsonl` index, `camera/` JPEG frames, and `sketch/` PNG frames of the sketch view as sent to the page. It saves one pair per second.
- A recording is independent of drawings. Each index line names the open drawing, if any, so recordings and drawing records can be joined later.
- `FrameRecorder` lives in `experiments/recordings.py` with no Gradio import, and `AppController` owns at most one at a time.

Alternatives considered: an export command that packs a drawing's existing captures was rejected, since it covers only time inside drawings and lacks the on-screen view. Saving every streamed frame was offered, and the owner chose one pair per second. A video file was rejected, since separate images with an index are simpler for a model to read and for a crash to leave usable.

## Consequences

- Recordings are participant data and stay in the ignored runs folder. The study export does not include them, and `study summary` passes over the `recordings` folder as it does other entries without drawings.
- The sketch view omits what the browser draws over it, the lasso outline and click ripples.
- The stopped-camera notice now points to Stream instead of Record.
- The experiment name `recordings` is reserved, so no session folder shares the recordings folder.
- A recording left open when the server stops ends as `server_stopped`. One cut off by a crash keeps its saved frames and index lines, without an end time.

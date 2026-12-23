# Research recording

Requirements: S04, R06, R07. Decision: [ADR 0041](../decisions/0041-research-recordings.md).

## Goal

The owner wants a plain, timestamped sequence of what the camera saw and what the page showed, so any later research, including analysis by an AI model, can work from it without the app. Drawings already save a capture every second, but only between Start and Finish, and only the clean sketch, with revealed pieces in separate files. A recording runs whenever the experimenter chooses, inside or outside a drawing, and keeps the sketch view as it appeared on screen.

## Camera control

Gradio's own Record and Stop button under the camera is hidden. In its place a three-way control named Camera offers Off, Stream, and Record:

- **Off:** the browser stops the camera, and the sketch view stops following it.
- **Stream:** the camera streams, and the sketch view follows each frame. This is where the page starts, unless `[ui] autostart_record` is off.
- **Record:** the camera streams as in Stream, and the server saves one frame pair each second. Choosing Record from Off starts the stream first. A red "REC 00:00" badge on the camera view counts the time since the recording started.

`page/static/ui.js` keeps the browser's stream in step with the control. It presses Gradio's hidden controls to start or stop the stream, and starts the stream again when the browser drops it while the control is on Stream or Record. Choosing Stream or Off ends a recording. The control shows only with the webcam source, since the file source has no stream to record. Hovering over each choice names what it does: "Nothing streamed or saved", "Preprocess and show the sketch", and "Stream and save frames for research". The selected option is purple, as other selected options on the page are.

## Files

Each recording is one folder in the runs folder, `recordings/recording-<UTC time>/`:

- `recording.json`: schema version, start and end times in UTC, the interval, the frame count, and how it ended, rewritten atomically at the start and the end.
- `frames.jsonl`: one line per saved pair, appended as it is saved, with the frame number, the UTC time, seconds since the start, the camera frame's age, the camera and sketch file paths, and the open drawing's experiment and number, or null.
- `camera/frame-<n>.jpg`: the camera frame as the browser sent it, before rotation, at JPEG quality 90, as drawing captures keep it.
- `sketch/frame-<n>.png`: the sketch view's PNG exactly as the server sent it to the page, with revealed pieces drawn in. The lasso outline and click ripples are drawn by the browser and are not in it. When no paper is found, the line's sketch is null.

The recorder saves a pair at most once per second, from frames that arrive with the stream, so a pause in the stream shows as a gap in the times rather than a repeated frame. The experiment name `recordings` is refused, so no session folder can share the recordings folder. Lines are appended one at a time, so a recording cut off by a crash keeps every frame saved before it, and only its `recording.json` lacks an end.

## Components

- `experiments/recordings.py`: `FrameRecorder` opens a folder, offers each frame pair to `record`, which keeps one per interval, and closes with a reason. It knows nothing of Gradio.
- `AppController`: `start_recording`, `stop_recording`, `record_frame`, and `recording_started_at`. Closing the controller ends an open recording as `server_stopped`.
- `SketchPage`: the Camera control, its handler, the hook in the stream handler that passes each frame and its sketch view to the controller, and a page-load handler that shows Record while a recording runs.

## Out of scope

Video files, audio, and the participant's mouse events are not recorded. The study export does not include recordings, which stay in the ignored runs folder like every other participant record.

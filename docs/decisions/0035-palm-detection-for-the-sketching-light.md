# ADR 0035: Palm detection for the sketching light

Status: accepted

## Context

The debug sketching light (T09b, R07) turns green while the camera sees the person sketching. Fresh strokes stay hidden under the hand that draws them, so the light also turned on when a dark shape on the paper moved between frames. On the owner's webcam, shadows of the head, the arm, and a hand held above the sheet moved the same way, so the light turned on while nobody drew.

A rule based on color was tried first and rejected. Under a warm lamp with mixed light, shadows shifted the paper's chromaticity by up to about 0.06, close to what a hand would. The owner asked for a rule that holds across room colors, lighting, and skin tones.

Hand detection by shape meets that need. MediaPipe's palm detector is published by the OpenCV model zoo as an ONNX model under Apache 2.0, at 3.9 MB, and runs through the installed `opencv-python` (5.0, the model needs 4.10 or later), so no package is added. These figures come from the owner's M2 Pro with a webcam above the sheet, on frames turned upright and cut to the configured focus area:

- Detection took about 16 ms per frame on the CPU.
- In 126 frames the owner recorded, the light stayed off while the sheet was still, lit through most of the drawing, and lit while a hand waved above the sheet.
- In a 689-frame drawing with only head and arm shadows on the paper, it lit 2 frames.
- Hands drawing scored mostly 0.6 to 0.97. A shadow shaped like a hand scored 0.54 on the whole frame, and objects beside the sheet scored up to 0.64.

## Decision

The sketching light is on while strokes change away from any hand or shadow between two canvases cut by the same sheet, or while a palm's center lies on the sheet, and it stays on for a second after the last such frame. It no longer follows moving dark shapes.

- **Detector:** `sketchloop.hands.PalmDetector` runs `palm_detection_mediapipe_2023feb.onnx` through `cv2.dnn`. Each frame is padded to the model's 192 px square input. A palm counts at a score of 0.5 or more. `HandDetector` is the abstract interface, so tests use a stand-in.
- **Pin:** `scripts/download_models.py` fetches the model and its license from the Hugging Face repository `opencv/palm_detection_mediapipe` at commit `233e619dcea1759bf6de707b9b904fe30881ea55` into `models/palm-detection-mediapipe/`. Its name is `palm`, and it is required whenever `[debug] show_sketching_light` is on.
- **Coordinates:** the controller turns the color frame upright and cuts it to the focus area as the paper canvas was, so palm centers share the sheet geometry the canvas was cut by.
- **Placement:** the controller's observer thread runs the detection before the runner observes the canvas, so the preview never waits for it. Uploaded files and canvases without a sheet are never checked for hands.
- **Still palms:** `StillPalmFilter` wraps the detector and drops a palm when a palm was also found within 3% of the frame's long side of it 4 to 30 s before, since a drawing hand moves. On the owner's desk the detector found a palm on the table beside the sheet in about half the frames for minutes, inside the sheet's box when the box took in the table, and the filter left 3 of 79 such captures. Changing strokes still light the light while a hand rests.
- **Missing model:** the server starts with a warning, and the light then follows strokes only. A detection error on one frame leaves that frame to strokes.

The detector is used only for the light. The hidden images' settling still compares strokes outside hands and shadows, and no record field changes.

Alternatives considered:

- **Chromaticity:** rejected for the reasons above.
- **A full hand landmark model:** rejected. It costs a second model, and the light needs only presence.
- **MediaPipe's own package:** rejected. It adds a dependency the OpenCV runtime already covers.
- **The int8 model:** not adopted, since the zoo states no accuracy for it and fp32 is already fast enough.

## Consequences

- **Hover:** a hand held above the sheet lights the light too, since a camera above cannot tell hovering from touching.
- **Misses:** motion blur and a closed fist around the pen sometimes go undetected. Strokes changing beside the hand and the one-second hold cover most of these gaps.
- **Evidence:** the threshold rests on one webcam, one room, and one person's hands, so it should be checked with other people and lighting before the light is used as data.
- **Tests:** the default checks use stand-in detectors and do not need the model.
- **Scope:** the light remains a debug aid. If hand presence later feeds settling or follow detection, that needs its own decision.

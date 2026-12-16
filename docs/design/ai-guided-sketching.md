# AI-guided sketching with Claude

Status: implemented as a debug experiment and set aside by [ADR 0037](../decisions/0037-continue-with-hidden-images.md). Requirements S01, S02, and R07. Written on 2026-12-06.

## Idea

In this mode a Claude session watches the paper through the camera and guides the drawing on its own. It decides whether the person is drawing, when to suggest, what to suggest, when to take a suggestion away, and whether the person followed it. The app only carries frames and page events to Claude and draws Claude's strokes on the sketch view. No local image model runs.

The hidden-candidate mode in [the T09b design](t09b-hidden-candidates.md) works differently. There the system generates whole images ahead of time, and the person reveals parts of them with a lasso. Here Claude proposes a few labeled line strokes, which appear on the sketch without being asked for, and Claude keeps track of the conversation with the person over the whole drawing.

The mode starts as a debug-only experiment. If it works, it gets an ADR, a privacy decision, and a proper place in the application.

## Feasibility check

The check asked whether Claude can place strokes on a sketch precisely enough to read as continuations, and how long a call from a separate session takes.

### Method

Five 512×360 px canvases were used. The car, airplane, and ship are synthetic sketches from the hidden-candidate comparison. The chair is a real webcam capture. A sparse wavy line is another real webcam capture, given the prompt "a car". Each canvas got a faint grid with pixel labels every 50 px. For each one, Claude wrote suggestions as labeled SVG paths in canvas pixels without seeing them drawn first, and the paths were then drawn over the sketch.

Separately, two one-shot headless calls ran on the car with `claude -p`, in an empty folder with only the Read tool, asking for up to four suggestions as JSON.

### Results

| Sketch | Suggestions | Placement |
| --- | --- | --- |
| Car | Wheels with hubs, two side windows, a door handle, and a headlight | All on the drawing, with the wheels centered in the arches |
| Chair, webcam | Two armrests and three back slats | Slats inside the back. Armrests run from the back posts to the seat's front corners, and the right one reads less clearly because it crosses the seat in this view |
| Airplane | A swept wing with an engine, a tail plane, and a cockpit window | All attached, with the wing as an open outline |
| Ship | A funnel, a mast with a flag, and five portholes | All on the cabin roof and the hull |
| Wavy line, webcam | Wheels under both bumps, and a body with a roof | Reads as a small car, with the wheels inside the bumps |

| Headless call | Time | Turns | Cost the CLI reported | Result on the car |
| --- | --- | --- | --- | --- |
| Opus | 11.0 s, 18 s with the CLI's start | 2 | $0.145 | Wheels with hubs, windows, door handles, a headlight, and a taillight, all placed correctly |
| Haiku | 10.0 s, 17 s with the CLI's start | 2 | $0.0045 | Hubcaps without rims, a door seam continuing the pillar, and lights, placed correctly but sparser |

Each call took one turn to read the image and one to answer. With a subscription login, the reported cost is an API equivalent that counts against the plan's usage limits rather than a bill.

### Conclusions and limits

On clean sketches with a grid, placement is good enough for suggestions, including on the two webcam captures. The larger model gave fuller suggestions at about the same speed. The in-session placements came from one attempt each, with no time pressure. This check did not cover messy frames in the middle of drawing, hands over the paper, judging whether someone is drawing, the time per turn in a session that stays open, or usage over a 20-minute drawing. Phase 0 below covers them. The overlays and replies are kept in the ignored `data/continuation-prototype/claude-guide-01/`.

## Phase 0 results

On the same day, a trial script kept locally in `data/trial-scripts/try_claude_guide.py` played a scripted car drawing to one Claude Code process that stayed open. The process took streamed JSON with inline images, ran with no tools and the guide's own system prompt, and started in an empty folder. The drawing had 13 frames over 110 s of pencil-gray strokes on unevenly lit paper with sensor noise. Soft arm shadows covered the paper while strokes were added, the drawing paused twice, and Suggest was pressed once. The person in the script drew the wheels after they were suggested, then a front window of their own instead of the suggested windows.

| Run | Turn time | Sketching state right | Suggestion placement | Session total | Cost the CLI reported |
| --- | --- | --- | --- | --- | --- |
| Opus with the grid | 1.1 to 5.8 s, median 2.3 s | 13 of 13 | Wheels centered in both arches, windows under the roof, a headlight, a taillight, and a rear window, all on the drawing | 36 s | $0.141 |
| Opus without the grid | 1.2 to 5.3 s, median 1.7 s | 13 of 13 | The same parts, as accurately placed | 30 s | $0.128 |
| Sonnet with the grid | 0.9 to 2.4 s, median 1.2 s | 13 of 13 | Wheels and windows on the drawing, but the front and rear wheel labels swapped, and the rear window ignored the roof's slope | 19 s | $0.056 |

- **Judgment:** in every run, Claude waited while shadows covered the paper and strokes grew. It suggested only on a pause or after Suggest, and it removed each wheel as followed as soon as it was drawn. It treated the person's own window as following the window suggestion and offered a matching rear window.
- **Turn times:** turns that showed suggestions took longest, at about 4 to 6 s with Opus, since the model reasoned briefly before answering. Turns that only watched took 1 to 2 s.
- **Context:** the session held about 9,500 tokens after 13 turns, mostly cached, so a 20-minute drawing at one turn every 3 s stays well within one session's memory.
- **Image settings:** the grid made no visible difference on this sketch, so it becomes an option, on by default.
- **Limits:** the drawing, its pencil, and its shadows are synthetic, and the frames came 8 to 14 s apart rather than every few seconds. Real hands, faint pencil, a drawing that differs from the expected object, and an hour's usage against the subscription's limits are untested.

The results meet the bar set for Phase 0: the median turn is far below 10 s, the suggestions land on the drawing, and the sketching state was right every time. Opus stays the default.

## Phase 1 and 2 as built

Built on 2026-12-06. [ADR 0037](../decisions/0037-continue-with-hidden-images.md) later made both guides removable experiments, so the notes below on local settings files describe the trial, and the settings are now tracked as `configs/claude.toml` and `configs/codex.toml`.

- **Guide module:** `src/sketchloop/experiments/online_guides/claude_guide.py` holds the `ClaudeGuide` turn loop and the `ClaudeProcess` that runs one Claude Code process per drawing with streamed JSON. It also reads replies, draws the overlay, and finds the suggestion under a right click.
- **Settings:** `[debug] guide = "claude"` turns the mode on, with `guide_command`, `guide_model` (Opus by default), `guide_idle_seconds`, `guide_min_turn_seconds`, `guide_max_suggestions`, and `guide_grid`. The server refuses to start when the command is not found.
- **Page:**
  - Suggestions show on the sketch view with their label and tip.
  - Suggest asks Claude at once, and its button fills while a turn runs.
  - A right click hides a suggestion, and a lasso explains how to ask Claude.
  - The sketching light follows Claude's judgment.
  - The hidden images panel shows the latest view Claude saw with its suggestions.
  - The experimenter sees a warning that frames go to Anthropic.
  - Every turn prints one line in the terminal.
- **Records:** in place of new fields in `drawing.json`, the guide writes `guide.json` and `guide/frame-NNNN.png` in the drawing folder. The log holds every turn's text, raw reply, latency, and errors, and every suggestion's strokes with when and why it ended. The follow detector's comparison is left to the analysis after the trial.
- **Long drawings:** after 80 turns a fresh session continues the drawing with Claude's latest notes. Three failed turns in a row stop the guide and show the problem.
- **Tests:** a stand-in command answers with canned replies. The new tests in `tests/experiments/online_guides/` cover reading replies, hitting suggestions, page events reaching Claude, stopping after failures, and the controller's guide mode.
- **Settings:** [claude.toml](../../configs/claude.toml) turns the guide on and finds `claude` on the PATH.

### Second version after the first trial

In the owner's first trial with a chair, the strokes were too simple to need an AI, suggestions were redrawn many times while Claude was thinking, the sketching light was often wrong, and the room's light was poorer than before. The second version, `claude-guide-v2`, changes the following:

- **Coaching:** the instructions now ask Claude to coach an inexperienced person toward a product-level design. Each suggestion has 3 to 12 strokes, with curves, thickness, perspective, and construction lines where they help.
- **Curves:** shapes may be SVG paths with lines, cubic and quadratic curves, and arcs, which the guide samples into lines, as well as lines and ellipses.
- **Strokes only:** no text shows near the suggestions. Each suggestion's label stays in the log and in Claude's list of what is on screen.
- **Tracking:** when the sheet's cut shifts or zooms between frames, as the poorer light made it do, a tracker thread aligns the strokes of each suggestion's frame with the newest frame. It searches zoom and shift by phase correlation, then refines an affine warp with ECC, and keeps the suggestion on the drawing. On 20 recorded frames, including a 1.5 times zoom, the strokes stayed on the chair. Claude is told the app does this, so it no longer redraws suggestions when the view moves.
- **Guards:** a suggestion stays at least 10 s unless Claude says it was drawn, and new suggestions wait while Claude judges the person to be drawing. Claude learns of each held action in the next turn.
- **What Claude sees:** the canvas is sent with its shading flattened, as the sketch view shows it, which helps in poor light.
- **Sketching light:** `claude.toml` turns it off.
- **Live camera check:** with the paper facing the webcam in the poorer light, no sheet corners were found, so the cut followed the sheet's box. With the stabilizer, the box changed once in 6 s with no one drawing, from 888 to 930 px high, which tracking now absorbs.

## Design

### Flow

```text
webcam -> page -> AppController -> PaperCanvas (existing)
                                       |
                                       v
                                 ClaudeGuide (new) <-> claude process, one per drawing
                                       |
          suggestions, sketching state, turn log
                                       |
                 sketch view overlay, sketching light, guide log, drawing record
```

### The Claude session

- **One process per drawing:** one headless Claude Code process runs for each drawing, from Start to Finish, with streamed JSON input and output. Each turn sends one user message with the current canvas as an inline image and a short text, and Claude answers with one JSON object. One long session keeps Claude's memory of what it suggested and what the person did. It also avoids the CLI's start of about 6 s per call and lets prompt caching cover the instructions and earlier turns.
- **Isolation:** the process runs in an empty temporary folder, with no tools and the guide's own system prompt. It cannot read or change files, and it does not load this repository's instructions.
- **Login:** the process uses the owner's Claude Code login, so no API key goes into the settings.
- **Context:** a 512×360 px frame costs about 250 image tokens. A 20-minute drawing at one turn every 10 s adds about 30,000 tokens, and Claude Code compacts the session if it grows too long. If the memory still becomes a problem, the guide restarts the session every N turns with a summary that Claude writes.
- **Fallback:** if streamed input with images does not work, each turn becomes one call that resumes the same session by its ID, with the frame written to the folder for Claude to read. That costs about 6 s more per turn.

### Turn loop

The guide's thread runs one turn at a time.

1. Wait for the previous reply.
2. Take the newest canvas. Send it when it differs from the last one sent by more than a small number of pixels, after a page event, or once `idle_seconds` (15 s by default) have passed. Otherwise wait. This saves turns on identical frames only. Every decision about the drawing stays with Claude.
3. Send the message, parse the reply, apply its actions, and log the turn.

Phase 0 measured 1 to 6 s per turn with Opus, so suggestions follow a pause by a few seconds and never arrive mid-stroke.

### Message to Claude

- **Image:** the paper canvas the sketch view shows, with the faint coordinate grid. The raw camera frame, which shows the person, is never sent.
- **Text:**
  - Seconds since the start and since the last turn.
  - The Initial and Guidance prompts.
  - The suggestions on screen, with their IDs and labels.
  - The events since the last turn, such as Suggest pressed, a suggestion dismissed with a right click, the Guidance prompt edited, or Reset pressed.
  - Why the previous reply was refused, when it was.

### Reply

```json
{
  "sketching": "drawing",
  "note": "The person drew the rear arch and paused.",
  "remove": [{"id": "s3", "reason": "followed"}],
  "show": [{"id": "s4", "label": "rear wheel", "tip": "A wheel fills the empty arch.", "shapes": [{"ellipse": [365, 230, 33, 33]}, {"polyline": [[355, 230], [375, 230]]}]}]
}
```

- **`sketching`:** one of `drawing`, `pausing`, or `away`.
- **`label` and `tip`:** the page shows the label beside the strokes, and the tip, one short sentence, below it. The owner chose to allow text notes as well as strokes.
- **Removal reasons:** `followed`, `ignored`, `outdated`, or `dismissed`.
- **Shapes:** only polylines and ellipses, so the server draws them with OpenCV and needs no SVG library.
- **Waiting:** an empty `show` and `remove` means Claude chose to wait.
- **Refused replies:** a reply that fails to parse is skipped, and the next message says why.
- **Limits:** coordinates are clipped to the canvas, and the guide enforces a maximum number of suggestions on screen, 4 by default.

### Instructions to Claude

The system prompt is a versioned template in code, starting as `claude-guide-v1`, and its version is recorded with each drawing. Its main rules:

- Guide the design. Never draw it. Suggest a few strokes for the next step, never a whole object (S01).
- Use only the sketch, the prompts, and the person's actions.
- Suggest on your own when the person pauses, as the owner chose, and at once when they press Suggest. Keep only a few suggestions on screen.
- Remove a suggestion once it has been drawn over, has been ignored for a while, or no longer fits.
- Reply with JSON only.

### Page

- **Setting:** `[debug] guide = "claude"` replaces the hidden-candidate runner in AI drawings, and study mode refuses it.
- **Suggestions:** they are drawn on the sketch view in color with a small label, through the existing preview composition in `GuidedDrawing.compose_preview`.
- **Suggest button:** it asks for a turn at once, sent with a "the person asked for a suggestion" event. It shows that Claude is thinking while the turn runs, in place of the ready count.
- **Right click on a suggestion:** it hides the suggestion and tells Claude in the next turn.
- **Lasso:** it is off in this mode.
- **Sketching light:** it follows Claude's `sketching` value, so it shows how well Claude reads the drawing, a turn late.
- **Hidden images panel:** a guide log replaces it, with the latest turns' notes, latency, and raw reply.
- **Pause Suggestions:** it stops sending turns.
- **Reset Suggestions:** it clears the suggestions and tells Claude.

### Records

- **Turns:** each turn records its number, the capture it sent, the events it sent, the raw reply, the parsed actions, its latency, and any parse error.
- **Suggestions:** each suggestion records its ID, label, shapes, when it was shown and removed, Claude's removal reason, and any right-click dismissal. It also records the existing follow detector's decision on the strokes drawn inside the suggestion's area, so Claude's judgment of "followed" can be compared with the measured one (S02).
- **Drawing:** the drawing records the CLI version, the model, and the prompt template version.
- **Replay:** turns are marked as not replayable, since the same frames give different replies.

### Privacy

Frames leave the machine for Anthropic's servers. The owner earlier ruled out sending sketches to a model over an API, and S05 keeps participant data local. So the mode is for the owner's own drawings only. It stays a debug option that study mode refuses, and it sends only the paper canvas. Using it in the study needs an ADR, participant consent, and a check that the subscription's terms allow that use.

### Code

- **New guide module:** `src/sketchloop/experiments/online_guides/claude_guide.py` holds three pieces:
  - `ClaudeGuide`, with the thread, the process, the turn loop, and the state.
  - `parse_guide_reply`.
  - `draw_guide_shapes`.
- **Settings:** `settings.py` adds `[debug] guide`, `guide_model`, `guide_command`, and `guide_idle_seconds`. `guide_model` takes any model name the CLI accepts and defaults to `opus`, as the owner chose. The command defaults to `claude` on the PATH, so no local path enters a repository file.
- **Controller:** `app.py` creates the guide in place of the runner and feeds it canvases from the existing observer. It also routes Suggest, right clicks, Pause, and Reset to the guide.
- **Drawing record:** `drawing.py` records guide turns and suggestions.
- **Page:** `ui.py` and `static/` add the guide log and the Suggest button's thinking state.
- **Replay script:** kept locally under `data/trial-scripts/`, it feeds a recorded drawing's captures through the guide and writes a contact sheet, so the instructions can be tuned without drawing.
- **Tests:** a fake `claude` command answers with canned replies, so the checks need no network or login. About 8 tests cover:
  - Parsing valid and invalid replies.
  - Clipping and the suggestion limit.
  - Sending on a change, after a page event, and after the idle time.
  - A dismissal reaching the next message.
  - The records.

## Plan

### Phase 0: checks before code

These take about an hour and a few dozen calls.

1. **Time per turn:** measure a session that stays open, with streamed input and inline images, over 10 turns each with Opus and Sonnet.
2. **Judgment:** replay 30 consecutive captures of a recorded webcam drawing, and compare Claude's `sketching` value with the visible stroke changes.
3. **Messy frames:** ask for suggestions on partial drawings taken from the recorded captures, with hands and shadows.
4. **Image settings:** compare a grid with no grid, and 512 px with 1024 px wide canvases.

Continue only if the median turn takes under 10 s, most suggestions land on the drawing, and the sketching state is mostly right.

### Later phases

- **Phase 1, guide module:** the guide module, its tests with the fake command, and the replay script.
- **Phase 2, page and records:** the page and the records.
- **Phase 3, owner trial:** the owner tries the mode live and compares it with hidden candidates on the same objects.
- **Phase 4, integration, if it works:**
  - An ADR on guiding by a remote model.
  - A `Guide` interface, so Claude, an API model, or a local model can be swapped in.
  - The privacy and consent decision.
  - Study integration.

## Risks

- **Latency:** Claude sees the drawing every 1 to 6 s, so suggestions lag behind the strokes by that much.
- **Usage limits:** a drawing takes 100 or more turns, which may reach the subscription's limits, especially with Opus.
- **Messy frames:** hands, shadows, and half-drawn strokes may confuse what Claude sees.
- **Overreach:** Claude may push its own design. The instructions and the suggestion limit are meant to hold it back.
- **Availability:** the mode needs a network and a login. When the process fails, the page shows a problem and the drawing goes on without suggestions.
- **Reproducibility:** turns cannot be replayed, so the records keep the raw replies.

## Owner decisions

- The model is configurable and defaults to Opus.
- Suggestions appear on their own when the person pauses.
- Claude may add a short text tip to each suggestion. After the first trial the owner removed all text near suggestions.

## Codex guide

Status: Phase 0 checked and Phase 1 approved and implemented on 2026-12-10 for S01, R07, and R09. The Phase 0 measurements below are retained as the basis for the owner's approval. The Claude implementation is preserved with small shared additions for raster suggestions. Both modes are removable debug experiments.

### CLI capabilities checked

The installed `codex-cli 0.157.1` was checked with its own `--help`, `exec --help`, `exec resume --help`, `features list`, and login status. The trial also exercised the options rather than relying on help alone.

| Question | What was verified |
| --- | --- |
| Non-interactive session | `codex exec --json` starts a session and reports its thread ID. `codex exec resume <thread-id>` continues it. A nonce supplied before the measurements was recalled throughout the six text and vision turns without being sent again. This trial resumed a process each turn. It did not measure a persistent app-server process. |
| Image each turn | `--image <file>` attaches a paper canvas to an initial or resumed turn. Three different saved canvases reached the same session. |
| Model choice | `--model` selects the model. The trial used `gpt-6-sol` with `model_reasoning_effort="low"`, from the CLI's model catalog. No user configuration was changed. |
| Isolation | Each process ran in an empty temporary folder, with `--ignore-user-config`, `--ignore-rules`, `project_doc_max_bytes=0`, and a trial-owned `model_instructions_file`. Shell, image-view, app, plugin, browser, computer, hook, memory, and agent features were disabled. Web search was disabled. The session reported no repository instructions. |
| File tools and approvals | `-a never` and `--sandbox read-only` prevent approval prompts and writes. The tool inventory contained no shell or general file-reading tool, but still exposed `apply_patch`. A separate probe actually invoked it and received a read-only rejection, with no file created. This is enforced write refusal, not complete removal of the patch tool. The image tool can read its explicitly supplied reference image and save its own generated artifact. |
| Subscription login | The trial used the CLI's ChatGPT login. It removed API-key environment variables and set `forced_login_method="chatgpt"`. Text, vision, and image generation all succeeded with those settings. |
| Image generation | A natural-language request caused the CLI to invoke its built-in `image_gen.imagegen` tool non-interactively. Reference images were supplied with `referenced_image_paths`. The native images were saved under `$CODEX_HOME/generated_images/<thread-id>/<call-id>.png` and copied into ignored trial storage without deleting the originals. |

Initial tool-host probes timed out. The successful runs removed inherited `CODEX_*` agent variables from the child environment and selected the matching bundled tool host and an already installed working Node runtime through a process-local PATH. Which of these changes resolved the timeout was not isolated. Disabling the tool host prevents image-tool execution on this model. Nothing was installed or changed globally.

The [official non-interactive guide](https://learn.chatgpt.com/docs/non-interactive-mode), [configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference), and [image artifact implementation](https://github.com/openai/codex/blob/main/codex-rs/ext/image-generation/src/artifact.rs) provide background. The results above describe the installed version and the actual probes.

### Measurements

Three 360×512 px paper canvases from the owner's earlier debug chair drawing were copied into ignored `data/` storage before the calls. They are guide frames 1, 10, and 20, showing the same chair at different positions and scales, with uneven light and some occlusion. Only the paper canvases were inspected and sent. No raw camera frame was opened or sent.

The trial used one resumed session, `gpt-6-sol` at low reasoning effort, and three calls of each kind. Times are wall-clock seconds from starting each CLI process until it exited, including startup, network, and reply handling. Earlier probe turns had already warmed the session. These are small-sample transport and generation measurements, not a live drawing trial or a comparison of guide judgment.

| Turn | Text only | Canvas and text reply | Canvas and generated suggestion image |
| --- | --- | --- | --- |
| 1 | 6.79 s | 7.90 s | 31.57 s |
| 2 | 7.35 s | 8.87 s | 34.27 s |
| 3 | 7.34 s | 7.21 s | 34.61 s |
| Median | 7.34 s | 7.90 s | 34.27 s |

The timing prompts did not use the full guide protocol. In particular, `sketching` contained an object description rather than the required activity enum, so these replies do not establish compatibility with `parse_guide_reply` or reliable drawing-state judgment. The future mode must send the full contract and validate it.

### Image contract and overlay review

Each generation explicitly requested one image of only new pencil strokes on white, exactly 360×512 px, without moving or redrawing the existing chair. All three calls generated curved armrests in a pencil style, but all three returned RGB images at **1052×1495 px**, and all three **redrew the existing chair**. Native output therefore passed neither the exact-size check nor the new-strokes-only check.

For diagnosis only, each full image was resized to the paper canvas size. The existing `make_stroke_map` and `track_drawing` helpers then found an affine alignment in all three cases, and `cv2.warpAffine` mapped the generated image to the paper. Removing generated pixels near existing strokes produced orange RGBA overlays at 360×512 px. These are postprocessed diagnostic overlays, not native outputs satisfying the requested contract.

| Paper frame | Native size correct | Tracker converged after resizing | Existing-chair stroke distance before / after alignment |
| --- | --- | --- | --- |
| 1 | No | Yes | 1.4 / 2.0 px |
| 10 | No | Yes | 2.0 / 2.0 px |
| 20 | No | Yes | 2.0 / 2.8 px |

The distance is the 95th percentile from pixels in the source chair's largest connected stroke component to generated ink, measured at canvas size. It is a coarse layout diagnostic, not an error bound on new suggestions. Alignment did not improve this measure, and convergence alone does not establish that the image is suitable.

Visual inspection found the left armrest near its intended place, while subtracting the source strokes also removed much of the right armrest because it lies close to the seat's existing diagonal. The third image retained more of the left armrest's double edge. The resulting overlays are incomplete, so useful product-level coaching has not been demonstrated. A 32 to 35 s image turn also leaves a long interval in which the person can change the drawing.

The local trial scripts are `data/trial-scripts/probe_codex_guide.py` and `data/trial-scripts/review_codex_guide.py`. The inputs, native images, exact prompts, raw replies, latencies, checksums, alignment metrics, three full-size overlays, and `overlay-review.png` remain under ignored `data/continuation-prototype/codex-guide-01/`. No image or research artifact was added to the publishable files. Remote image generation has no recorded seed or pinned model revision and is not exactly replayable.

### Phase 0 approval gate

At the end of Phase 0, only the isolated local trial and its diagnostic review had been built. Application settings, controller routing, page behavior, and persistence were unchanged, no `codex.toml` had been created, and the page had not been restarted.

Before Phase 1, the owner reviews the overlays and decides whether to approve more image-contract work or accept a design that normalizes and extracts strokes from a complete generated image. The latter changes the requested native-image contract and still needs a way to preserve useful strokes near existing lines. If implementation is approved, it must keep the existing turn guards, tracking, page events, failure handling, and public controller methods, retain vector replies, refuse study mode, and name OpenAI in the debug warning. The owner approved Phase 1 with the local filename `codex.toml`. Its implementation follows below.

Offline validation: `sketchloop-ai-venv/bin/python scripts/check.py` passed with 257 tests and 3 model tests deselected, including the guide, controller, UI, settings, and CLI suites, Ruff, the publication guard, syntax, TOML, and Markdown targets. No new unit tests or dependencies were added. The existing development extra was reinstalled offline. No live camera or application integration was run for the Codex trial.


### Phase 1 as built

[ADR 0036](../decisions/0036-experimental-cli-guides.md) records the experimental interface, privacy boundary, and image processing decision.

- **Mode and settings:** `[debug] guide = "codex"` selects `CodexGuide`, with the shared `guide_command` and `guide_model` keys. The defaults are `codex` and the checked `gpt-6-sol` model. Pacing, the grid, the maximum shown suggestions, and the existing page operations use the same settings and methods as Claude. [codex.toml](../../configs/codex.toml) matches `claude.toml`, with the Codex command and model.
- **Shared behavior:** `CodexGuide` subclasses the existing guide without moving or restructuring its turn loop. The `GuideProcess` contract supplies the transport. Scheduling, carried notes, the ten-second minimum, the drawing-state guard, Suggest, Guidance, right-click events, Pause, Reset, and the tracker remain shared. Malformed replies now count toward the existing three-failure stop, as failed processes already did. The page uses neutral guide wording and needs no provider branch.
- **CLI and privacy:** `CodexProcess` keeps one subscription session and resumes its ID each turn. The verified isolation controls still apply. It sends grid and plain copies of the same flattened paper canvas, and the image tool references the plain copy. Initial image arguments explicitly end before the prompt so the CLI does not consume it as another image filename. The guide has a 240 s timeout for image turns and stops its active process at Finish. Native artifacts remain in Codex's own storage and are copied into the drawing log.
- **Image reply:** the original vector JSON is supported. A suggestion may instead name one `image` returned by the native generator in that turn. Only files newly created in that session are registered, so a reply cannot load an arbitrary local path. Every native image is copied before validation, including refused or unused ones. Image refusals are carried in the next turn's events.
- **Normalization and extraction:** a complete generated edit is an intermediate, not the visible suggestion. The app refuses changed page proportions, normalizes the full page extent, and uses `make_stroke_map` and `track_drawing` to register the existing anchors. It tries unchanged placement first and keeps it when its source-stroke fit is better than ECC's refinement. Lost, implausible, or poor alignments are refused. A sharp local-contrast ink mask suppresses repeats within 3 px and drops tiny fragments, preserving more nearby detail than the blurred mask used in Phase 0. The accepted suggestion is a canvas-sized pencil alpha mask rendered as RGBA in its assigned color.
- **Tracking and clicks:** the shared tracker applies `cv2.warpAffine` to the raster mask where it maps vector strokes. Its reported box follows the moved pixels. A right click within the existing 8 px reach of drawn pixels dismisses it. The image test exercises a shifted paper while turns are paused and then dismisses the tracked image.
- **Log:** `guide.json` retains the CLI version, provider, model setting, prompt version, image-processing version, each frame and raw reply, latency, native image copies, derived stroke masks, normalization and affine details, colors, and removal actor and reason. The native image and the visible layer remain separate. `replayable` is false. No new inferred-acceptance claim is added.
- **Study refusal:** there is one page layout and no separate study switch. Remote guides therefore require `debug.temporary_runs = true` at launch. The controller refuses them for an AI study drawing unless its caller explicitly grants the debug exception, which the CLI grants only for temporary runs. The warning names OpenAI for Codex and Anthropic for Claude. Participant use remains disallowed.

A real turn through the implemented guide used the same saved chair canvas and the subscription login. It generated one native image at 1052×1495, normalized it to 360×512, accepted unchanged page placement with a 1.0 px 95th-percentile source-stroke distance, and displayed and logged an orange armrest suggestion in 35.98 s. The raw image, derived mask, preview, and complete log are retained in ignored `data/continuation-prototype/codex-guide-01/phase1/real-guide-02/`. This verifies execution and registration on one frame. It does not establish live coaching quality or drawing-state accuracy.

The owner's trial found this armrest-sized help too small to inspire drawing. It led to the whole-sketch completion revision below. Strokes close to existing lines can still be removed, and generated edits can leave small repeated-edge fragments, so inspect the actual overlay rather than assume it meets the native image contract.

Phase 1 offline validation: `sketchloop-ai-venv/bin/python scripts/check.py` passed with 264 tests and 3 model tests deselected, including all requested suites and Ruff on source and tests. The full diff and call graph were reviewed. No Python dependency was added.

A live trial with `scripts/restart_server.sh configs/codex.toml` showed the OpenAI warning on the page. Without inspecting a raw camera image, the live terminal confirmed that the first image was refused for having no usable new strokes, that the refusal reached the next turn, and that the resumed session then showed a suggestion. Live usefulness and steadiness remain for the owner to assess.

### Whole-sketch completions after the owner's trial

The owner asked for Codex to see the sketch and complete it live, with enough visual substance to justify the image-generation wait. The prior prompt inherited Claude's ban on a whole object and also asked for one minimal image edit. Those instructions caused small details even when a larger completion could have helped. The Codex debug experiment now uses `codex-completion-v3`, independently of Claude's incremental prompt. It asks for a connected product-design concept with substantial missing structure, considered parts, thickness, perspective, and expressive pencil contours. A complete ghost continuation is allowed as inspiration. The person still chooses what to draw on the physical paper, and this does not change the local user-study mode.

The first whole-completion attempt still used the full paper as its edit target. It made three full chair images in 147.16 s, enlarged the object, and failed registration. Merely widening the prompt was insufficient. The final approach makes the existing sketch prominent in the generation reference:

- `choose_completion_box` finds significant drawing components while excluding thin page edges and isolated specks, and leaves padding equal to 65% of the longer drawing span, with a minimum of 32 px. Prefer a square target when it fits the sketch with at least 32 px of room on each side. The observer still sees the full paper, while the generator edits a plain close-up that includes room for missing parts. The turn names the target's dimensions and its full-paper box. Native aspect variation up to 5% is normalized, with subsequent anchor verification.
- The image prompt requests exactly one generation call per turn. It describes the actual visible geometry and a substantial coherent completion, preserves the reference extent and source anchors, and forbids a tiny vector substitute after an image failure. Its `image = "generated"` reply binds to exactly one new native image in that turn, without requiring the model to discover a saved filename. Exact native paths and deliberate vector proposals remain compatible. Missing or ambiguous native artifacts are refused.
- Registration first checks source anchors in unchanged reference coordinates, then tries bounded translation through `find_completion_translation`. Original ink is matched against generated-ink distances, so adding useful geometry does not lower a whole-image correlation score. Accepted translations keep the 5 px p95 bound and preserve the concept's shape. A majority-anchor rule handles a minority of tentative source marks that differ. The existing tracker is the last option, with additional limits on rotation and shear. [ADR 0036](../decisions/0036-experimental-cli-guides.md) records all bounds.
- Sharp source subtraction now removes repeated ink within 1 px. Keep connected contours of at least 3 pixels and require at least 12 new pixels overall. The previous 3 px reach and 12 px component cutoff removed paired edges and short new contours, leaving fragments even from a complete native chair.
- `_read_reply` places the new-stroke mask back into the reference box on the full paper. Subsequent tracking and clicks use the same whole-canvas coordinates as before. Native images remain unchanged, and each image logs its reference box. Accepted layers additionally record reference and canvas sizes, normalization, local warp, alignment method, and p80 and p95 source distances. Image processing is `codex-image-v3`.
- `_apply_reply` swaps one coherent concept for the previous concept once the ten-second minimum permits it. A failed image or a replacement held while drawing keeps the previous idea. It does not stack competing whole-object completions. Followed removals, right clicks, Reset, Pause, Guidance, the configured upper cap, scheduling, and failure handling remain available through the shared interface.
- The model is instructed to keep a useful completion on unchanged views and adapt to substantial new physical strokes at a pause, or to Suggest and Guidance. Those decisions remain model judgments. This is asynchronous sketch completion, not continuous video generation.

Two initial close-up checks used authorized saved paper canvases, the unchanged `gpt-6-sol` model, and version 2 processing. Both full-paper overlays were inspected, not just the generated images:

| Saved sketch | Edit reference | Native output | Total turn | Source distance p95 | New overlay pixels | Visible completion |
| --- | --- | --- | --- | --- | --- | --- |
| Side-view chair from the owner's live trial | 198×206 | 1230×1279 | 52.74 s | 2.0 px | 2,678 | Flowing armrests, curved slatted back, seat detail, support frame, connected legs |
| Earlier front-view chair | 322×389 | 1141×1378 | 59.86 s | 4.0 px | 3,546 | Curved armrests with supports, slatted back, seat and frame thickness, legs and stretchers |

Both used one native generation call and unchanged reference placement. Their final alpha masks are 360×512, matching the paper canvas. Pixel counts describe retained geometry and do not measure inspiration or design quality. The first earlier armrest check on the front-view frame retained 182 new pixels. Its small overlay is superseded by this completion approach.

The live restart exposed further failures before handoff: native aspect changes, excessive affine deformation around tentative leg marks, and one saved image unused because the model could not report its filename. These led to square targets, bounded anchor translation, closer stroke subtraction, and the `generated` reference. Saved native completions from that same current paper were then reprocessed with the corrected registration. One moved by only 4 px horizontally and 10 px vertically, preserving its geometry, with p80 1.4 px, p95 4.0 px, and 1,622 new pixels. Another needed a 6 px horizontal and 1 px vertical move, with p80 2.0 px, p95 3.2 px, and 2,252 new pixels. Their native generation turns took 49.39 and 50.82 s. These are saved-output processing checks, not fresh end-to-end generations. The previews in `live-square-03/anchor-translation-review/` and `live-square-02/anchor-translation-review/` show the retained chair structure. Their earlier refusals and unused native outputs remain intact.

The final live restart verified the complete path with `codex-completion-v3` and `codex-image-v3`. The first turn judged drawing and waited. At the next pause, one subscription image turn took 52.17 s and displayed a connected curved-back wooden chair with armrests, a supporting frame, and splayed legs. Its 1254×1254 native image was normalized to a 213×213 reference and translated by 2 px horizontally and 20 px vertically before placement on the 360×512 paper. It retained 1,601 new pixels, with p80 2.2 px and p95 5.0 px. No rotation, scale, or shear was applied. The full-paper overlay was inspected. Two subsequent unchanged-view turns took 8.77 and 8.20 s, kept the concept, and generated no new images. The exact inputs, native image, derived mask, log snapshot, and `live-final-01/preview.png` are retained under the same ignored completion folder. This verifies live completion delivery on one sketch, not inspiration or drawing-state accuracy.

The inputs, exact CLI records, all native outputs including the failed full-page attempt, masks, and previews remain in ignored `data/continuation-prototype/codex-guide-01/completion/`. `side-chair-02/preview.png` and `front-chair-01/preview.png` show the accepted overlays. No raw camera image was inspected. There is no new dependency or exact-replay claim. Cropping can limit an idea at its margins, source subtraction can remove close contours, and a turn still uses a snapshot while drawing continues. Usefulness during actual drawing remains for the owner's next trial.

Offline regression checks cover a shifted completion whose new geometry defeats whole-image correlation, a minority of differing tentative marks, native aspect rounding, excessive shear refusal, close contours, isolation of a small sketch from a page edge, mapping a generated close-up back to the full canvas, unique native artifact binding and its legacy path form, and preserving or swapping a concept across failure, drawing, and the minimum display time. Full repository checks passed with 269 tests and 3 model tests deselected, including the guide, app, UI, settings, and CLI suites and Ruff. The call graph was checked and updated. Claude's code and its tests were unchanged by this revision.

To try it, run `scripts/restart_server.sh configs/codex.toml`. On a useful pause, expect a connected completion rather than one detail. Allow roughly a minute based on the observed image turns. Check whether it supplies a clear direction, stays attached when the paper moves, and adapts to new drawing and Guidance without piling up incompatible concepts. Suggest requests another direction, and right click, Pause, and Reset remain available.

### Faster preview and verified live placement

The next owner trial reported both excessive delay and a suggestion far from the sketch. A well-aligned saved output did not validate placement on later live frames. The existing tracker could optimize the whole page and hold a previous warp without proving it still matched the current drawing. Preview handlers also observed the canvas and drew the overlay in separate calls, allowing different concurrent frames to be paired. The exact transient screenshot was not captured in the saved turn frames, so the work does not claim an exact replay of that image.

The revised path keeps the interface thin and the Claude experiment's default tracker intact:

- `AppController.preview_guided_sketch` calls `draw_overlay(canvas)`. The guide observes and renders under one lock, and its debug preview also pairs the same frame and overlay. Old no-argument calls still work.
- Shared `_make_reference_map` and `_track_reference` hooks retain the original Claude defaults. Codex flattens lighting before finding occluders and filters thin page edges and small disconnected noise. A gray sheet against a newly exposed white margin must not become an occluder merely because its brightness differs.
- Codex first keeps a pose whose original drawing ink still fits. Otherwise `find_sketch_placement` matches that ink across the existing zoom pyramid against current ink distances, without a penalty for new strokes or unrelated page contours. A constrained and checked ECC fit is the fallback. `measure_tracking_distance` requires p90 at most 2.5 px, 85% expected ink inside the frame, bounded scale and rotation, and little anisotropic distortion.
- `_place` checks the pose against the exact current frame even while a background turn is thinking. An unverified pose is hidden until recovered. This covers a camera jump before the tracker catches up and an image arriving after its source view moved. Traced strokes and occluders are suppressed in the displayed layer. That display operation does not record a followed decision.
- `codex-completion-v4` first asks for a light, complete SVG concept with several connected parts. This quick phase sends one full-paper coordinate image and measured drawing bounds. Image generation and the code-mode host are disabled. Then one refine phase enables those tools and adds the plain close-up to produce native pencil strokes. The outline remains available while refinement runs and if its image is refused. Observe turns maintain the concept without image generation.
- Running-time estimates use samples from the same phase. A new Suggest, Guidance edit, Reset, or dismissal cancels an obsolete refinement locally and drops its stale reply, so it cannot block or overwrite the latest action. An action that comes just as the refinement ends cancels its CLI session too, and the next turn then starts a new one. Cancellation is logged separately from failure. POSIX runs stop the owned CLI process group, including tool-host children. Remote service work may already be underway, and Windows descendant termination remains unverified.
- The log adds phase, cancellation, `codex-tracking-v1`, and visibility transitions with source turn, observed frame version, p90 distance, and warp. The physical drawing and all native generated artifacts retain their existing provenance.

Two subscription trials used the same authorized saved paper and the configured `gpt-6-sol` model:

| Trial | First complete outline | Native refinement after the outline | Total to refined image |
| --- | --- | --- | --- |
| Initial two-stage prompt, 22 vector paths | 19.19 s | 48.50 s | 67.68 s |
| Single-image quick phase, 15 vector paths | 14.53 s | 57.50 s | 72.03 s |
| Live page after restart | 14.48 s | 46.82 s | About 61 s, excluding startup |

The previews and actual native refinements were inspected. These measurements establish an earlier rough visual guide, not a faster native image generator. The pencil refinement still takes about a minute after the outline, and usefulness remains for the owner to judge. Exact inputs, outputs, logs, and timing records remain under ignored `data/continuation-prototype/codex-guide-01/placement-latency/two-stage-01/` and `two-stage-02/`. No raw camera image was inspected.

The restarted live page completed both stages and kept the refined concept on subsequent observation turns. Its log verified the quick concept at p90 1.0 px and the refinement at 0 px on first display. When later views exceeded the 2.5 px bound, the layer was hidden and recovered on the next verified pose about half a second later. The log and paper-only reconstructed previews are retained in `placement-latency/live-01/`. These demonstrate the visibility guard on this session, not an exact reproduction of the reported screenshot or a general placement guarantee. Image-time estimates exclude observation-only refinement waits and cancelled work.

The new tracker replayed 17 saved paper views with p90 source distances from 0 to 2.2 px. A controlled 70 px horizontal and −35 px vertical drawing move, with the paper edge kept fixed, recovered that translation. A synthetic 1.1× zoom with another large contour stayed within 4 px at four drawing anchors. Offline tests cover the first moved preview, lost and recovered drawing, masking traced ink, a moved paper during delayed refinement, valid and refused images, and prompt cancellation of a delayed child process. The existing Claude, controller, page, settings, and CLI behavior is also checked. Full repository checks passed with 273 tests and 3 model tests deselected. The call graph was checked and updated.

A last trial with `scripts/restart_server.sh configs/codex.toml` delivered another outline in 15.6 s and native refinement after a further 48.7 s. Next trial: wait for the light outline, move the paper during pencil refinement, and verify that the overlay either follows the drawing or hides until its pose is verified. Draw one proposed part and check that its physical ink stays visible. Press Suggest or edit Guidance while refinement is pending to check that the new request takes priority. Evaluate the quality of the outline and the later pencil image separately.

# Study readiness plan

This plan turns the System Implementation items of the owner's next steps into work that an agent can finish and test alone, so that the guided-sketching study (S01 to S05, [ADR 0021](../decisions/0021-guided-sketching-and-user-study.md)) can start. The owner agreed to the decisions below on 2026-12-18. Work that needs the owner's hands or hardware is listed at the end.

## Decisions

### How suggestions appear

| Topic | Decision |
| --- | --- |
| With AI condition | Both kinds of suggestion are on. The system circles and reveals a part on its own at a pause, and the participant can still circle an area with the mouse and click a piece for the next suggestion. |
| What counts as a pause for a proposal | About 4 s without stroke changes, which reads as considering what to draw next. The shorter 1.75 s settle still drives generation. |
| A system loop's lifetime | It stays while the person draws, so they can glance back and copy it, and the next system loop replaces it. At most one system loop shows at a time. |
| A lasso piece's lifetime | It stays until the participant's next lasso replaces it. At most one lasso piece and one system loop show at a time. |
| Right click | It hides the piece at once, and the record keeps when it was hidden. The follow window keeps running until the piece would have been replaced, so a part drawn from memory still counts as followed. |
| Big sketch change | When the reset for a changed sketch fires, every visible piece also leaves the screen, and its window ends as `sketch_changed`. |
| Follow decision | Each window is decided when it ends, from the captures inside it, as today. |

### Study setup

| Topic | Decision |
| --- | --- |
| Screen | One monitor shared by the participant and the experimenter, so experimenter controls must be compact and out of the participant's way. |
| Task choice | The experimenter picks one of the four objects, car, motorcycle, ship, or airplane, with the participant code. This fills the object's fixed detailed Initial prompt and names the experiment, such as `p1_car`. The prompts live in `configs/study.toml`. |
| Initial prompts | One fixed prompt per object, used for every participant, that names the object's usual parts. |
| Generator | `sketch-to-image` in quality mode with `sketch-image-v6`, frozen in `configs/study.toml` and recorded in an ADR. |

### Smaller rules

- A lasso that finds nothing still waits for up to two new images before saying there is no suggestion.
- Idle top-up stops once the pool has turned over once on the same settled sketch.
- Drawings do not record an extra prompt-kind field, since nothing reads it.
- The Florence-2 weights were deleted from the local models folder. The code had already dropped it.

## Work plan

Each step is a small, tested slice with its own commits. The order puts CI first, then behavior, then the page, then cleanup, then the end-to-end checks on the final code.

### 0. CI

Find and fix the Linux-only failure of `scripts/check.py --all` that failed runs 125 to 128 on Ubuntu with Python 3.11, while all 312 offline tests pass on macOS. The job log needs a GitHub sign-in, so it needs `gh auth login` or the pasted log.

### 1. Piece lifetimes and proposals

- **Proposal pause:** add `[candidates] proposal_pause_seconds`, 4.0 by default. The runner reports how long the strokes have been still, and the controller proposes once per pause of that length.
- **Replacement:** a new system loop ends the previous one's window as `replaced`, and a new lasso ends the previous lasso piece's window the same way.
- **Right click:** hiding takes the piece off the screen and records `hidden_at`, while the window ends at the replacement that would have come. This adds an optional field to the reveal record, which older drawings load without.
- **Big change:** the sketch-change reset also ends every visible piece's window, with a new window end, `sketch_changed`.
- **Top-up bound:** the scheduler stops idle top-up after `pool_size` jobs on the same settled sketch.
- **Records and docs:** amend ADR 0032 and update `docs/EXPERIMENTS.md`, the design note, and the call graph.

### 2. Study setup

- **Objects:** a `[study]` table of the four objects and their prompts in `configs/study.toml`, and an object choice on the experimenter panel that fills the prompt and the experiment name. Free text stays available in `configs/debug.toml`.
- **Freeze:** turn on proposals and freeze the generator, mode, and prompt template in `configs/study.toml`, and record them in an ADR. Check a fresh install from the lock in a clean folder.
- **Summary and export:** `study summary` counts system loops and lassos apart, with their follow results, and the export is unchanged.
- **Study guide:** update `docs/STUDY-GUIDE.md` for the object choice, both kinds of suggestion, Pause, Reset, and the problem popup.

### 3. Page layout for one shared screen

Move Source and Camera into the experimenter sidebar, which folds away during a drawing, so the participant sees only the sketch view, the Suggest button, the Guidance prompt, and the help icon. The `frontend-developer` builds it and the `ux-reviewer` reviews it as a participant and as an experimenter, in headless Chrome at the study monitor's size.

### 4. Cleanup pass

One bounded pass with no behavior change: remove functions and constants nothing uses, use `StrEnum` where a fixed set of strings is passed around, and use classes only where they remove repetition. Every offline test passes before and after, and the `code-reviewer` reviews it.

### 5. End-to-end checks on the final code

- **Replay:** an ignored local script turns recorded webcam drawings from the local runs folder into a fake camera for headless Chrome, and drives the study page with the real model. Nothing leaves the machine.
- **What it covers:** an AI and a no-AI drawing per study object where recordings exist, pauses and system loops, lassos and clicks, right clicks, a big change, a reload, a stopped camera, Finish, `study summary`, and `study export`.
- **What it reports:** time to the first loop, loops per drawing and where they land, follow decisions, record integrity, memory, and every problem found. Sheets of the loops are kept in ignored storage for the owner to look at.
- **Checks:** full offline checks with `--all`, the model tests, and green CI on every system.

## Left to the owner

- Rerun the camera test with a drawing across most of the sheet, for each study object.
- Run the pilot with real drawing, as in [the study guide](../STUDY-GUIDE.md).
- Hand-label a few revealed pieces as followed or not, to check the provisional follow rule (S02).
- Tune the reset share, the sketching light, the proposal pause, and the follow threshold from the pilot, with an agent.
- Run the tests and the benchmark on the Windows laptop.

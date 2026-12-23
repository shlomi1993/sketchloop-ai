# ADR 0039: Freeze the study's generator, suggestions, and package versions

Status: accepted

## Context

The study in [ADR 0021](0021-guided-sketching-and-user-study.md) compares drawings made with and without AI (S03), so every participant must get the same system in the AI condition. [The study readiness plan](../design/study-readiness.md) records the owner's decisions:

- In the AI condition the participant circles an area with the mouse to see a suggestion. The system can also circle and reveal a part on its own when the strokes stay still, which the owner first chose for the study and then turned off by default.
- The study runs in quality mode on the owner's M2 Pro.
- The page stays a sketching tool the experimenter uses for each session, with a typed experiment name and Initial prompt. An object picker with fixed prompts was built and dropped at the owner's request.

Until now, proposals were a debug setting, and `configs/study.toml` left the mode to the device. `pyproject.toml` pins only the direct dependencies, and a clean install from it gave newer versions of 25 indirect ones, such as FastAPI and uvicorn under Gradio.

## Decision

- Proposals move from `[debug]` to `[candidates] propose_areas`, with `start --propose-areas` and the settings page's switch kept. They stay off by default and in every settings file, since they are not part of the study unless the owner turns them on. The pause before a proposal stays `[candidates] proposal_pause_seconds`, 4 s by default.
- `configs/study.toml` fixes the generator to `sketch-to-image` on the `diffusers` backend in `quality` mode. The prompt template stays `sketch-image-v6` and the proposal method `longest-new-outlines` 1 for the whole study. A change to either bumps its recorded version, so a drawing made after a change can be told apart.
- `configs/study-constraints.txt` holds the exact version of every installed package on the study machine, macOS on Apple Silicon with Python 3.14, and the study installs with `python -m pip install -e ".[dev]" -c configs/study-constraints.txt`. No package changes between the pilot and the end of the study.

Alternatives considered: pinning every package in `pyproject.toml` was rejected because the Windows and Linux installs and CI need their own builds of some packages, and a constraints file leaves them free.

## Consequences

- `[debug]` again holds only options that stay off in the study. A settings file that sets `debug.propose_areas` is refused as an unknown key, and only the owner's files used it.
- A clean install in a new folder with the constraints file gave the same 74 packages and versions as the study machine, and the quick checks passed there. The file fits only that system, so CI and other installs keep the looser pins, and it is refreshed with `pip freeze` only between studies.
- Each new drawing starts with suggestions resumed, so a pause left from the previous drawing cannot take an AI drawing's help.

## Amendment: reset share from the pilot

In the pilot's AI drawing, shading a car's window changed 66% of its strokes and replaced every hidden image at the default `[candidates] reset_change_share` of 0.5, although the drawing was the same car. A replay of its 891 captures found no reset at 0.6 or 0.7, while a swapped sheet changes nearly all strokes. `configs/study.toml` now sets the share to 0.7, which the frozen settings include from the pilot on. The follow rule stays provisional, since every rule variant decided the pilot's pieces the same way.

# Easier and more correct settings files

Status: first draft of 2026-12-16, **not approved**. The owner wants it planned better before anything is built. Nothing here is implemented.

## Goal

A researcher can make a new settings file, or edit an existing one, without knowing every setting, and cannot save one whose settings conflict (R03, R07, R08). The owner wants a creator page for this, with the conflicts between settings resolved first, and finds a design that asks the user to understand the internals too complicated.

## The problem today

- There are 52 settings, and nothing says which ones matter for a given file. `configs/example.toml` lists most of them without saying when each applies.
- One choice, where suggestions come from, is spread over `generator.backend`, `candidates.generator`, and `debug.guide`.
- Settings that do nothing are accepted in silence. With a guide, `[generator]` and `[candidates]` have no useful effect on the page, yet `candidates.generator = "sketch-to-image"` still loads the image model.
- `[capture]`, `[run]`, and `[evaluator]` matter only to the `sketchloop dev` commands, and no command reads `[prompt_suggester]`.
- A setting's meaning, choices, and limits are spread over code comments, tables in `settings.py`, the registries in `components.py`, and the example file.

## Draft plan

### Part 1: remove the conflicts

`[suggestions] method` replaces `candidates.generator` and `debug.guide`, and decides which sections a file may contain:

| Method | Sections allowed |
| --- | --- |
| `sketch-to-image` | `[generator]` and `[candidates]` |
| `sketch-to-lines`, `fake` | `[candidates]` |
| `claude`, `codex`, or any registered guide | `[guide]` |

- A setting or flag that the method does not use is refused with a message that names it, rather than ignored.
- `[generator.diffusers]` and `[generator.hailo]` are allowed only with the backends that use them.
- `[guide]` takes over the `guide_*` settings of `[debug]`, shared by every guide.
- No image model loads when a guide is chosen, and a guide without temporary runs is refused when the file is checked.
- The files in `configs/` move to the new format. `[prompt_suggester]` and `configs/example.toml` are removed, since a file that sets everything would be invalid.

### Part 2: a creator page

`sketchloop config` opens a local page, separate from the study page, so participants never see it.

- The person starts from a new file or one in `configs/`, chooses the method, and sees only its settings, each with an explanation and its default. Less common settings are folded away.
- The page checks while the person types with the app's own checks, previews the file, and saves only a valid one, in `configs/`.
- Editing keeps comments and order. Overwriting asks first, and changing the method lists the settings that will be removed.
- A new file holds only the values that differ from the defaults.
- A newly registered guide or backend appears in the choices by itself.

### Building it

- Each setting's explanation, choices, and limits move to one place in `settings.py`, which the checks and the page share.
- Reading and writing files is a module without page code. Writing uses `tomlkit`, which keeps comments and is already installed by Gradio.
- The conflicts come first, then the file module, then the page, then an ADR and the documentation.

## Alternatives discussed

- **Claude as a backend name:** a backend turns a sketch into an image, while a guide watches the paper and decides when to suggest, so the shared choice is the suggestion method. Hailo is a backend.
- **Commands that write a template or ask questions in the terminal:** set aside as too complicated for the user, in favor of a page.
- **Settings declared by each experiment's class:** removes the last experiment settings from the core, but was also found too complicated as presented.
- **Editor completion from a schema, or files that extend another file:** possible additions, not chosen.

## To settle before building

- What the owner dislikes in this draft, and what the simplest flow for the user looks like.
- Which few settings the page shows first, and which it folds away or leaves out.
- Whether a file should hold only changed values, or every value it uses, so a study's file shows its full setup.
- Whether settings for the `dev` commands belong in the same files and page.
- Whether `configs/example.toml` and `[prompt_suggester]` go.
- Whether the new format lands before the pilot, since it changes `configs/study.toml`.

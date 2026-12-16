# ADR 0038: Edit settings files on a local page

Status: accepted

## Context

A person making a settings file (R03, R07, R08) had 52 settings to choose from, with nothing saying which ones apply together. Where suggestions come from is spread over `generator.backend`, `candidates.generator`, and `debug.guide`, and settings the choice makes useless were accepted in silence. The owner asked for a page that shows the available settings with their defaults, prevents conflicting or irrelevant ones, and shows, changes, creates, and deletes the existing files. After a clickable mock-up the owner asked for the Claude and Codex guides as one option with one model list, and later for the rarely changed settings in sections that fold, and common paper sizes.

## Decision

- **Rarely changed settings are apart.** 23 settings that no tracked file used for a real choice sit in sections that start folded, say how many settings differ from their defaults, and show only those that apply. They are the pool, trigger, and reveal values of `[candidates]`, the pacing values of the guides, `[drawing]`, `[generator.hailo]`, `generator.diffusers.precision`, and the page's capture interval, webcam autostart, and rotation. They were first removed, then brought back with their flags at the owner's request. `listed_settings` describes them, while their defaults and limits stay in `settings`.
- **The defaults are the study's.** A reveal needs 25 new pixels without attachment, and the drawing is saved every second, as `configs/study.toml` already set. A file that relied on the earlier 150 pixels with attachment or on 2 s must now say so.
- **Two redundant settings are removed.** `storage.store` had one value, the folder, and `candidates.max_alignment_cost_pixels` applied only to the fake generator's test shapes, so its 4 pixels are now fixed in `RevealParams`. A file that still names either is refused with the key's name. Library callers can still pass any `ExperimentStore`.
- **The prompt suggester is removed.** Only its setting still named it, since the page stopped suggesting prompts. Its templates, the Florence-2 captioner, `[prompt_suggester]`, and the `florence` download are gone, and records with prompt suggestions still load.
- **Paper is chosen by name.** A3 / A4 / A5, Letter, Legal, Tabloid, or Square sets `drawing.canvas_width` and `drawing.canvas_height`, and Custom shows the two numbers. A3, A4, and A5 have the same proportions, so they are one option. The file still holds only the two numbers.
- **The file format is unchanged**, so `configs/*.toml`, the flags, and `sketchloop start` work as before. `configs/example.toml` was first removed, since the page shows every option, then brought back at the owner's request with values of its own, for people who edit the files by hand.
- **`sketchloop config` serves the page**, at an address apart from the study page. `settings_files` holds the rules without any page code, and `settings_page` serves them on 127.0.0.1 with the standard library.
- **One choice leads.** The page asks first how suggestions are made, by hidden images or an online AI guide, and shows only the settings of that choice. The fake generator's test shapes are offered only for a file that already uses them. `SettingsForm` cannot hold a conflict, such as a guide that keeps its records.
- **The drawing page loads settings files.** At the owner's request, its header has a Settings menu with the usable files, a Load button, and a link to the settings page, which `sketchloop start` now serves too. Loading checks the file and that its guide can run, then ends serving and starts the drawing page again in the same process with a new controller, and the open tab reloads by itself. Reading every setting anew is simpler and safer than changing a running drawing. With a drawing open, the page asks first, since the drawing stops without being finished. Flags given at the start still override the loaded file.
- **Files keep their comments.** The page changes only the lines whose meaning changes, and a changed line loses the comment after its value, which described the old one. When a file's layout cannot be edited by lines, its values are written anew. Eleven settings for the `dev` commands and folders are not shown and are kept as they are.
- **Nothing is lost by accident.** Every save is checked as `sketchloop start` checks it, writes through a temporary file, and is refused when the file changed since the page read it.
- **Models come from the guides.** `Guide.list_models` names them. Claude's are fixed aliases, and Codex CLI is asked for its own list, since it changes with the subscription.

Alternatives considered: a new file format with one `[suggestions] method` was dropped, since the page prevents the same conflicts without changing the study's files or the flags shortly before the pilot. `tomlkit` was dropped, since it attaches the comment above a table to the table before it, so removing a table would take the next one's comment. A Gradio page was dropped, since drafts of several files, live checks, and the focus area picker need custom code there too.

## Consequences

- A new setting of this kind needs a line in `listed_settings`, or the page only keeps it as it is.
- A hand-written file can still combine settings that do nothing together. The page tidies those settings only when a choice on it changes.
- The page protects against other websites with checks of the host, origin, and content type, a content security policy, and names that must match a listed file. It has no password, so any program of the same user can reach it, as it can reach the files.
- Participants can see the Settings menu, since the study page is one page with the experimenter's controls.
- Gradio keeps a closed page in memory, so closing the controller waits for the running image's next step and releases the models, and the server frees their memory before it loads others. On the M2 Pro the server fell from about 5 to 6 GB with the models to under 1.5 GB after they were released.
- The settings page that `sketchloop start` serves ends with the drawing page, so it takes unsaved changes with it.
- `webbrowser` opens the page, and the focus area can show the browser's camera, which stays in the browser.
- Validated with offline tests and in headless Chrome with a synthetic camera. Not yet tried with the real webcam, on Windows or Linux, or by a person other than its author.

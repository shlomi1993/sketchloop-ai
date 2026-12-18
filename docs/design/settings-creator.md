# Settings page

Status: implemented on 2026-12-16 and extended the same day with the rarely changed settings at the owner's request, with the decision in [ADR 0038](../decisions/0038-settings-page.md). It replaces a first draft that split the settings into a new file format.

## Goal

A researcher can make or edit a settings file without knowing every setting, and cannot save one whose settings conflict (R03, R07, R08).

## The page

`sketchloop config` opens it, and so does the Settings menu of the drawing page, which also loads a file. The list of files on the left, the last modified first, scrolls apart from the settings on the right, and no file is open until the person chooses one.

1. **Suggestion approach:** hidden images or an online AI guide. Test shapes, which need no model, appear only for a file that already uses them, since they are for tests and not for drawing.
2. **The settings of that choice:**

| Choice | Settings |
| --- | --- |
| Hidden images | What to make, the image engine, and its speed and number precision or its own options, when it has them. Line drawings have their own, so all three are gray then |
| Online AI guide | Model, with the models of every registered guide in one list |
| Test shapes, when offered | None |

3. **Settings of every file:** sketch source, paper orientation, paper size with Custom for other proportions, focus area, whether a drawing starts by itself with its name, condition, and Initial prompt, and whether records are deleted at the end or where they are saved.
4. **Rarely changed settings**, in sections of their own:

| Section | Shown |
| --- | --- |
| Camera | Always, including how often the drawing is saved |
| Suggestions | With hidden images or test shapes |
| Guide pace | With an online AI guide |
| For developers | Always, as the hidden images or guide view, the sketching light, and with hidden images, suggestions as lines and circling the next part |

Every section folds under its title, which says how many of its settings differ from their defaults. Those of steps 2 and 3 start open, and the others folded. A button in the title gives the section its defaults. A setting with an unsaved change has a small button beside its value that takes the change back and names the saved value on hover. Pointing at a choice whose name does not say enough, such as Automatic, or reaching it with the keyboard, explains it. Reset all to defaults sets every setting on the page, the suggestion approach included, and writes nothing until Save. A new file starts with every setting at its default, and Duplicate copies another file.

## Rules

| Rule | Why |
| --- | --- |
| A guide always deletes its records when the server stops | Remote frames are never allowed in study records |
| The folder for drawings appears only when they are kept, as a full path | It is unused otherwise, and a relative path leaves its start unclear |
| A folder inside the project is written relative to the settings file | A tracked file must not name someone's home folder |
| A drawing that starts by itself needs a valid name and a prompt | The server would not open it |
| A listed setting is written only when it applies and differs from its default | A file shows what was really chosen |
| A batch fits in the suggestions kept ready, and a pause lasts at least one look at the webcam | The server would refuse the file |
| The paper fits the image engine | An engine with a fixed input size would fail on the first image |
| An unusable file is listed with its problem and can only be deleted | Guessing at it could lose settings |
| A value the page does not offer, such as an unlisted model, stays chosen | Opening a file must not change it |
| A name must follow the experiment naming rules, and be free in any letter case | File systems on macOS and Windows ignore case |

## Parts

| Part | Holds |
| --- | --- |
| `settings_files.py` | `SettingsForm`, the rules, the line editing, and `SettingsFolder` |
| `listed_settings.py` | The listed settings, when each applies, what their less obvious choices mean, and the paper sizes |
| `settings_page.py` | `SettingsServer` and what the page may ask for |
| `static/settings.html`, `.css`, `.js` | The page, which never decides what a choice writes |
| `cli/config.py` | The command |

A new guide appears by itself with its `name`, `default_model`, and `list_models`, and a new experimental engine with its `label`, `note`, `settings_table`, and `max_side_pixels`.

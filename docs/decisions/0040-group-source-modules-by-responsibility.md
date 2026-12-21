# ADR 0040: Group source modules by responsibility

Status: accepted

## Context

The source root had 35 Python files. Settings, browser pages, the application controller, and the hidden-candidate workflow each spanned several neighboring files, which made their boundaries harder to find. The owner approved grouping these files into packages and shortening `candidate_generators` to `generators` inside the candidate package. This is a T07 organization refinement for R07, R08, and R10.

## Decision

Move the existing implementations without changing their behavior:

- `app/` holds `controller.py`, `frames.py`, `generator_start.py`, `suggestions.py`, and `views.py`.
- `candidates/` holds `base.py`, `pool.py`, `runner.py`, and `reveal.py`. Its `generators/` contains the fake, sketch-to-image, and sketch-to-lines candidate adapters.
- `settings/` holds `config.py`, `files.py`, `listed.py`, and `switch.py`.
- `page/` holds `ui.py`, `server.py`, `status.py`, `errors.py`, `tabs.py`, `settings_menu.py`, and `settings.py`, the settings editor's HTTP server. Browser assets live in `page/static/` and are shipped as that package's data.

Keep explicit exports from `sketchloop.app`, `sketchloop.candidates`, and `sketchloop.settings` for the symbols those modules defined before the move. Their initializers import only their controller, base contract, or configuration module. The page initializer imports no Gradio code. The model engines stay in `backends/`, apart from the candidate adapters that prepare their requests and outputs.

Mirror the new source layout in `tests/`. Update the staged-check script's asset mapping, lazy imports, string-based test patches, source links, and the call graph. Keep the remaining core modules and existing packages in place. No dependency or record-schema change is needed.

## Consequences

The source root has 15 Python files, and each moved implementation has one location. Imports of helper modules move to their package paths, such as `sketchloop.candidates.pool` and `sketchloop.page.server`. The three retained entry imports continue to work, while old helper-module paths are not retained as aliases. Commands, settings keys, recorded adapter identities, and experiment artifacts keep their existing formats.

Validation covers the affected offline suites, import boundaries, the full repository checks, and an isolated wheel build whose modules and browser assets are checked. Camera and model integrations are outside this organization change and must not be inferred from those checks.

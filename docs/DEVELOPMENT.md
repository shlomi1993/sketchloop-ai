# Development environment

## Baseline

Python 3.11+ runs the scaffold and its repository checks and pytest tests. Python 3.11 and 3.12 are configured in CI; local validation may use a newer interpreter. Compatibility of future ML packages must be evaluated separately before fixing the application runtime. No runtime dependencies, provider credentials, model downloads, camera access, or GPU are needed yet.

From the repository root:

```sh
python3 install.py && . sketchloop-ai-venv/bin/activate
python scripts/check.py
```

The installer uses the Python interpreter that launches it to create `sketchloop-ai-venv`. It also works when invoked by path from another directory. Existing valid environments are reused; existing incomplete directories are not deleted or overwritten. To change Python versions, move the old environment aside and rerun with the desired interpreter. Installation stops on any failed command and reports success only after `pip check` and a readiness test passes, covering the editable package import. It does not run the full suite or download models. Initial dependency installation requires network access or cached packages. If creation fails because `venv`/`ensurepip` is unavailable, install your operating system's Python venv support and move the partial environment aside before retrying.

On Windows, run `py -3 install.py` and activate with `sketchloop-ai-venv\Scripts\Activate.ps1`. Alternatively invoke `sketchloop-ai-venv/bin/python` or `sketchloop-ai-venv\Scripts\python.exe` directly. Checks run offline once the development dependencies are installed.

For a library-only editable install without testing tools, which requires the build backend unless cached:

```sh
python -m pip install -e .
python -c "import sketchloop"
```

The package is an intentionally empty namespace scaffold. An import succeeding does not mean the application exists. Declare future runtime dependencies in `pyproject.toml`, keep hardware/backend extras optional, and commit a resolved lock or constraints file with the chosen compatible runtime when dependencies are introduced. Do not freeze an unrelated global environment or commit machine-specific paths.

## Commands

Run these from the repository root in the activated environment. Without activation, replace `python` with `sketchloop-ai-venv/bin/python` (Linux/macOS) or `sketchloop-ai-venv\Scripts\python.exe` (Windows). On Windows, `python3` may resolve to a Microsoft Store stub, so avoid it there.

| Command | Purpose |
| --- | --- |
| `python3 install.py` (`py -3 install.py` on Windows) | Create/reuse `sketchloop-ai-venv`, install development dependencies, and run a readiness test |
| `python scripts/check.py` | Privacy/publication guard, local Markdown target checks, Python syntax checks, Ruff lint, and the tests marked `sanity` on every core, in about 10 seconds |
| `python scripts/check.py --staged` | The same checks, but only the test files of the staged changes instead of the sanity tests, as the pre-commit hook runs it, in a few seconds for most commits |
| `python scripts/check.py --all` | The same with every offline test, as the pre-push hook and CI run it, in about 30 seconds |
| `python scripts/privacy_check.py` | Scan publishable working files and staged blobs; reject private artifact paths and suspicious data patterns |
| `python scripts/identity_check.py` | Refuse a next commit, or with `--pushed` pushed commits, whose author or committer email is not a GitHub noreply address |
| `python scripts/replay_drawing.py runs/<session>` | Replay saved drawings to show how often the sketching light would be on, when the sketch change reset would start over, and how the follow rule would decide at other values |
| `python -m pytest` | Run all offline tests only |

The environment stays in `sketchloop-ai-venv` and uses the shell prompt name `sketchloop-ai`. Running the installer alone prepares it but cannot activate it in the calling terminal. If Conda shows `(base)`, run `conda deactivate` before activating the project environment to avoid stacked prompts. Check the selected interpreter with `python -c "import sys; print(sys.prefix)"`, which should point to this repository's `sketchloop-ai-venv`. Rerunning the installer refreshes the prompt name of an existing environment without removing its packages.

Default verification is deliberately lightweight. As application code grows, add selected lint/type tools with reproducible versions and meaningful contract/integration tests. Keep hardware/network tests separately invoked and accurately report skipped coverage.

## Repository layout

- `src/sketchloop/`: Python library, with `app/`, `candidates/`, `settings/`, and `page/` grouping related modules, alongside `backends/`, `cli/`, `evaluators/`, and `experiments/`. See [ADR 0040](decisions/0040-group-source-modules-by-responsibility.md).
- `tests/`: synthetic, offline tests; never use copied private documents as fixtures.
- `docs/`: durable project knowledge, decisions, and handoff.
- `scripts/`: repository maintenance checks.
- `.github/`: CI.
- `.githooks/`: the Git hooks that check before every commit and push.
- `notebooks/`: exploratory research notebooks, not library code.
- `CLAUDE.md`, `.claude/`: Claude Code entry point, skills, subagents, and shared permissions.
- `runs/`, `data/`, `models/`, `private/`, `tmp/`: ignored local-only artifacts, created as needed.

Two Git hooks in `.githooks/` refuse what fails. `pre-commit` runs the identity check and `python scripts/check.py --staged`, so a private detail is caught before it enters the history and each change runs its own tests, and `pre-push` checks the pushed commits' emails, then runs `python scripts/check.py --all`. A failing test on GitHub Actions prints an error annotation that names it, which the run's page and the public API show without a sign-in. Its message holds the assertion's values, so tests assert only on synthetic values, never on captures, environment variables, or ignored folders. See [the commit identity rules](PRIVACY.md#commit-identity). The installer turns the hooks on, or run `git config core.hooksPath .githooks` in an existing clone. Ruff and the push check read the files in the working folder, including uncommitted changes.

CI runs the installer, then runs the full offline checks with `scripts/check.py --all` using its prepared environment on pushes and pull requests, on Linux, macOS, and Windows with Python 3.11 and 3.12, and lets every system finish when one fails. It uses read-only repository permissions, does not request secrets, and does not execute real inference. See the [official checkout action](https://github.com/actions/checkout), [Python setup action](https://github.com/actions/setup-python), and [PyPA packaging guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) for the configuration conventions used here.

## Windows model check

The "Windows model check" workflow runs the real model on GitHub's Windows runner, which has 4 CPU cores, 16 GB of memory, and no GPU. It starts only by hand, since it downloads about 5.4 GB of pinned weights. Start it from the repository's Actions tab with Run workflow, or with `gh workflow run windows-model.yml -f mode=fast -f rounds=3`, then follow it with `gh run watch`. It installs the project as CI does, restores the weights from the Actions cache or downloads them with `scripts/download_models.py --models sd15`, runs the real-model test in `tests/backends/test_diffusers.py`, and runs `sketchloop dev benchmark` on the example photo. The run's summary page shows the benchmark's stage timings and hardware, and its artifacts hold the generated images.

The first run took about 8.5 minutes once a runner was free, with the download taking under a minute, and the weights stay in the Actions cache, which GitHub drops after 7 days unused. Each fast-mode image took about 62 s on the CPU, after a 12.5 s model load. The timings come from a shared CPU and vary between runs, so they are reported and never fail the job. They show how a CPU-only Windows machine behaves, not the study's Apple GPU. The check does not cover the webcam, the page, or the T2I-Adapter and CLIP models.

## Delivering a change

Select a roadmap task, define its observable outcome, implement a complete slice, run focused verification plus repository checks, review the diff, and update the handoff. Record important design changes in an ADR. Include requirement IDs and actual validation in PR descriptions. Do not conflate a passing offline test with a successful camera/model demonstration.

## Test conventions

Use pytest test functions, plain assertions, `tmp_path` for temporary files, and parametrization for related cases. Discovery is restricted to `tests/`; the repository scripts directory is configured as an import path in `pyproject.toml`, so tests need no manual `sys.path` edits. The pytest version is pinned in the `dev` extra. Mark a test `@pytest.mark.sanity` when it takes under about 0.3 s with its setup, so the local check runs it and stays quick. See [pytest parametrization](https://docs.pytest.org/en/stable/how-to/parametrize.html) for the supported convention.

The `[tool.pyright]` section exposes the same `scripts/` folder to Pylance and Pyright, so imports such as `from repository_paths import REPOSITORY_ROOT` resolve in the editor as well as in pytest. Its `tests` execution environment turns off the four optional-access checks there, since a test reads record fields it just filled and a None fails the test anyway, while source and scripts keep every check. After changing these paths, use **Python: Restart Language Server** if the editor keeps showing an old warning. See [Pylance import paths](https://github.com/microsoft/pylance-release/blob/main/docs/howto/extra-paths-glob-resolution.md).

## Code style

`AGENTS.md` is the single source for code style, docstrings, and import ordering. `scripts/check.py` runs `ruff check` (pinned in the `dev` extra) for pyflakes errors, wildcard imports, missing type hints (`ANN`), and the 130-character hard limit. The 120-character target, blank-line rules, import blocks, and naming are not machine-checked and rely on review. The Ruff formatter is not enforced. See [ADR 0004](decisions/0004-research-workspace-and-tooling.md).

## Coding agents

`AGENTS.md` is the single working agreement for all coding agents. Tool-specific entry points only import it and add tool mechanics, so shared rules are never duplicated. See [ADR 0003](decisions/0003-claude-code-environment.md).

- Claude Code reads `CLAUDE.md`, which imports `AGENTS.md`, `docs/STATUS.md`, and `docs/PROJECT.md`. Shared configuration in `.claude/` provides the `/start-task`, `/handoff`, `/adr`, `/commit`, `/bisect`, `/readability`, and `/audit` skills, a permission policy in `.claude/settings.json`, and eight role subagents: `architect`, `researcher`, `backend-developer`, `frontend-developer`, `qa-engineer`, `code-reviewer`, `ux-reviewer`, and `privacy-reviewer`. `CLAUDE.md` describes their scope and the typical task flow. Research notes from the `researcher` go in `docs/research/`. That policy allows all shell commands and edits within the repository. It asks before push, merge, rebase, and pull. It denies force pushes, destructive deletes outside the repository tree, privilege escalation, disk tools, and reading ignored private material. Personal overrides go in the ignored `.claude/settings.local.json`.
- Agents that read `AGENTS.md` natively need no extra files.

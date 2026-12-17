"""
Create or refresh the project virtual environment and install SketchLoop with its development tools.
"""

import os
import subprocess
import sys
import venv

from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_NAME = "sketchloop-ai"
VENV_FOLDER = f"{ENV_NAME}-venv"
VENV = ROOT / VENV_FOLDER


def run(label: str, *command: str | Path) -> None:
    """
    Print the step's label, then run the command in the repository and stop on failure.
    """
    print(label, flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def update_environment_prompt(environment: Path) -> None:
    """
    Set the environment's shell prompt to the project name in its activation scripts and pyvenv.cfg.

    Args:
        environment (Path): Virtual environment folder.

    Returns:
        None: No return value.
    """
    builder = venv.EnvBuilder(prompt=ENV_NAME)
    context = builder.ensure_directories(str(environment))
    builder.setup_scripts(context)
    config = environment / "pyvenv.cfg"
    lines = [line for line in config.read_text().splitlines() if not line.startswith("prompt =")]
    config.write_text("\n".join([*lines, f"prompt = {ENV_NAME!r}"]) + "\n")


def main() -> int:
    """
    Create or reuse the project environment, check its interpreter, and install SketchLoop with its development tools.

    Returns:
        int: Exit code, 0 on success and 1 on failure.
    """
    if sys.version_info < (3, 11):
        print("Python 3.11 or newer is required.", file=sys.stderr)
        return 1

    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        if VENV.is_symlink():
            raise RuntimeError(f"{VENV_FOLDER} is a symlink; use a local project environment.")

        if VENV.exists():
            if not (VENV / "pyvenv.cfg").is_file() or not python.is_file():
                raise RuntimeError(f"Existing {VENV_FOLDER} is invalid or incomplete. Move it aside and rerun the installer.")

            print(f"Reusing {VENV_FOLDER}.", flush=True)
        else:
            run(f"Creating {VENV_FOLDER}...", sys.executable, "-m", "venv", "--prompt", ENV_NAME, VENV)

        interpreter_check = (
            "import sys; from pathlib import Path; "
            "valid = sys.version_info >= (3, 11) and sys.prefix != sys.base_prefix "
            "and Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve(); "
            f"sys.exit(0 if valid else 'Invalid {VENV_FOLDER}: move it aside and rerun the installer.')"
        )
        run("Checking the environment interpreter...", python, "-c", interpreter_check, VENV)
        update_environment_prompt(VENV)
        run("Installing dependencies...", python, "-m", "pip", "--disable-pip-version-check", "install", "-e", ".[dev]")
        run("Checking dependency compatibility...", python, "-m", "pip", "check")
        run("Running the readiness test...", python, "-m", "pytest", "-q", "tests/test_environment.py")

        # A downloaded copy without Git history has nothing to commit or push.
        if (ROOT / ".git").exists():
            run("Turning on the checks before every commit and push...", "git", "config", "core.hooksPath", ".githooks")

    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print("Installation did not complete: " + str(exc), file=sys.stderr)
        print("Resolve the error above and rerun. Python must include venv/pip; "
              "dependency installation needs package-index access or cached packages.", file=sys.stderr)
        return 1

    activation = f"{VENV_FOLDER}\\Scripts\\Activate.ps1" if os.name == "nt" else f". {VENV_FOLDER}/bin/activate"
    print(f"\nEnvironment ready: {ENV_NAME} (stored in {VENV_FOLDER}).")
    print("Activate it in your current terminal with the command below.")
    print("The installer cannot change the environment of the shell that launched it.")
    if os.environ.get("CONDA_DEFAULT_ENV"):
        print("  conda deactivate  # Leave the active Conda environment first")

    print("From the repository root:")
    print("  " + activation)
    print("  python scripts/check.py  # Quick repository checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

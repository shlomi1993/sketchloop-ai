"""
Run the offline repository checks: the publication guard, syntax, TOML, Markdown links, Ruff, and pytest.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tomllib

from pathlib import PurePosixPath
from urllib.parse import SplitResult, unquote, urlsplit

from privacy_check import main as privacy_main, public_paths
from repository_paths import REPOSITORY_ROOT


# Each test process takes about 4 s to import the tests, and more processes slow the tests that wait on threads.
MAX_TEST_WORKERS = 6

# Files whose tests live in a file of another name.
TEST_FILES_BY_NAME = {
    "install.py": "tests/test_installer.py",
    "scripts/identity_check.py": "tests/test_git_hooks.py",
}


def find_test_file(name: str) -> str | None:
    """
    Name the test file that covers a repository file, by the layout tests/ mirrors.

    Args:
        name (str): Repository-relative path of a changed file.

    Returns:
        str | None: Repository-relative path of an existing test file, or None when no test file covers it.
    """
    # Tests cover themselves, the page's static files and modules without their own file have page tests, a few files have
    # tests of another name, and other files have the mirrored test file.
    path = PurePosixPath(name)
    page_tests = PurePosixPath("tests", "page", "test_ui.py")
    if name in TEST_FILES_BY_NAME:
        candidate = PurePosixPath(TEST_FILES_BY_NAME[name])
    elif path.parts[0] == "tests":
        candidate = path if path.name.startswith("test_") and path.suffix == ".py" else None
    elif path.parts[:4] == ("src", "sketchloop", "page", "static"):
        candidate = PurePosixPath("tests", "page", "test_settings.py") if path.stem == "settings" else page_tests
    elif path.parts[:2] == ("src", "sketchloop") and path.suffix == ".py":
        candidate = PurePosixPath("tests", *path.parts[2:-1], f"test_{path.stem}.py")

        # Page modules without their own test file, such as status.py and tabs.py, are tested through the page tests.
        if path.parts[2] == "page" and not (REPOSITORY_ROOT / candidate).is_file():
            candidate = page_tests
    elif path.parts[0] == "scripts" and path.suffix == ".py":
        candidate = PurePosixPath("tests", "scripts", f"test_{path.stem}.py")
    elif path.parts[0] == ".githooks":
        candidate = PurePosixPath("tests", "test_git_hooks.py")
    else:
        candidate = None

    return str(candidate) if candidate is not None and (REPOSITORY_ROOT / candidate).is_file() else None


def find_staged_test_files() -> list[str]:
    """
    Name the test files that cover the files staged for the next commit.
    """
    staged = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], cwd=REPOSITORY_ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    return sorted({test_file for name in staged if (test_file := find_test_file(name)) is not None})


def make_test_environment() -> dict[str, str]:
    """
    Copy the environment without the Git variables a hook gets, which would give the tests' repositories its index or author.
    """
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def main() -> int:
    """
    Run the privacy guard, file checks, Ruff lint, and pytest in order, stopping at the first failure.

    Returns:
        int: Process exit code, 0 when every check passes.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--all", action="store_true", help="run every offline test, as CI and the pre-push hook do, not only the sanity tests")  # noqa: E501
    tests.add_argument("--staged", action="store_true", help="run only the test files of the staged changes instead of the sanity tests, as the pre-commit hook does")  # noqa: E501
    arguments = parser.parse_args()

    # Read the staged changes while Git's variables still name the index of the commit being made.
    staged_test_files = find_staged_test_files() if arguments.staged else []

    # Stop before any other check if publishable content leaks private data.
    if privacy_main():
        return 1

    # Collect every file problem first so one run reports all of them.
    failures = []
    for name in public_paths():
        path = REPOSITORY_ROOT / name

        # Skip directories, deleted entries, and symlinks, which the privacy guard already reviews.
        if not path.is_file() or path.is_symlink():
            continue

        # Catch syntax errors cheaply, even in files pytest never imports.
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=name)
            except SyntaxError as exc:
                failures.append(f"Python syntax: {name}:{exc.lineno}")

        # Verify that relative Markdown links resolve inside the repository.
        elif path.suffix == ".md":
            text = path.read_text(encoding="utf-8")
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                target: str
                parsed: SplitResult = urlsplit(target)

                # External URLs and in-page anchors are not checked offline.
                if parsed.scheme or target.startswith("#"):
                    continue

                # Reject targets that are missing or escape the repository root.
                destination = (path.parent / unquote(parsed.path)).resolve()
                if not destination.is_relative_to(REPOSITORY_ROOT) or not destination.exists():
                    failures.append(f"Broken/nonportable Markdown target in {name}: {target}")

    # Parse pyproject.toml so a malformed config fails here rather than inside pip or pytest.
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as stream:
        tomllib.load(stream)

    # Report all file problems together before running the slower tools.
    if failures:
        print("\n".join(failures))
        return 1

    # Flush so this line appears before the subprocess output.
    print("Python syntax, TOML, and local Markdown targets passed.", flush=True)
    if subprocess.run([sys.executable, "-m", "ruff", "check", "."], cwd=REPOSITORY_ROOT).returncode:
        return 1

    # A commit runs only the test files of its staged changes, since the pre-push hook and CI run every test.
    if arguments.staged and not arguments.all and not staged_test_files:
        print("No test files cover the staged changes, so no tests ran. The pre-push hook and CI run every test.")
        return 0

    # Run the tests last in parallel and pass their exit code through: every test, the staged files' tests, or the sanity tests.
    test_selection = [] if arguments.all else staged_test_files if arguments.staged else ["--quick", ""]
    command = [sys.executable, "-m", "pytest", "-n", str(min(MAX_TEST_WORKERS, os.cpu_count() or 1)), *test_selection]
    result = subprocess.run(command, cwd=REPOSITORY_ROOT, env=make_test_environment())
    if arguments.staged and not arguments.all:
        print(f"Ran {len(staged_test_files)} test files of staged changes. The pre-push hook and CI run every test.")
    elif not arguments.all:
        print("Ran the sanity tests. The pre-push hook and CI run every test.")

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

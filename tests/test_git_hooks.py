"""
Tests of the Git hooks that check before every commit and every push.
"""

import os
import pytest
import shutil
import subprocess
import sys

from pathlib import Path

from repository_paths import REPOSITORY_ROOT


pytestmark = pytest.mark.skipif(os.name == "nt" or shutil.which("git") is None, reason="Needs Git and a POSIX shell")


def run_git(folder: Path, *arguments: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """
    Run Git in a folder as a test author, with extra environment variables.
    """
    command = ["git", "-c", "user.name=Test", "-c", "user.email=", *arguments]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, env=os.environ | variables)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """
    Make a repository with one commit, the real hooks and guard, and an interpreter that fails for what FAILING names.
    """
    folder = tmp_path / "work"
    python = folder / "sketchloop-ai-venv/bin/python"
    python.parent.mkdir(parents=True)

    # Only the guard really runs. Ruff and the check script pass, unless the check script sees Git's own variables.
    python.write_text(f"""#!/bin/sh
case "$*" in
    *"${{FAILING:-nothing}}"*) exit 1 ;;
    scripts/privacy_check.py) exec "{sys.executable}" "$@" ;;
    scripts/check.py) [ -z "$GIT_DIR" ] ;;
esac
""")
    python.chmod(0o755)
    (folder / "scripts").mkdir()
    for name in ("pyproject.toml", "scripts/privacy_check.py", "scripts/repository_paths.py"):
        shutil.copy(REPOSITORY_ROOT / name, folder / name)

    # Ignore the interpreter, whose path names the user's home folder, then commit before the hooks are on.
    (folder / ".gitignore").write_text("sketchloop-ai-venv/\n__pycache__/\n")
    (folder / "notes.txt").write_text("A note.\n")
    for arguments in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "Start"],
                      ["config", "core.hooksPath", str(REPOSITORY_ROOT / ".githooks")]):
        result = run_git(folder, *arguments)
        assert result.returncode == 0, f"Git could not {arguments[0]}: {result.stderr}"
    return folder


@pytest.mark.parametrize(("failing", "note"), [
    ("", "Another note."),
    ("scripts/privacy_check.py", "Another note."),
    ("ruff check", "Another note."),
    ("", "Write to someone" + "@example.com."),
])
def test_commit_needs_the_privacy_guard_and_ruff(repository: Path, failing: str, note: str) -> None:
    """
    A commit of all changes is made only when Ruff passes and the guard finds nothing private in them.
    """
    (repository / "notes.txt").write_text(note)
    commit = run_git(repository, "commit", "-a", "-m", "Next", FAILING=failing)
    count = run_git(repository, "rev-list", "--count", "HEAD").stdout.strip()
    is_refused = bool(failing) or "@" in note
    assert count == ("1" if is_refused else "2"), f"There are {count} commits: {commit.stderr}"
    assert ("Commit refused" in commit.stderr) == is_refused, f"Got {commit.stderr!r}"

    # The guard saw the private detail in the index of this commit, not only in the folder.
    if "@" in note:
        assert "index notes.txt: email address" in commit.stdout + commit.stderr, f"Got {commit.stdout}{commit.stderr}"


@pytest.mark.parametrize("failing", ["", "scripts/check.py"])
def test_push_needs_the_check(repository: Path, tmp_path: Path, failing: str) -> None:
    """
    A push reaches the remote only when the check passes, and the check does not see Git's own variables.
    """
    remote = tmp_path / "remote.git"
    run_git(tmp_path, "init", "-q", "--bare", str(remote))

    # Name the repository through GIT_DIR, as Git does for some hooks.
    variables = {"FAILING": failing, "GIT_DIR": str(repository / ".git"), "GIT_WORK_TREE": str(repository)}
    push = run_git(repository, "push", "-q", str(remote), "HEAD:refs/heads/main", **variables)
    pushed = run_git(remote, "branch").stdout
    assert bool(pushed) != bool(failing), f"With {failing!r} failing the remote has {pushed!r}: {push.stderr}"
    assert ("Push refused" in push.stderr) == bool(failing), f"Got {push.stderr!r}"

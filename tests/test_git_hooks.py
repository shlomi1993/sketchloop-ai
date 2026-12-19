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


NOREPLY_EMAIL = "1+test" + "@users.noreply.github.com"
PERSONAL_EMAIL = "test" + "@example.com"


def run_git(folder: Path, *arguments: str, email: str = NOREPLY_EMAIL, **variables: str) -> subprocess.CompletedProcess[str]:
    """
    Run Git in a folder as a test author with the given email, with extra environment variables.
    """
    command = ["git", "-c", "user.name=Test", "-c", f"user.email={email}", *arguments]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, env=os.environ | variables)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """
    Make a repository with one commit, the real hooks and guard, and an interpreter that fails for what FAILING names.
    """
    folder = tmp_path / "work"
    python = folder / "sketchloop-ai-venv/bin/python"
    python.parent.mkdir(parents=True)

    # Only the identity check and the guard really run, the guard in place of the quick check, which runs it first. The full
    # check passes unless it sees Git's own variables.
    python.write_text(f"""#!/bin/sh
case "$*" in
    *"${{FAILING:-nothing}}"*) exit 1 ;;
    scripts/identity_check.py*) exec "{sys.executable}" "$@" ;;
    "scripts/check.py --staged") exec "{sys.executable}" scripts/privacy_check.py ;;
    "scripts/check.py --all") [ -z "$GIT_DIR" ] ;;
esac
""")
    python.chmod(0o755)
    (folder / "scripts").mkdir()
    for name in ("pyproject.toml", "scripts/identity_check.py", "scripts/privacy_check.py", "scripts/repository_paths.py"):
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
    ("scripts/check.py --staged", "Another note."),
    ("", "Write to someone" + "@example.com."),
])
def test_commit_needs_the_quick_check(repository: Path, failing: str, note: str) -> None:
    """
    A commit of all changes is made only when the quick check passes and the guard finds nothing private in them.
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


@pytest.mark.parametrize("failing", ["", "scripts/check.py --all"])
def test_push_needs_the_full_check(repository: Path, tmp_path: Path, failing: str) -> None:
    """
    A push reaches the remote only when the full check passes, and the check does not see Git's own variables.
    """
    remote = tmp_path / "remote.git"
    run_git(tmp_path, "init", "-q", "--bare", str(remote))

    # Name the repository through GIT_DIR, as Git does for some hooks.
    variables = {"FAILING": failing, "GIT_DIR": str(repository / ".git"), "GIT_WORK_TREE": str(repository)}
    push = run_git(repository, "push", "-q", str(remote), "HEAD:refs/heads/main", **variables)
    pushed = run_git(remote, "branch").stdout
    assert bool(pushed) != bool(failing), f"With {failing!r} failing the remote has {pushed!r}: {push.stderr}"
    assert ("Push refused" in push.stderr) == bool(failing), f"Got {push.stderr!r}"


def test_commit_needs_a_noreply_email(repository: Path) -> None:
    """
    A commit whose author email is not a GitHub noreply address is refused.
    """
    (repository / "notes.txt").write_text("Another note.")
    commit = run_git(repository, "commit", "-a", "-m", "Next", email=PERSONAL_EMAIL)
    count = run_git(repository, "rev-list", "--count", "HEAD").stdout.strip()
    assert count == "1", f"A commit with a personal email was made: {commit.stderr}"
    assert "author email is not a GitHub noreply address" in commit.stderr, f"Got {commit.stderr!r}"


def test_push_needs_noreply_emails_on_every_new_commit(repository: Path, tmp_path: Path) -> None:
    """
    A push is refused when a commit the remote lacks names a personal email, and passes once the remote has it.
    """
    remote = tmp_path / "remote.git"
    run_git(tmp_path, "init", "-q", "--bare", str(remote))
    push = run_git(repository, "push", "-q", str(remote), "HEAD:refs/heads/main")
    assert push.returncode == 0, f"The first push failed: {push.stderr}"

    # A commit authored with a personal email, made without the hooks, cannot be pushed.
    (repository / "notes.txt").write_text("Another note.")
    run_git(repository, "-c", "core.hooksPath=/dev/null", "commit", "-a", "-q", "-m", "Next", email=PERSONAL_EMAIL)
    push = run_git(repository, "push", "-q", str(remote), "HEAD:refs/heads/main")
    assert "Push refused" in push.stderr, f"A commit with a personal email was pushed: {push.stderr!r}"
    assert "noreply" in push.stderr, f"The refusal does not name the cause: {push.stderr!r}"

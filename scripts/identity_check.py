"""
Refuse a commit or a push whose author or committer email is not a GitHub noreply address.
"""

from __future__ import annotations

import re
import subprocess
import sys


# GitHub's private per-account address, and the address GitHub itself commits with on the website.
NOREPLY_EMAIL = re.compile(r"[^@\s]+@users\.noreply\.github\.com|noreply@github\.com")
NO_COMMIT = "0" * 40


def run_git(*arguments: str) -> str:
    """
    Run Git in the current folder and return its standard output.
    """
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout


def is_noreply(email: str) -> bool:
    """
    Tell whether an email is a GitHub noreply address.
    """
    return NOREPLY_EMAIL.fullmatch(email) is not None


def find_next_commit_problems() -> list[str]:
    """
    Check the author and committer identities Git will give the next commit.

    Returns:
        list[str]: One line for each identity whose email is not a noreply address.
    """
    problems = []
    for role in ("AUTHOR", "COMMITTER"):
        email = run_git("var", f"GIT_{role}_IDENT").rsplit(">", 1)[0].rpartition("<")[2]
        if not is_noreply(email):
            problems.append(f"the next commit's {role.lower()} email is not a GitHub noreply address")
    return problems


def find_pushed_commit_problems(push_lines: list[str]) -> list[str]:
    """
    Check the author and committer of every commit a push sends that the remote does not have yet.

    Args:
        push_lines (list[str]): Lines Git gives the pre-push hook, each a local ref, its commit, a remote ref, and its commit.

    Returns:
        list[str]: One line for each commit whose author or committer email is not a noreply address.
    """
    problems = []
    for line in push_lines:
        fields = line.split()
        if len(fields) != 4 or fields[1] == NO_COMMIT:
            continue

        # A new remote branch is compared with every branch the remote is known to have, an existing one with its tip.
        local_commit, remote_commit = fields[1], fields[3]
        excluded = ["--not", "--remotes"] if remote_commit == NO_COMMIT else [f"^{remote_commit}"]
        for record in run_git("log", "--format=%h %ae %ce", local_commit, *excluded).splitlines():
            commit, author_email, committer_email = record.split(" ")
            if not (is_noreply(author_email) and is_noreply(committer_email)):
                problems.append(f"commit {commit} has an author or committer email that is not a GitHub noreply address")
    return problems


def main() -> int:
    """
    Check the next commit's identity, or with --pushed the pushed commits that Git lists on standard input.

    Returns:
        int: 1 when an email is not a noreply address, otherwise 0.
    """
    is_push = "--pushed" in sys.argv[1:]
    problems = find_pushed_commit_problems(sys.stdin.read().splitlines()) if is_push else find_next_commit_problems()
    for problem in problems:
        print(f"Identity check failed: {problem}.", file=sys.stderr)
    if problems:
        print("Set user.email to your GitHub noreply address, then redo the named commits with it.", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

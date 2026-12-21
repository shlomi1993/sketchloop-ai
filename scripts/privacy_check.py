"""
Refuse private, ignored, or secret-bearing files in the publishable worktree and index.
"""

from __future__ import annotations

import codecs
import re
import subprocess

from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from repository_paths import REPOSITORY_ROOT


NUL = b"\0"

# Label each pattern by what it suggests, so findings can be reported without echoing the match.
PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    "personal home path": re.compile(r"(?:/(?:Users|home)/|[A-Za-z]:\\Users\\)[^\s/\\]+"),
    "possible nine-digit personal identifier": re.compile(r"(?<!\d)\d{9}(?!\d)"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "possible API credential": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,})\b"),
}


def git(*args: str, root: Path = REPOSITORY_ROOT, stdin: bytes | None = None,
        allowed_exit_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[bytes]:
    """
    Run Git in the repository and validate its exit code.

    Args:
        args (str): Git subcommand and arguments.
        root (Path, optional): Repository directory. Defaults to REPOSITORY_ROOT.
        stdin (bytes | None, optional): Bytes passed to standard input. Defaults to None.
        allowed_exit_codes (tuple[int, ...], optional): Accepted exit codes. Defaults to (0,).

    Returns:
        subprocess.CompletedProcess[bytes]: Exit code and captured stdout and stderr as bytes.
    """
    result = subprocess.run(["git", *args], cwd=root, input=stdin, capture_output=True)
    if result.returncode not in allowed_exit_codes:
        result.check_returncode()

    return result


def public_paths(root: Path = REPOSITORY_ROOT) -> list[str]:
    """
    Include tracked and unignored untracked files; never traverse ignored data.
    """
    raw = git("ls-files", "--cached", "--others", "--exclude-standard", "-z", root=root).stdout
    return sorted(set(encoded_path.decode("utf-8") for encoded_path in raw.split(NUL) if encoded_path))


def find_ignored_paths(relative_paths: list[str], root: Path, *, worktree: Path | None = None) -> set[str]:
    """
    Find paths excluded by Git ignore rules, including tracked files.

    Args:
        relative_paths (list[str]): Repository-relative paths to check.
        root (Path): Repository directory.
        worktree (Path | None, optional): Alternate directory containing ignore files. Defaults to None.

    Returns:
        set[str]: Paths matching the effective ignore rules.
    """
    if not relative_paths:
        return set()

    # Ask Git once for all paths, preserving spaces and newlines in file paths.
    stdin = NUL.join(relative_path.encode("utf-8") for relative_path in relative_paths) + NUL
    options = [] if worktree is None else ["--work-tree", str(worktree)]
    result = git(*options, "check-ignore", "--no-index", "--stdin", "-z", root=root, stdin=stdin, allowed_exit_codes=(0, 1))
    return {encoded_path.decode("utf-8") for encoded_path in result.stdout.split(NUL) if encoded_path}


def find_staged_ignored_paths(relative_paths: list[str], root: Path) -> set[str]:
    """
    Check paths against staged ignore files in a temporary directory without changing the checkout or index.

    Args:
        relative_paths (list[str]): Repository-relative paths to check.
        root (Path): Repository directory.

    Returns:
        set[str]: Paths excluded by staged ignore rules and local or global exclusions.
    """
    # Reconstruct only normal staged ignore files, leaving the real worktree and index untouched.
    entries = git("ls-files", "--stage", "-z", "--", ".gitignore", ":(glob)**/.gitignore", root=root).stdout
    with TemporaryDirectory(prefix="sketchloop-ignore-") as directory:
        worktree = Path(directory)
        for entry in filter(None, entries.split(NUL)):
            metadata, encoded_path = entry.split(b"\t", 1)
            mode, object_id, stage = metadata.decode("ascii").split()
            if stage != "0" or mode not in {"100644", "100755"}:  # Regular files, non-executable or executable.
                continue

            # Materialize nested rules so Git applies their original scope and exceptions.
            path = worktree / encoded_path.decode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            blob = git("cat-file", "blob", object_id, root=root).stdout
            path.write_bytes(blob)

        return find_ignored_paths(relative_paths, root, worktree=worktree)


def read_blobs(object_ids: list[str], root: Path) -> dict[str, bytes]:
    """
    Read index blobs with one Git process, since starting one per file takes most of the guard's time.

    Args:
        object_ids (list[str]): Blob ids to read.
        root (Path): Repository directory.

    Returns:
        dict[str, bytes]: Contents by blob id.
    """
    output = git("cat-file", "--batch", root=root, stdin="".join(f"{object_id}\n" for object_id in object_ids).encode()).stdout
    blobs, position = {}, 0
    for object_id in object_ids:
        # Each reply is "id blob size", a newline, the contents, and a newline. Stop on anything else, such as a missing blob.
        header_end = output.index(b"\n", position)
        header = output[position:header_end].decode("ascii").split()
        if header[:2] != [object_id, "blob"]:
            raise RuntimeError(f"Git could not read staged blob {object_id}. Run git fsck and check the index.")

        content_start = header_end + 1
        position = content_start + int(header[2])
        blobs[object_id] = output[content_start:position]
        position += 1
    return blobs


def is_public_article(relative_path: str) -> bool:
    """
    Return True if the path points to a PDF directly under `docs/articles/`, where openly licensed articles are stored.
    """
    path = PurePosixPath(relative_path)
    return path.parent == PurePosixPath("docs/articles") and path.suffix.lower() == ".pdf"


def path_findings(relative_path: str) -> list[str]:
    """
    Flag environment-file paths independently of Git ignore rules.

    Args:
        relative_path (str): Repository-relative POSIX path.

    Returns:
        list[str]: Finding labels, or an empty list for an allowed path.
    """
    # Openly licensed article PDFs are the one allowed exception to the PDF rule.
    if is_public_article(relative_path):
        return []

    # Keep case-insensitive environment-file protection even without ignore rules.
    path = PurePosixPath(relative_path.lower())
    return ["private artifact path"] if path.name.startswith(".env") and path.name != ".env.example" else []


def content_findings(data: bytes) -> list[str]:
    """
    Detect PDF signatures and sensitive patterns in UTF-8 or BOM-marked UTF-16 text.
    Skip other content that cannot be decoded.

    Args:
        data (bytes): File or index blob contents.

    Returns:
        list[str]: Finding labels without the matched content.
    """
    # Detect PDFs by magic bytes so a renamed source document is still caught.
    if b"%PDF-" in data[:1024]:
        return ["PDF content (including renamed source documents)"]

    # Detect byte-order marks before decoding Windows UTF-16 text.
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8"
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        return []  # Binary additions require manual review; this is not a DLP system.
    return [label for label, pattern in PATTERNS.items() if pattern.search(text)]


def check(root: Path = REPOSITORY_ROOT) -> list[str]:
    """
    Collect publication findings from repository paths, working files, and staged blobs.

    Args:
        root (Path, optional): Repository directory. Defaults to REPOSITORY_ROOT.

    Returns:
        list[str]: Findings naming the worktree or index path and issue without quoting matched content.
    """
    # Use Git's ignore rules instead of maintaining duplicate directory and suffix lists.
    relative_paths = public_paths(root)
    ignored = find_ignored_paths(relative_paths, root)
    staged_ignored = find_staged_ignored_paths(relative_paths, root)

    # Scan worktree files that a commit could publish, keeping bytes and findings to avoid rescanning unchanged index blobs.
    findings = []
    worktree_cache: dict[str, tuple[bytes, list[str]]] = {}
    for relative_path in relative_paths:
        path = root / relative_path
        issues = path_findings(relative_path)
        if relative_path in ignored:
            issues.append("ignored artifact path")

        # Never follow a symlink, since its target may lie outside the repository.
        if path.is_symlink():
            issues.append("symlink requires explicit publication review")
        elif path.is_file() and not is_public_article(relative_path):
            data = path.read_bytes()
            file_findings = content_findings(data)
            worktree_cache[relative_path] = (data, file_findings)
            issues += file_findings
        findings.extend(f"worktree {relative_path}: {issue}" for issue in issues)

    # Scan index blobs too: a cleaned worktree must not hide an older staged secret.
    entries = []
    for entry in filter(None, git("ls-files", "--stage", "-z", root=root).stdout.split(NUL)):
        # Each entry is "mode object stage<TAB>path".
        metadata, encoded_path = entry.split(b"\t", 1)
        entries.append((*metadata.decode("ascii").split(), encoded_path.decode("utf-8")))

    # Symlink and submodule entries have no file content to scan, and article PDFs are allowed.
    scanned = [object_id for mode, object_id, _, relative_path in entries
               if mode not in {"120000", "160000"} and not is_public_article(relative_path)]
    blobs = read_blobs(scanned, root)
    for mode, object_id, stage, relative_path in entries:
        issues = path_findings(relative_path)
        if relative_path in ignored or relative_path in staged_ignored:
            issues.append("ignored artifact path")

        if stage != "0":
            issues.append("unresolved merge entry")

        # Symlinks and submodules need a human look, since nothing scans them.
        if mode in {"120000", "160000"}:
            issues.append("symlink/submodule requires explicit publication review")
        elif not is_public_article(relative_path):
            blob = blobs[object_id]
            cached = worktree_cache.get(relative_path)
            issues += cached[1] if cached is not None and cached[0] == blob else content_findings(blob)
        findings.extend(f"index {relative_path}: {issue}" for issue in issues)
    return findings


def main() -> int:
    """
    Run the publication guard and print its findings or a success message.

    Returns:
        int: 1 when findings exist, otherwise 0.
    """
    findings = check()
    if findings:
        print("Publication guard failed (matched content is withheld):")
        for finding in findings:
            print(f"- {finding}")
        return 1
    print("Publication guard passed for publishable worktree files and index blobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Tests of the repository check script's choice of test files for staged changes.
"""

import pytest

from check import find_test_file


@pytest.mark.sanity
@pytest.mark.parametrize(("changed", "expected"), [
    ("src/sketchloop/drawing.py", "tests/test_drawing.py"),
    ("src/sketchloop/cli/study.py", "tests/cli/test_study.py"),
    ("src/sketchloop/static/ui.js", "tests/test_ui.py"),
    ("src/sketchloop/static/settings.js", "tests/test_settings_page.py"),
    ("scripts/privacy_check.py", "tests/scripts/test_privacy_check.py"),
    (".githooks/pre-push", "tests/test_git_hooks.py"),
    ("tests/test_follow.py", "tests/test_follow.py"),
    ("tests/conftest.py", None),
    ("docs/STATUS.md", None),
    ("src/sketchloop/__init__.py", None),
])
def test_staged_files_map_to_the_test_files_that_cover_them(changed: str, expected: str | None) -> None:
    """
    Each changed file runs its mirrored test file, page files run the page tests, and files without tests run none.
    """
    assert find_test_file(changed) == expected, f"Expected {expected} for {changed}, got {find_test_file(changed)}"

"""
Tests of the repository check script's choice of test files for staged changes.
"""

import pytest

from check import find_test_file


@pytest.mark.sanity
@pytest.mark.parametrize(("changed", "expected"), [
    ("src/sketchloop/drawing.py", "tests/test_drawing.py"),
    ("src/sketchloop/cli/study.py", "tests/cli/test_study.py"),
    ("src/sketchloop/app/controller.py", "tests/app/test_controller.py"),
    ("src/sketchloop/candidates/base.py", "tests/candidates/test_base.py"),
    ("src/sketchloop/candidates/pool.py", "tests/candidates/test_pool.py"),
    ("src/sketchloop/candidates/generators/fake.py", "tests/candidates/generators/test_fake.py"),
    ("src/sketchloop/settings/config.py", "tests/settings/test_config.py"),
    ("src/sketchloop/page/ui.py", "tests/page/test_ui.py"),
    ("src/sketchloop/page/settings.py", "tests/page/test_settings.py"),
    ("src/sketchloop/page/static/ui.js", "tests/page/test_ui.py"),
    ("src/sketchloop/page/static/settings.js", "tests/page/test_settings.py"),
    ("src/sketchloop/page/status.py", "tests/page/test_ui.py"),
    ("install.py", "tests/test_installer.py"),
    ("scripts/identity_check.py", "tests/test_git_hooks.py"),
    ("scripts/privacy_check.py", "tests/scripts/test_privacy_check.py"),
    (".githooks/pre-push", "tests/test_git_hooks.py"),
    ("tests/test_follow.py", "tests/test_follow.py"),
    ("tests/conftest.py", None),
    ("docs/STATUS.md", None),
    ("src/sketchloop/__init__.py", None),
])
def test_staged_files_map_to_the_test_files_that_cover_them(changed: str, expected: str | None) -> None:
    """
    Each changed file runs its mirrored test file, page files run the page tests, a few files run tests of another
    name, and files without tests run none.
    """
    assert find_test_file(changed) == expected, f"Expected {expected} for {changed}, got {find_test_file(changed)}"

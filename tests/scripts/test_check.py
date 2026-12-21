"""
Tests of the repository check script's choice of test files for staged changes.
"""

import pytest

from check import build_pytest_command, find_test_file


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
    ("src/sketchloop/page/tabs.py", "tests/page/test_ui.py"),
    ("src/sketchloop/page/settings.py", "tests/page/test_settings.py"),
    ("src/sketchloop/page/static/ui.js", "tests/page/test_ui.py"),
    ("src/sketchloop/page/static/settings.js", "tests/page/test_settings.py"),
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


@pytest.mark.sanity
def test_check_tiers_keep_staged_fast_and_all_complete() -> None:
    """
    Staged commits run core smoke tests plus touched non-slow tests without xdist overhead, while --all runs every offline test.
    """
    staged_cmd, _ = build_pytest_command(mode="staged", staged_test_files=["tests/test_outlines.py"])
    all_cmd, _ = build_pytest_command(mode="all", staged_test_files=[])
    sanity_cmd, _ = build_pytest_command(mode="sanity", staged_test_files=[])
    assert "-n" not in staged_cmd and "not model and not slow" in staged_cmd, f"Small commit must skip xdist, got {staged_cmd}"
    assert "tests/test_outlines.py" in staged_cmd, f"Staged file must be included, got {staged_cmd}"
    assert "-n" in all_cmd and "--quick" not in all_cmd and "-m" not in all_cmd[3:], f"--all must run every test: {all_cmd}"
    assert "--quick" in sanity_cmd, f"Default check must run sanity tests, got {sanity_cmd}"

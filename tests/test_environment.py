"""
Test that an editable install imports the package from this checkout's src folder.
"""

import pytest

from importlib.metadata import version
from pathlib import Path

import sketchloop

from repository_paths import REPOSITORY_ROOT


@pytest.mark.sanity
def test_editable_package_import() -> None:
    """
    An editable install must resolve the package to this checkout's src/ folder, not a stale copy.
    """
    # The package imports from this checkout's src folder and has installed metadata.
    assert Path(sketchloop.__file__).resolve() == REPOSITORY_ROOT / "src/sketchloop/__init__.py", "Package must import from src/"
    assert version("sketchloop-ai"), "Package metadata must be installed"

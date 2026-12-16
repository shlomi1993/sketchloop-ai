"""
Paths of the repository's files and folders for scripts and tests, found from the folder that holds pyproject.toml.
"""

from pathlib import Path
from typing import Final


def find_repository_root(start: Path) -> Path:
    """
    Return the nearest folder at or above start that holds pyproject.toml, so moving a file never changes the root.
    """
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file():
            return folder

    raise FileNotFoundError(f"No pyproject.toml at or above {start}. Run from a SketchLoop checkout.")


REPOSITORY_ROOT: Final = find_repository_root(Path(__file__).resolve().parent)
EXAMPLE_SKETCH: Final = REPOSITORY_ROOT / "sketch-examples" / "sketch-photo.jpg"  # Sample image of a paper sketch
MODELS_DIR: Final = REPOSITORY_ROOT / "models"  # Downloaded weights, the default [models] dir when run from the root
INSTALLER: Final = REPOSITORY_ROOT / "install.py"
GITIGNORE: Final = REPOSITORY_ROOT / ".gitignore"
LOCAL_ARTICLES_DIR: Final = REPOSITORY_ROOT / "docs" / "articles" / "local"

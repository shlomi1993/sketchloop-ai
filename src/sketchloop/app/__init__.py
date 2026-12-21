"""
The framework-free application controller and its drawing helpers.
"""

from sketchloop.app.controller import (AppController, CAPTURE_DUE_SHARE, DEFAULT_CANVAS_SIZE,
                                       DEFAULT_SAVE_INTERVAL_SECONDS, FAKE_CANDIDATES_WARNING, NO_DRAWING_MESSAGE,
                                       NO_FILES_MESSAGE, NO_INITIAL_PROMPT_MESSAGE, STALE_DRAWING_MESSAGE)


__all__ = [
    "AppController",
    "CAPTURE_DUE_SHARE",
    "DEFAULT_CANVAS_SIZE",
    "DEFAULT_SAVE_INTERVAL_SECONDS",
    "FAKE_CANDIDATES_WARNING",
    "NO_DRAWING_MESSAGE",
    "NO_FILES_MESSAGE",
    "NO_INITIAL_PROMPT_MESSAGE",
    "STALE_DRAWING_MESSAGE",
]

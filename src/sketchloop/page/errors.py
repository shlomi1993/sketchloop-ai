"""
Shows a typed or file failure in a page action as the page's error or warning.
"""

import gradio as gr

from collections.abc import Generator
from contextlib import contextmanager

from sketchloop.domain import SketchLoopError


@contextmanager
def report_on_page(*, as_warning: bool = False) -> Generator[None, None, None]:
    """
    Show a typed or file failure in the block as the page's one-line error, or as a warning that lets the action finish.

    Args:
        as_warning (bool, optional): Show a warning and go on instead of stopping with an error. Defaults to False.

    Returns:
        Generator[None, None, None]: Control for the block whose failures the page shows.
    """
    try:
        yield
    except (SketchLoopError, OSError) as error:
        if not as_warning:
            raise gr.Error(str(error)) from error

        gr.Warning(str(error))

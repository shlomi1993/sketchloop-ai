"""
Shared pytest fixtures for the command-line tests.
"""

import os
import pytest
import sys
import types

from pathlib import Path
from typing import Any

import sketchloop.page
from sketchloop.app import AppController


@pytest.fixture(autouse=True)
def run_from_empty_folder(isolated_cwd: Path) -> None:
    """
    Run every command-line test from its empty tmp_path.
    """


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[tuple[AppController, dict[str, Any]]]:
    """
    Replace sketchloop.page.server with a stub whose launch_app records its arguments and the telemetry settings, without gradio.
    """
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    calls: list[tuple[AppController, dict[str, Any]]] = []

    def record_launch(controller: AppController, **options: Any) -> None:
        """
        Record a launch instead of starting a server.
        """
        telemetry = {name: os.environ.get(name) for name in ("GRADIO_ANALYTICS_ENABLED", "HF_HUB_DISABLE_TELEMETRY")}
        calls.append((controller, options | telemetry))

    stub = types.ModuleType("sketchloop.page.server")
    setattr(stub, "launch_app", record_launch)
    monkeypatch.setitem(sys.modules, "sketchloop.page.server", stub)
    monkeypatch.setattr(sketchloop.page, "server", stub, raising=False)
    return calls

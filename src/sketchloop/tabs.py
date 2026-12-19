"""
Tracks the page's open browser tabs, to warn about extra tabs and stop the server after the last one closes.
"""

import gradio as gr
import threading
import time

from typing import Final


RECONNECT_WAIT_SECONDS: Final = 8.0  # A tab still open from before a restart reloads within this, so no new one opens

# A tab that sent nothing for this many seconds counts as closed, since a hidden tab's timers can slow to once a minute.
OPEN_TAB_SECONDS: Final = 90.0


class TabTracker:
    """
    Each open tab's session and when it last ticked, and when the last connected tab closed.
    """

    def __init__(self) -> None:
        """
        Start with no tab open or closed.
        """
        self._lock = threading.Lock()

        # Each open tab's session and when it last sent a status tick, since extra tabs starve the browser's connections.
        self._open: dict[str, float] = {}
        self._connected: set[str] = set()  # Sessions connected until Gradio reports their disconnect
        self._last_closed_at: float | None = None  # Start of the reload grace period, absent until the last tab closes

    def note(self, request: gr.Request | None) -> None:
        """
        Remember the tab's session as open, so the experimenter hears about extra tabs.
        """
        session = getattr(request, "session_hash", None)
        if session:
            with self._lock:
                self._open[session] = time.monotonic()
                self._connected.add(session)
                self._last_closed_at = None

    def forget(self, request: gr.Request | None = None) -> None:
        """
        Forget a tab that closed or reloaded.
        """
        # Only a known session can begin shutdown, and another connected tab keeps the server alive.
        session = getattr(request, "session_hash", None) or ""
        with self._lock:
            self._open.pop(session, None)
            if session in self._connected:
                self._connected.remove(session)
                if not self._connected:
                    self._last_closed_at = time.monotonic()

    def is_last_closed_long_ago(self) -> bool:
        """
        Tell whether the last connected tab closed at least the reload grace period ago.
        """
        with self._lock:
            return self._last_closed_at is not None and time.monotonic() - self._last_closed_at >= RECONNECT_WAIT_SECONDS

    def has_never_connected(self) -> bool:
        """
        Tell whether no tab is connected and none has closed since the server started.
        """
        with self._lock:
            return not self._connected and self._last_closed_at is None

    def count_open(self) -> int:
        """
        Drop tabs silent for too long, which closed without the page hearing, then count the rest.

        Returns:
            int: Open tabs.
        """
        now = time.monotonic()
        with self._lock:
            for session, seen_at in list(self._open.items()):
                if now - seen_at > OPEN_TAB_SECONDS:
                    self._open.pop(session, None)
            return len(self._open)

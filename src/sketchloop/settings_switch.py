"""
The settings files the drawing page can load, and the choice that makes the server start again.
"""

from collections.abc import Callable
from pathlib import Path

from sketchloop.settings_files import SettingsFolder


class SettingsSwitch:
    """
    Lists the settings files for the drawing page and reads the one the person loads, before the page stops for it.
    """

    def __init__(self, folder: SettingsFolder, page_url: str, current: str | None, read_settings: Callable[[Path], None]) -> None:
        """
        Keep where the files are and how to read one.

        Args:
            folder (SettingsFolder): Folder with the settings files.
            page_url (str): Address of the settings page.
            current (str | None): Name of the file in use, or None for the built-in settings.
            read_settings (Callable[[Path], None]): Reads and keeps a file's settings, refusing any the page cannot use.
        """
        self.page_url = page_url
        self.current = current
        self.is_requested = False  # Whether the page must stop and start again with the file just read
        self._folder = folder
        self._read_settings = read_settings

    def list_names(self) -> list[str]:
        """
        List the files that can be used, the last modified first.
        """
        return [file.name for file in self._folder.list_files() if file.problem is None]

    def load(self, name: str) -> None:
        """
        Read a file, then ask the server to start again with it. A refused file changes nothing.
        """
        self._read_settings(self._folder.find_path(name))
        self.current = name
        self.is_requested = True

    def take_request(self) -> bool:
        """
        Tell whether the server must start again, once for each load.
        """
        is_requested, self.is_requested = self.is_requested, False
        return is_requested

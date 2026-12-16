"""
The config subcommand, which serves the settings page on localhost.
"""

import argparse
import webbrowser

from rich.console import Console

from sketchloop.settings_files import SettingsFolder
from sketchloop.settings_page import SettingsServer


def serve_settings_page(args: argparse.Namespace, console: Console) -> None:
    """
    Open the settings page in the browser and serve it until the person presses Ctrl+C.

    Args:
        args (argparse.Namespace): Parsed config options.
        console (Console): Console used for output.
    """
    with SettingsServer(SettingsFolder(args.folder)) as server:
        console.print(f"Settings page: {server.url}\nPress Ctrl+C to stop.", markup=False, soft_wrap=True)
        webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            console.print("Stopped.")

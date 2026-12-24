"""
The page header's Settings menu, which lists the settings files, loads one, and links to the settings page.
"""

import gradio as gr

from html import escape
from typing import Final

from sketchloop.page.errors import report_on_page
from sketchloop.settings.switch import SettingsSwitch


# Ask before loading settings while a drawing is open, and send no file if declined.
CONFIRM_LOAD_SCRIPT: Final = """(name) => {
    const open = document.querySelector("#experiment-name.locked-field");
    const message = "A drawing is open. Loading settings stops it without finishing it. Continue?";
    return open && !window.confirm(message) ? null : name;
}"""


class SettingsMenu:
    """
    The menu ui.js opens from the sidebar's Settings button, loading settings through a settings switch.
    """

    def __init__(self, switch: SettingsSwitch) -> None:
        """
        Keep the switch that lists and loads the settings files.
        """
        self.switch = switch  # Lists the settings files and loads one, which ends serving

    def list_files(self) -> gr.Dropdown:
        """
        Offer the settings files as they are now, since the settings page may have added or deleted some.
        """
        with report_on_page():
            return gr.Dropdown(choices=self.switch.list_names())

    def load(self, name: str | None) -> str | dict[str, object]:
        """
        Load a settings file, which starts the server again, and cover the page until it comes back.
        """
        if not name:
            return gr.skip()

        with report_on_page():
            self.switch.load(name)
        return f'<div role="status"><p>Loading {escape(name)}.</p><p>The page comes back by itself.</p></div>'

    def build(self) -> None:
        """
        Build the menu ui.js opens from the sidebar's Settings button, with the files to load and the settings page's link.
        """
        switch = self.switch
        names = switch.list_names()
        with gr.Column(elem_id="settings-menu"):
            file = gr.Dropdown(choices=names, value=switch.current if switch.current in names else None, label="Settings file",
                               info="Loading one starts SketchLoop again with it.", filterable=False)
            load = gr.Button("Load", variant="primary")
            gr.HTML(f'<a href="{escape(switch.page_url)}" target="_blank" rel="noopener">Open the settings page</a>',
                    padding=False)
            refresh = gr.Button("List settings files", visible="hidden", elem_id="settings-refresh")

        # The menu lists the files each time it opens, and loading one covers the page until the server is back.
        cover = gr.HTML("", elem_id="settings-loading")
        refresh.click(self.list_files, None, file, show_progress="hidden")
        load.click(self.load, file, cover, js=CONFIRM_LOAD_SCRIPT, concurrency_id="session", concurrency_limit=1,
                   show_progress="hidden")

"""
Serves the drawing page on this machine only, with its theme, styles, and script, until the last tab closes.
"""

import gradio as gr
import threading
import time
import webbrowser

from gradio.themes import Default
from typing import Final, Literal

from sketchloop.app import AppController
from sketchloop.page.tabs import RECONNECT_WAIT_SECONDS
from sketchloop.page.ui import STATIC_DIR, SketchPage
from sketchloop.settings import UiSettings
from sketchloop.settings.switch import SettingsSwitch


# Page styles, the script, and the tab icon shipped as package data.
STYLESHEET_PATH: Final = STATIC_DIR / "ui.css"
SCRIPT_PATH: Final = STATIC_DIR / "ui.js"
FAVICON_PATH: Final = STATIC_DIR / "sketchloop-icon-light.svg"

# Serve only on this machine.
SERVER_HOST: Final = "127.0.0.1"

# The study page's only footer link, leaving out the API, runs, and settings pages.
STUDY_FOOTER_LINKS: Final[list[dict[str, str] | Literal["api", "gradio", "settings", "runs"]]] = ["gradio"]

# A neutral look, so the images stand out.
THEME: Final = Default(primary_hue="indigo", neutral_hue="slate", radius_size="lg")


def open_tab_unless_reconnected(app: gr.Blocks, page: SketchPage) -> None:
    """
    Open the page in a browser tab only when no tab from before a restart reloaded, so restarts never pile up tabs.
    """
    # Do not reopen a tab the person already closed during the startup wait.
    if page.tabs.has_never_connected():
        assert app.local_url is not None, "A launched page has its address."
        webbrowser.open(app.local_url)


def serve_app(app: gr.Blocks, controller: AppController, page: SketchPage) -> None:
    """
    Serve a built page on this machine only, with no share link, the theme, CSS, and script, and access to the runs folder only.

    Args:
        app (gr.Blocks): Page built by SketchPage.
        controller (AppController): Service whose store holds the runs folder.
        page (SketchPage): The page, which counts the open tabs.

    Returns:
        None: No return value.
    """
    # Show only the "Built with Gradio" footer link and keep no call history, so participants find no API or settings pages.
    head = f"<script>{SCRIPT_PATH.read_text(encoding='utf-8')}</script>"
    runs_root = controller.store.root
    assert runs_root is not None, "The page saves its drawings in a folder."
    app.launch(server_name=SERVER_HOST, share=False, ssr_mode=False, inbrowser=False, theme=THEME,
               css_paths=[STYLESHEET_PATH], head=head, favicon_path=FAVICON_PATH,
               allowed_paths=[str(runs_root.resolve())], max_file_size="20mb", show_error=False,
               footer_links=STUDY_FOOTER_LINKS, run_history=False, prevent_thread_lock=True)

    # A tab left open by the previous server reloads by itself, so open a new one only when none came back.
    opener = threading.Timer(RECONNECT_WAIT_SECONDS, open_tab_unless_reconnected, args=(app, page))
    opener.start()

    # Let a refresh reconnect, but release the server and return to controller cleanup after the last tab closes.
    try:
        while app.is_running and not page.should_close_server():
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        opener.cancel()
        app.close()


def launch_app(controller: AppController, *, page_settings: UiSettings = UiSettings(), show_hidden_images: bool = False,
               show_sketching_light: bool = False, settings_switch: SettingsSwitch | None = None) -> None:
    """
    Build the page for the controller and serve it on this machine.

    Args:
        controller (AppController): Service holding the generator and the session.
        page_settings (UiSettings, optional): Frame interval and the values the page's fields start with. Defaults to
            the built-in page settings.
        show_hidden_images (bool, optional): Show the open drawing's hidden candidate images below the experimenter
            controls. Defaults to False.
        show_sketching_light (bool, optional): Show a light under the help icon that turns green while sketching is
            detected. Defaults to False.
        settings_switch (SettingsSwitch | None, optional): Loads another settings file, which ends serving, or None to
            offer none. Defaults to None.

    Returns:
        None: No return value.
    """
    page = SketchPage(controller, page_settings=page_settings, show_hidden_images=show_hidden_images,
                      show_sketching_light=show_sketching_light, settings_switch=settings_switch)
    serve_app(page.build(), controller, page)

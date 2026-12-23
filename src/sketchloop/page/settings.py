"""
The local web server of the settings page, which edits the settings files of one folder.
"""

import errno
import json
import os
import threading

from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from sketchloop.backends.diffusers import DiffusersSketchGenerator
from sketchloop.backends.t2i_adapter import T2IAdapterSketchGenerator
from sketchloop.components import ExperimentalGenerator
from sketchloop.domain import SketchLoopError
from sketchloop.experiments.approaches import list_approaches
from sketchloop.guide import Guide
from sketchloop.settings import Settings
from sketchloop.settings.files import SettingsFileError, SettingsFolder, SettingsForm, check_form, make_form, read_form
from sketchloop.settings.listed import (CANVAS_HEIGHT_KEY, CANVAS_WIDTH_KEY, DIFFUSERS_BACKENDS, LISTED_SETTINGS,
                                        PAPER_SIZES, find_default, list_engines)


HOST: Final = "127.0.0.1"
PREFERRED_PORT: Final = 7861  # Next to the drawing page's usual 7860, or any free port when it is taken
MAX_BODY_BYTES: Final = 64 * 1024
STATIC_DIR: Final = Path(__file__).parent / "static"

# The page's own files by address, with their types.
STATIC_FILES: Final = {
    "/": ("settings.html", "text/html; charset=utf-8"),
    "/settings.css": ("settings.css", "text/css; charset=utf-8"),
    "/settings.js": ("settings.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("sketchloop-icon-dark.svg", "image/svg+xml"),
}

# The page loads nothing from elsewhere, and no other site can frame it.
SECURITY_HEADERS: Final = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",  # noqa: E501
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

# Names and explanations people read for the image backends that are not experiments, which bring their own.
ENGINE_WORDS: Final = {
    DiffusersSketchGenerator.BACKEND_NAME: ("Stable Diffusion 1.5 with ControlNet",
                                            "The sketch guides the image as it is made. The study uses it."),
    T2IAdapterSketchGenerator.BACKEND_NAME: ("Stable Diffusion 1.5 with T2I-Adapter",
                                             "Reads the sketch once per image. About 15 to 20% faster in our trial."),
}


def describe_options() -> dict[str, object]:
    """
    Return the image engines, the guides with their models, the listed settings, and the papers the page offers, and the
    default choices.
    """
    engines = [{"key": key, "label": label, "note": "", "words": words, "hasMode": key in DIFFUSERS_BACKENDS}
               for key, (label, words) in ENGINE_WORDS.items()]
    engines += [{"key": key, "label": engine.label, "note": engine.note, "words": engine.note, "hasMode": False}
                for key, engine in list_approaches(ExperimentalGenerator).items()]
    guides = [{"key": key, "name": guide.name, "warning": guide.warning, "defaultModel": guide.default_model,
               "models": [asdict(model) for model in guide.list_models()]}  # pyright: ignore[reportAbstractUsage]
              for key, guide in list_approaches(Guide).items()]

    # A path left to its default is empty on the page, so its default is sent as the example to show.
    defaults = {setting.key: find_default(setting.key) for setting in LISTED_SETTINGS}
    listed = [{**asdict(setting), "engines": list_engines(setting.key),
                 "example": defaults[setting.key].as_posix() if isinstance(defaults[setting.key], Path) else ""}
                for setting in LISTED_SETTINGS]
    paper = {"widthKey": CANVAS_WIDTH_KEY, "heightKey": CANVAS_HEIGHT_KEY,
             "sizes": [{"label": label, "width": width, "height": height} for label, width, height in PAPER_SIZES]}
    return {
        "listed": listed,
        "paper": paper,
        "engines": engines,
        "guides": guides,
        "defaults": asdict(replace(read_form({}), method=SettingsForm().method)),
    }


class SettingsServer(ThreadingHTTPServer):
    """
    Serves the settings page for one folder, on this machine only.
    """
    daemon_threads = True
    allow_reuse_address = os.name == "posix"  # On Windows this would share a port another program uses

    def __init__(self, folder: SettingsFolder, port: int = PREFERRED_PORT) -> None:
        """
        Listen on the port, or on any free one when it is taken.
        """
        self.folder = folder
        self.options = describe_options()
        self.write_lock = threading.Lock()  # One change at a time, so two tabs cannot both pass the version check
        try:
            super().__init__((HOST, port), SettingsRequestHandler)
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise

            super().__init__((HOST, 0), SettingsRequestHandler)

    @property
    def url(self) -> str:
        """
        Return the page's address.
        """
        return f"http://{HOST}:{self.server_port}"

    def describe_state(self) -> dict[str, object]:
        """
        Return every settings file with the options the page offers.
        """
        folder = self.folder
        files = [asdict(file) for file in folder.list_files()]
        default_runs_dir = str(Settings().storage.runs_dir.absolute())
        return {"folder": folder.folder.as_posix(), "files": files, "defaultRunsDir": default_runs_dir, **self.options}

    def check(self, request: Mapping[str, Any]) -> dict[str, object]:
        """
        Return what must be fixed in the page's choices before saving.
        """
        return {"errors": check_form(make_form(request["form"]))}

    def create(self, request: Mapping[str, Any]) -> dict[str, object]:
        """
        Create a file and return it.
        """
        with self.write_lock:
            return asdict(self.folder.create(request["name"], request["source"] or None))

    def save(self, request: Mapping[str, Any]) -> dict[str, object]:
        """
        Save the page's choices into a file and return it as saved.
        """
        with self.write_lock:
            return asdict(self.folder.save(request["name"], make_form(request["form"]), request["version"]))

    def delete(self, request: Mapping[str, Any]) -> dict[str, object]:
        """
        Delete a file.
        """
        with self.write_lock:
            self.folder.delete(request["name"], request["version"])
        return {}


# What the page may ask for, by address, with the fields each request must hold. All but the form are text.
ACTIONS: Final[dict[str, tuple[Callable[[SettingsServer, Mapping[str, object]], dict[str, object]], frozenset[str]]]] = {
    "/api/check": (SettingsServer.check, frozenset({"form"})),
    "/api/create": (SettingsServer.create, frozenset({"name", "source"})),
    "/api/save": (SettingsServer.save, frozenset({"name", "form", "version"})),
    "/api/delete": (SettingsServer.delete, frozenset({"name", "version"})),
}


class SettingsRequestHandler(BaseHTTPRequestHandler):
    """
    Answers the page's requests, refusing any that another website could have sent.
    """
    server: SettingsServer  # pyright: ignore[reportIncompatibleVariableOverride]
    timeout = 30  # Seconds before a stalled connection is dropped

    def log_message(self, format: str, *args: object) -> None:
        """
        Keep the terminal quiet, since every key press asks for a check.
        """

    def _send(self, status: HTTPStatus, payload: bytes, content_type: str) -> None:
        """
        Send one whole reply with the security headers.
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        """
        Send a JSON reply.
        """
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def _refuse(self, status: HTTPStatus, problem: str) -> None:
        """
        Refuse a request with a message the page can show, and close the connection, since its body may be unread.
        """
        self.close_connection = True
        self._send_json({"problem": problem}, status)

    def _is_own_host(self) -> bool:
        """
        Tell whether the request names this server, which a page of another site rebound to this address does not.
        """
        return self.headers.get("Host") in (f"{HOST}:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def do_GET(self) -> None:
        """
        Serve the page's files and the settings files' current state.
        """
        if not self._is_own_host():
            self._refuse(HTTPStatus.FORBIDDEN, "Open the page at the address the terminal shows.")
            return

        path = urlsplit(self.path).path
        if path == "/api/state":
            self._answer(self.server.describe_state)
        elif path in STATIC_FILES:
            name, content_type = STATIC_FILES[path]
            self._send(HTTPStatus.OK, (STATIC_DIR / name).read_bytes(), content_type)
        else:
            self._refuse(HTTPStatus.NOT_FOUND, "There is no such page.")

    def do_POST(self) -> None:
        """
        Run one of the page's actions from its JSON request.
        """
        # A browser adds the sending page's origin to every such request, and another site cannot send this content type
        # without asking first, which this server never allows.
        is_own_page = self._is_own_host() and self.headers.get("Origin") == f"http://{self.headers.get('Host')}"
        if not is_own_page or self.headers.get_content_type() != "application/json":
            self._refuse(HTTPStatus.FORBIDDEN, "Only the settings page itself can change settings.")
            return

        if self.path not in ACTIONS:
            self._refuse(HTTPStatus.NOT_FOUND, "There is no such action.")
            return

        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdigit() or int(length) > MAX_BODY_BYTES:
            self._refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is too large.")
            return

        # Read the request, which must hold exactly the action's fields.
        action, names = ACTIONS[self.path]
        try:
            request = json.loads(self.rfile.read(int(length)))
        except ValueError:
            request = None
        is_complete = isinstance(request, dict) and request.keys() == names
        text_names = names - {"form"}
        if not isinstance(request, dict) or not is_complete or not all(isinstance(request[name], str) for name in text_names):
            self._refuse(HTTPStatus.BAD_REQUEST, "The page sent an incomplete request. Reload it.")
            return

        self._answer(lambda: action(self.server, request))

    def _answer(self, action: Callable[[], dict[str, object]]) -> None:
        """
        Send what an action returns, or the problem when the files do not allow it.
        """
        try:
            reply = action()
        except SettingsFileError as error:
            self._refuse(HTTPStatus.CONFLICT, str(error))
        except SketchLoopError as error:
            self._refuse(HTTPStatus.UNPROCESSABLE_ENTITY, str(error))
        except OSError as error:
            self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR, f"The folder could not be used: {error.strerror or error}.")
        else:
            self._send_json(reply)

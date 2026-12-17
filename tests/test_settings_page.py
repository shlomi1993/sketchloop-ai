"""
Tests of the settings page's local server, over real requests to a free port.
"""

import http.client
import json
import pytest
import threading

from collections.abc import Iterator
from pathlib import Path

from sketchloop.settings_files import SettingsFolder
from sketchloop.settings_page import SettingsServer


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SettingsServer]:
    """
    Serve a folder with one settings file, without asking any installed CLI for its models.
    """
    monkeypatch.setattr("sketchloop.settings_page.list_approaches", lambda base: {})
    (tmp_path / "mine.toml").write_text('[ui]\nsource = "file"\n', encoding="utf-8")
    with SettingsServer(SettingsFolder(tmp_path), port=0) as running:
        thread = threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield running
        running.shutdown()
        thread.join()


def send(server: SettingsServer, path: str, request: object = None, **headers: str) -> tuple[int, dict[str, object], str]:
    """
    Send one request as the page does, with any headers replaced, and return the status, JSON reply, and security policy.
    """
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    replaced = {name.replace("_", "-"): value for name, value in headers.items()}
    sent = {"Origin": server.url, "Content-Type": "application/json"} | replaced
    connection.request("GET" if request is None else "POST", path, None if request is None else json.dumps(request), sent)
    reply = connection.getresponse()
    body = reply.read()
    connection.close()
    is_json = reply.headers.get_content_type() == "application/json"
    return reply.status, json.loads(body) if is_json else {}, reply.headers["Content-Security-Policy"]


@pytest.mark.sanity
def test_page_lists_checks_and_saves(server: SettingsServer, tmp_path: Path) -> None:
    """
    The page and its files are served, and a choice is checked, then saved to disk.
    """
    for path in ("/", "/settings.css", "/settings.js", "/icon.svg"):
        status, _, policy = send(server, path)
        assert status == 200 and "default-src 'none'" in policy, f"{path} gave {status} with policy {policy}"

    # A check writes nothing, and the save that follows does.
    file = send(server, "/api/state")[1]["files"][0]
    form = file["form"] | {"orientation": "portrait"}
    status, check, _ = send(server, "/api/check", {"form": form})
    assert status == 200 and check == {"errors": {}}, f"Got {status} and {check}"
    check = send(server, "/api/check", {"form": form | {"open_drawing": True}})[1]
    assert "experiment" in check["errors"], f"A drawing without a name must be marked, got {check}"
    assert "portrait" not in (tmp_path / "mine.toml").read_text(encoding="utf-8"), "A check must not write"
    status, saved, _ = send(server, "/api/save", {"name": "mine", "form": form, "version": file["version"]})
    assert status == 200 and saved["form"]["orientation"] == "portrait", f"Got {status} and {saved}"

    # A second save from the old version is refused with a message for the page.
    status, refusal, _ = send(server, "/api/save", {"name": "mine", "form": file["form"], "version": file["version"]})
    assert status == 409 and "changed outside" in refusal["problem"], f"Got {status} and {refusal}"


@pytest.mark.sanity
def test_new_file_starts_at_the_defaults(server: SettingsServer) -> None:
    """
    A file created without a source holds exactly the choices the page calls defaults.
    """
    status, created, _ = send(server, "/api/create", {"name": "fresh", "source": ""})
    defaults = send(server, "/api/state")[1]["defaults"]
    assert status == 200 and created["form"] == defaults, f"Expected {defaults}, got {status} and {created}"


@pytest.mark.sanity
def test_requests_from_elsewhere_are_refused(server: SettingsServer, tmp_path: Path) -> None:
    """
    Another site's origin, a rebound host name, a plain form, and an incomplete request cannot delete a file.
    """
    request = {"name": "mine", "version": server.folder.read_file("mine").version}
    attempts = [({"Origin": "http://evil.example"}, request, 403), ({"Host": "evil.example"}, request, 403),
                ({"Content_Type": "text/plain"}, request, 403), ({}, {"name": "mine"}, 400), ({}, [1], 400)]
    for headers, body, expected in attempts:
        status = send(server, "/api/delete", body, **headers)[0]
        assert status == expected, f"Expected {expected} for {headers} and {body}, got {status}"
    assert (tmp_path / "mine.toml").exists(), "A refused request must not delete the file"
    assert send(server, "/api/state", Host="evil.example")[0] == 403, "A rebound host must not read the files"

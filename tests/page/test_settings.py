"""
Tests of the settings page's local server, over real requests to a free port.
"""

import http.client
import json
import numpy as np
import pytest
import re
import shutil
import subprocess
import sys
import threading

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from sketchloop.page.settings import SettingsServer
from sketchloop.preprocessing import crop_to_focus_area, rotate_image
from sketchloop.settings.files import SettingsFolder


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SettingsServer]:
    """
    Serve a folder with one settings file, without asking any installed CLI for its models.
    """
    monkeypatch.setattr("sketchloop.page.settings.list_approaches", lambda base: {})
    (tmp_path / "mine.toml").write_text('[ui]\nsource = "file"\n', encoding="utf-8")
    with SettingsServer(SettingsFolder(tmp_path), port=0) as running:
        thread = threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield running
        running.shutdown()
        thread.join()


def send(server: SettingsServer, path: str, request: object = None, **headers: str) -> tuple[int, dict[str, Any], str]:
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


def find_chrome_binary() -> str | None:
    """
    Locate a local Chrome or Chromium binary for headless layout verification, or return None if unavailable.
    """
    candidates = (
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    )
    return next((path for path in candidates if path and Path(path).is_file()), None)


def extract_js_function(source: str, name: str) -> str:
    """
    Extract one top-level JavaScript function definition by name from a static asset.
    """
    match = re.search(rf"function {name}\([^)]*\)\s*\{{.*?\n\}}", source, re.S)
    assert match is not None, f"Could not find JS function {name} in settings.js"
    return match.group(0)


def test_camera_picker_crops_matching_marker_across_all_rotations(server: SettingsServer, tmp_path: Path) -> None:
    """
    Dragging over a corner marker in the rotated camera picker saves a focus area that selects that marker at 0, 90, 180,
    and 270 degrees on a non-square camera frame.
    """
    chrome = find_chrome_binary()
    if chrome is None:
        pytest.skip("Chrome binary is not installed in this environment")

    # Build a synthetic 640x480 frame with four distinct intensity markers at its four corners.
    width, height = 640, 480
    frame = np.full((height, width), 255, dtype=np.uint8)
    markers = ((10, (30, 90, 30, 90)), (80, (550, 610, 30, 90)), (150, (550, 610, 390, 450)), (220, (30, 90, 390, 450)))
    for level, (x0, x1, y0, y1) in markers:
        frame[y0:y1, x0:x1] = level

    # Run the real settings CSS and JS camera layout and pointer normalization inside headless Chrome.
    static_dir = Path(__file__).resolve().parents[2] / "src/sketchloop/page/static"
    css = (static_dir / "settings.css").read_text(encoding="utf-8")
    js = (static_dir / "settings.js").read_text(encoding="utf-8")
    layout_fn = extract_js_function(js, "layoutCamera")
    pointer_fn = extract_js_function(js, "findPointer")
    drag_fn = extract_js_function(js, "findDraggedArea")
    probe_html = f"""<!doctype html>
<html><head><style>{css}
body {{ margin: 0; }}
.wrap {{ width: 400px; }}
.camera .proxy {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
.camera .proxy.turned {{ transform: rotate(180deg); }}
#tl {{ position: absolute; left: {30 / width * 100}%; top: {30 / height * 100}%;
       width: {60 / width * 100}%; height: {60 / height * 100}%; }}
</style></head>
<body>
<div class="wrap"><div class="camera" id="focus_area"><video></video><div class="proxy"><span id="tl"></span></div></div></div>
<pre id="out"></pre>
<script>
const find = sel => document.querySelector(sel);
const state = {{ dragFrom: [0, 0] }};
const roundShare = share => Math.round(share * 1e4) / 1e4;
{layout_fn}
{pointer_fn}
{drag_fn}
const video = find("#focus_area video");
const proxy = find("#focus_area .proxy");
const picker = find("#focus_area");
const tl = find("#tl");
Object.defineProperty(video, "videoWidth", {{ value: {width} }});
Object.defineProperty(video, "videoHeight", {{ value: {height} }});
const out = [];
for (const rotation of [0, 90, 180, 270]) {{
    layoutCamera(video, rotation);
    proxy.className = "proxy" + (video.classList.contains("turned") ? " turned" : "");
    proxy.style.cssText = video.style.cssText;
    const p = picker.getBoundingClientRect();
    const v = video.getBoundingClientRect();
    const m = tl.getBoundingClientRect();
    state.dragFrom = findPointer({{ clientX: m.left, clientY: m.top }});
    const area = findDraggedArea({{ clientX: m.right, clientY: m.bottom }});
    out.push({{
        rotation,
        picker: [p.left, p.top, p.width, p.height],
        video: [v.left, v.top, v.width, v.height],
        area,
    }});
}}
document.getElementById("out").textContent = JSON.stringify(out);
</script></body></html>"""
    probe_path = tmp_path / "camera_probe.html"
    probe_path.write_text(probe_html, encoding="utf-8")
    chrome_args = [chrome, "--headless=new", "--disable-gpu", "--dump-dom"]
    if sys.platform.startswith("linux"):
        chrome_args.append("--no-sandbox")
    # A cold headless Chrome can take over 20 s to start on a CI runner, so allow a minute.
    dom = subprocess.check_output([*chrome_args, probe_path.as_uri()], text=True, stderr=subprocess.DEVNULL, timeout=60)
    match = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    assert match is not None, "Expected headless Chrome probe output in DOM"

    # For each rotation, video bounds must match picker bounds and saving the dragged area must crop only marker 10.
    for row in json.loads(match.group(1)):
        rotation, picker_rect, video_rect, area = row["rotation"], row["picker"], row["video"], row["area"]
        deltas = [abs(a - b) for a, b in zip(picker_rect, video_rect)]
        assert max(deltas) < 1.0, f"At {rotation} deg, picker {picker_rect} and video {video_rect} disagree"

        file_state = send(server, "/api/state")[1]["files"][0]
        form = file_state["form"] | {"focus_area": area}
        status, saved, _ = send(server, "/api/save", {"name": "mine", "form": form, "version": file_state["version"]})
        assert status == 200, f"Expected save to succeed for rotation {rotation}, got {status}: {saved}"

        cropped, _ = crop_to_focus_area(rotate_image(frame, rotation), tuple(saved["form"]["focus_area"]))
        assert (cropped == 10).any(), f"At {rotation} deg, cropped focus area missed target marker 10"
        for other in (80, 150, 220):
            assert not (cropped == other).any(), f"At {rotation} deg, cropped focus area included wrong marker {other}"


# Settings folders and the command each copies: plain paths, a Windows drive, spaces and an apostrophe in double quotes,
# and a path with a character double quotes expand in POSIX single quotes.
COPIED_COMMANDS: Final = (
    ("configs", "sketchloop start --config configs/mine.toml"),
    ("D:/Studio/configs", "sketchloop start --config D:/Studio/configs/mine.toml"),
    ("D:/Design Studio/it's here", 'sketchloop start --config "D:/Design Studio/it\'s here/mine.toml"'),
    ("/tmp/cost $5", "sketchloop start --config '/tmp/cost $5/mine.toml'"),
)


@pytest.mark.parametrize(("folder", "expected"), COPIED_COMMANDS)
def test_copied_command_quotes_the_path_for_every_shell(folder: str, expected: str) -> None:
    """
    The copied start command quotes a path only when needed, with quotes that cmd, PowerShell, and POSIX shells all read.
    """
    node = shutil.which("node")
    if node is None or subprocess.run([node, "--version"], capture_output=True, timeout=20, check=False).returncode != 0:
        pytest.skip("Node is not installed or cannot start in this environment")

    # Run the page's own function on the folder through Node.
    js = (Path(__file__).resolve().parents[2] / "src/sketchloop/page/static/settings.js").read_text(encoding="utf-8")
    function = extract_js_function(js, "findCommand")
    script = f"const state = {{folder: {json.dumps(folder)}}};\n{function}\nprocess.stdout.write(findCommand('mine'));"
    command = subprocess.check_output([node, "-e", script], text=True, timeout=20)

    # The command names the file, quoted as the folder needs.
    assert command == expected, f"Expected {expected!r}, got {command!r}"

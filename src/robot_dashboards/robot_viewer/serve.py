"""Serve a `save_levels` folder and open the viewer on every level.

    python -m robot_dashboards.robot_viewer.serve <folder>               # the web viewer, opened in your browser
    python -m robot_dashboards.robot_viewer.serve <folder> --no-browser  # print the viewer URL instead
    python -m robot_dashboards.robot_viewer.serve <folder> --desktop     # the native viewer on the same URLs

Two servers, both on 127.0.0.1, both stopped on Ctrl+C: a static file server (CORS on) at the port the folder's
viewer.json names, because every Contents link is ``http://127.0.0.1:<port>/<level>.rrd`` and Rerun 0.40 switches to a
loaded recording only when a link names the URL it was loaded from; and the viewer, loading every file's URL at start.
It opens on a level of its own choosing; Contents is under contents_page in the Sources panel.
WHY all at start: a link to a recording that is not loaded yet does nothing (measured in round 2026-11-29).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from robot_dashboards.robot_viewer.levels import MANIFEST


class _Files(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args: object) -> None:  # quiet: one line per .rrd fetch is noise
        pass


def _rerun() -> str:
    """The rerun next to this interpreter (the venv's, the one the SDK matches), else the one on PATH."""
    here = Path(sys.executable).parent / "rerun"
    found = str(here) if here.exists() else shutil.which("rerun")
    if not found:
        raise FileNotFoundError("no `rerun` next to this Python or on PATH (pip install rerun-sdk==0.40.0)")
    return found


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Served:
    """A running `serve`: its URLs, and `stop()` (also on Ctrl+C when it blocks)."""

    folder: Path
    urls: list[str]
    viewer_url: str
    server: http.server.ThreadingHTTPServer
    viewer: subprocess.Popen | None = None
    extra: dict = field(default_factory=dict)

    def stop(self) -> None:
        if self.viewer is not None and self.viewer.poll() is None:
            try:
                os.killpg(self.viewer.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.viewer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.viewer.pid, signal.SIGKILL)
        self.server.shutdown()
        self.server.server_close()


def serve(folder: str | Path, *, desktop: bool = False, browser: bool = True, block: bool = True,
          web_port: int | None = None) -> Served:  # fmt: skip
    """Serve the folder `save_levels` wrote and start the viewer on every level (module docstring)."""
    folder = Path(folder).resolve()
    manifest = json.loads((folder / MANIFEST).read_text())
    port = int(manifest["port"])
    handler = functools.partial(_Files, directory=str(folder))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as error:
        raise OSError(f"port {port} (the one the Contents links name) is taken: stop what holds it, or save the levels "
                      f"again with another port= ({error})") from None  # fmt: skip
    threading.Thread(target=server.serve_forever, daemon=True).start()
    urls = [f"http://127.0.0.1:{port}/{name}" for name in manifest["files"]]
    if desktop:
        # WHY --new: without it, rerun hands the URLs to any viewer already on :9876 (someone else's window) and exits
        viewer = subprocess.Popen([_rerun(), "--new", *urls], start_new_session=True)
        viewer_url = "(desktop viewer)"
    else:
        web = web_port or _free_port()
        viewer = subprocess.Popen([_rerun(), "--serve-web", "--bind", "127.0.0.1", "--web-viewer-port", str(web),
                                   "--port", str(_free_port())], start_new_session=True,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        viewer_url = f"http://127.0.0.1:{web}/?hide_welcome_screen=true&" + "&".join(f"url={quote(u, safe='')}"
                                                                                       for u in urls)  # fmt: skip
    served = Served(folder, urls, viewer_url, server, viewer)
    print(f"serving {folder} on http://127.0.0.1:{port}/ ({len(urls)} recordings)")
    # WHY said, not done: Rerun 0.40 opens on a level of its own choosing (not the first URL, the last to arrive, nor
    # a #?app_id= fragment: all measured); Contents is one click away in the Sources panel
    print("open Contents from the Sources panel (top left): contents_page › Contents")
    if not desktop:
        print(f"viewer: {viewer_url}")
        if browser:
            time.sleep(1.5)  # the viewer's web server comes up in about a second
            webbrowser.open(viewer_url)
    if not block:
        return served
    try:
        while viewer.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        served.stop()
    return served


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--desktop", action="store_true", help="the native viewer instead of the web one")
    parser.add_argument("--no-browser", action="store_true", help="print the web viewer's URL, open nothing")
    args = parser.parse_args(argv)
    serve(args.folder, desktop=args.desktop, browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())

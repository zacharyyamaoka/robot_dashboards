"""Open one proposal of the 2026-11-29 robot-viewer round in Rerun 0.40 (build.py first).

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/docs/proposals/robot-viewer-2026-11-29/open.py v4

v1, v2, v3, v5: the native viewer on that proposal's .rrd. v4: serves rrd/v4/ at http://127.0.0.1:47811/v4/ (the URLs its
Contents links name: Rerun switches to a loaded recording when a link names its URL) and opens the web viewer on every
level, Contents first; Ctrl+C stops the file server. `alone <servo|arm|camera|hyperspectral|conveyor|gripper>` opens a
level launched on its own; `e001` the servo page on E001's six backends.
"""

from __future__ import annotations

import functools
import http.server
import subprocess
import sys
import threading
from pathlib import Path

RRD = Path("/home/bam/robot_dashboards/reports/media/robot-viewer-2026-11-29/rrd")
RERUN = "/home/bam/robot_dashboards/.venv/bin/rerun"
PORT = 47811


class _Cors(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args) -> None:  # quiet
        pass


def main(argv: list[str]) -> int:
    which = argv[0] if argv else "v4"
    if which == "v4":
        handler = functools.partial(_Cors, directory=str(RRD))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        files = ["contents.rrd"] + sorted(p.name for p in (RRD / "v4").glob("[0-9]*.rrd"))
        urls = [f"http://127.0.0.1:{PORT}/v4/{name}" for name in files]
        print(f"serving {RRD / 'v4'} on :{PORT}; Ctrl+C stops it")
        try:
            subprocess.run([RERUN, "--web-viewer", *urls], check=False)
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
        return 0
    path = {"alone": RRD / "alone" / f"{argv[1] if len(argv) > 1 else 'servo'}.rrd", "e001": RRD / "e001-servo.rrd"}.get(
        which, RRD / f"{which}.rrd")
    return subprocess.run([RERUN, str(path)], check=False).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

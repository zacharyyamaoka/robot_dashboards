"""`robot-dashboard serve`: the one entry point to every run's data.

    robot-dashboard serve                         # every root data_recorder.runs.roots() lists (default /archive/datasets/runs)
    robot-dashboard serve --root /tmp/runs        # one root instead (repeat --root for several)
    robot-dashboard serve --port 8790 --no-browser
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
import webbrowser
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robot-dashboard", description="The Robot Dashboard: one door to all run data.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="serve the dashboard on 127.0.0.1")
    serve.add_argument("--root", type=Path, action="append", help="a runs root (default: data_recorder.runs.roots())")
    serve.add_argument("--port", type=int, default=None, help="default 8790, else the next free port")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--no-browser", action="store_true", help="print the URL, open nothing")
    args = parser.parse_args(argv)

    from data_recorder import runs as recorder

    from robot_dashboards.dashboard.server import start

    roots = args.root or recorder.roots()
    app = start(roots, host=args.host, port=args.port)
    print(f"Robot Dashboard: {app.url}")
    print(f"runs from: {', '.join(str(r) for r in roots)}")
    if not args.no_browser:
        webbrowser.open(app.url)

    def _stop(*_: object) -> None:
        raise KeyboardInterrupt

    # WHY: a SIGTERM (a closed terminal, a supervisor) must stop the Rerun web viewer this server started, as Ctrl+C does
    signal.signal(signal.SIGTERM, _stop)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

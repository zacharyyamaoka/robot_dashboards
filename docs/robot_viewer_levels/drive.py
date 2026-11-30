"""Serve a `save_levels` folder with the shipped launcher (no browser), drive the web viewer headlessly, stop both.

    env -u VIRTUAL_ENV uv run --no-sync --directory /home/bam/robot_dashboards python docs/robot_viewer_levels/drive.py <folder> <job.json>

The job is drive.cjs's, minus "url" (this fills it in with the launcher's own viewer URL).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from robot_dashboards import robot_viewer as rv

HERE = Path(__file__).resolve().parent


def drive(folder: Path, job: dict, timeout: int = 900) -> dict:
    served = rv.serve(folder, browser=False, block=False)
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({**job, "url": served.viewer_url}, handle)
        done = subprocess.run(["node", str(HERE / "drive.cjs"), handle.name], capture_output=True, text=True,
                              timeout=timeout)  # fmt: skip
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        if not lines:
            raise SystemExit(done.stderr[-2000:])
        return json.loads(lines[-1])
    finally:
        served.stop()


if __name__ == "__main__":
    print(json.dumps(drive(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())), indent=1))

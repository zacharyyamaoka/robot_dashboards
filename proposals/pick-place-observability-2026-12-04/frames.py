"""Hero replays: the first tab of every variant shot at 1 s steps through cycle 4 (the slip), plus the two existing
pick dashboards' stills, all in the real Rerun 0.40 web viewer.

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python \
        /home/bam/robot_dashboards/proposals/pick-place-observability-2026-12-04/frames.py OUT
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _fixture  # noqa: E402
import robot_dashboards as dash  # noqa: E402
from variants import VARIANTS  # noqa: E402

TIMES = [25.5 + i for i in range(9)]  # cycle 4: look at +0 s … the slip at +5.6 s … return


def main() -> int:
    out = Path(sys.argv[1]).resolve()
    (out / "rrd").mkdir(parents=True, exist_ok=True)
    jobs = []
    for key, (make, _) in VARIANTS.items():
        rrd = out / "rrd" / f"{key}_0.rrd"
        _fixture.write(str(rrd), make(0))
        jobs += [{"rrd": str(rrd), "out": str(out / "frames" / key / f"{i:02d}.png"), "time": t, "wait_ms": 8000}
                 for i, t in enumerate(TIMES)]
    for key in ("pick_and_lift", "pick_and_place"):
        rrd = dash.save(out / "rrd" / f"existing_{key}.rrd", key)
        jobs.append({"rrd": str(rrd), "out": str(out / "shots" / f"existing_{key}.png"), "time": "end", "wait_ms": 9000})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(jobs, handle)
    env = dict(os.environ, SHOOT_WIDTH="1600", SHOOT_HEIGHT="1000", RERUN_BIN=str(Path(sys.executable).parent / "rerun"))
    run = subprocess.run(["node", "/home/bam/robot_msg_viz/tools/shoot.cjs", handle.name], capture_output=True, text=True, env=env)
    bad = [json.loads(l) for l in run.stdout.splitlines() if l.startswith("{") and not json.loads(l).get("ok")]
    print(f"{len(jobs)} shots, {len(bad)} bad", bad[:3])
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())

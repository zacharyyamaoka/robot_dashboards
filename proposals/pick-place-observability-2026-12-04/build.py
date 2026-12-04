"""Write every variant × tab as an .rrd over the shared recording and shoot each in the real Rerun 0.40 web viewer.

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python \
        /home/bam/robot_dashboards/proposals/pick-place-observability-2026-12-04/build.py OUT [--time 32.2]

OUT/rrd/<v>_<tab>.rrd, OUT/shots/<v>_<tab>.png, OUT/shots.json. Open one live: `rerun OUT/rrd/v1_0.rrd`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _fixture  # noqa: E402
from variants import VARIANTS  # noqa: E402

SHOOT = Path("/home/bam/robot_msg_viz/tools/shoot.cjs")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--time", type=float, default=32.2)  # cycle 4, just after CheckHeld failed: the slip
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    out = args.out.resolve()
    (out / "rrd").mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for key, (make, names) in VARIANTS.items():
        if args.only and key not in args.only:
            continue
        for i, name in enumerate(names):
            rrd = out / "rrd" / f"{key}_{i}.rrd"
            _fixture.write(str(rrd), make(i))
            jobs.append({"rrd": str(rrd), "out": str(out / "shots" / f"{key}_{i}.png"), "time": args.time, "wait_ms": 9000})
            meta.append({"variant": key, "tab": i, "name": name})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(jobs, handle)
    env = dict(os.environ, SHOOT_WIDTH="1600", SHOOT_HEIGHT="1000", RERUN_BIN=str(Path(sys.executable).parent / "rerun"))
    run = subprocess.run(["node", str(SHOOT), handle.name], capture_output=True, text=True, env=env)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    for m, r in zip(meta, rows, strict=False):
        m.update(r)
        print(("OK " if r.get("ok") and not r.get("errors") else "BAD"), m["variant"], m["tab"], m["name"], r.get("errors"))
    (out / "shots.json").write_text(json.dumps(meta, indent=1))
    if run.returncode:
        print(run.stderr[-3000:], file=sys.stderr)
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())

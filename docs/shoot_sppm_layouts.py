"""Stills of the SPPM layouts in the real Rerun 0.40 web viewer (headless): every layout over its run, chosen tabs open.

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python docs/shoot_sppm_layouts.py OUT RUN_FOLDER...

Writes OUT/rrd/*.rrd and OUT/shots/*.png through robot_msg_viz's tools/shoot.cjs (its own rerun --serve-web and headless
Chrome, all stopped at the end). Each run is drawn with the layout of its back end; Recent failures over every run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("ROBOT_RUNS_LIVE", "off")

from data_recorder import runs as recorder  # noqa: E402

from robot_dashboards.layouts import sppm  # noqa: E402

SHOOT = Path(os.environ.get("SHOOT_CJS", "/home/bam/robot_msg_viz/tools/shoot.cjs"))
RERUN = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "rerun"
# per layout: (middle tab to open, its name) shot at a time inside the first failure clip when there is one
# (the failures tab is Recent failures · red beside Warnings · yellow; the lanes row names the run's G · Y · R + gate)
FAILURES = sppm.FAILURES_TAB  # opened by name: its index moves with the tabs a run has
TABS = {"sppm_kinematics": ((0, "joints"), (FAILURES, "failures")),
        "sppm_physics": ((0, "planned-vs-executed"), (2, "target-vs-run"), (3, "contacts"), (FAILURES, "failures")),
        "sppm_reality": ((0, "q-vs-command"), (2, "effort"), (3, "temperature"), (FAILURES, "failures"))}  # fmt: skip
ONLY = set(filter(None, os.environ.get("SHOOT_ONLY", "").split(",")))  # e.g. "failures": shoot only those tabs


def main(out: Path, folders: list[Path]) -> int:
    out = out.resolve()
    jobs = []
    for folder in folders:
        entry = recorder.Entry.load(folder)
        run = sppm.read(entry)
        key = sppm.key_for(run.backend)
        lines = sppm.failure_lines(run)
        at = lines[0][0] + sppm.PAD_S + 0.5 if lines else (run.state.t[len(run.state.t) // 3] if run.state else 0.0)
        for tab, name in TABS[key]:
            if ONLY and name not in ONLY:
                continue
            rrd = out / "rrd" / f"{run.tags.get('robot_rung', 'R')}-{run.backend}-{key}-{name}.rrd"
            notes = sppm.save(rrd, [entry], key, tab=tab)
            print(rrd.name, notes, f"{rrd.stat().st_size / 1e6:.1f} MB")
            jobs.append({"rrd": str(rrd), "out": str(out / "shots" / f"{rrd.stem}.png"), "time": float(at)})
    failures = out / "rrd" / "recent-failures.rrd"
    clips = sppm.save_failures(failures, runs=folders)
    print(failures.name, len(clips), "clips")
    jobs.append({"rrd": str(failures), "out": str(out / "shots" / "recent-failures.png"), "time": 3.0})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(jobs, handle)
    env = {**os.environ, "RERUN_BIN": str(RERUN), "SHOOT_WIDTH": "1600", "SHOOT_HEIGHT": "1000", "SHOOT_WAIT_MS": "25000"}
    done = subprocess.run(["node", str(SHOOT), handle.name], env=env, capture_output=True, text=True)
    print(done.stdout)
    print(done.stderr[-2000:], file=sys.stderr)
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]))

"""python -m robot_dashboards.repick_candidates [run folder | candidates folder ...] - every grasp candidate and IK solution of the BAM
five-bar's repick on a saved look, in the ``grasp_candidates`` Rerun dashboard.

No argument: the newest real ``pick_loop_full_arm_repick_plan_*`` run whose static preflight refused. A run folder is recomputed by
``bam_repick_extract.py`` under the planner's own interpreter (``--planner-python``; its bam_rack_twin from ``--planner-src`` when given,
else whatever that venv installs) into ``~/.cache/robot_dashboards/repick_candidates/<run>/`` (``--fresh`` recomputes); a folder that already
holds ``candidates.json`` is read as it is. Writes one .rrd (``--out``) and serves it in the Rerun web viewer on a free port (``--no-open``:
only prints ``rerun <file.rrd>``). Nothing here touches the arm, rackq or arm-hold: the replay is ``--plan-only`` (files and step 1's frame).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path("/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real")
PLANNER_PYTHON = Path("/home/bam/bam_ws-armhold/src/dev/bam_rack_twin/.venv/bin/python")
# WHY a lane's tree by default: full_arm_pan.solve_all landed on bam_ws origin/main (1419ec865) but the arm's pinned runtime (and the
# local main checkout) predate it; its bam_rack_twin is otherwise byte-identical to the pin 4b23f0061's. Drop this once the pin moves.
PLANNER_SRC = next((p for p in (Path("/home/bam/bam_ws-worktrees/grasp-candidate-viewer-ik/src/dev/bam_rack_twin"),) if p.is_dir()), None)
CACHE = Path.home() / ".cache" / "robot_dashboards" / "repick_candidates"
EXTRACT = Path(__file__).with_name("bam_repick_extract.py")


def refused(run: Path) -> bool:
    """The run's static preflight refused (pick_loop.json preflight_static.met false)."""
    try:
        report = json.loads((run / "pick_loop.json").read_text())
    except (OSError, ValueError):
        return False
    return "--plan-only" in report.get("argv", []) and (report.get("preflight_static") or {}).get("met") is False


def newest_refused(root: Path = RUNS) -> Path:
    runs = sorted(root.glob("pick_loop_full_arm_repick_plan_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        if refused(run):
            return run
    raise SystemExit(f"no refused --plan-only repick run under {root}")


def extract(run: Path, *, python: Path, src: Path | None, fresh: bool) -> Path:
    out = CACHE / run.name
    if (out / "candidates.json").exists() and not fresh:
        print(f"[repick_candidates] cached: {out} (--fresh recomputes)", flush=True)
        return out
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    if src is not None:
        env["PYTHONPATH"] = str(src)
    print(f"[repick_candidates] recomputing {run.name} with {python}" + (f" (bam_rack_twin from {src})" if src else ""), flush=True)
    started = time.monotonic()
    done = subprocess.run([str(python), str(EXTRACT), str(run), str(out)], env=env, capture_output=True, text=True)
    (CACHE / f"{run.name}.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0 or not (out / "candidates.json").exists():
        sys.stderr.write(done.stdout[-3000:] + done.stderr[-3000:])
        raise SystemExit(f"[repick_candidates] the extract failed (exit {done.returncode}); log: {CACHE / f'{run.name}.log'}")
    print(f"[repick_candidates] {done.stdout.strip().splitlines()[-1]} in {time.monotonic() - started:.0f} s", flush=True)
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_dashboards.repick_candidates", description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="*", type=Path, help="run folders (pick_loop.json) or candidates folders; default: the newest refusal")
    parser.add_argument("--planner-python", type=Path, default=PLANNER_PYTHON)
    parser.add_argument("--planner-src", type=Path, default=PLANNER_SRC,
                        help="a bam_rack_twin source dir put first on the planner's PYTHONPATH (needs full_arm_pan.solve_all)")
    parser.add_argument("--fresh", action="store_true", help="recompute even when the cache has the run")
    parser.add_argument("--out", type=Path, help="the .rrd (default: next to the first look's candidates)")
    parser.add_argument("--no-open", action="store_true", help="write the .rrd and print how to open it; serve nothing")
    arguments = parser.parse_args(argv)

    import robot_dashboards as dash
    from robot_dashboards.repick_candidates import looks_ticks

    inputs = arguments.inputs or [newest_refused()]
    folders = []
    for path in inputs:
        path = path.resolve()
        if path.is_file():
            path = path.parent
        if (path / "candidates.json").exists():
            folders.append(path)
        elif (path / "pick_loop.json").exists():
            folders.append(extract(path, python=arguments.planner_python, src=arguments.planner_src, fresh=arguments.fresh))
        else:
            raise SystemExit(f"{path}: neither a run folder (pick_loop.json) nor a candidates folder (candidates.json)")
    ticks = looks_ticks(folders)
    out = arguments.out or (folders[0] / "grasp_candidates.rrd")
    dash.save(out, "grasp_candidates", ticks=ticks)
    print(f"[repick_candidates] {len(ticks) - 1} solutions over {len(folders)} look(s) -> {out}\n  open it: rerun {out}", flush=True)
    if arguments.no_open:
        return 0
    # the Rerun web viewer on free ports, serving this .rrd (rerun --serve-web), until Ctrl-C
    rerun = Path(sys.executable).with_name("rerun")
    web, grpc = free_port(), free_port()
    viewer = subprocess.Popen([str(rerun), "--serve-web", "--web-viewer-port", str(web), "--port", str(grpc), str(out)])
    print(f"  web viewer: http://127.0.0.1:{web}/?url=rerun%2Bhttp://127.0.0.1:{grpc}/proxy   (Ctrl-C stops it)", flush=True)
    try:
        return viewer.wait()
    except KeyboardInterrupt:
        viewer.terminate()
        try:
            viewer.wait(timeout=5)
        except subprocess.TimeoutExpired:
            viewer.kill()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Real repick sessions in Rerun, on the pick_and_lift layout: one line from a run folder to a web viewer.

    python -m robot_dashboards.repick_runs <run folder> [<run folder> ...] [--rebuild] [--no-serve] [--web-port N]

Each run folder (``pick_loop_v1 --robot full_arm --mode repick``) is recorded by data_recorder's own reader
(``data_recorder.adapters.repick``: schema data-recorder/1, domain ``real``) into ``<run folder>/run.rrd`` with the
``pick_and_lift`` layout inside, ``profile.json`` (sppm-time-profile/1) beside it, and the other standard layouts for the same
recording as blueprint files in ``<run folder>/layouts/`` (``review.rbl``: data_recorder's A->B review; ``cell.rbl``: its
default cell view). Then one Rerun web viewer serves every recording on 127.0.0.1 (a free port, never 9090 / 9877, the live
recorder's) and the URL is printed; nothing is opened or fronted. Stop it with ``kill <pid>`` (printed).

Switch layouts: drag a ``layouts/*.rbl`` file onto the viewer (same application id, ``data_recorder``). Live: the same paths
take a stream - the data-recorder service (producers sending through ``data_recorder.tap.Publisher``) or
``dash.stream("pick_and_lift")``; see docs/pick_and_lift.md.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ARM_JOINTS = ("revolute_3", "revolute_6", "revolute_7", "revolute_11", "revolute_14", "revolute_17", "revolute_5")
DEVICES = {"can_12": ("torque", "temp_c"), "can_13": ("torque", "temp_c"), "can_14": ("torque", "temp_c"),
           "can_15": ("torque", "temp_c"), "can_16": ("torque", "temp_c"), "can_17": ("gap_mm", "torque", "temp_c")}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _layout(span: tuple[float, float] | None = None):
    """pick_and_lift's layout for bam_fb_v2, its 3D view framed on the cell (base_link: the arm hangs, z up), the lanes on
    the run's whole ``span``."""
    import numpy as np

    from robot_dashboards.dashboards import pick_and_lift
    from robot_dashboards.dashboards._motion_state_helpers import eye

    view = eye(np.array([[-0.45, -0.35, -0.80], [0.30, 0.40, 0.05]]))

    def layout(joints, devices, cameras, videos, names=None):
        ordered = [j for j in ARM_JOINTS if j in joints] + sorted(set(joints) - set(ARM_JOINTS))
        return pick_and_lift.layout(ordered, devices, cameras or (pick_and_lift.CAMERA,), videos, names, eye=view, span=span)

    return layout


def build(folder: Path, rebuild: bool = False) -> Path:
    from data_recorder.adapters import repick
    from data_recorder.blueprint import default_blueprint, review_blueprint
    from data_recorder.schema import APPLICATION_ID

    out = folder / "run.rrd"
    newest = max((p.stat().st_mtime for p in folder.iterdir() if p.is_file() and p.name not in ("run.rrd", "profile.json")),
                 default=0.0)  # fmt: skip
    if rebuild or not out.exists() or out.stat().st_mtime < newest:
        started = time.monotonic()
        run = repick.read(folder)
        repick.convert(folder, out, blueprint=_layout((run.t0, run.t_end)), progress=lambda text: print(f"  {folder.name}: {text}", flush=True))
        print(f"  {folder.name}: wrote {out} ({out.stat().st_size / 1e6:.0f} MB) in {time.monotonic() - started:.0f} s", flush=True)
    layouts = folder / "layouts"
    layouts.mkdir(exist_ok=True)
    cameras = ("overhead_d435",)
    review_blueprint(urdf=True)(ARM_JOINTS, DEVICES, cameras, ()).save(APPLICATION_ID, str(layouts / "review.rbl"))
    default_blueprint(ARM_JOINTS, DEVICES, cameras, ()).save(APPLICATION_ID, str(layouts / "cell.rbl"))
    _layout(_span(folder))(ARM_JOINTS, DEVICES, cameras, ()).save(APPLICATION_ID, str(layouts / "pick_and_lift.rbl"))
    return out


def _span(folder: Path) -> tuple[float, float] | None:
    from data_recorder.adapters import repick

    try:
        run = repick.read(folder)
    except (OSError, ValueError):
        return None
    return run.t0, run.t_end


def serve(paths: list[Path], web_port: int | None = None) -> tuple[subprocess.Popen, str]:
    """One Rerun web viewer on 127.0.0.1 over ``paths``, detached; (process, URL)."""
    rerun = Path(sys.executable).with_name("rerun")
    web_port, grpc_port = web_port or _free_port(), _free_port()
    log_path = Path.home() / ".cache" / "robot_dashboards" / "repick_viewer.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")  # noqa: SIM115 - the child owns it
    process = subprocess.Popen([str(rerun), "--serve-web", "--bind", "127.0.0.1", "--web-viewer-port", str(web_port),
                                "--port", str(grpc_port), *map(str, paths)],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)  # fmt: skip
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", web_port)) == 0:
                break
        if process.poll() is not None:
            raise RuntimeError(f"rerun exited ({process.returncode}); see {log_path}")
        time.sleep(0.25)
    # WHY the url= parameter: the served page alone opens empty; it connects to the gRPC proxy holding the recordings
    from data_recorder.schema import viewer_url

    return process, viewer_url(grpc_port, web_port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_dashboards.repick_runs", description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="repick run folders (pick_loop_full_arm_repick_real_*)")
    parser.add_argument("--rebuild", action="store_true", help="rewrite run.rrd even when it is newer than the run's files")
    parser.add_argument("--no-serve", action="store_true", help="only write the .rrd files")
    parser.add_argument("--web-port", type=int, default=None, help="the web viewer's port (default: a free one)")
    args = parser.parse_args(argv)
    paths = []
    for folder in args.runs:
        folder = folder.expanduser().resolve()
        if not (folder / "attempts.jsonl").exists():
            parser.error(f"{folder} has no attempts.jsonl: not a repick run folder")
        paths.append(build(folder, args.rebuild))
        print(f"{folder.name}: {paths[-1]} · layouts in {folder / 'layouts'}", flush=True)
    if args.no_serve:
        return 0
    process, url = serve(paths, args.web_port)
    print(f"Rerun web viewer: {url}  (pid {process.pid}; stop it with: kill {process.pid})", flush=True)
    os._exit(0)  # WHY: leave the detached viewer running; nothing of ours must wait on it


if __name__ == "__main__":
    raise SystemExit(main())

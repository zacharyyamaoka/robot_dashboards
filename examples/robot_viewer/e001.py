"""The robot viewer on hardware_interface_agent's E001: the CAN 11 pendulum's +2° step on every backend, overlaid.

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/examples/robot_viewer/e001.py
    ... e001.py --sources real,mujoco_twin             # a tier: calibrated twin vs real
    ... e001.py --sources mujoco_frictionless,analytical,kinematic   # sims vs each other
    ... e001.py --save out.rrd                           # write the page instead of opening it

The data is the box's own: its tools/export_rerun.py `dataset()` (the reader behind site/data/rerun/E001-every-backend.rrd)
turns runs/E001-pendulum-step/traces.json into a robot_msgs Run, one Recording per backend; the description is the box's
assets/pendulum_can11.urdf. Nothing here opens a device.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from robot_dashboards import robot_viewer as rv

BOX = Path.home() / "hardware_interface_agent"


def e001_run(box: Path = BOX):
    """The box's Run, read by its own exporter (imported from its file, never copied)."""
    spec = importlib.util.spec_from_file_location("hwi_export_rerun", box / "tools" / "export_rerun.py")
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)  # type: ignore[union-attr]
    runs = box / "runs" / "E001-pendulum-step"
    data = export.dataset(json.loads((runs / "traces.json").read_text()), json.loads((runs / "evidence.json").read_text()))
    return data.runs[0], export.SOURCES


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--box", type=Path, default=BOX)
    parser.add_argument("--sources", help="comma-separated backends, in plot order (default: all six)")
    parser.add_argument("--save", type=Path, help="write the .rrd here instead of opening the viewer")
    parser.add_argument("--web", action="store_true", help="serve the web viewer instead of the desktop one")
    parser.add_argument("--tab", type=int, default=0, help="the tab to open on")
    args = parser.parse_args(argv)
    run, order = e001_run(args.box)
    sources = tuple(args.sources.split(",")) if args.sources else tuple(order)
    urdf = args.box / "assets" / "pendulum_can11.urdf"
    options = dict(sources=sources, title=run.title, active_tab=args.tab)
    if args.save:
        print(rv.save(args.save, urdf, run, **options))
        return 0
    rv.show(urdf, run, web=args.web, **options)
    if args.web:
        input("serving the web viewer; Enter stops it\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

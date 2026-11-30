"""The robot viewer, one recording per level: write the levels, serve them, open the web viewer on Contents.

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/examples/robot_viewer/levels.py fb_cell
    ... levels.py fb_cell --at front_right        # launch at one level: the arm and its parts, the same pages
    ... levels.py fb_cell --sources real,mujoco   # a comparison tier
    ... levels.py grip_ur5e | e001                # Grip's UR5e with three grippers; the CAN 11 pendulum, every backend
    ... levels.py fb_cell --no-browser            # print the viewer URL instead of opening a browser
    ... levels.py fb_cell --desktop               # the native viewer on the same served files
    ... levels.py fb_cell --no-serve              # write the files only (~/.cache/robot_viewer/<cell>/)

Ctrl+C stops both servers. Works from any cwd. fb_cell and grip_ur5e are real descriptions with SYNTHETIC backends
(demo_cells.py) and SYNTHETIC channels (below: a driver fault on one servo and its reset, a camera's exposure
configured and read back, the belt's identify call); e001 is hardware_interface_agent's real run and E002's records.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from robot_msgs.std import DiagnosticRecord, Header, LogRecord  # noqa: E402

from robot_dashboards import robot_viewer as rv  # noqa: E402
from robot_dashboards.robot_viewer.levels import DEFAULT_PORT  # noqa: E402

CACHE = Path.home() / ".cache" / "robot_viewer"


def synthetic_channels(description, run) -> dict[str, rv.Channels]:
    """SYNTHETIC channels for a demo cell: every part reports ok and operational; the second servo of the second arm
    faults at 2.6 s (MoteusFault.33) and is reset at 4.0 s; cameras are configured to 4 ms exposure at 1.5 s; a
    conveyor answers an identify dry run. Every message says SYNTHETIC."""
    tree = rv.parts_of(description)
    sources = list(run.recordings)
    out: dict[str, rv.Channels] = {}
    servos = [p for p, part in tree.leaves() if part.kind == "servo"]
    arms = [c.name for c in tree.children if c.kind == "group"]
    in_last_arm = [p for p in servos if arms and p.startswith(arms[-1] + "/")]
    faulty = set((in_last_arm or servos)[1:2])  # the second servo of the last arm
    for path, part in tree.leaves():
        dotted = path.replace("/", ".")

        def diag(t, level, code="", mode="operational", message="SYNTHETIC: reading", source="real"):
            return t, source, DiagnosticRecord(header=Header(stamp=t), path=dotted, level=level, code=code,
                                               message=message, mode=mode)  # fmt: skip

        diagnostics = [diag(0.0, "unknown", mode="initialization", message="SYNTHETIC: opened", source=s)
                       for s in sources] + [diag(0.12, "ok", source=s) for s in sources]  # fmt: skip
        logs = [(0.0, "real", LogRecord(header=Header(stamp=0.0), path=dotted, tick=0, level=20,
                                        message=f"SYNTHETIC: {part.name} open"))]  # fmt: skip
        events: list[tuple] = []
        settings: list[tuple] = []
        if path in faulty:
            diagnostics += [diag(2.6, "error", "MoteusFault.33", message="SYNTHETIC: motor driver fault"),
                            diag(4.0, "ok", mode="initialization", message="SYNTHETIC: resetting"),
                            diag(4.3, "ok", message="SYNTHETIC: after reset")]  # fmt: skip
            logs += [(2.6, "real", LogRecord(header=Header(stamp=2.6), path=dotted, tick=130, level=40,
                                             message="SYNTHETIC: fault 33 (motor driver) on read; torque off")),
                     (4.3, "real", LogRecord(header=Header(stamp=4.3), path=dotted, tick=215, level=20,
                                             message="SYNTHETIC: board restarted; stored config loaded"))]  # fmt: skip
            events += [(4.0, "INFO", "utility request: reset (Reset…, interrupts) from the operator"),
                       (4.3, "INFO", "utility answer: reset done (live settings back to the stored ones)")]
        if part.kind == "servo":
            settings = [(0.0, {"max_current_a": 20.0, "kp": 40.0, "kd": 1.2})]
        if part.kind == "camera":
            settings = [(0.0, {"exposure_time": 0.008, "auto_exposure": True}),
                        (1.52, {"exposure_time": 0.004, "auto_exposure": False})]
            events += [(1.5, "INFO", "configure: exposure_time 8 ms → 4 ms, auto_exposure off")]
        if part.kind == "conveyor":
            events += [(0.3, "INFO", "utility request: identify (Identify (jog)) dry run"),
                       (0.31, "INFO", "utility answer: identify dry run: would jog the belt 1 s")]
            settings = [(0.0, {"max_speed_m_s": 0.5})]
        out[path] = rv.Channels(diagnostics=diagnostics, logs=logs, events=events, settings=settings)
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cell", choices=("fb_cell", "grip_ur5e", "e001"))
    parser.add_argument("--at", help="launch at this level (a tree path, e.g. front_right)")
    parser.add_argument("--sources", help="comma-separated backends, in plot order")
    parser.add_argument("--out", type=Path, help="where the files go (default ~/.cache/robot_viewer/<cell>)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="the file server's port")
    parser.add_argument("--no-serve", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args(argv)
    sources = tuple(args.sources.split(",")) if args.sources else None
    out = args.out or CACHE / (args.cell + (f"-{args.at.replace('/', '.')}" if args.at else ""))
    if args.cell == "e001":
        import e001

        run, order = e001.e001_run()
        site = rv.save_levels(out, e001.BOX / "assets" / "pendulum_can11.urdf", run, channels=e001.e002_channels(),
                              sources=sources or tuple(order), at=args.at, port=args.port, title=run.title)  # fmt: skip
    else:
        import demo_cells

        description, run, urdf = demo_cells.build(args.cell)
        site = rv.save_levels(out, description, run, channels=synthetic_channels(description, run), sources=sources,
                              urdf=urdf, at=args.at, port=args.port)  # fmt: skip
    print(f"{len(site.files)} recordings ({len(site.levels)} levels + Contents) in {site.out_dir}")
    if not args.no_serve:
        rv.serve(site.out_dir, desktop=args.desktop, browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

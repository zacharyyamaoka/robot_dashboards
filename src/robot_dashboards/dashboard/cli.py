"""`robot-dashboard serve`: the one entry point to every run's data.

    robot-dashboard serve                         # every root data_recorder.runs.roots() lists (default /archive/datasets/runs)
    robot-dashboard serve --root /tmp/runs        # one root instead (repeat --root for several)
    robot-dashboard serve --port 8790 --no-browser
    robot-dashboard open-rerun <run id | run folder> [--layout joint_tracking]     # the backdoors, from the shell
    robot-dashboard open-foxglove <run id | run folder> [--layout joint_tracking]
    robot-dashboard catalog [--root DIR] [--web]       # Rerun 0.44's catalog over every run: the run table + our layouts
    robot-dashboard sppm <run folder | runs root> ... [--failures-only] [--dry-run]   # the SPPM viewer (layouts.sppm)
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
    for verb, what in (("open-rerun", "a run in the native Rerun viewer, drawn with a layout"),
                       ("open-foxglove", "a run's MCAP chunks in Foxglove desktop, plus the layout JSON to import")):
        sub_parser = sub.add_parser(verb, help=what)
        sub_parser.add_argument("run", help="a run id, or a run folder path")
        sub_parser.add_argument("--layout", default=None, help="a layout key (default: composed_robot)")
        sub_parser.add_argument("--root", type=Path, action="append", help="where to find the run id")
        sub_parser.add_argument("--dry-run", action="store_true", help="print what would open, open nothing")
    cat = sub.add_parser("catalog", help="Rerun's catalog as the run dashboard: sync run folders to .rrd, serve them")
    cat.add_argument("--root", type=Path, action="append", help="a runs root (default: data_recorder.runs.roots())")
    cat.add_argument("--out", type=Path, default=None, help="the catalog folder (default ~/.cache/robot-dashboard/catalog)")
    cat.add_argument("--port", type=int, default=None, help="the catalog server's port (default: a free one)")
    cat.add_argument("--web", action="store_true", help="also serve the web viewer, pointed at the catalog")
    cat.add_argument("--sync-only", action="store_true", help="convert and write layouts, start nothing")
    cat.add_argument("--rebuild", action="store_true", help="convert every run again (after a converter change)")
    cat.add_argument("--use-cases", default=None, help="per-run dashboards logged into each run: trajectory_comparison,"
                     "robot_state (default: both) or none")  # fmt: skip
    tc = sub.add_parser("traj-compare", help="traj_compare's dataset report + runs workbench from run folders")
    tc.add_argument("--root", type=Path, action="append", help="a runs root (default: data_recorder.runs.roots())")
    tc.add_argument("--deployment", default=None, help="only this deployment (default: one site per deployment)")
    tc.add_argument("--out", type=Path, required=True, help="where the sites go")
    tc.add_argument("--no-workbench", action="store_true", help="the dataset report only")
    sp = sub.add_parser("sppm", help="the SPPM viewer: each run in its back end's layout + Recent failures, in Rerun")
    sp.add_argument("paths", type=Path, nargs="+", help="SPPM run folders, or roots that hold them")
    sp.add_argument("--out", type=Path, default=None, help="where the .rrd files go (default: the dashboard cache)")
    sp.add_argument("--failures-only", action="store_true", help="only the Recent failures preset across the runs")
    sp.add_argument("--limit", type=int, default=50, help="failure clips at most (newest)")
    sp.add_argument("--dry-run", action="store_true", help="write the files, print the viewer command, open nothing")
    lb = sub.add_parser("lichtblick", help="Lichtblick (open-source Foxglove, no sign-in) for the Foxglove backdoor")
    lb.add_argument("action", choices=("fetch", "status"), help="fetch: download the pinned release once; status: where")
    lb.add_argument("--archive", type=Path, default=None, help="use this lichtblick-web.tar.gz instead of downloading")
    args = parser.parse_args(argv)

    if args.command == "lichtblick":
        from robot_dashboards import lichtblick

        return lichtblick.main(args)

    from data_recorder import runs as recorder

    if args.command == "sppm":
        return _sppm(args)
    if args.command in ("open-rerun", "open-foxglove"):
        return _open(args)
    if args.command == "traj-compare":
        from collections import defaultdict

        from robot_dashboards import traj_compare_views
        from robot_dashboards.dashboard import catalog

        groups: dict[str, list] = defaultdict(list)
        for entry in catalog.entries(args.root or recorder.roots()):
            if entry.status == "done":
                groups[str(entry.manifest.get("deployment") or "runs")].append(entry)
        for deployment, entries in sorted(groups.items()):
            if args.deployment and deployment != args.deployment:
                continue
            out = args.out / deployment
            try:
                index = (traj_compare_views.write_dataset_site(entries, out / "site", deployment) if args.no_workbench
                         else traj_compare_views.write_workbench(entries, out, deployment))  # fmt: skip
                print(f"{deployment}: {index}")
            except ValueError as error:
                print(f"{deployment}: skipped ({error})")
        return 0
    if args.command == "catalog":
        from robot_dashboards import rerun_catalog

        return rerun_catalog.main(args)

    from robot_dashboards.dashboard.server import start

    roots = args.root or recorder.roots()
    app = start(roots, host=args.host, port=args.port)
    print(f"Robot Dashboard: {app.url}")
    if app.lichtblick_url:
        print(f"Lichtblick (Open in Foxglove's no-sign-in link): {app.lichtblick_url}")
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


def _sppm(args: argparse.Namespace) -> int:
    """Every SPPM run under `paths` in its back end's layout, plus the Recent failures preset, opened in one Rerun."""
    import json
    import subprocess

    from robot_dashboards.dashboard import catalog
    from robot_dashboards.dashboard.server import CACHE
    from robot_dashboards.layouts import sppm
    from robot_dashboards.robot_viewer.serve import _rerun

    entries = [e for e in catalog.entries([p.expanduser() for p in args.paths])
               if e.manifest.get("backend") in sppm.BACKENDS and (e.path / "events.jsonl").is_file()]  # fmt: skip
    if not entries:
        print(f"no SPPM run folders under {[str(p) for p in args.paths]}", file=sys.stderr)
        return 1
    out = (args.out or CACHE / "sppm").expanduser()
    files, notes = [], {}
    if not args.failures_only:
        for entry in entries:
            rrd = out / f"{entry.run_id}.{sppm.key_for(entry.manifest['backend'])}.rrd"
            notes[entry.run_id] = sppm.save(rrd, [entry])
            files.append(rrd)
    failures = out / f"recent-failures-{catalog.cache_key(entries)}.rrd"
    clips = sppm.save_failures(failures, runs=[e.path for e in entries], limit=args.limit)
    files.insert(0, failures)
    argv = [_rerun(), "--new", *map(str, files)]
    print(json.dumps({"runs": len(entries), "failure_clips": len(clips), "files": [str(f) for f in files],
                      "notes": {k: v for k, v in notes.items() if v}}, indent=1))  # fmt: skip
    if args.dry_run:
        print(" ".join(argv))
        return 0
    subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def _open(args: argparse.Namespace) -> int:
    """The backdoors from the shell: the same files the dashboard's buttons open (Zach: one-line launchers)."""
    import json
    import subprocess

    from robot_dashboards import layouts
    from robot_dashboards.dashboard import catalog, render
    from robot_dashboards.dashboard.server import CACHE
    from robot_dashboards.robot_viewer.serve import _rerun

    given = Path(args.run).expanduser()
    entries = catalog.entries([given]) if (given / "run.json").is_file() else catalog.selection_of([args.run], args.root)
    layout = layouts.get(args.layout or layouts.DEFAULT)
    if args.command == "open-rerun":
        rrd, facts = render.rerun_page(layout, entries, CACHE)
        argv = [_rerun(), "--new", str(rrd)]
        print(json.dumps({"rrd": str(rrd), "layout": layout.key, "notes": facts.get("notes", [])}))
    else:
        export = render.foxglove_export(layout, entries[0], CACHE.parent / "foxglove")
        argv = export["argv"]
        print(json.dumps({k: export[k] for k in ("layout", "mcaps", "problems")}, indent=1))
        print(export["how"])
    if args.dry_run:
        print(" ".join(argv))
        return 0
    subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())

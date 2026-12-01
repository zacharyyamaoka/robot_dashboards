"""Rerun's catalog as the run dashboard: run folders -> .rrd per run, one dataset per robot, our layouts as blueprints.

    robot-dashboard catalog                      # sync every root, start the catalog server (127.0.0.1), print links
    robot-dashboard catalog --root /tmp/runs --web   # another root; also serve the web viewer

What it builds (the Rerun trial of 2026-11-30, reports/foxglove-rerun-as-dashboard-2026-11-30.html, recommended this):

- **One .rrd per run** (`run_rrd`): the composed robot viewer's data for that run, as ONE source named `run` (so one
  blueprint fits every run of a robot), its events as text logs on `/events/<name>`, `recording_id = run_id`, the
  recording named after the run, and every run.json field plus per-event counts as recording properties (`run:*`),
  which become the catalog table's columns. Angles in degrees (robot_viewer's rule). Derived and regenerable: the
  run folder stays the record; .rrd files live in `~/.cache/robot-dashboard/catalog/<dataset>/`.
- **One dataset per robot** (its deployment, else its robot): a robot's runs share joints and topics, so the layouts
  registered on its dataset fit every run in it.
- **Layouts as blueprints**: `composed_robot` (robot_viewer's own page, the default), and the layout spec's
  `joint_tracking` and `events_timeline` mapped onto the same entities; plus a runs-table blueprint.
- **The server is Rerun 0.44** in its own pinned env (`ensure_env`): 0.40, the version every package here writes,
  ignores registered blueprints and has no layout switcher. The shared 0.40 pin is not moved by this (a cross-repo
  call); 0.44 reads the 0.40 files. Registration runs in that env (`rerun_catalog_register.py`, stdlib + rerun 0.44).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP = "robot_runs"
SOURCE = "run"  # the one source name in a catalog .rrd: a blueprint names it, so every run of a robot fits one blueprint
CATALOG_DIR = Path(os.environ.get("ROBOT_DASHBOARD_CATALOG", Path.home() / ".cache" / "robot-dashboard" / "catalog"))
RERUN_VERSION = "0.44.0"
ENV = Path(os.environ.get("ROBOT_DASHBOARD_RERUN_ENV", Path.home() / ".local" / "share" / "robot-dashboard" /
                          f"rerun-{RERUN_VERSION.rsplit('.', 1)[0]}"))  # fmt: skip
REGISTER = Path(__file__).with_name("rerun_catalog_register.py")
CATALOG_LAYOUTS = ("composed_robot", "joint_tracking", "events_timeline")
EVENT_WARN = re.compile(r"fault|fail|error|abort|estop|collision", re.I)


def dataset_of(entry: Any) -> str:
    """The dataset a run belongs to: its deployment, else its robot (a Rerun dataset name: [a-z0-9_])."""
    name = entry.manifest.get("deployment") or entry.manifest.get("robot") or "unsorted"
    return re.sub(r"[^a-z0-9_]+", "_", str(name).lower()).strip("_") or "unsorted"


# ── one run -> one .rrd ────────────────────────────────────────────────────────────────────────────────────────


def _properties(entry: Any, events: list[dict]) -> dict[str, Any]:
    from robot_dashboards.dashboard import catalog

    row = catalog.row(entry)
    m = entry.manifest
    props: dict[str, Any] = {
        "name": row["name"], "kind": m.get("kind"), "deployment": m.get("deployment"), "robot": m.get("robot"),
        "backend": m.get("backend"), "status": entry.status, "started_utc": m.get("started_utc"),
        "duration_s": row["duration_s"], "size_mb": row["size_mb"], "keep": bool(m.get("keep")), "host": m.get("host"),
        "git_sha": (m.get("git") or {}).get("sha"), "fault": row["fault"], "n_events": len(events),
    }  # fmt: skip
    for key, value in sorted((m.get("tags") or {}).items()):
        props[f"tag_{re.sub(r'[^A-Za-z0-9_]+', '_', key)}"] = str(value)
    counts: dict[str, int] = defaultdict(int)
    for event in events:
        counts[event["name"]] += 1
    for name, n in sorted(counts.items()):
        props[f"n_{re.sub(r'[^A-Za-z0-9_]+', '_', name)}"] = n
    # WHY drop missing: a property column reads null as missing already; an empty string would look like a value
    return {k: v for k, v in props.items() if v is not None}


def _events(entry: Any) -> list[dict]:
    path = entry.path / "events.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def run_rrd(entry: Any, out: Path) -> Path:
    """Write one run as a catalog .rrd (module docstring). Raises when the run holds nothing to draw."""
    import rerun as rr

    from robot_dashboards import robot_viewer as rv
    from robot_dashboards.dashboard import catalog

    description, run, urdf, notes, drawn = catalog.robot_run([entry])
    recordings = dict(run.recordings)
    single = rv.run_of({SOURCE: recordings[drawn[0][1]].streams}, name=entry.run_id,
                       titles={SOURCE: str(entry.manifest.get("backend") or "")})  # fmt: skip
    colour = rv.NAMED_COLOURS.get(str(entry.manifest.get("backend")), rv.NAMED_COLOURS["real"])
    events = _events(entry)
    t0 = _t0(entry)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.rrd")
    rec = rr.RecordingStream(APP, recording_id=entry.run_id)
    rec.save(str(tmp))
    rec.send_recording_name(str(entry.manifest.get("name") or entry.run_id))
    rec.send_property("run", rr.AnyValues(**_properties(entry, events)))
    # WHY no blueprint inside: a recording's own blueprint overrides the dataset's registered default, and the 0.44
    # layout switcher then shows "<unnamed>" (measured 2026-11-30); the catalog's composed_robot is the default instead
    rv._fill(rec, description, single, {"urdf": urdf, "colours": {SOURCE: colour}})
    from robot_msg_viz import TIMELINE

    for event in events:
        rec.set_time(TIMELINE, duration=float(event.get("start", 0.0)) - t0)
        fields = event.get("fields") or {}
        text = event["name"] + (f"  {json.dumps(fields, separators=(', ', ': '))}" if fields else "")
        level = "WARN" if EVENT_WARN.search(event["name"]) or EVENT_WARN.search(json.dumps(fields)) else "INFO"
        rec.log(f"/events/{re.sub(r'[^A-Za-z0-9_]+', '_', event['name'])}", rr.TextLog(text, level=level))
    rec.flush()
    rec.disconnect()
    tmp.replace(out)
    return out


def _t0(entry: Any) -> float:
    """The run's first log time: robot_viewer starts each run at 0 (catalog.robot_run), the events must too."""
    from robot_dashboards.dashboard import catalog

    streams = catalog.read(entry)
    starts = [float(t[0]) for t, _ in streams.topics.values() if len(t)]
    return min(starts) if starts else 0.0


# ── layouts as blueprints, per dataset ─────────────────────────────────────────────────────────────────────────


def _catalog_resolver(tree: Any):
    """A layout series -> robot_viewer's entity for it in a catalog .rrd (`/robot/<part>/<signal>[/<finger>]/run`,
    the command at `…/command`); None for a series robot_viewer does not draw."""
    from robot_msg_viz._engine import part as _entity

    from robot_dashboards.layouts import base_field

    joints = tree.joint_parts()

    def resolve(series: Any, joint_names: Sequence[str]) -> str | None:
        signal = base_field(series.field)
        if signal not in ("position", "velocity", "effort") or series.index is None or series.index >= len(joint_names):
            return None
        joint = joint_names[series.index]
        if joint not in joints:
            return None
        path, part = joints[joint]
        leaf = f"/{_entity(joint)}" if part.kind == "gripper" else ""
        who = "command" if series.label.startswith("command") else SOURCE
        return f"/robot/{path}/{signal}{leaf}/{who}"

    return resolve


def blueprints(entries: Sequence[Any], out_dir: Path) -> list[dict[str, Any]]:
    """Write the catalog layouts for one dataset's runs as .rbl files; returns [{name, path, default}]."""
    import rerun.blueprint as rrb

    from robot_dashboards import layouts
    from robot_dashboards import robot_viewer as rv
    from robot_dashboards.dashboard import catalog
    from robot_dashboards.layouts import rerun as layout_rerun
    from robot_dashboards.layouts import spec as L
    from robot_dashboards.robot_viewer.tree import parts_of

    out_dir.mkdir(parents=True, exist_ok=True)
    sample = list(entries[:1])
    info = layouts.inputs_of(sample)
    description, run, urdf, _, drawn = catalog.robot_run(sample)
    single = rv.run_of({SOURCE: dict(run.recordings)[drawn[0][1]].streams}, name="layout")
    tree = parts_of(description)
    resolve = _catalog_resolver(tree)
    names_by_topic = {t.topic: t.joints for t in info.topics}
    written = []
    _, page = rv.recording(description, single, urdf=urdf, application_id=APP)
    target = out_dir / "composed_robot.rbl"
    page.save(APP, str(target))
    written.append({"name": "composed_robot", "path": str(target.resolve()), "default": True})

    def entity(series: Any) -> str | None:
        return resolve(series, names_by_topic.get(series.topic, ()))

    def catalog_node(node: Any) -> Any:
        """The spec with what a catalog .rrd does not hold (raw messages) left out; events point at /events."""
        if isinstance(node, L.RawMessages):
            return None
        if isinstance(node, L.Split):
            kids = tuple(k for c in node.children if (k := catalog_node(c)) is not None)
            return None if not kids else (kids[0] if len(kids) == 1 else L.Split(node.direction, kids))
        if isinstance(node, L.Tabs):
            pages = tuple((t, k) for t, c in node.tabs if (k := catalog_node(c)) is not None)
            return L.Tabs(pages) if pages else None
        return node

    for key in CATALOG_LAYOUTS[1:]:
        layout = layouts.get(key)
        if layout.ready(info):
            continue
        node = catalog_node(layout.spec(info))
        if node is None:
            continue
        target = out_dir / f"{key}.rbl"
        rrb.Blueprint(layout_rerun.blueprint_of(node, entity=entity), collapse_panels=True).save(APP, str(target))
        written.append({"name": key, "path": str(target.resolve()), "default": False})
    return written


# ── sync: every run under the roots -> the catalog folder ──────────────────────────────────────────────────────


@dataclass
class Plan:
    """What `sync` did and what the server needs: datasets (name -> folder), their layouts, and per-run results."""

    out: Path
    datasets: dict[str, Path] = field(default_factory=dict)
    layouts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    written: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {"out": str(self.out), "datasets": {k: str(v) for k, v in self.datasets.items()},
                "layouts": self.layouts, "written": self.written, "kept": self.kept, "skipped": self.skipped,
                "removed": self.removed}  # fmt: skip


def sync(roots: Sequence[Path] | None = None, out: Path | None = None, rebuild: bool = False) -> Plan:
    """Bring the catalog folder in step with the run roots: a .rrd for each new or changed run, blueprints per dataset,
    and the .rrd of a run that is gone removed (only files this module wrote, under `out`)."""
    from robot_dashboards.dashboard import catalog

    out = Path(out or CATALOG_DIR)
    plan = Plan(out)
    by_dataset: dict[str, list[Any]] = defaultdict(list)
    for entry in catalog.entries(roots):
        by_dataset[dataset_of(entry)].append(entry)
    alive: set[Path] = set()
    for dataset, entries in sorted(by_dataset.items()):
        folder = out / dataset
        drawable = []
        for entry in entries:
            target = folder / f"{entry.run_id}.rrd"
            alive.add(target)
            if not rebuild and target.is_file() and target.stat().st_mtime >= entry.last_change:
                plan.kept.append(entry.run_id)
                drawable.append(entry)
                continue
            try:
                run_rrd(entry, target)
                plan.written.append(entry.run_id)
                drawable.append(entry)
            except Exception as error:  # a run with nothing to draw (no joints, unreadable): said, not converted
                plan.skipped[entry.run_id] = f"{type(error).__name__}: {error}"
        if drawable:
            plan.datasets[dataset] = folder
            plan.layouts[dataset] = blueprints(drawable, out / "_blueprints" / dataset)
    for stale in out.glob("*/*.rrd"):
        if stale not in alive and not stale.parent.name.startswith("_"):
            stale.unlink()
            plan.removed.append(stale.stem)
    return plan


# ── the pinned 0.44 env and the server ─────────────────────────────────────────────────────────────────────────


def ensure_env(env: Path | None = None) -> Path:
    """The pinned Rerun 0.44 env (its `rerun` server + viewer and the catalog SDK); created with uv on first use."""
    env = Path(env or ENV)
    rerun = env / "bin" / "rerun"
    python = env / "bin" / "python"
    if rerun.exists() and python.exists():
        return env
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    subprocess.run([uv, "venv", "-q", "--python", "3.12", str(env)], check=True)
    subprocess.run([uv, "pip", "install", "-q", f"rerun-sdk[catalog]=={RERUN_VERSION}"], check=True,
                   env={**os.environ, "VIRTUAL_ENV": str(env)})  # fmt: skip
    return env


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, timeout: float = 30.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError(f"nothing answered on 127.0.0.1:{port} within {timeout:.0f} s")


@dataclass
class Served:
    url: str
    server: subprocess.Popen
    web: subprocess.Popen | None
    web_url: str | None
    registered: dict[str, Any]

    def stop(self) -> None:
        import signal

        for proc in (self.web, self.server):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def serve(plan: Plan, *, port: int | None = None, web: bool = False, web_port: int | None = None,
          env: Path | None = None) -> Served:  # fmt: skip
    """Start `rerun server` (0.44, 127.0.0.1 only) over the plan's datasets, register the layouts, and optionally the
    web viewer pointed at it. WHY --host 127.0.0.1: the built-in catalog otherwise listens on 0.0.0.0 (trial)."""
    if not plan.datasets:
        raise ValueError(f"no runs to serve under {plan.out} (skipped: {plan.skipped or 'none'})")
    env = ensure_env(env)
    port = port or _free_port()
    argv = [str(env / "bin" / "rerun"), "server", "--host", "127.0.0.1", "-p", str(port)]
    for name, folder in plan.datasets.items():
        argv += ["-d", f"{name}={folder}"]
    server = subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"rerun+http://127.0.0.1:{port}"
    try:
        _wait_port(port)
        job = plan.out / "_register.json"
        job.write_text(json.dumps({"url": url, "layouts": plan.layouts}))
        done = subprocess.run([str(env / "bin" / "python"), str(REGISTER), str(job)], capture_output=True, text=True,
                              timeout=180)  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(f"registering layouts failed: {done.stderr[-2000:]}")
        registered = json.loads(done.stdout.strip().splitlines()[-1])
    except Exception:
        Served(url, server, None, None, {}).stop()
        raise
    proc = web_url = None
    if web:
        web_port = web_port or _free_port()
        proc = subprocess.Popen([str(env / "bin" / "rerun"), "--serve-web", "--web-viewer", "--bind", "127.0.0.1",
                                 "--web-viewer-port", str(web_port), "--port", str(_free_port())],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        _wait_port(web_port)
        from urllib.parse import quote

        web_url = f"http://127.0.0.1:{web_port}/?url={quote(url, safe='')}"
    return Served(url, server, proc, web_url, registered)


def main(args: Any) -> int:
    """`robot-dashboard catalog`: sync, serve, print the links, block until Ctrl+C or SIGTERM."""
    import signal

    from data_recorder import runs as recorder

    roots = args.root or recorder.roots()
    plan = sync(roots, args.out, rebuild=args.rebuild)
    print(f"catalog: {len(plan.written)} written, {len(plan.kept)} unchanged, {len(plan.skipped)} skipped, "
          f"{len(plan.removed)} removed -> {plan.out}")  # fmt: skip
    for run_id, why in plan.skipped.items():
        print(f"  skipped {run_id}: {why}")
    if args.sync_only:
        print(json.dumps(plan.as_json(), indent=1))
        return 0
    served = serve(plan, port=args.port, web=args.web)
    env = ensure_env()
    counts = {k: len(list(v.glob("*.rrd"))) for k, v in plan.datasets.items()}
    print("datasets: " + ", ".join(f"{k} ({n} runs)" for k, n in counts.items()))
    print(f"layouts: {json.dumps(served.registered)}")
    print(f"catalog: {served.url}")
    print(f"native viewer: {env / 'bin' / 'rerun'} {served.url}")
    if served.web_url:
        print(f"web viewer: {served.web_url}")

    def _stop(*_: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        while served.server.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        served.stop()
    return 0


__all__ = ["APP", "CATALOG_DIR", "ENV", "Plan", "Served", "blueprints", "dataset_of", "ensure_env", "run_rrd", "serve",
           "sync"]

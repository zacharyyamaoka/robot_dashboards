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

import contextlib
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
# per-run use-case dashboards whose data is logged into each run's .rrd (their own logger), each a named blueprint
USE_CASES = ("trajectory_comparison", "robot_state", "robot_tree")
# WHY these names: they are what the 0.44 layout drop-down shows; Zach reads them there ("view as the composed robot,
# then switch to any of the other robot dashboards views per run"), so they are said the way he says them
TITLES = {"composed_robot": "Composed robot", "joint_tracking": "Joint tracking", "events_timeline": "Events",
          "trajectory_comparison": "Trajectory comparison (command vs measured)", "robot_state": "Robot state (10 Hz)",
          "robot_tree": "Robot tree (per level)"}
# WHY 10 Hz for robot_state in the catalog: it logs its whole live page per tick (a 150 s, 50 Hz soak: 7500 ticks,
# 54 s, 31 MB of .rrd, measured 2026-11-30), while the same run's full-rate joints are already in the composed page.
# Its name says the rate, so the page never passes 10 Hz off as the recording rate.
TICK_HZ = {"robot_state": 10.0}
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


def run_rrd(entry: Any, out: Path, use_cases: Sequence[str] = USE_CASES) -> Path:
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
    # WHY: since run/1.2, events.jsonl holds epoch seconds and read_messages the run's own clock (0 at t0_epoch)
    epoch = float(entry.manifest.get("t0_epoch") or 0.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.rrd")
    rec = rr.RecordingStream(APP, recording_id=entry.run_id)
    rec.save(str(tmp))
    rec.send_recording_name(str(entry.manifest.get("name") or entry.run_id))
    rec.send_property("run", rr.AnyValues(**_properties(entry, events)))
    # WHY no blueprint inside: a recording's own blueprint overrides the dataset's registered default, and the 0.44
    # layout switcher then shows "<unnamed>" (measured 2026-11-30); the catalog's composed_robot is the default instead
    composed = _Writer(rec, None)
    rv._fill(composed, description, single, {"urdf": urdf, "colours": {SOURCE: colour}})
    worlds = {"composed_robot": composed.world}
    from robot_msg_viz import TIMELINE

    worlds.update(_log_use_cases(rec, entry, use_cases, _world_file(out).parent))
    for event in events:
        rec.set_time(TIMELINE, duration=float(event.get("start", 0.0)) - epoch - t0)
        fields = event.get("fields") or {}
        text = event["name"] + (f"  {json.dumps(fields, separators=(', ', ': '))}" if fields else "")
        level = "WARN" if EVENT_WARN.search(event["name"]) or EVENT_WARN.search(json.dumps(fields)) else "INFO"
        rec.log(f"/events/{re.sub(r'[^A-Za-z0-9_]+', '_', event['name'])}", rr.TextLog(text, level=level))
    rec.flush()
    rec.disconnect()
    tmp.replace(out)
    _world_file(out).parent.mkdir(parents=True, exist_ok=True)
    _world_file(out).write_text(json.dumps({k: sorted(v) for k, v in worlds.items()}))
    return out


def _world_file(rrd: Path) -> Path:
    """Where `run_rrd` records which /world subtrees each page wrote (beside the dataset folder, not in it: the server
    loads every file in a dataset folder)."""
    return rrd.parent.parent / "_worlds" / rrd.parent.name / f"{rrd.stem}.json"


def _worlds_of(rrds: Sequence[Path]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = defaultdict(set)
    for rrd in rrds:
        try:
            for key, subtrees in json.loads(_world_file(rrd).read_text()).items():
                found[key] |= set(subtrees)
        except (OSError, ValueError):
            continue
    return found


def _use_cases_for(entry: Any) -> list[str]:
    from robot_dashboards import layouts

    info = layouts.inputs_of([entry])
    return [key for key in USE_CASES if layouts.get(key).ready(info) is None]


def _tree_of(entry: Any) -> Any:
    """robot_model_viz's Node tree for a run (its node_of), the run's attached URDF as the description when run.json
    names none; None when it cannot build one (said by the layout's absence)."""
    from robot_dashboards.dashboard import catalog

    try:
        from robot_model_viz.runs import node_of

        urdf = catalog.urdf_of(entry)
        return node_of(entry, description=None if entry.manifest.get("description") or urdf is None else str(urdf))
    except Exception:
        return None


def _log_use_cases(rec: Any, entry: Any, wanted: Sequence[str] = USE_CASES,
                   rbl_dir: Path | None = None) -> dict[str, set[str]]:  # fmt: skip
    """Each per-run use-case dashboard this run can feed, logged into the run's own recording with the dashboard's own
    logger (robot_dashboards.viewers.rerun._write), so its registered blueprint draws this run.

    WHY one recording, not a recording per dashboard: a catalog segment is one recording, and the drop-down switches
    blueprints over it. Entity overlap measured 2026-11-30: robot_state shares nothing with the composed page;
    trajectory_comparison writes the same URDF arm at /world/run/robot with the same measured joints (identical data)."""
    import robot_dashboards as dash
    from robot_dashboards.layouts.usecases import ADAPTERS
    from robot_dashboards.viewers.rerun import _write

    done: dict[str, set[str]] = {}
    if "robot_tree" in wanted and (node := _tree_of(entry)) is not None:
        from robot_model_viz.rerun.navigation import levels, log_navigation
        from robot_model_viz.rerun.registry import view

        writer = _Writer(rec, "robot_tree")
        found = levels(node)
        # WHY no links: the levels viewer's Contents links name `serve_levels`' page files; in the catalog its tab strip
        # is the navigation, so Contents is a plain table of contents
        log_navigation(writer, found, lambda tab: "")
        view(node.key).log(writer, found[0].origin, node)
        done["robot_tree"], done["robot_tree#written"] = writer.world, writer.written
    for key in _use_cases_for(entry):
        if key not in wanted:
            continue
        ticks = ADAPTERS[key][0]([entry])
        if key in TICK_HZ and len(ticks) > 1 and ticks[0][0] is not None:
            keep, last = [], None
            for tick in ticks:
                if last is None or tick[0] - last >= 1.0 / TICK_HZ[key] - 1e-9:
                    keep.append(tick)
                    last = tick[0]
            ticks = keep
        writer = _Writer(rec, key)
        _write(writer, dash.get(key).renderer("rerun"), ticks)
        done[key] = writer.world
        done[f"{key}#written"] = writer.written
        if writer.sent is not None and rbl_dir is not None:
            # the layout these inputs asked for, moved under its root and trimmed to what was written: ready to register
            page = prefix_blueprint(writer.sent, key)
            if writer.world:
                narrow_3d(page, writer.world)
            prune_blueprint(page, writer.written)
            rbl_dir.mkdir(parents=True, exist_ok=True)
            page.save(APP, str(rbl_dir / f"{entry.run_id}.{key}.rbl"))
    return done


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


WORLD = "/world"


def _world_root(path: str) -> str | None:
    """The 3-deep `/world/<part>/<thing>` subtree a path is in (where one page's 3D content ends and another's starts)."""
    parts = str(path).strip("/").split("/")
    if not parts or parts[0] != WORLD.strip("/"):
        return None
    return "/" + "/".join(parts[:3])


class _Writer:
    """One page's view of the run's recording in the catalog.

    - Every entity it writes OUTSIDE /world lands under `/<root>` (`root=None`: left where it is). WHY (measured
      2026-11-30): trajectory_comparison and robot_state both write `/positions/<joint>`; in one recording each plot drew
      the other's lines.
    - /world stays shared: 3D content is placed by named frames (robot_msgs mounts an arm on `tf#/world/<part>`, its URDF
      loader sends chunks with link frames), so moving it would cut the arm off its frames. Instead the 3-deep /world
      subtrees it touches are recorded (`world`), and each page's 3D view is narrowed to its own (`narrow_3d`).
    - Its own `send_blueprint` is dropped: the dataset's registered blueprints are the catalog's."""

    def __init__(self, rec: Any, root: str | None) -> None:
        self._rec = rec
        self._root = None if root is None else "/" + root.strip("/")
        self.world: set[str] = set()
        self.written: set[str] = set()  # every entity path it wrote (after moving): `prune_blueprint` drops views of none
        self.sent: Any = None  # the blueprint the page sent for these inputs, if it sent one

    def _path(self, path: Any) -> str:
        text = "/" + str(path).lstrip("/") if str(path) else "/"
        if (found := _world_root(text)) is not None:
            self.world.add(found)
            self.written.add(text)
            return text
        moved = text if self._root is None else (self._root if text == "/" else f"{self._root}{text}")
        self.written.add(moved)
        return moved

    def send_blueprint(self, blueprint: Any = None, *args: Any, **kwargs: Any) -> None:
        # kept, not sent: a dashboard builds its layout from its inputs (sim2real_arm's per-run tabs, the comparison's
        # ×N) and sends it; inside the recording it would fight the dataset's registered blueprints, so the catalog
        # registers this one instead of the dashboard's fixed sample layout (found 2026-11-30: empty pick_* tabs)
        self.sent = blueprint

    def log(self, entity_path: Any, *args: Any, **kwargs: Any) -> Any:
        return self._rec.log(self._path(entity_path), *args, **kwargs)

    def send_columns(self, entity_path: Any, *args: Any, **kwargs: Any) -> Any:
        return self._rec.send_columns(self._path(entity_path), *args, **kwargs)

    def send_chunks(self, chunks: Any, *args: Any, **kwargs: Any) -> Any:
        moved = []
        for chunk in chunks:
            path = self._path(chunk.entity_path)
            moved.append(chunk if path == chunk.entity_path else chunk.with_entity_path(path))
        return self._rec.send_chunks(moved, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rec, name)


def _move(path: str, root: str) -> str:
    sign, body = "", path
    for mark in ("+ ", "- "):
        if path.startswith(mark):
            sign, body = mark, path[len(mark):]
    if body.startswith("/") and not (body == WORLD or body.startswith(WORLD + "/")):
        body = root if body == "/" else f"{root}{body}"
    return sign + body


def _views(node: Any):
    if hasattr(node, "class_identifier"):
        yield node
    for child in getattr(node, "contents", None) or []:
        if not isinstance(child, str):
            yield from _views(child)


@contextlib.contextmanager
def restored(blueprint: Any):
    """Edit a (possibly cached) blueprint in place inside the block; every origin, contents and active tab is put back
    after. WHY not a deepcopy: a copy loses the arrow fields' non-null flag, and Rerun 0.44's blueprint validation then
    rejects the whole layout ("unexpected encodings": EyeControls3D, ScalarAxis; measured 2026-11-30). WHY restore:
    dashboards cache their blueprint (functools.cache); left edited, the next dataset got `/robot_state/robot_state`."""
    nodes = [blueprint, *(_all_nodes(getattr(blueprint, "root_container", blueprint)))]
    saved = [(node, attr, getattr(node, attr)) for node in nodes for attr in ("origin", "contents", "active_tab")
             if hasattr(node, attr)]  # fmt: skip
    saved = [(node, attr, list(value) if isinstance(value, list) else value) for node, attr, value in saved]
    try:
        yield blueprint
    finally:
        for node, attr, value in saved:
            setattr(node, attr, value)


def _all_nodes(node: Any):
    yield node
    for child in getattr(node, "contents", None) or []:
        if not isinstance(child, str):
            yield from _all_nodes(child)


def prefix_blueprint(blueprint: Any, root: str) -> Any:
    """`blueprint` (IN PLACE; wrap a cached one in `restored`) with every non-3D view's origin and absolute contents
    under `/<root>` (as `_Writer` moved its data); 3D views keep theirs (/world is shared) for `narrow_3d`."""
    root = "/" + root.strip("/")
    for view in _views(getattr(blueprint, "root_container", blueprint)):
        if "3D" in str(view.class_identifier):
            continue
        if isinstance(view.origin, str):
            view.origin = _move(view.origin, root)
        if isinstance(view.contents, (list, tuple)):
            view.contents = [_move(c, root) if isinstance(c, str) else c for c in view.contents]
    return blueprint


def _bases(view: Any) -> list[str]:
    """The entity subtrees a view draws: its contents' include rules (`$origin` resolved, `/**` dropped)."""
    origin = view.origin if isinstance(view.origin, str) else "/"
    contents = view.contents if isinstance(view.contents, (list, tuple)) else [view.contents or "$origin/**"]
    found = []
    for rule in contents:
        if not isinstance(rule, str) or rule.startswith("- "):
            continue
        body = rule[2:] if rule.startswith("+ ") else rule
        body = body.replace("$origin", origin.rstrip("/") or "")
        found.append(body.removesuffix("/**").removesuffix("/*") or "/")
    return found


def prune_blueprint(blueprint: Any, written: set[str]) -> Any:
    """`blueprint` (in place) without the views that draw nothing this page wrote, nor the containers that leaves empty.

    WHY (2026-11-30): a dashboard's fixed blueprint is built from its own sample; sim2real_arm's has a tab per sample run
    (pick_0.5x, pick_0.75x, pick_1x) that a real run never fills. A tab with nothing in it is not shipped."""

    def draws(view: Any) -> bool:
        if "3D" in str(view.class_identifier):
            return any(w.startswith("/world") for w in written)
        for base in _bases(view):
            if base == "/" or any(w == base or w.startswith(base.rstrip("/") + "/") for w in written):
                return True
        return False

    def keep(node: Any) -> bool:
        if hasattr(node, "class_identifier"):
            return draws(node)
        children = [c for c in (getattr(node, "contents", None) or []) if isinstance(c, str) or keep(c)]
        node.contents = children
        if hasattr(node, "active_tab") and isinstance(getattr(node, "active_tab", None), int):
            node.active_tab = None
        return bool(children)

    keep(getattr(blueprint, "root_container", blueprint))
    return blueprint


def narrow_3d(blueprint: Any, world: set[str]) -> Any:
    """Every 3D view of `blueprint` (in place) shows only the /world subtrees its page wrote (and /world itself)."""
    contents = [WORLD] + [f"{w}/**" for w in sorted(world) if w != WORLD]  # /world itself: its view coordinates only
    for view in _views(getattr(blueprint, "root_container", blueprint)):
        if "3D" in str(view.class_identifier):
            view.contents = list(contents)
    return blueprint


def blueprints(entries: Sequence[Any], out_dir: Path, use_cases: Sequence[str] = USE_CASES,
               worlds: dict[str, set[str]] | None = None, sent_dir: Path | None = None) -> list[dict[str, Any]]:  # fmt: skip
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
    worlds = worlds or {}
    _, page = rv.recording(description, single, urdf=urdf, application_id=APP)
    if worlds.get("composed_robot"):
        narrow_3d(page, worlds["composed_robot"])
    target = out_dir / "composed_robot.rbl"
    page.save(APP, str(target))
    written.append({"key": "composed_robot", "name": TITLES["composed_robot"], "path": str(target.resolve()),
                    "default": True})  # fmt: skip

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
        written.append({"key": key, "name": TITLES[key], "path": str(target.resolve()), "default": False})
    import robot_dashboards as dash

    if "robot_tree" in use_cases and worlds.get("robot_tree#written") and (node := _tree_of(sample[0])) is not None:
        from robot_model_viz.rerun.navigation import levels_blueprint

        page = prefix_blueprint(levels_blueprint(node, 0), "robot_tree")
        if worlds.get("robot_tree"):
            narrow_3d(page, worlds["robot_tree"])
        prune_blueprint(page, worlds["robot_tree#written"])
        target = out_dir / "robot_tree.rbl"
        page.save(APP, str(target))
        written.append({"key": "robot_tree", "name": TITLES["robot_tree"], "path": str(target.resolve()), "default": False})
    for key in use_cases:
        if key == "robot_tree" or layouts.get(key).ready(info):
            continue
        sent = sent_dir / f"{sample[0].run_id}.{key}.rbl" if sent_dir is not None else None
        if sent is not None and sent.is_file():  # the layout the dashboard built from this robot's own run
            target = out_dir / f"{key}.rbl"
            target.write_bytes(sent.read_bytes())
            written.append({"key": key, "name": TITLES[key], "path": str(target.resolve()), "default": False})
            continue
        target = out_dir / f"{key}.rbl"
        with restored(dash.get(key).renderer("rerun").blueprint()) as page:
            prefix_blueprint(page, key)
            if worlds.get(key):
                narrow_3d(page, worlds[key])
            if worlds.get(f"{key}#written"):
                prune_blueprint(page, worlds[f"{key}#written"])
            page.save(APP, str(target))
        written.append({"key": key, "name": TITLES[key], "path": str(target.resolve()), "default": False})
    return written


# ── multi-run views: one combined recording per group, in a sibling dataset ────────────────────────────────────

MULTI_SUFFIX = "_multi_run"


def groups_of(entries: Sequence[Any]) -> dict[str, list[Any]]:
    """Runs to compare: those of one robot on the same target (`tags.target`), two or more. WHY the target: a
    comparison only means something over the same commanded motion (sim vs real, before vs after a fix)."""
    found: dict[str, list[Any]] = defaultdict(list)
    for entry in entries:
        target = (entry.manifest.get("tags") or {}).get("target")
        if target:
            found[str(target)].append(entry)
    return {k: sorted(v, key=lambda e: e.manifest["started_utc"]) for k, v in found.items() if len(v) >= 2}


def multi_rrd(target: str, entries: Sequence[Any], out: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Every run on one target overlaid: robot_viewer's composed page with one source per run (catalog.robot_run, the
    app's own multi-run view), as one recording of the `<robot>_multi_run` dataset.

    WHY a combined recording written by the sync (the stock Rerun way that works here): a catalog blueprint draws ONE
    recording, opening several segments gives several recordings side by side, never one overlay, and 0.44 has no
    dataset-level plot. Each group is its own dataset (`<robot>_multi_run_<target>`), its overlay registered as that
    dataset's default: a catalog ignores a blueprint inside a recording (measured: it opened in "Heuristic"), and each
    group's sources differ, so no one blueprint fits two groups."""
    import hashlib

    import rerun as rr
    import rerun.blueprint as rrb

    from robot_dashboards import robot_viewer as rv
    from robot_dashboards.dashboard import catalog

    description, run, urdf, notes, drawn = catalog.robot_run(entries)
    names = [s for _, s in drawn]
    digest = hashlib.sha1("|".join(e.run_id for e in entries).encode()).hexdigest()[:6]
    recording_id = f"multi-{re.sub(r'[^a-z0-9]+', '-', target.lower()).strip('-')}-{digest}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.rrd")
    rec, page = rv.recording(description, run, urdf=urdf, application_id=APP,
                             title=f"multi-run · {target} · {len(names)} runs")  # fmt: skip
    rec = rr.RecordingStream(APP, recording_id=recording_id)
    rec.save(str(tmp))
    rec.send_recording_name(f"multi-run · {target} · {len(names)} runs")
    rec.send_property("run", rr.AnyValues(
        name=f"every run on {target}", kind="multi-run", target=target, n_runs=len(names), sources=", ".join(names),
        runs=", ".join(e.run_id for e in entries), backends=", ".join(sorted({str(e.manifest.get('backend')) for e in entries})),
        notes=" · ".join(notes) or "-"))  # fmt: skip
    overlay = _Writer(rec, None)
    rv._fill(overlay, description, run, {"urdf": urdf})
    pages: list[tuple[str, str, Any, set[str]]] = []  # (key, name, blueprint, the /world subtrees it wrote)
    # the trajectory coverage of the group's measured runs (traj_compare computes it, rerun_coverage only draws it)
    coverage = _coverage_payload(target, entries)
    if coverage is not None:
        from robot_dashboards import rerun_coverage

        rerun_coverage.log_coverage(rec, coverage)
        pages.append(("trajectory_coverage", "Trajectory coverage (multi-run)",
                      rrb.Blueprint(rerun_coverage.coverage_blueprint(coverage), collapse_panels=True), set()))  # fmt: skip
    # the sim-to-real arm on the group's real run and one sim run (robot_dashboards' use case, its own logger)
    pair = _real_and_sim(entries)
    if pair is not None:
        import robot_dashboards as dash
        from robot_dashboards.layouts.usecases import sim2real_arm_ticks
        from robot_dashboards.viewers.rerun import _write

        writer = _Writer(rec, "sim2real_arm")
        _write(writer, dash.get("sim2real_arm").renderer("rerun"), sim2real_arm_ticks(list(pair)))
        # the layout sim2real_arm built for THIS pair (a tab for the real run), not its fixed sample's (pick_* tabs);
        # built fresh for these inputs, so edited in place (a copy would fail 0.44's validation: see `restored`)
        if writer.sent is None:
            raise RuntimeError("sim2real_arm sent no layout for these inputs")
        sim_page = prune_blueprint(prefix_blueprint(writer.sent, "sim2real_arm"), writer.written)
        pages.append(("sim2real_arm", f"Sim-to-real arm ({pair[0].manifest.get('backend')} vs "
                      f"{pair[1].manifest.get('backend')}, multi-run)", sim_page, writer.world))  # fmt: skip
    rec.flush()
    rec.disconnect()
    tmp.replace(out)
    # registered on its dataset (a catalog ignores a blueprint inside a recording), the overlay the default
    layouts = [{"key": "multi_run_overlay", "name": "Every run overlaid (multi-run)",
                "path": str(_save_page(narrow_3d(page, overlay.world), out, "multi_run_overlay")), "default": True}]
    for key, name, blueprint, world in pages:
        if world:
            narrow_3d(blueprint, world)
        layouts.append({"key": key, "name": name, "path": str(_save_page(blueprint, out, key)), "default": False})
    return out, layouts


def _save_page(blueprint: Any, rrd: Path, key: str) -> Path:
    target = rrd.parent.parent / "_blueprints" / rrd.parent.name / f"{rrd.stem}.{key}.rbl"
    target.parent.mkdir(parents=True, exist_ok=True)
    blueprint.save(APP, str(target))
    return target.resolve()


def _coverage_payload(target: str, entries: Sequence[Any]) -> Any:
    """traj_compare's coverage of the group's measured joint trajectories (None when it cannot be computed)."""
    from robot_dashboards.layouts.usecases import _joint, _state, _streams

    try:
        from traj_compare.coverage import analyze

        trajectories: dict[str, Any] = {}
        for entry in entries:
            state = _state(_streams(entry))
            if state is None:
                continue
            # WHY named: traj_compare names unnamed trajectories traj_<i>; its "runs in the order added" should say which
            name = f"{entry.manifest.get('name')} · {entry.manifest.get('backend')} · {entry.run_id.split('-')[0][9:15]}"
            trajectories[name] = _joint(state)
        if len(trajectories) < 2:
            return None
        return analyze(trajectories, title=target).payload
    except Exception:  # a group whose joints differ, or no joint stream: no coverage page, said by its absence
        return None


def _real_and_sim(entries: Sequence[Any]) -> tuple[Any, Any] | None:
    """The sim-to-real pair of a group: the first run of another backend, and the finished real run (not a fault dump or a
    calibration) closest to it in length; None when there is no such pair or sim2real_arm cannot draw it (UR5e only)."""
    from robot_dashboards import layouts

    from robot_dashboards.dashboard import catalog

    real = [e for e in entries if e.manifest.get("backend") == "real" and e.status == "done"
            and e.manifest.get("kind") not in ("fault", "calibration")]  # fmt: skip
    sims = [e for e in entries if e.manifest.get("backend") not in (None, "real")]
    if not real or not sims:
        return None
    sim = sims[0]
    # WHY the closest length: the same target can be run once or soaked for minutes; sim vs real compares like with like
    length = catalog.row(sim)["duration_s"] or 0.0
    pair = (min(real, key=lambda e: (abs((catalog.row(e)["duration_s"] or 0.0) - length), -e.last_change)), sim)
    return pair if layouts.get("sim2real_arm").ready(layouts.inputs_of(list(pair))) is None else None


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


def sync(roots: Sequence[Path] | None = None, out: Path | None = None, rebuild: bool = False,
         use_cases: Sequence[str] = USE_CASES) -> Plan:  # fmt: skip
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
                run_rrd(entry, target, use_cases)
                plan.written.append(entry.run_id)
                drawable.append(entry)
            except Exception as error:  # a run with nothing to draw (no joints, unreadable): said, not converted
                plan.skipped[entry.run_id] = f"{type(error).__name__}: {error}"
        if drawable:
            plan.datasets[dataset] = folder
            worlds = _worlds_of([folder / f"{e.run_id}.rrd" for e in drawable])
            plan.layouts[dataset] = blueprints(drawable, out / "_blueprints" / dataset, use_cases, worlds,
                                               _world_file(folder / "x.rrd").parent)  # fmt: skip
    for dataset, entries in sorted(by_dataset.items()):
        drawable = [e for e in entries if e.run_id in set(plan.written) | set(plan.kept)]
        for target, group in groups_of(drawable).items():
            name = f"{dataset}{MULTI_SUFFIX}_{re.sub(r'[^a-z0-9]+', '_', target.lower()).strip('_')}"
            target_file = out / name / f"{re.sub(r'[^a-z0-9]+', '-', target.lower()).strip('-')}.rrd"
            alive.add(target_file)
            newest = max(e.last_change for e in group)
            pages_file = out / "_blueprints" / name / f"{target_file.stem}.pages.json"
            if rebuild or not target_file.is_file() or not pages_file.is_file() or target_file.stat().st_mtime < newest:
                try:
                    _, pages = multi_rrd(target, group, target_file)
                except Exception as error:
                    plan.skipped[f"{name}/{target}"] = f"{type(error).__name__}: {error}"
                    continue
                pages_file.parent.mkdir(parents=True, exist_ok=True)
                pages_file.write_text(json.dumps(pages))
            plan.datasets[name] = out / name
            plan.layouts[name] = json.loads(pages_file.read_text())
    for stale in out.glob("*/*.rrd"):
        if stale not in alive and not stale.parent.name.startswith("_"):
            stale.unlink()
            _world_file(stale).unlink(missing_ok=True)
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
    use_cases = USE_CASES if args.use_cases is None else tuple(k for k in args.use_cases.split(",") if k and k != "none")
    plan = sync(roots, args.out, rebuild=args.rebuild, use_cases=use_cases)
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

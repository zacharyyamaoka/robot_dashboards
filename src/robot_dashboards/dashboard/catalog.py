"""Run folders (data_recorder's run/1) as the dashboard sees them: table rows, and one composed robot-viewer page.

Everything is read through `data_recorder.runs` (`catalog()`, `read_messages()`; contract
/home/bam/data_recorder/docs/RUN_FOLDER.md, frozen), never by parsing the files here.

    rows(roots)                     # one JSON-ready row per run, newest first (the Runs table, Home, Ctrl+K)
    selection_of(ids, roots)        # the Entries for those run ids, in the order given
    robot_run(entries)              # a robot_msgs compare.Run: one Recording (source) per selected run
    viewer_rrd(entries, cache_dir)  # robot_viewer's composed page over them, cached by what is on disk

A selection of runs is the one input every view takes (proposals 2026-11-30 §3): the robot viewer overlays them, one
source per run, coloured by backend.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from data_recorder import runs as recorder

# bump when the page a cached .rrd holds would change for the same runs
VIEWER_VERSION = "3"


def entries(roots: Sequence[Path] | None = None) -> list[recorder.Entry]:
    """Every run under these paths, newest first. A path is a root (runs at <root>/<date>/<run_id>/) or one run folder
    (it holds run.json itself: an opened folder or a wrapped .mcap file). None: data_recorder's roots."""
    if not roots:
        return list(recorder.catalog(None))
    folders = [Path(p) for p in roots if (Path(p) / "run.json").is_file()]
    plain = [Path(p) for p in roots if Path(p) not in folders]
    # WHY guard: data_recorder's catalog([]) means "its default roots", not "nothing"
    found = {e.run_id: e for e in recorder.catalog(plain)} if plain else {}
    for folder in folders:
        try:
            entry = recorder.Entry.load(folder)
        except (OSError, ValueError, KeyError):
            continue
        found.setdefault(entry.run_id, entry)
    return sorted(found.values(), key=lambda e: e.manifest["started_utc"], reverse=True)


def wrap_mcap(files: Sequence[Path], into: Path) -> Path:
    """Bare .mcap file(s) (not a run folder) as a run folder in the dashboard's cache: a run.json whose `files[]` name
    them by absolute path, so data_recorder's reader opens them where they are. Nothing is copied or changed."""
    import hashlib
    from datetime import datetime, timezone

    files = [Path(f).resolve() for f in files]
    digest = hashlib.sha1("|".join(map(str, files)).encode()).hexdigest()[:4]
    stamp = datetime.fromtimestamp(min(f.stat().st_mtime for f in files), timezone.utc)
    run_id = f"{stamp:%Y%m%dT%H%M%SZ}-{recorder.slug(files[0].stem)}-{digest}"
    folder = into / run_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": recorder.SCHEMA, "run_id": run_id, "name": files[0].name if len(files) == 1 else
                f"{files[0].name} +{len(files) - 1}", "kind": "file", "deployment": None, "robot": None,
                "backend": "file", "started_utc": stamp.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "ended_utc": stamp.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "git": None, "host": None,
                "producer": "robot-dashboard open (wrapped files)",
                "files": [{"path": str(f), "bytes": f.stat().st_size, "format": "mcap"} for f in files],
                "bytes_total": sum(f.stat().st_size for f in files), "keep": False,
                "tags": {"opened_from": str(files[0].parent)}}  # fmt: skip
    (folder / "run.json").write_text(json.dumps(manifest, indent=2))
    return folder


def _duration(manifest: dict[str, Any], entry: recorder.Entry) -> float | None:
    """The run's length on its own log clock (run/1.1 files[] t_start/t_end), else wall time from started to ended.
    WHY log time first: a replayed or seeded run is written faster than it ran (a 150 s soak in 1.7 s of wall time)."""
    from datetime import datetime

    spans = [(f["t_start"], f["t_end"]) for f in manifest.get("files", []) if "t_start" in f and "t_end" in f]
    if spans:
        return round(max(e for _, e in spans) - min(s for s, _ in spans), 2)
    if not manifest.get("ended_utc"):  # open (recording or crashed): what its chunks hold so far, on the log clock
        try:
            held = recorder.chunks(entry.path)
        except Exception:
            held = []
        if held:
            return round(max(c.t_end for c in held) - min(c.t_start for c in held), 2)

    def parse(text: str | None) -> float | None:
        if not text:
            return None
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()

    start, end = parse(manifest.get("started_utc")), parse(manifest.get("ended_utc"))
    if start is None:
        return None
    if end is None:
        end = entry.last_change  # recording or crashed: how long it has written so far
    return round(max(0.0, end - start), 2)


def _local(iso: str | None) -> str | None:
    from datetime import datetime

    if not iso:
        return None
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def row(entry: recorder.Entry) -> dict[str, Any]:
    """One run as a flat row. Missing is null, never 0 (data-ui §2)."""
    m = dict(entry.manifest)
    tags = dict(m.get("tags") or {})
    fault = tags.get("fault") or tags.get("error")
    if not fault and entry.kind == "fault":
        fault = "fault dump"
    if not fault and entry.status == "crashed":
        fault = "crashed (no ended_utc, no writes for 10 min)"
    git = m.get("git") or {}
    return {
        "id": entry.run_id,
        "name": m.get("name") or entry.run_id,
        # WHY local wall time as sortable text: the table is read by a person at this machine; UTC stays in started_utc
        "started": _local(m.get("started_utc")),
        "started_utc": m.get("started_utc"),
        "deployment": m.get("deployment"),
        "robot": m.get("robot"),
        "backend": m.get("backend"),
        "kind": m.get("kind"),
        "status": entry.status,
        "duration_s": _duration(m, entry),
        # WHY max: a wrapped .mcap's folder holds only run.json; its files[] say where the bytes are
        "size_mb": round(max(entry.bytes_on_disk, int(m.get("bytes_total") or 0)) / 1e6, 3),
        "bytes": max(entry.bytes_on_disk, int(m.get("bytes_total") or 0)),
        "keep": bool(m.get("keep")),
        "fault": fault,
        "tags": ", ".join(f"{k}={v}" for k, v in sorted(tags.items()) if k not in ("fault", "error")) or None,
        "git": (f"{git.get('repo')}@{git.get('sha')}" + ("+dirty" if git.get("dirty") else "")) if git else None,
        "host": m.get("host"),
        "path": str(entry.path),
    }


def rows(roots: Sequence[Path] | None = None) -> list[dict[str, Any]]:
    return [row(e) for e in entries(roots)]


def selection_of(ids: Iterable[str], roots: Sequence[Path] | None = None) -> list[recorder.Entry]:
    by_id = {e.run_id: e for e in entries(roots)}
    wanted = [i for i in ids if i]
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise KeyError(f"no run {missing} under {[str(r) for r in (roots or recorder.roots())]}")
    return [by_id[i] for i in wanted]


# ── run folder → robot_msgs ──────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Streams:
    """A run's messages, decoded: per topic, the times and the robot_msgs values (or plain dicts)."""

    topics: dict[str, tuple[np.ndarray, list[Any]]]


def read(entry: recorder.Entry) -> Streams:
    from robot_msgs import from_dict

    by_topic: dict[str, tuple[list[float], list[Any]]] = defaultdict(lambda: ([], []))
    for topic, t, value in recorder.read_messages(entry.path):
        if isinstance(value, dict) and "_type" in value:
            try:
                value = from_dict(value, unknown="drop")
            except Exception:  # WHY: a type this robot_msgs does not know stays a dict; it is shown, not dropped
                pass
        ts, values = by_topic[topic]
        ts.append(t)
        values.append(value)
    topics = {}
    for topic, (ts, values) in by_topic.items():
        # WHY sort: an open (recording or crashed) run reads back in write order, not log-time order (data_recorder e2e51ac)
        order = np.argsort(np.asarray(ts), kind="stable")
        topics[topic] = (np.asarray(ts)[order], [values[i] for i in order])
    return Streams(topics)


def topic_samples(entry: recorder.Entry) -> dict[str, tuple[str, Any, int]]:
    """{topic: (type name, the first message as a plain dict, message count)} without reading the whole run when the
    manifest already lists its topics (run/1.1 `files[].topics`); else one full pass."""
    counts: dict[str, int] = {}
    for f in entry.manifest.get("files", []):
        for topic, n in (f.get("topics") or {}).items():
            counts[topic] = counts.get(topic, 0) + int(n)
    known = set(counts)
    seen: dict[str, tuple[str, Any, int]] = {}
    tally: dict[str, int] = {}
    try:
        for topic, _, value in recorder.read_messages(entry.path):
            tally[topic] = tally.get(topic, 0) + 1
            if topic not in seen:
                kind = value.get("_type", "json") if isinstance(value, dict) else type(value).__name__
                seen[topic] = (str(kind), value, 0)
            if known and known <= set(seen):
                break
    except Exception:  # an unreadable open run: whatever was sampled stands
        pass
    return {t: (kind, sample, counts.get(t, tally.get(t, 0))) for t, (kind, sample, _) in seen.items()}


def _stack(values: list[Any], field: str) -> np.ndarray | None:
    columns = [getattr(v, field, None) for v in values]
    if any(c is None for c in columns):
        return None
    return np.stack([np.asarray(c, dtype=np.float64) for c in columns])


def _stream_name(topic: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_") or "stream"


def trajectories(streams: Streams, t0: float) -> dict[str, Any]:
    """Per-tick robot_msgs messages stacked into the trajectories robot_viewer reads; whole trajectories kept as they are.

    `t0` is subtracted so every selected run starts at 0 on the shared timeline. WHY: `t` is the producer's clock
    (run-relative or epoch, RUN_FOLDER.md), and runs overlaid for comparison must line up at their own start."""
    from robot_msgs.control import ServoCommand, ServoState
    from robot_msgs.sensor import JointState
    from robot_msgs.trajectory import JointTrajectory, ServoCommandTrajectory, ServoStateTrajectory, Trajectory

    out: dict[str, Any] = {}
    for topic, (t, values) in streams.topics.items():
        name = _stream_name(topic)
        first = values[0]
        if isinstance(first, Trajectory) and len(values) == 1:
            out[name] = first.replace(t=np.asarray(first.t, dtype=np.float64) - t0) if hasattr(first, "replace") else first
            continue
        same = all(type(v) is type(first) and getattr(v, "name", None) == getattr(first, "name", None) for v in values)
        if not same:
            continue
        tt = t - t0
        if isinstance(first, ServoState):
            out[name] = ServoStateTrajectory(t=tt, joint_names=first.name, positions=_stack(values, "position"),
                                             velocities=_stack(values, "velocity"), effort=_stack(values, "effort"),
                                             temperature=_stack(values, "temperature"),
                                             voltage=_stack(values, "voltage"),
                                             fault=None if (f := _stack(values, "fault")) is None else f.astype(np.int64))  # fmt: skip
        elif isinstance(first, ServoCommand):
            out[name] = ServoCommandTrajectory(t=tt, joint_names=first.name, positions=_stack(values, "position"),
                                               velocities=_stack(values, "velocity"),
                                               feedforward_effort=_stack(values, "feedforward_effort"))  # fmt: skip
        elif isinstance(first, JointState):
            out[name] = JointTrajectory(t=tt, joint_names=first.name, positions=_stack(values, "position"),
                                        velocities=_stack(values, "velocity"), effort=_stack(values, "effort"))  # fmt: skip
    return out


def source_names(selected: Sequence[recorder.Entry]) -> list[str]:
    """One source name per run: its backend when that is unique in the selection (so robot_viewer's named colours
    apply: real white, twin green, mujoco orange …), else backend_hhmmss (its UTC start). WHY [a-z0-9_] only: the name
    is a Rerun entity path part, and a space or a dot in it is escaped into an unreadable path."""
    backends = [re.sub(r"[^a-z0-9_]+", "_", str(e.manifest.get("backend") or "run").lower()) for e in selected]
    names: list[str] = []
    for entry, backend in zip(selected, backends):
        name = backend if backends.count(backend) == 1 else f"{backend}_{entry.run_id.split('-')[0][9:15]}"
        base, k = name, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        names.append(name)
    return names


def source_colours(names: Sequence[str]) -> list[tuple[int, int, int]]:
    """Each source's colour, by robot_viewer's own rule (`sources_of`): its named colour, else the next unused cycle hue."""
    from robot_dashboards.robot_viewer import CYCLE, NAMED_COLOURS

    spare = iter(c for c in CYCLE if c not in {NAMED_COLOURS.get(s) for s in names})
    return [NAMED_COLOURS.get(s) or next(spare, (200, 200, 200)) for s in names]


def urdf_of(entry: recorder.Entry) -> Path | None:
    """The robot description a run carries: its attachments/*.urdf, else a `urdf` tag naming a file that exists."""
    attached = sorted((entry.path / "attachments").glob("*.urdf"))
    if attached:
        return attached[0]
    tagged = (entry.manifest.get("tags") or {}).get("urdf")
    if tagged and Path(tagged).expanduser().is_file():
        return Path(tagged).expanduser()
    return None


def robot_run(selected: Sequence[recorder.Entry]) -> tuple[Any, Any, Path | None, list[str], list[tuple[str, str]]]:
    """(description, Run, urdf, notes) for robot_viewer: one Recording per selected run, named by `source_names`.

    The description is the first run's URDF that exists; without one, a servo per joint the streams name (no 3D)."""
    from robot_dashboards import robot_viewer as rv
    from robot_dashboards.robot_viewer.tree import Part

    names = source_names(selected)
    recordings: dict[str, dict[str, Any]] = {}
    titles: dict[str, str] = {}
    joints: list[str] = []
    notes: list[str] = []
    for source, entry in zip(names, selected):
        try:
            streams = read(entry)
        except Exception as error:
            if entry.status == "done":
                raise
            notes.append(f"{entry.manifest.get('name')} is {entry.status}: its MCAP could not be read "
                         f"({type(error).__name__})")  # fmt: skip
            continue
        if entry.status != "done":
            # WHY draw it: data_recorder flushes an open run every second (e2e51ac), so a recording or crashed run
            # holds everything but at most its last second
            if not streams.topics:
                notes.append(f"{entry.manifest.get('name')} is {entry.status}: nothing flushed yet")
                continue
            notes.append(f"{entry.manifest.get('name')} is {entry.status}: drawn up to its last flushed second")
        starts = [float(t[0]) for t, _ in streams.topics.values() if len(t)]
        made = trajectories(streams, min(starts) if starts else 0.0)
        if not made:
            notes.append(f"{entry.run_id}: no joint or servo streams to draw")
        recordings[source] = made
        titles[source] = f"{entry.manifest.get('name')} · {entry.manifest.get('kind')} · {entry.run_id}"
        for traj in made.values():
            for joint in getattr(traj, "joint_names", ()):
                if joint not in joints:
                    joints.append(joint)
    if not recordings:
        raise ValueError(" · ".join(notes) or "nothing to draw")
    urdfs = [u for u in (urdf_of(e) for e in selected) if u]
    urdf = urdfs[0] if urdfs else None
    if len({u.name for u in urdfs}) > 1:
        notes.append(f"runs carry different URDFs; drawn with {urdf.name}")
    if urdf is not None:
        description: Any = urdf
    else:
        robot = str(selected[0].manifest.get("robot") or "robot")
        description = Part.group(robot, *(Part.servo(j) for j in joints))
        notes.append("no URDF attached to these runs: plots only, no 3D")
    run = rv.run_of(recordings, name=", ".join(e.run_id for e in selected), titles=titles)
    drawn = [(e.run_id, n) for n, e in zip(names, selected) if n in recordings]
    return description, run, urdf, notes, drawn


def cache_key(selected: Sequence[recorder.Entry]) -> str:
    parts = [VIEWER_VERSION] + [f"{e.run_id}:{e.bytes_on_disk}:{e.last_change:.3f}" for e in selected]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def viewer_rrd(selected: Sequence[recorder.Entry], cache_dir: Path) -> tuple[Path, dict[str, Any]]:
    """robot_viewer's composed page over these runs, as one .rrd (blueprint inside); rebuilt only when a run changed.

    Returns the file and its facts: {runs, notes, sources: [{run, source, colour}]} (the runs actually drawn)."""
    from robot_dashboards import robot_viewer as rv

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(selected)
    out = cache_dir / f"{key}.rrd"
    facts_file = cache_dir / f"{key}.json"
    if out.is_file() and facts_file.is_file():
        return out, json.loads(facts_file.read_text())
    description, run, urdf, notes, drawn = robot_run(selected)
    tmp = cache_dir / f"{key}.tmp.rrd"
    rv.save(tmp, description, run, urdf=urdf)
    tmp.replace(out)
    colours = source_colours([source for _, source in drawn])
    facts = {"runs": [e.run_id for e in selected], "notes": notes,
             "sources": [{"run": r, "source": s, "colour": list(c)} for (r, s), c in zip(drawn, colours)]}
    facts_file.write_text(json.dumps(facts))
    return out, facts

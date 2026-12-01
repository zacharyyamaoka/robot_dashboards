"""Render a layout to Rerun: the spec as a blueprint, and the selected runs' messages logged where it points.

    rerun.save(out, layout, entries)   # one .rrd, blueprint inside (rerun out.rrd opens it laid out)

Entity layout (one source per run, named as catalog.source_names): a series `topic` · `position.data` · index 2 is
`<topic>/position/data/2/<source>`; events are `/events/<source>` (text log); raw messages `/raw<topic>/<source>`;
notes `/notes/<n>`. WHY convert rather than open the MCAP: Rerun 0.40 does open these MCAPs, but as raw
`McapMessage:data` JSON blobs with nothing to plot (measured 2026-11-30 with `rerun rrd print`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from data_recorder import runs as recorder
from robot_msg_viz import TIMELINE

from robot_dashboards.layouts import spec as L

DEG = 180.0 / np.pi
COMMAND = (255, 220, 120)  # robot_viewer.COMMAND
RAW_CAP = 2000  # raw messages per topic per run written to the text log; the rest is said, never silently dropped


def _part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "x"


def series_entity(series: L.Series) -> str:
    base = "/".join(_part(p) for p in series.topic.strip("/").split("/"))
    path = "/".join(_part(p) for p in series.field.split("."))
    return f"/{base}/{path}" + (f"/{series.index}" if series.index is not None else "")


def raw_entity(topic: str) -> str:
    return "/raw/" + "/".join(_part(p) for p in topic.strip("/").split("/"))


def _get(tree: Any, accessor: str, index: int | None) -> float | None:
    for key in accessor.split("."):
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    if index is not None:
        if not isinstance(tree, list) or index >= len(tree):
            return None
        tree = tree[index]
    return float(tree) if isinstance(tree, (int, float)) and not isinstance(tree, bool) else None


# ── blueprint ──────────────────────────────────────────────────────────────────────────────────────────────────


def blueprint_of(node: L.Node, name: str | None = None, entity: Any = None) -> Any:
    """The spec as a Rerun container. `entity(series) -> path | None` maps a series to where its data is logged
    (default: this module's own layout; the run catalog maps onto robot_viewer's /robot/<part>/<signal>/run)."""
    entity = entity or (lambda s: f"{series_entity(s)}/**")
    if isinstance(node, L.Plot):
        contents = [path for s in node.series if (path := entity(s))]
        return rrb.TimeSeriesView(name=name or node.title, origin="/", contents=contents)
    if isinstance(node, L.EventLog):
        return rrb.TextLogView(name=name or node.title, origin="/events")
    if isinstance(node, L.RawMessages):
        return rrb.TextLogView(name=name or node.title or node.topic, origin=raw_entity(node.topic))
    if isinstance(node, L.Note):
        return rrb.TextDocumentView(name=name or node.title, origin=f"/notes/{_part(node.title)}")
    if isinstance(node, L.Scene3D):
        return rrb.Spatial3DView(name=name or node.title, origin="/world")
    if isinstance(node, L.Split):
        children = [blueprint_of(c, entity=entity) for c in node.children]
        if node.direction == "row":
            return rrb.Horizontal(*children, column_shares=list(node.shares) or None, name=name)
        return rrb.Vertical(*children, row_shares=list(node.shares) or None, name=name)
    if isinstance(node, L.Tabs):
        return rrb.Tabs(*[blueprint_of(child, title, entity) for title, child in node.tabs], name=name)
    raise TypeError(f"no Rerun view for {type(node).__name__}")


# ── data ───────────────────────────────────────────────────────────────────────────────────────────────────────


def log_spec(rec: rr.RecordingStream, node: L.Node, entries: Sequence[Any], sources: Sequence[str]) -> list[str]:
    """Log what `node` points at, for each run; returns notes (caps, missing series)."""
    nodes = list(L.walk(node))
    series = {s for n in nodes if isinstance(n, L.Plot) for s in n.series}
    raw_topics = {n.topic for n in nodes if isinstance(n, L.RawMessages)}
    pose_topics = {t for n in nodes if isinstance(n, L.Scene3D) for t in n.topics}
    want_events = any(isinstance(n, L.EventLog) for n in nodes)
    wanted = {s.topic for s in series} | raw_topics | pose_topics | ({"/events"} if want_events else set())
    notes: list[str] = []
    from robot_dashboards.dashboard.catalog import source_colours

    colours = dict(zip(sources, source_colours(list(sources))))
    for n in nodes:
        if isinstance(n, L.Note):
            rec.log(f"/notes/{_part(n.title)}", rr.TextDocument(n.markdown, media_type=rr.MediaType.MARKDOWN), static=True)
    for entry, source in zip(entries, sources):
        times: dict[L.Series, list[float]] = defaultdict(list)
        values: dict[L.Series, list[float]] = defaultdict(list)
        raw_count: dict[str, int] = defaultdict(int)
        t0 = None
        by_topic: dict[str, list[L.Series]] = defaultdict(list)
        for s in series:
            by_topic[s.topic].append(s)
        try:
            messages = list(recorder.read_messages(entry.path))
        except Exception as error:  # an open run whose MCAP cannot be read: said, not drawn
            notes.append(f"{entry.manifest.get('name')}: {type(error).__name__}")
            continue
        messages.sort(key=lambda m: m[1])
        if messages:
            t0 = messages[0][1]
        for topic, t, value in messages:
            if topic not in wanted:
                continue
            rel = t - (t0 or 0.0)
            for s in by_topic.get(topic, ()):
                v = _get(value, s.field, s.index)
                if v is not None:
                    times[s].append(rel)
                    values[s].append(v * DEG if s.degrees else v)
            if topic == "/events" and want_events and isinstance(value, dict):
                fields = value.get("fields") or {}
                text = f"{value.get('name')}" + (f"  {json.dumps(fields)}" if fields else "")
                # WHY the message's own log time, not value["start"]: since run/1.2 an event's start field is epoch
                # seconds while read_messages gives the run's clock; the /events message is logged at its start
                rec.set_time(TIMELINE, duration=rel)
                rec.log(f"/events/{source}", rr.TextLog(text, level="INFO"))
            if topic in pose_topics and isinstance(value, dict):
                pose = value.get("pose", value)  # PoseStamped carries its Pose under "pose"
                p, q = pose.get("position") or {}, pose.get("orientation") or {}
                rec.set_time(TIMELINE, duration=rel)
                rec.log(f"/world{raw_entity(topic).removeprefix('/raw')}/{_part(source)}", rr.Transform3D(
                    translation=[p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)],
                    quaternion=rr.Quaternion(xyzw=[q.get("x", 0.0), q.get("y", 0.0), q.get("z", 0.0), q.get("w", 1.0)])),
                    rr.TransformAxes3D(0.1))  # fmt: skip
            if topic in raw_topics:
                raw_count[topic] += 1
                if raw_count[topic] <= RAW_CAP:
                    rec.set_time(TIMELINE, duration=rel)
                    rec.log(f"{raw_entity(topic)}/{source}", rr.TextLog(json.dumps(value, separators=(",", ":"))[:4000]))
        for topic, n in raw_count.items():
            if n > RAW_CAP:
                notes.append(f"{entry.manifest.get('name')} {topic}: first {RAW_CAP} of {n} messages in the raw log")
        for s, ts in times.items():
            entity = f"{series_entity(s)}/{_part(source)}"
            # WHY these colours: robot_viewer's own, so a layout reads like the composed viewer (command amber,
            # each run in its backend's colour: real white, mujoco orange …)
            colour = COMMAND if s.label.startswith("command") else colours[source]
            rec.log(entity, rr.SeriesLines(names=f"{s.label} · {source}" if len(sources) > 1 else s.label,
                                           colors=[colour]), static=True)  # fmt: skip
            rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=np.asarray(ts))],
                             columns=rr.Scalars.columns(scalars=np.asarray(values[s])))  # fmt: skip
        missing = [s for s in series if s not in times]
        if missing and len(missing) == len(series):
            notes.append(f"{entry.manifest.get('name')}: none of this layout's series are in it")
    return notes


def save(out: Path, layout: Any, entries: Sequence[Any], info: L.Inputs) -> list[str]:
    """Write the spec layout over these runs to `out` (blueprint inside). Returns notes."""
    from robot_dashboards.dashboard.catalog import source_names

    node = layout.spec(info)
    rec = rr.RecordingStream(f"robot_dashboard_{layout.key}")
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(str(out))
    rec.send_blueprint(rrb.Blueprint(blueprint_of(node), collapse_panels=True), make_active=True, make_default=True)
    notes = log_spec(rec, node, entries, source_names(entries))
    rec.flush()
    rec.disconnect()
    return notes

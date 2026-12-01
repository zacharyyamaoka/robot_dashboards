"""Layouts: every way the Robot Dashboard can draw a selection of runs, standard, use-case and custom alike.

    from robot_dashboards import layouts

    info = layouts.inputs_of(entries)              # what the selected run folders hold (topics, joints, events, URDF)
    for layout in layouts.available(info):         # every layout, each with .ready(info) -> None | the reason it can't
        ...
    node = layouts.get("joint_tracking").spec(info)          # the backend-free page (layouts.spec)
    layouts.foxglove.layout_json(node)                       # -> a Foxglove layout (Import from file…)
    layouts.rerun.save(path, layout, entries)                # -> an .rrd, its blueprint inside

Zach, 2026-11-30: "It's all just selecting a particular layout": the composed robot viewer is the standard one, then the
use-case dashboards, then custom ones; Foxglove and Rerun stay as backdoors onto the same data folder with the same
layouts. A view that cannot read run folders yet is listed with the reason (needs adapter), never hidden.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robot_dashboards.layouts import spec as L

STANDARD, USE_CASE, CUSTOM = "standard", "use-case", "custom"
CUSTOM_DIR = Path(os.environ.get("ROBOT_DASHBOARD_LAYOUTS", Path.home() / ".config" / "robot-dashboard" / "layouts"))
STATE_FIELDS = ("position", "velocity", "effort")
JOINT_TYPES = ("ServoState", "JointState", "ServoCommand")


@dataclass(frozen=True)
class Layout:
    """One selectable layout. `spec` builds the backend-free page; `draw` names how the app and Rerun render it:
    "spec" (layouts.rerun from the spec), "robot_viewer" (the composed viewer), "dashboard:<key>" (a robot_dashboards
    use case through its adapter). `needs` says why it cannot draw these runs (None = it can)."""

    key: str
    label: str
    group: str
    summary: str
    spec: Callable[[L.Inputs], L.Node] | None = None
    draw: str = "spec"
    takes_min: int = 1
    takes_max: int | None = 8
    needs: Callable[[L.Inputs], str | None] | None = None
    adapter: str = ""  # "needs adapter: …" when no run folder can feed it yet (static reason)
    foxglove: dict | None = None  # a custom Foxglove layout imported from a file, used as is

    def ready(self, info: L.Inputs) -> str | None:
        if self.adapter:
            return self.adapter
        if info.runs < self.takes_min:
            return f"takes at least {self.takes_min} run{'s' if self.takes_min > 1 else ''}"
        if self.takes_max is not None and info.runs > self.takes_max:
            return f"takes at most {self.takes_max} runs"
        return self.needs(info) if self.needs else None

    def as_json(self, info: L.Inputs | None = None) -> dict[str, Any]:
        why = self.ready(info) if info is not None else (self.adapter or None)
        return {"key": self.key, "label": self.label, "group": self.group, "summary": self.summary, "draw": self.draw,
                "ready": why is None, "reason": why, "needs_adapter": bool(self.adapter),
                "foxglove": self.foxglove is not None or self.spec is not None, "takes_min": self.takes_min,
                "takes_max": self.takes_max}  # fmt: skip


# ── reading what runs hold ──────────────────────────────────────────────────────────────────────────────────────


def inputs_of(entries: Sequence[Any]) -> L.Inputs:
    """Sample each selected run's topics (one message per topic is enough to know its joints and array fields)."""
    from robot_dashboards.dashboard import catalog

    found: dict[str, L.Topic] = {}
    backends: list[str] = []
    has_urdf = False
    for entry in entries:
        backends.append(str(entry.manifest.get("backend") or "run"))
        has_urdf = has_urdf or catalog.urdf_of(entry) is not None
        for topic, (type_name, sample, count) in catalog.topic_samples(entry).items():
            if topic in found:
                found[topic] = L.Topic(topic, found[topic].type, found[topic].joints, found[topic].array_fields,
                                       found[topic].count + count)  # fmt: skip
                continue
            joints: tuple[str, ...] = ()
            arrays: tuple[str, ...] = ()
            if isinstance(sample, dict) and isinstance(sample.get("name"), list):
                joints = tuple(str(n) for n in sample["name"])
                arrays = tuple(_array_paths(sample, len(joints)))
            found[topic] = L.Topic(topic, type_name, joints, arrays, count)
    return L.Inputs(tuple(found.values()), len(entries), tuple(backends), has_urdf, "/events" in found)


def _array_paths(sample: dict, n: int):
    """The JSON accessors of `sample`'s per-joint arrays: `position` for a plain list, `position.data` for robot_msgs'
    encoded array ({dtype, shape, data}). WHY the accessor, not the field: Foxglove's message path and the Rerun
    renderer both index the same JSON (`/servo/state.position.data[2]`)."""
    for key, value in sample.items():
        if key in ("name", "_type"):
            continue
        if isinstance(value, list) and len(value) == n and all(isinstance(x, (int, float)) for x in value):
            yield key
        elif isinstance(value, dict) and isinstance(value.get("data"), list) and len(value["data"]) == n:
            yield f"{key}.data"


def base_field(accessor: str) -> str:
    return accessor.split(".", 1)[0]


# ── the standard layouts (generated from the topics) ───────────────────────────────────────────────────────────


def _joint_topics(info: L.Inputs) -> tuple[list[L.Topic], list[L.Topic]]:
    # WHY the suffix: robot_msgs type names carry their module ("control/ServoState")
    measured = [t for t in info.topics if t.type.split("/")[-1] in ("ServoState", "JointState") and t.joints]
    commanded = [t for t in info.topics if t.type.split("/")[-1] == "ServoCommand" and t.joints]
    return measured, commanded


def _series(topics: list[L.Topic], joint: str, field: str, label: str) -> list[L.Series]:
    out = []
    for t in topics:
        accessor = next((a for a in t.array_fields if base_field(a) == field), None)
        if joint in t.joints and accessor:
            out.append(L.Series(t.topic, accessor, t.joints.index(joint), label if len(topics) == 1 else f"{label} {t.topic}",
                                degrees=field in ("position", "velocity")))  # fmt: skip
    return out


UNITS = {"position": "°", "velocity": "°/s", "effort": "N·m"}


def _joint_plot(info: L.Inputs, joint: str, field: str) -> L.Plot | None:
    measured, commanded = _joint_topics(info)
    series = _series(measured, joint, field, "measured") + _series(commanded, joint, field, "command")
    return L.Plot(f"{joint} · {field} {UNITS.get(field, '')}".strip(), tuple(series), UNITS.get(field, "")) if series else None


def _needs_joints(info: L.Inputs) -> str | None:
    measured, _ = _joint_topics(info)
    return None if measured else "no ServoState or JointState topic in these runs"


def joint_tracking(info: L.Inputs) -> L.Node:
    """One tab per signal (position, velocity, effort), a plot per joint, command over measured."""
    tabs = []
    for field in STATE_FIELDS:
        plots = [p for j in info.joints if (p := _joint_plot(info, j, field))]
        if plots:
            tabs.append((field.capitalize(), L.grid(plots, 3)))
    return L.Tabs(tuple(tabs))


def composed_robot(info: L.Inputs) -> L.Node:
    """The composed robot viewer's page as a spec: per joint, position / velocity / effort stacked (its servo view),
    the events, and every topic raw. The app draws the real composed viewer (robot_viewer); this is its Foxglove twin."""
    joints = []
    for joint in info.joints:
        stack = [p for f in STATE_FIELDS if (p := _joint_plot(info, joint, f))]
        if stack:
            joints.append(L.Split("column", tuple(stack)))
    tabs: list[tuple[str, L.Node]] = [("Joints", L.grid(joints, 3))] if joints else []
    if info.has_events:
        tabs.append(("Events", L.Split("row", (L.EventLog(), L.RawMessages("/events")), (0.6, 0.4))))
    poses = pose_topics(info)
    if poses:
        tabs.append(("3D", L.Scene3D("3D · " + ", ".join(poses), poses)))
    tabs.append(("Raw", raw_topics(info)))
    return L.Tabs(tuple(tabs))


POSE_TYPES = ("Pose", "PoseStamped")


def pose_topics(info: L.Inputs) -> tuple[str, ...]:
    """Topics carrying a robot_msgs Pose or PoseStamped (e.g. /tcp): the 3D tab draws them."""
    return tuple(t.topic for t in info.topics if t.type.split("/")[-1] in POSE_TYPES)


def events_timeline(info: L.Inputs) -> L.Node:
    positions = [p for j in info.joints if (p := _joint_plot(info, j, "position"))]
    lower = L.grid(positions, 3) if positions else L.RawMessages(info.topics[0].topic if info.topics else "/events")
    return L.Split("column", (L.Split("row", (L.EventLog(), L.RawMessages("/events")), (0.6, 0.4)), lower), (0.4, 0.6))


def raw_topics(info: L.Inputs) -> L.Node:
    return L.Tabs(tuple((t.topic, L.RawMessages(t.topic)) for t in info.topics)) if info.topics else \
        L.Note("Raw", "No topics in these runs.")


STANDARD_LAYOUTS: tuple[Layout, ...] = (
    # WHY first and the default: Zach, 2026-11-30, "The default view should be our composed rerun views"
    Layout("composed_robot", "Composed robot viewer", STANDARD,
           "robot_viewer's page: the URDF, one tab per part, every selected run overlaid on each joint's plots.",
           spec=composed_robot, draw="robot_viewer", needs=_needs_joints),
    Layout("joint_tracking", "Joint tracking", STANDARD,
           "Command over measured for every joint: position, velocity and effort tabs.",
           spec=joint_tracking, needs=_needs_joints),
    Layout("events_timeline", "Events / timeline", STANDARD,
           "The run's events (run.event(), /events) over every joint's position.",
           spec=events_timeline, needs=lambda i: None if i.has_events else "no /events in these runs (run.event())"),
    Layout("raw_topics", "Raw messages", STANDARD, "Every topic's messages as recorded, one tab per topic.",
           spec=raw_topics, takes_max=1),
)


# ── custom layouts: Foxglove layout files or spec files under CUSTOM_DIR ──────────────────────────────────────


def custom_layouts(directory: Path | None = None) -> list[Layout]:
    """`<dir>/*.json`: a Foxglove layout (has `layout`/`configById`) is offered as is, for Open in Foxglove."""
    found = []
    for path in sorted(Path(directory or CUSTOM_DIR).glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "configById" in data:
            found.append(Layout(f"custom:{path.stem}", path.stem.replace("-", " ").replace("_", " "), CUSTOM,
                                f"Foxglove layout imported from {path.name}", draw="foxglove-only", takes_max=1,
                                foxglove=data))  # fmt: skip
    return found


def available(directory: Path | None = None) -> list[Layout]:
    from robot_dashboards.layouts.usecases import USE_CASE_LAYOUTS

    return [*STANDARD_LAYOUTS, *USE_CASE_LAYOUTS, *sppm_layouts(), *custom_layouts(directory)]


def sppm_layouts() -> list[Layout]:
    """The SPPM viewer (layouts.sppm): one layout per back end of the SPPM run contract, drawn by its own Rerun page.

    WHY layouts and not an app (Zach, 2026-11-30/12-01): his own viewers "haven't been that helpful"; the SPPM viewer is
    stock Rerun with a layout per back end (Kinematics / Physics / Reality), switched like every other layout here."""
    from robot_dashboards.layouts import sppm

    summaries = {
        "sppm_kinematics": "SPPM on the kinematic back end: the arm in 3D, stage + pick + collision lanes, events, "
                           "declines, Recent failures (click one: the cursor lands on its clip).",
        "sppm_physics": "SPPM on MuJoCo: planned vs executed vs measured per joint [deg], tracking error, contacts, "
                        "videos, traj_compare's Target vs run, Recent failures.",
        "sppm_reality": "SPPM on the real arm (R3): cameras, the twin overlay, effort / i_q and temperature, the picks, "
                        "Recent failures.",
    }  # fmt: skip
    return [Layout(key, sppm.LABELS[key], USE_CASE, summaries[key], spec=sppm.spec(key), draw=f"sppm:{key}",
                   takes_max=1, needs=sppm.needs(backend))
            for backend, key in sppm.KEYS.items()]  # fmt: skip


def get(key: str, directory: Path | None = None) -> Layout:
    for layout in available(directory):
        if layout.key == key:
            return layout
    raise KeyError(f"no layout {key!r}")


DEFAULT = "composed_robot"

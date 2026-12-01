"""One layout spec, three renderers: a backend-free description of a page over a run's topics.

    from robot_dashboards.layouts import spec as L

    page = L.Tabs((("Joints", L.grid([L.Plot("elbow", (L.Series("/servo/state", "position", 2, "measured"),))])),
                   ("Events", L.EventLog())))

Renderers: `layouts.rerun` (a Rerun blueprint + the run's data logged to match), `layouts.foxglove` (a Foxglove layout
JSON over the run's own MCAP topics), and the app (which embeds the Rerun rendering). WHY a spec of our own rather than
a Rerun blueprint or a Foxglove layout as the source: Zach (2026-11-30) wants both viewers as backdoors onto the same
data folder, with the same layouts; each viewer's format is an output, never the truth.

Nodes: `Plot` (series on one time axis), `Scene3D`, `RawMessages`, `EventLog` (the run's /events), `Note` (markdown),
`Split` (row/column, n children), `Tabs`. Angles: a `Series` with `degrees=True` is converted on screen (Zach's rule),
data stays SI.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Union


@dataclass(frozen=True)
class Series:
    """One line: `topic`'s `field`, a JSON accessor (`position.data` with `index` 2 is position.data[2]), labelled."""

    topic: str
    field: str
    index: int | None = None
    label: str = ""
    degrees: bool = False


@dataclass(frozen=True)
class Plot:
    title: str
    series: tuple[Series, ...]
    unit: str = ""


@dataclass(frozen=True)
class Scene3D:
    title: str = "3D"
    topics: tuple[str, ...] = ()  # pose topics drawn in it (robot_msgs Pose / PoseStamped; Foxglove via the converter)


@dataclass(frozen=True)
class RawMessages:
    topic: str
    title: str = ""


@dataclass(frozen=True)
class EventLog:
    topic: str = "/events"
    title: str = "Events"


@dataclass(frozen=True)
class Note:
    title: str
    markdown: str


@dataclass(frozen=True)
class Split:
    direction: str  # "row" (side by side) | "column" (stacked)
    children: tuple[Node, ...]
    shares: tuple[float, ...] = ()  # relative sizes; empty = equal

    def __post_init__(self) -> None:
        if self.direction not in ("row", "column"):
            raise ValueError(f"Split direction {self.direction!r} is not row or column")
        if not self.children:
            raise ValueError("a Split needs at least one child")


@dataclass(frozen=True)
class Tabs:
    tabs: tuple[tuple[str, Node], ...]


Node = Union[Plot, Scene3D, RawMessages, EventLog, Note, Split, Tabs]


def grid(nodes: Sequence[Node], columns: int = 3) -> Node:
    """Nodes in rows of `columns` (a column of rows)."""
    nodes = list(nodes)
    if len(nodes) == 1:
        return nodes[0]
    rows = [nodes[i:i + columns] for i in range(0, len(nodes), columns)]
    built = [r[0] if len(r) == 1 else Split("row", tuple(r)) for r in rows]
    return built[0] if len(built) == 1 else Split("column", tuple(built))


def walk(node: Node):
    """Every node, depth first."""
    yield node
    if isinstance(node, Split):
        for child in node.children:
            yield from walk(child)
    elif isinstance(node, Tabs):
        for _, child in node.tabs:
            yield from walk(child)


def topics_used(node: Node) -> set[str]:
    out: set[str] = set()
    for n in walk(node):
        if isinstance(n, Plot):
            out |= {s.topic for s in n.series}
        elif isinstance(n, (RawMessages, EventLog)):
            out.add(n.topic)
    return out


# ── the input: what a selection of runs holds ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Topic:
    """One topic of a run as a layout sees it: its type, the joint names its array fields index, those fields."""

    topic: str
    type: str
    joints: tuple[str, ...] = ()
    array_fields: tuple[str, ...] = ()  # e.g. position, velocity, effort (one value per joint)
    count: int = 0


@dataclass(frozen=True)
class Inputs:
    """What the selected runs hold: topics (union, first run's description wins), backends, runs, URDF present."""

    topics: tuple[Topic, ...]
    runs: int
    backends: tuple[str, ...]
    has_urdf: bool = False
    has_events: bool = False
    extras: dict = field(default_factory=dict)

    def topic(self, name: str) -> Topic | None:
        return next((t for t in self.topics if t.topic == name), None)

    def of_type(self, *types: str) -> list[Topic]:
        return [t for t in self.topics if t.type in types]

    @property
    def joints(self) -> tuple[str, ...]:
        seen: list[str] = []
        for t in self.topics:
            for j in t.joints:
                if j not in seen:
                    seen.append(j)
        return tuple(seen)

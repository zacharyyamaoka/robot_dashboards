"""One page per type, keyed by its robot_models Contract key (a part) or its level type (cell / station / arm / group).

    PAGES = {"servo": servo_page, "camera/rgb": camera_page, ..., "arm": group_page, "cell": group_page}

A level's recording is drawn by ONE page (round 2026-11-29, V4): its Rerun application id is its type
(`application_id_of`), and Rerun keeps one blueprint per application, so every servo of every run shares one layout.
That only holds if a part's page depends on nothing but its type: no part name, no source name, no "is there an effort
stream" branch. The part's identity is in its recording's name and its ``about`` document; every source overlays on
the same plots (one series per source under each plot's origin).

A group's page (V2's tree tabs inside the group's recording): its own page first (``▣ arm``), then one tab per child,
each that child's own page rooted at ``/part/<child>``; a child that is a group nests the same way. Its layout depends
on the shape below it (Rerun 0.40's entity filter takes ``**`` only at the end of a path, so a group page names its
parts' paths), so its application id is its type plus a hash of that shape: two arms built the same way share one.

Every page, part or group, carries the full-visibility panels (`panels`): status · health over time, the event stream,
diagnostics · logs, settings (read back), contract · utilities. A new part of a known type adds no page; a new type is
one entry here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import rerun.blueprint as rrb
from robot_msg_viz import TIMELINE

ROOT = "/part"
LEGEND = rrb.PlotLegend(corner="LeftTop", visible=True)
PANEL_NAMES = ("status · health", "event stream", "diagnostics · logs", "settings (read back)", "contract · utilities")
ICONS = {"servo": "⚙", "camera": "◉", "gripper": "✋", "conveyor": "⇶", "encoder": "◔", "arm": "🦾", "station": "▣",
         "group": "▤", "cell": "▦"}  # fmt: skip
GROUP_TYPES = ("cell", "station", "arm", "group")


def family(type_: str) -> str:
    """``camera/rgbd`` -> ``camera``: what the Contents page groups by."""
    return type_.split("/")[0]


def application_id_of(type_: str, shape: str = "") -> str:
    """A type's Rerun application id: ``servo_page``, ``camera_rgbd_page``; a group's carries its shape hash."""
    base = type_.replace("/", "_") + "_page"
    return f"{base}_{shape}" if shape else base


# ── the shape a group page is built from (never the Part itself: the page must not see names it does not show) ──────


@dataclass(frozen=True)
class Shape:
    """A level as its page sees it: its type and kind, and its children by entity segment (their tab titles)."""

    type: str
    kind: str
    children: tuple[tuple[str, Shape], ...] = ()
    has_3d: bool = False

    def digest(self) -> str:
        return hashlib.sha1(repr(self).encode()).hexdigest()[:8]

    def below(self, prefix: str = "") -> list[tuple[str, Shape]]:
        """(relative entity path, shape) of every part (non-group) below, depth first."""
        out = []
        for seg, child in self.children:
            path = f"{prefix}{seg}"
            if child.kind == "group":
                out += child.below(path + "/")
            else:
                out.append((path, child))
        return out


# ── the panels every page carries ──────────────────────────────────────────────────────────────────────────────────


def panels(root: str, below: list[str] | None = None) -> rrb.Container:
    """status · health, the event stream, diagnostics · logs, settings (read back), contract · utilities.

    `below`: a group's page gathers every part below it (by relative path) into the first three, one lane or line each
    (the entity path column says whose); its settings and contract documents are the group's own summaries."""
    kids = [f"{root}/{rel}" for rel in below] if below is not None else [root]
    timeline = rrb.StateTimelineView(origin=root, contents=[c for k in kids for c in (f"{k}/status/**", f"{k}/health/**")],
                                     name=PANEL_NAMES[0])  # fmt: skip
    columns = ["loglevel", "entitypath", "body"] if below is not None else ["loglevel", "body"]
    events = rrb.TextLogView(origin=root, contents=[f"{k}/events" for k in kids], name=PANEL_NAMES[1],
                             columns=rrb.TextLogColumns(timeline_columns=[TIMELINE], text_log_columns=columns))
    diagnostics = rrb.TextLogView(origin=root, contents=[c for k in kids for c in (f"{k}/diagnostics", f"{k}/logs")],
                                  name=PANEL_NAMES[2],
                                  columns=rrb.TextLogColumns(timeline_columns=[TIMELINE],
                                                             text_log_columns=["loglevel", "entitypath", "body"]))
    docs = rrb.Horizontal(rrb.TextDocumentView(origin=f"{root}/settings", name=PANEL_NAMES[3]),
                          rrb.TextDocumentView(origin=f"{root}/about", name=PANEL_NAMES[4]))
    return rrb.Vertical(timeline, events, diagnostics, docs, row_shares=[0.8, 1.0, 0.9, 1.4])


def _plot(root: str, signal: str, name: str) -> rrb.TimeSeriesView:
    return rrb.TimeSeriesView(origin=f"{root}/read/{signal}", name=name, plot_legend=LEGEND)


def _page(streams: list, root: str, name: str) -> rrb.Container:
    shares = [1.5] + [1.0] * (len(streams) - 1)
    return rrb.Horizontal(rrb.Vertical(*streams, row_shares=shares), panels(root), column_shares=[1.35, 1.0], name=name)


# ── the part pages (one per Contract key) ──────────────────────────────────────────────────────────────────────────

ERROR = "position error ° / m · each source − reference (one source: − command)"


def servo_page(root: str, name: str = "servo") -> rrb.Container:
    """V1's big plots: position (every source and the command overlaid), velocity, effort (grey: the cap), error."""
    return _page([_plot(root, "position", "position ° / m · every source + command (yellow)"),
                  _plot(root, "velocity", "velocity °/s / m/s"), _plot(root, "effort", "effort N·m / N · grey: cap"),
                  _plot(root, "error", ERROR)], root, name)  # fmt: skip


def gripper_page(root: str, name: str = "gripper") -> rrb.Container:
    """Every finger of every source on one plot (a source's second finger darker), then effort and error."""
    return _page([_plot(root, "position", "fingers ° / m · every source + command"),
                  _plot(root, "effort", "finger effort"), _plot(root, "error", ERROR)], root, name)


def conveyor_page(root: str, name: str = "conveyor") -> rrb.Container:
    """Belt speed first (what a conveyor is judged on), then travel and its error."""
    return _page([_plot(root, "velocity", "belt speed · every source + command"), _plot(root, "position", "travel"),
                  _plot(root, "error", "travel error · each source − reference (one source: − command)")], root, name)


def encoder_page(root: str, name: str = "encoder") -> rrb.Container:
    """An encoder only measures: its angle, then its rate."""
    return _page([_plot(root, "position", "angle ° / m · every source"), _plot(root, "velocity", "rate")], root, name)


def camera_page(root: str, name: str = "camera") -> rrb.Container:
    """The camera's frames, every source side by side in one view (each its own 2D offset, labelled)."""
    return _page([rrb.Spatial2DView(origin=f"{root}/image", name="image · every source side by side")], root, name)


def hyperspectral_page(root: str, name: str = "camera/hyperspectral") -> rrb.Container:
    """The middle band of the cube, every source side by side, and the centre pixel's spectrum."""
    return _page([rrb.Spatial2DView(origin=f"{root}/image", name="middle band · every source side by side"),
                  rrb.BarChartView(origin=f"{root}/read/spectrum", name="spectrum at the centre pixel, per band")],
                 root, name)  # fmt: skip


PART_PAGES: dict[str, Callable[..., rrb.Container]] = {
    "servo": servo_page, "camera/rgb": camera_page, "camera/rgbd": camera_page,
    "camera/hyperspectral": hyperspectral_page, "gripper": gripper_page, "conveyor": conveyor_page,
    "encoder": encoder_page,
}  # fmt: skip


# ── the group page (cell, station, arm, group): its own page first, then its children ─────────────────────────────


def own_page(root: str, shape: Shape, name: str) -> rrb.Container:
    """A group's own page: its 3D (when the run has a URDF), every joint part's error below it, else its cameras."""
    below = shape.below()
    streams: list = []
    if shape.has_3d:
        streams.append(rrb.Spatial3DView(origin="/world", name="3D · one arm per source"))
    moving = [rel for rel, s in below if s.kind in ("servo", "gripper", "conveyor", "encoder")]
    if moving:
        streams.append(rrb.TimeSeriesView(origin=root, contents=[f"{root}/{rel}/read/error/**" for rel in moving],
                                          name="tracking error · every part below", plot_legend=LEGEND))  # fmt: skip
    if not streams:
        streams += [rrb.Spatial2DView(origin=f"{root}/{rel}/image", name=f"{rel} · image") for rel, s in below
                    if s.kind == "camera"][:4]  # fmt: skip
    if not streams:
        streams.append(rrb.TextDocumentView(origin=f"{root}/about", name="what is below"))
    shares = [1.6] + [1.0] * (len(streams) - 1)
    return rrb.Horizontal(rrb.Vertical(*streams, row_shares=shares), panels(root, below=[rel for rel, _ in below]),
                          column_shares=[1.3, 1.0], name=name)  # fmt: skip


def group_page(root: str, shape: Shape, name: str | None = None) -> rrb.Container:
    tabs = [own_page(root, shape, f"▣ {shape.type}")]
    for seg, child in shape.children:
        tabs.append(page(child, f"{root}/{seg}", seg))
    return rrb.Tabs(*tabs, name=name or shape.type, active_tab=0)


def page(shape: Shape, root: str = ROOT, name: str | None = None) -> rrb.Container:
    """THE page of a level of this shape, rooted at `root` (``/part`` in its own recording, ``/part/<child>`` inside
    its parent's)."""
    if shape.kind == "group":
        return group_page(root, shape, name)
    return PAGES[shape.type](root, name or shape.type)


PAGES: dict[str, Callable[..., rrb.Container]] = {**PART_PAGES, **{t: group_page for t in GROUP_TYPES}}


def blueprint(shape: Shape) -> rrb.Blueprint:
    # WHY the blueprint panel open: it lists the loaded recordings grouped by application, i.e. type → part
    return rrb.Blueprint(page(shape), rrb.BlueprintPanel(state="expanded"), rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="collapsed", timeline=TIMELINE), collapse_panels=False)  # fmt: skip


def contents_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(rrb.TextDocumentView(origin="/contents", name="Contents"), rrb.BlueprintPanel(state="expanded"),
                         rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(state="collapsed"),
                         collapse_panels=False)  # fmt: skip

"""The page's layout, composed from the description tree: one stock view per part kind, a group is its children's views.

    STOCK_VIEWS = {"servo": servo_view, "camera": camera_view, "gripper": gripper_view, "conveyor": conveyor_view}

A new part kind is one entry here and one in tree.KINDS; a new part of a known kind is no edit at all.

How a group composes (recursively, the same rule at every depth):
- only leaves below it (servos, cameras, ...) -> a Grid of their views;
- nested parts below it -> Tabs: each nested part (and each camera / gripper / conveyor) is its own tab, the group's
  own servos share one tab named after the group.
The root's composition is the page's right half, plus the Config tab (V1's) at the end.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import rerun.blueprint as rrb
from robot_msg_viz._engine import part as entity_part

from robot_dashboards.robot_viewer.tree import Part

LEGEND = rrb.PlotLegend(corner="LeftTop", visible=True)
NO_LEGEND = rrb.PlotLegend(visible=False)


def label(name: str, parent: str = "", path: bool = False) -> str:
    """``front_right_wrist_1_joint`` under ``front_right`` -> ``wrist_1``: what a title shows. `path`: entity-safe."""
    if path:
        return entity_part(name)
    short = name[len(parent) + 1:] if parent and name.startswith(parent + "_") else name
    short = short[: -len("_joint")] if short.endswith("_joint") and len(short) > 6 else short
    return entity_part(short) if path else short


def _units(part: Part) -> tuple[str, str, str]:
    prismatic = any(t == "prismatic" for t in part.joint_types.values())
    return ("m", "m/s", "N") if prismatic else ("°", "°/s", "N·m")


def _plot(path: str, signal: str, name: str, legend: bool = False) -> rrb.TimeSeriesView:
    return rrb.TimeSeriesView(origin=f"/robot/{path}/{signal}", name=name, plot_legend=LEGEND if legend else NO_LEGEND)


class _Ctx:
    def __init__(self, data: Any) -> None:
        self.data = data
        self.compare = data.reference is not None and len(data.order) >= 2

    def has(self, joints: tuple[str, ...], field: str) -> bool:
        d = self.data
        for s in d.order:
            for j in joints:
                for table in (d.measured[s], d.commanded[s]):
                    got = table.get(j)
                    if got is not None and getattr(got, field) is not None:
                        return True
        return False


def servo_view(path: str, part: Part, ctx: _Ctx, parent: str = "", legend: bool = True) -> rrb.Container:
    """V1's big per-joint plots: position (the sources and the command overlaid), velocity, effort, error vs reference.

    `legend`: only the first servo of a grid carries it (one colour per source on the whole page; a legend in every
    cell covered the curves)."""
    pos, vel, eff = _units(part)
    name = label(part.name, parent)
    views = [_plot(path, "position", f"{name} · position {pos} · every source + command", legend=legend)]
    shares = [1.6]
    if ctx.has(part.joints, "velocity"):
        views.append(_plot(path, "velocity", f"{name} · velocity {vel}"))
        shares.append(1.0)
    if ctx.has(part.joints, "effort") or ctx.has(part.joints, "max_effort"):
        views.append(_plot(path, "effort", f"{name} · effort {eff} (grey: cap)"))
        shares.append(1.0)
    if ctx.compare:
        views.append(_plot(path, "error", f"{name} · position − {ctx.data.reference} {pos}"))
        shares.append(1.0)
    return rrb.Vertical(*views, row_shares=shares, name=name)


def gripper_view(path: str, part: Part, ctx: _Ctx, parent: str = "") -> rrb.Container:
    """Every finger on one plot (each source's hue, the second finger darker), then effort and error the same way."""
    pos, vel, eff = _units(part)
    name = label(part.name, parent)
    fingers = " / ".join(label(j, part.name) for j in part.joints)
    views = [_plot(path, "position", f"{name} gripper · fingers {fingers} {pos}", legend=True)]
    shares = [1.6]
    if ctx.has(part.joints, "effort") or ctx.has(part.joints, "max_effort"):
        views.append(_plot(path, "effort", f"{name} · finger effort {eff}"))
        shares.append(1.0)
    if ctx.compare:
        views.append(_plot(path, "error", f"{name} · fingers − {ctx.data.reference} {pos}"))
        shares.append(1.0)
    return rrb.Vertical(*views, row_shares=shares, name=name)


def conveyor_view(path: str, part: Part, ctx: _Ctx, parent: str = "") -> rrb.Container:
    """Belt speed first (what a conveyor is judged on), then travel."""
    pos, vel, eff = _units(part)
    name = label(part.name, parent)
    views = [_plot(path, "velocity", f"{name} conveyor · belt speed {vel} · every source + command", legend=True),
             _plot(path, "position", f"{name} · travel {pos}")]
    shares = [1.6, 1.0]
    if ctx.compare:
        views.append(_plot(path, "error", f"{name} · travel − {ctx.data.reference} {pos}"))
        shares.append(1.0)
    return rrb.Vertical(*views, row_shares=shares, name=name)


def camera_view(path: str, part: Part, ctx: _Ctx, parent: str = "") -> rrb.Container:
    """The camera's image, one panel per source that recorded it, side by side (sim render next to the real frame)."""
    name = label(part.name, parent)
    have = [s for s in ctx.data.order if part.name in ctx.data.images[s]]
    if not have:
        return rrb.Vertical(rrb.TextDocumentView(origin=f"/robot/{path}/missing", name=f"{name} · no frames"),
                            name=name)  # fmt: skip
    return rrb.Horizontal(*[rrb.Spatial2DView(origin=f"/robot/{path}/image/{s}", name=f"{name} · {s}") for s in have],
                          name=name)  # fmt: skip


def encoder_view(path: str, part: Part, ctx: _Ctx, parent: str = "") -> rrb.Container:
    """An encoder only measures: its angle (every source), then its rate."""
    pos, vel, _ = _units(part)
    name = label(part.name, parent)
    return rrb.Vertical(_plot(path, "position", f"{name} encoder · angle {pos} · every source", legend=True),
                        _plot(path, "velocity", f"{name} · rate {vel}"), row_shares=[1.6, 1.0], name=name)


STOCK_VIEWS: dict[str, Callable[..., rrb.Container]] = {
    "servo": servo_view, "camera": camera_view, "gripper": gripper_view, "conveyor": conveyor_view,
    "encoder": encoder_view,
}  # fmt: skip


def _grid(views: list[rrb.Container], name: str) -> rrb.Container:
    if len(views) == 1:
        return rrb.Vertical(*views, name=name)
    columns = min(3, math.ceil(math.sqrt(len(views)))) if len(views) > 2 else len(views)
    return rrb.Grid(*views, grid_columns=columns, name=name)


def compose(part: Part, ctx: _Ctx, prefix: str = "", name: str | None = None,
            joints_name: str | None = None) -> list[rrb.Container]:
    """A group's tabs (or its one Grid, when nothing below it nests): the rule in the module docstring.

    `name` titles the single Grid; `joints_name` the group's own-servos tab when there are several tabs."""
    name = name or part.name
    joints_name = joints_name or name

    def path_of(child: Part) -> str:
        return f"{prefix}{child.name}"

    def view(child: Part) -> rrb.Container:
        return STOCK_VIEWS[child.kind](path_of(child), child, ctx, part.name)

    servos = [c for c in part.children if c.kind == "servo"]
    others = [c for c in part.children if c.kind != "servo"]
    def servo_grid(servos: list[Part]) -> list[rrb.Container]:
        return [servo_view(path_of(c), c, ctx, part.name, legend=i == 0) for i, c in enumerate(servos)]

    if not others:
        return [_grid(servo_grid(servos), name)]
    if not servos and len(others) == 1 and others[0].kind != "group":
        return [_grid([view(others[0])], name)]
    tabs: list[rrb.Container] = []
    if servos:
        tabs.append(_grid(servo_grid(servos), joints_name))
    for child in others:
        if child.kind == "group":
            short = label(child.name, part.name)
            inner = compose(child, ctx, path_of(child) + "/", name=short, joints_name=f"{short} joints")
            tabs.append(inner[0] if len(inner) == 1 else rrb.Tabs(*inner, name=short))
        else:
            tabs.append(view(child))
    return tabs


def blueprint(tree: Part, data: Any, *, has_3d: bool, title: str = "", active_tab: int = 0,
              eye: Any = None) -> rrb.Blueprint:
    ctx = _Ctx(data)
    tabs = compose(tree, ctx)
    config = rrb.Vertical(*[rrb.TextDocumentView(origin=f"/config/{doc}", name=_doc_name(doc, tree))
                            for doc in _config_doc_names(tree)], name="Config")  # fmt: skip
    right = rrb.Tabs(*tabs, config, active_tab=active_tab)
    page = right
    if has_3d:
        three_d = rrb.Spatial3DView(origin="/world", name=f"3D · {tree.name} · one arm per source",
                                   **({"eye_controls": eye} if eye is not None else {}))
        page = rrb.Horizontal(three_d, right, column_shares=[1, 2])
    return rrb.Blueprint(page, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="collapsed", timeline="t"), collapse_panels=False)  # fmt: skip


def _config_doc_names(tree: Part) -> list[str]:
    names = ["sources"]
    for path, part in tree.walk():
        if part.config:
            top = path.split("/")[0] if "/" in path else "_root"
            if top not in names:
                names.append(top)
    return names


def _doc_name(doc: str, tree: Part) -> str:
    return {"sources": "sources · what each backend is", "_root": f"{tree.name} · parts"}.get(doc, f"{doc} · parts")


def tab_names(tree: Part, data: Any) -> list[str]:
    """The page's top-level tab names, in order (tests and the report read them)."""
    return [str(t.name) for t in compose(tree, _Ctx(data))] + ["Config"]

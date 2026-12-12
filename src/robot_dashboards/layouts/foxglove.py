"""Render a layout to a Foxglove layout JSON over the run's own MCAP topics (Import from file…, or opened with the run).

    doc = foxglove.layout_json(node)      # {"configById", "layout", "globalVariables", "userNodes", "playbackConfig"}

The JSON itself is written by robot_msg_viz.foxglove_layout, the one Foxglove writer (robot_model_viz's per-level
pages use it too); this module only maps the spec onto it. Panels: Plot (one path per series: `/servo/state.position.data[2].@degrees`), RawMessages (`topicPath`), the run's
events as StateTransitions on `/events.name` (Log needs foxglove.Log messages; ours are JSON), 3D, Markdown for notes,
Tab for Tabs; Split becomes Foxglove's binary mosaic ({first, second, direction, splitPercentage}).

Foxglove opens one run at a time here: several selected runs share topic names, and Foxglove would merge them into one
stream. Comparing runs is the Rerun renderer's job (one source per run).
"""

from __future__ import annotations

import json
from typing import Any

from robot_msg_viz import foxglove_layout as fl

from robot_dashboards.layouts import spec as L


def message_path(series: L.Series) -> str:
    path = f"{series.topic}.{series.field}" + (f"[{series.index}]" if series.index is not None else "")
    return path + (".@degrees" if series.degrees else "")


def node_of(node: L.Node) -> dict[str, Any]:
    """The spec node as a robot_msg_viz.foxglove_layout node (the one Foxglove writer, shared with robot_model_viz)."""
    if isinstance(node, L.Plot):
        return fl.plot(node.title, [message_path(s) for s in node.series], [s.label or s.field for s in node.series])
    if isinstance(node, L.RawMessages):
        return fl.raw(node.topic, node.title or node.topic)
    if isinstance(node, L.EventLog):
        return fl.state_transitions([f"{node.topic}.name"], node.title)
    if isinstance(node, L.Scene3D):
        # its pose topics are robot_msgs Pose / PoseStamped: the shipped converter extension (foxglove_ext) turns them
        # into foxglove.PoseInFrame, which the stock 3D panel draws
        return fl.panel("3D", {"topics": {t: {"visible": True} for t in node.topics}}, node.title)
    if isinstance(node, L.Note):
        return fl.markdown(f"# {node.title}\n\n{node.markdown}", node.title)
    if isinstance(node, L.Split):
        return fl.split(node.direction, [node_of(c) for c in node.children], list(node.shares) or None)
    if isinstance(node, L.Tabs):
        return fl.tabs([(title, node_of(child)) for title, child in node.tabs])
    raise TypeError(f"no Foxglove panel for {type(node).__name__}")


def layout_json(node: L.Node, *, speed: float = 1.0) -> dict[str, Any]:
    doc = fl.layout(node_of(node), speed=speed)
    # WHY: robot-msg-viz before 4964cd2 (2026-12-11) also writes Lichtblick's title key, and pyproject's >=0.1.0 and the
    # site workflow's pin both allow it; Zach: "we should stop using Lichtblick." Delete once both require 4964cd2.
    for config in doc["configById"].values():
        config.pop("lichtblickPanelTitle", None)
    return doc


def dumps(node: L.Node) -> str:
    return json.dumps(layout_json(node), indent=2)


# validation lives with the writer (robot_msg_viz.foxglove_layout): the rules of Foxglove 3.6.1's own layout tool
validate = fl.validate
PANEL_TYPES = fl.PANEL_TYPES

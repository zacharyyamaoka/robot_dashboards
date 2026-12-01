"""Render a layout to a Foxglove layout JSON over the run's own MCAP topics (Import from file…, or opened with the run).

    doc = foxglove.layout_json(node)      # {"configById", "layout", "globalVariables", "userNodes", "playbackConfig"}

Panels: Plot (one path per series: `/servo/state.position.data[2].@degrees`), RawMessages (`topicPath`), the run's
events as StateTransitions on `/events.name` (Log needs foxglove.Log messages; ours are JSON), 3D, Markdown for notes,
Tab for Tabs; Split becomes Foxglove's binary mosaic ({first, second, direction, splitPercentage}).

Foxglove opens one run at a time here: several selected runs share topic names, and Foxglove would merge them into one
stream. Comparing runs is the Rerun renderer's job (one source per run).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from robot_dashboards.layouts import spec as L


def message_path(series: L.Series) -> str:
    path = f"{series.topic}.{series.field}" + (f"[{series.index}]" if series.index is not None else "")
    return path + (".@degrees" if series.degrees else "")


class _Builder:
    def __init__(self) -> None:
        self.config: dict[str, Any] = {}

    def _id(self, kind: str, seed: str) -> str:
        n = 0
        while True:
            pid = f"{kind}!{hashlib.sha1(f'{seed}:{n}'.encode()).hexdigest()[:8]}"
            if pid not in self.config:
                return pid
            n += 1

    def panel(self, kind: str, config: dict[str, Any], seed: str) -> str:
        pid = self._id(kind, seed)
        self.config[pid] = config
        return pid

    def build(self, node: L.Node, seed: str = "root") -> Any:
        if isinstance(node, L.Plot):
            # WHY these keys: Foxglove 3.6.1's own Plot defaults (its renderer bundle, module 56455), plus the panel title
            return self.panel("Plot", {
                "foxglovePanelTitle": node.title,
                "paths": [{"value": message_path(s), "enabled": True, "timestampMethod": "receiveTime",
                           "label": s.label or s.field} for s in node.series],
                "showXAxisLabels": True, "showYAxisLabels": True, "showYAxisGridLines": True, "showLegend": True,
                "legendDisplay": "floating", "floatingLegendPosition": "top-left", "showPlotValuesInLegend": False,
                "isSynced": True, "xAxisVal": "timestamp", "xAxisDisplayMethod": "relative", "secondaryAxes": [],
            }, seed + node.title)  # fmt: skip
        if isinstance(node, L.RawMessages):
            return self.panel("RawMessages", {"foxglovePanelTitle": node.title or node.topic, "topicPath": node.topic, "diffEnabled": False, "diffMethod": "custom",
                                              "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"},
                              seed + node.topic)  # fmt: skip
        if isinstance(node, L.EventLog):
            return self.panel("StateTransitions", {"foxglovePanelTitle": node.title, "paths": [{"value": f"{node.topic}.name", "timestampMethod": "receiveTime",
                                                              "label": "event"}], "isSynced": True},
                              seed + "events")  # fmt: skip
        if isinstance(node, L.Scene3D):
            return self.panel("3D", {}, seed + "3d")
        if isinstance(node, L.Note):
            return self.panel("Markdown", {"markdown": f"# {node.title}\n\n{node.markdown}"}, seed + node.title)
        if isinstance(node, L.Split):
            return self._mosaic([self.build(c, f"{seed}/{i}") for i, c in enumerate(node.children)], node.direction,
                                list(node.shares) or [1.0] * len(node.children))  # fmt: skip
        if isinstance(node, L.Tabs):
            tabs = [{"title": title, "layout": self.build(child, f"{seed}/{title}")} for title, child in node.tabs]
            return self.panel("Tab", {"activeTabIdx": 0, "tabs": tabs}, seed + "tabs")
        raise TypeError(f"no Foxglove panel for {type(node).__name__}")

    @staticmethod
    def _mosaic(children: list[Any], direction: str, shares: list[float]) -> Any:
        """n children -> Foxglove's binary mosaic, each split's percentage from the shares on either side."""
        if len(children) == 1:
            return children[0]
        first, rest = shares[0], sum(shares[1:])
        return {"first": children[0], "second": _Builder._mosaic(children[1:], direction, shares[1:]),
                "direction": direction, "splitPercentage": round(100.0 * first / (first + rest), 2)}


def layout_json(node: L.Node, *, speed: float = 1.0) -> dict[str, Any]:
    builder = _Builder()
    root = builder.build(node)
    return {"configById": builder.config, "globalVariables": {}, "userNodes": {}, "playbackConfig": {"speed": speed},
            "layout": root}


def dumps(node: L.Node) -> str:
    return json.dumps(layout_json(node), indent=2)


# ── validation (sign-in free): the rules Foxglove's own layout tool states, the 3.6.1 panel types ─────────────────

PANEL_TYPES = {"Markdown", "StateTransitions", "Plot", "TransformTree", "3D", "Image", "Audio", "DiagnosticSummary",
               "DiagnosticStatusPanel", "Indicator", "Gauge", "Teleop", "map", "Parameters", "Publish", "CallService",
               "RawMessages", "RosOut", "Table", "TopicGraph", "SourceInfo", "GlobalVariableSliderPanel",
               "NodePlayground", "Tab", "Stack"}  # fmt: skip
_PATH = re.compile(r"^/[A-Za-z0-9_/]+(\.[A-Za-z_][A-Za-z0-9_]*(\[\d+\])?)+(\.@[a-z]+(\([^)]*\))?)?$")


def validate(doc: dict[str, Any], topics: set[str] | None = None) -> list[str]:
    """Problems with a layout JSON: a leaf without a config, a config no leaf uses, a panel type 3.6.1 lacks, a bad
    Tab, a message path that does not parse or names a topic the run lacks. Empty = loads as laid out."""
    problems: list[str] = []
    configs = doc.get("configById")
    if not isinstance(configs, dict) or "layout" not in doc:
        return ["needs configById and layout"]
    used: set[str] = set()

    def leaves(tree: Any, where: str) -> None:
        if isinstance(tree, str):
            used.add(tree)
            kind = tree.split("!", 1)[0]
            if "!" not in tree or kind not in PANEL_TYPES:
                problems.append(f"{where}: {tree!r} is not a 3.6.1 panel id")
            if tree not in configs:
                problems.append(f"{where}: {tree} has no config")
                return
            if kind == "Tab":
                tabs = configs[tree].get("tabs")
                if not isinstance(tabs, list) or not tabs:
                    problems.append(f"{tree}: Tab without tabs")
                    return
                for k, tab in enumerate(tabs):
                    if not isinstance(tab, dict) or "title" not in tab or "layout" not in tab:
                        problems.append(f"{tree}: tab {k} needs title and layout")
                    else:
                        leaves(tab["layout"], f"{tree}/{tab['title']}")
            return
        if not isinstance(tree, dict) or {"first", "second", "direction"} - set(tree):
            problems.append(f"{where}: a split needs first, second, direction")
            return
        if tree["direction"] not in ("row", "column"):
            problems.append(f"{where}: direction {tree['direction']!r}")
        pct = tree.get("splitPercentage", 50)
        if not 0 < float(pct) < 100:
            problems.append(f"{where}: splitPercentage {pct}")
        leaves(tree["first"], where + ".first")
        leaves(tree["second"], where + ".second")

    leaves(doc["layout"], "layout")
    for orphan in sorted(set(configs) - used):
        problems.append(f"{orphan}: config not in the layout")
    for pid, config in configs.items():
        paths = [p.get("value", "") for p in config.get("paths", [])] if isinstance(config, dict) else []
        if pid.startswith("RawMessages!"):
            paths = [config.get("topicPath", "")]
        for path in paths:
            if pid.startswith("RawMessages!"):
                ok = bool(re.match(r"^/[A-Za-z0-9_/]+$", path))
            else:
                ok = bool(_PATH.match(path))
            if not ok:
                problems.append(f"{pid}: path {path!r} does not parse")
            elif topics is not None:
                topic = path.split(".", 1)[0]
                if topic not in topics:
                    problems.append(f"{pid}: topic {topic} is not in the run")
    return problems

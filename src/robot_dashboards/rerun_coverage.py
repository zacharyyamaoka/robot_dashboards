"""traj_compare's trajectory coverage drawn in Rerun, so it lives in the run catalog beside the other layouts.

    log_coverage(rec, payload)                   # payload = traj_compare.coverage.analyze(trajectories).payload
    coverage_blueprint(payload) -> rrb.Container

traj_compare computes coverage (`traj_compare.coverage.analyze`, payload "traj_compare.coverage/1") and draws it with
data-ui, Matplotlib, Viser and W&B, never Rerun; this module only draws that payload, it recomputes nothing. Per joint:
the position and velocity histograms (bars over bin centres, in the payload's display unit: degrees for a revolute
joint), and the position-velocity plane (cells visited, a heat map); plus the headline numbers and how coverage grew run
by run. Static data: coverage is a property of the whole set of runs, not of a moment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = "/coverage"
# WHY gaps, a named series, units in the title: Zach's chart rule (bar gaps, a legend per colour, the axis says its unit)
GAP = 0.8  # each bar's width as a share of its slot
GROWTH = (95, 170, 200)
SAMPLES = (90, 150, 255)


def _part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "x"


def _display(payload: Mapping[str, Any], joint: Mapping[str, Any], signal: str) -> tuple[float, str]:
    kind = joint.get("kind", "revolute")
    base_unit = (payload.get("units") or {}).get(kind, {}).get(signal, "")
    display = joint.get("display") or {}
    scale = float(display.get("scale", 1.0))
    unit = display.get("unit", base_unit)
    # the display scale converts radians; a derivative keeps its time units (deg -> deg/s)
    if scale != 1.0 and base_unit.startswith("rad"):
        unit = base_unit.replace("rad", unit, 1)
    return scale, unit


def _numbers_markdown(payload: Mapping[str, Any]) -> str:
    rows = ["| | |", "|---|---|"]
    for n in payload.get("numbers") or []:
        value = n.get("value")
        text = "—" if value is None else (f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}")
        rows.append(f"| {n.get('label', n.get('key'))} | {text} {n.get('unit', '')} |")
    runs = payload.get("trajectories") or []
    lines = [f"## Coverage · {payload.get('title') or ''}".rstrip(" ·"), "", *rows, "", "### Runs (in the order added)", ""]
    for k, run in enumerate(runs, 1):
        lines.append(f"{k}. {run.get('name')}: {run.get('samples')} samples, {run.get('duration_s')} s, "
                     f"+{run.get('new_cells', 0)} new cells")  # fmt: skip
    lines += ["", "*traj_compare.coverage computes it; this page only draws its payload.*"]
    return "\n".join(lines)


def log_coverage(rec: Any, payload: Mapping[str, Any], root: str = ROOT) -> None:
    rec.log(f"{root}/summary", rr.TextDocument(_numbers_markdown(payload), media_type=rr.MediaType.MARKDOWN), static=True)
    growth = (payload.get("growth") or {}).get("visited_pct") or []
    if growth:
        rec.log(f"{root}/growth/visited_pct_of_q_qd_cells", rr.BarChart(
            np.asarray(growth, dtype=np.float64), abscissa=np.arange(1, len(growth) + 1, dtype=np.float64),
            widths=np.full(len(growth), GAP), color=GROWTH), static=True)  # fmt: skip
    for joint in payload.get("joints") or []:
        name = joint["name"]
        for signal in ("q", "qd"):
            hist = ((payload.get("hist") or {}).get(name) or {}).get(signal)
            if not hist:
                continue
            low, high, bins = hist["edges"]
            scale, _ = _display(payload, joint, signal)
            width = (high - low) / bins
            centres = (low + width * (np.arange(bins) + 0.5)) * scale
            rec.log(f"{root}/{signal}/{_part(name)}/samples_per_bin", rr.BarChart(
                np.asarray(hist["counts"], dtype=np.float64), abscissa=centres, widths=np.full(bins, width * scale * GAP),
                color=SAMPLES), static=True)  # fmt: skip
        plane = ((payload.get("planes") or {}).get(name) or {}).get("q_qd")
        if plane:
            shape = tuple(int(s) for s in plane["shape"])
            counts = np.asarray(plane["samples"], dtype=np.float64)
            if counts.size == shape[0] * shape[1]:
                grid = counts.reshape(shape)
                rec.log(f"{root}/q_qd/{_part(name)}", rr.Tensor(np.flipud(grid.T), dim_names=("velocity", "position")),
                        static=True)  # fmt: skip


def coverage_blueprint(payload: Mapping[str, Any], root: str = ROOT) -> rrb.Container:
    joints = payload.get("joints") or []

    def grid(signal: str, view, label: str) -> rrb.Container:
        views = []
        for joint in joints:
            _, unit = _display(payload, joint, signal if signal != "q_qd" else "q")
            if signal == "q_qd":
                title = f"{joint['name']} · samples per cell (x: position, y: velocity)"
                views.append(view(origin=f"{root}/{signal}/{_part(joint['name'])}", name=title))
            else:
                title = f"{joint['name']} · samples per bin (x: {label.split()[0]}, {unit})"
                views.append(view(origin=f"{root}/{signal}/{_part(joint['name'])}", name=title,
                                  plot_legend=rrb.PlotLegend(visible=True)))  # fmt: skip
        return rrb.Grid(*views, grid_columns=3, name=label)

    summary = rrb.Horizontal(
        rrb.TextDocumentView(origin=f"{root}/summary", name="Coverage: the numbers"),
        rrb.BarChartView(origin=f"{root}/growth", name="Visited, % of q×qd cells (y) after each run added (x)",
                         plot_legend=rrb.PlotLegend(visible=True)),
        name="Summary")  # fmt: skip
    return rrb.Tabs(summary, grid("q", rrb.BarChartView, "position samples"),
                    grid("qd", rrb.BarChartView, "velocity samples"),
                    grid("q_qd", rrb.TensorView, "position × velocity"), name="Trajectory coverage")  # fmt: skip

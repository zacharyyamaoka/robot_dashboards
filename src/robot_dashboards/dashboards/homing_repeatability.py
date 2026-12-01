"""Homing repeatability: does each homing land where the earlier ones did, and how has that changed over the robot's life?

The use case: every homing reads each joint's encoder at a physical reference (a pin, a hard stop, the bottom of a
swing). On a healthy robot that reading repeats; when it moves, something moved (the reference, or the encoder against
the link), and what was calibrated in the old frame (a hand-eye calibration, taught poses) may be off. Zach, 2026-12-01:
"for each joint, we basically see like what the homing angle was, and we can see a time series data of like seeing how
it's changed over time".

One tick per homing (``t`` = seconds since the first homing on record; the ``homed_at`` timeline is wall time). Inputs:
- ``reading`` (sensor.JointState): each joint's reading at its reference, rad, in the latest homing's frame (a reading
  from before a power cycle already unwrapped by the encoder's period); ``header.stamp`` = when it homed;
- ``deviation`` (sensor.JointState): each judged joint's reading minus its baseline (the median of its last homings), rad;
- ``shift`` (sensor.JointState): minus the previous homing's, rad;
- ``limits`` (std.Metrics): ``fail_rad.<joint>``, ``warn_rad.<joint>``, and when known ``spread_rad.<joint>`` (the
  repeatability so far) and ``span_change_rad.<joint>`` (the stop span's change: a moved stop, not a slip);
- ``verdicts`` (list of std.DiagnosticRecord): one per joint (``path`` ends in the joint name), level ok / warn / error /
  unknown, the code and the cause in words.

Views (angles in degrees on screen; data stays SI):
- every joint's |deviation| as a share of its own limit on one axis, one band for all (warn 50 %, fail 100 %): the answer;
- one plot per joint, its deviation in degrees inside its own bands (sent per recording once the joints are known);
- the homing at the playhead as a table (reading, shift, deviation, spread, limit, verdict, cause) and every warning and
  failure as a log line.

The numbers come from robot_diagnostics ``stock.homing_repeatability`` (``compare_homing``); this page only draws them.
Real data: ``examples/homing/bam_fb_homing.py`` (the FB arm's dated homed maps since 2026-11-13).

Sample: a six-joint arm homed 24 times over 60 days; J3's encoder slips 0.35 deg at homing 15 and W2's reference creeps
(a wearing stop) until it warns. The real FB arm example adds what the sample does not: power-cycle jumps unwrapped.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.sensor import JointState
from robot_msgs.std import DiagnosticRecord, Header, Metrics

from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import inner

KEY = "homing_repeatability"
ROOT = "homing"
DEG = 180.0 / math.pi
# WHY these colours (calm UI: amber and red only for problems): ok is a quiet blue, unknown grey
LEVEL_COLOUR = {"ok": (70, 130, 200), "warn": (235, 165, 30), "error": (215, 50, 45), "unknown": (150, 150, 150)}
BAND = {"warn": (235, 165, 30), "fail": (215, 50, 45)}
WALL = "homed_at"


def slug(joint: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in joint).strip("_") or "joint"


def _metric(limits: Metrics | None, name: str) -> float | None:
    if limits is None or name not in limits.names:
        return None
    value = float(limits.values[limits.names.index(name)])
    return value if math.isfinite(value) else None


def _levels(verdicts: list[DiagnosticRecord] | None) -> dict[str, DiagnosticRecord]:
    out = {}
    for record in verdicts or ():
        out[record.path.rsplit(".", 1)[-1] if "." in record.path else record.path] = record
    return out


def log(
    rec: Any,
    reading: JointState | None = None,
    deviation: JointState | None = None,
    shift: JointState | None = None,
    limits: Metrics | None = None,
    verdicts: list[DiagnosticRecord] | None = None,
) -> None:
    stream = inner(rec)
    stamp = next((m.header.stamp for m in (reading, deviation, shift) if m is not None), None)
    if stamp:
        stream.set_time(WALL, timestamp=float(stamp))
    dev = deviation.as_dict() if deviation is not None else {}
    joints = list(reading.name) if reading is not None else list(dev)
    _per_joint_blueprint(stream, joints)
    by_joint = _levels(verdicts)
    for joint in dev:
        record = by_joint.get(slug(joint)) or by_joint.get(joint)
        level = record.level if record is not None else "unknown"
        colour = LEVEL_COLOUR[level]
        d_deg = dev[joint] * DEG
        fail = _metric(limits, f"fail_rad.{joint}")
        warn = _metric(limits, f"warn_rad.{joint}")
        s = slug(joint)
        # WHY value and style in ONE log call: logged apart, Rerun styled each point with the previous homing's colour
        # (a failed homing drawn blue, every first point uncoloured; seen 2026-12-01 on the FB arm)
        rec.log(f"{ROOT}/share/{s}", rr.Scalars([abs(dev[joint]) / fail * 100.0 if fail else float("nan")]),
                rr.SeriesPoints(colors=[colour], names=[joint], marker_sizes=[5.0]))
        rec.log(f"{ROOT}/joint/{s}/deviation", rr.Scalars([d_deg]),
                rr.SeriesPoints(colors=[colour], names=["deviation"], marker_sizes=[5.0]))
        for name, value, colour_band in (("fail", fail, BAND["fail"]), ("warn", warn, BAND["warn"])):
            if value is None:
                continue
            for sign, side in ((1, "high"), (-1, "low")):
                rec.log(f"{ROOT}/joint/{s}/{name}_{side}", rr.Scalars([sign * value * DEG]),
                        rr.SeriesLines(colors=[colour_band], names=[f"{name} {'+' if sign > 0 else '−'}{value * DEG:.3f}°"],
                                       widths=[1.0]))
        if level in ("warn", "error") and record is not None:
            rec.log(f"{ROOT}/alerts", rr.TextLog(f"{joint}: {d_deg:+.3f}° from baseline · {record.code} · {record.message}",
                                                 level="WARN" if level == "warn" else "ERROR"))
    for name, colour_band, value in (("warn", BAND["warn"], 50.0), ("fail", BAND["fail"], 100.0)):
        rec.log(f"{ROOT}/share/{name}_band", rr.Scalars([value]), rr.SeriesLines(colors=[colour_band], names=[f"{name} {value:.0f} %"], widths=[1.0]))
    rec.log(f"{ROOT}/table", rr.TextDocument(_table(reading, deviation, shift, limits, by_joint, stamp),
                                             media_type="text/markdown"))


def _deg(value: float | None, digits: int = 3) -> str:
    return "–" if value is None or not math.isfinite(value) else f"{value * DEG:+.{digits}f}°"


def _table(reading, deviation, shift, limits, by_joint, stamp) -> str:
    joints = list(reading.name) if reading is not None else list(deviation.name if deviation is not None else ())
    dev = deviation.as_dict() if deviation is not None else {}
    sh = shift.as_dict() if shift is not None else {}
    rd = reading.as_dict() if reading is not None else {}
    bad = [j for j in joints if (by_joint.get(slug(j)) or by_joint.get(j)) is not None
           and (by_joint.get(slug(j)) or by_joint.get(j)).level in ("warn", "error")]
    when = ""
    if stamp:
        import datetime as dt

        when = dt.datetime.fromtimestamp(float(stamp), dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    if bad:
        lead = f"**This homing ({when}) moved on {len(bad)} joint(s): {', '.join(bad)}.** Re-check what was calibrated in the old frame (hand-eye, taught poses)."
    elif dev:
        worst = max(dev, key=lambda j: abs(dev[j]))
        lead = f"**This homing ({when}) repeated:** worst joint {worst}, {dev[worst] * DEG:+.3f}° from its baseline."
    else:
        lead = f"**First homing on record ({when}):** it becomes the baseline."
    rows = ["| joint | reading | shift from previous | from baseline | spread so far | limit | verdict | what it can blame |",
            "|---|---:|---:|---:|---:|---:|---|---|"]
    for j in joints:
        record = by_joint.get(slug(j)) or by_joint.get(j)
        level = record.level if record is not None else "unknown"
        word = {"ok": "repeats", "warn": "**drifting**", "error": "**moved**", "unknown": "no history"}[level]
        fail = _metric(limits, f"fail_rad.{j}")
        spread = _metric(limits, f"spread_rad.{j}")
        reading_deg = f"{rd[j] * DEG:+.3f}°" if j in rd else "–"
        rows.append(f"| {j} | {reading_deg} | {_deg(sh.get(j))} | {_deg(dev.get(j))} | "
                    f"{'–' if spread is None else f'±{spread * DEG:.3f}°'} | {'–' if fail is None else f'{fail * DEG:.3f}°'} | "
                    f"{word} | {(record.message if record is not None and level != 'ok' else '')} |")
    tail = ["", "Reading: the encoder at the joint's homing reference, in this homing's frame (a reading from before a "
            "power cycle is unwrapped by the encoder's period). From baseline: minus the median of the last homings. "
            "A slip moves the reference with the stop span unchanged; a moved or worn stop changes the span."]
    return "\n".join([lead, "", *rows, *tail])


def _per_joint_blueprint(stream: rr.RecordingStream, joints: list[str]) -> None:
    """Once per recording, when the joints are known: the layout with one plot per joint (WHY sent from log: the stock
    blueprint() cannot know a robot's joints, and one plot per joint is what was asked for)."""

    known = getattr(stream, "_robot_dashboards_homing_joints", None)
    if known is not None and set(joints) <= known:
        return
    known = (known or set()) | set(joints)
    stream._robot_dashboards_homing_joints = known
    stream.send_blueprint(blueprint(sorted(known)), make_active=True, make_default=True)


# WHY the x axis pinned to the whole history: a homing history is a few points spread over weeks, and Rerun opened the
# plot ~30 s wide around the playhead, so only the last homing showed (measured 2026-12-01, FB arm and a 6-point repro)
WHOLE = rrb.TimeAxis(view_range=rr.encodings.TimeRange(start=rrb.TimeRangeBoundary.infinite(),
                                                       end=rrb.TimeRangeBoundary.infinite()))


def blueprint(joints: list[str] | None = None) -> rrb.Blueprint:
    share = rrb.TimeSeriesView(origin=f"/{ROOT}/share", name="every joint · |from baseline| as % of its limit (warn 50, fail 100)",
                               axis_y=rrb.ScalarAxis(range=(0.0, 150.0)), axis_x=WHOLE,
                               plot_legend=rrb.PlotLegend(corner="RightTop"))
    # WHY no legend per joint: it covered the points; each band's value is the table's limit column
    per_joint = [rrb.TimeSeriesView(origin=f"/{ROOT}/joint/{slug(j)}", name=f"{j} · from baseline (°)", axis_x=WHOLE,
                                    plot_legend=rrb.PlotLegend(visible=False)) for j in (joints or [])]
    plots = rrb.Tabs(share, rrb.Grid(*per_joint, name="per joint"), active_tab=1) if per_joint else share
    return rrb.Blueprint(
        rrb.Horizontal(
            plots,
            rrb.Vertical(
                rrb.TextDocumentView(origin=f"/{ROOT}/table", name="the homing at the playhead"),
                rrb.TextLogView(origin=f"/{ROOT}/alerts", name="warnings and failures"),
                row_shares=[3, 1],
            ),
            column_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=WALL),
    )


# ── the sample: six joints, 24 homings over 60 days, a slip, a wearing stop and a power cycle ─────────────────────

_JOINTS = ("J1", "J2", "J3", "W1", "W2", "W3")
_T0 = 1_764_590_400.0 - 60 * 86400.0


@functools.cache
def _inputs() -> list[tuple[float, dict[str, Any]]]:
    rng = np.random.default_rng(11)
    fail = {j: math.radians(0.1) for j in _JOINTS} | {"W1": math.radians(0.57), "W2": math.radians(0.57), "W3": math.radians(0.57)}
    sigma = {j: math.radians(0.012) for j in _JOINTS} | {"W1": math.radians(0.03), "W2": math.radians(0.03), "W3": math.radians(0.03)}
    base = dict(zip(_JOINTS, np.radians([12.4, -131.9, 139.4, -11.0, -145.0, 12.9])))
    times = np.sort(rng.uniform(0, 60 * 86400.0, 24))
    history: dict[str, list[float]] = {j: [] for j in _JOINTS}
    ticks = []
    for i, t in enumerate(times):
        true_offset = {j: 0.0 for j in _JOINTS}
        if i >= 15:
            true_offset["J3"] = math.radians(0.35)  # the slip
        true_offset["W2"] = math.radians(0.012 * max(0, i - 8))  # a stop wearing: the reference creeps
        reading = {j: base[j] + true_offset[j] + rng.normal(0.0, sigma[j]) for j in _JOINTS}
        stamp = _T0 + float(t)
        header = Header(stamp=stamp, frame_id="")
        dev, sh, records, names, values = {}, {}, [], [], []
        for j in _JOINTS:
            past = history[j][-5:]
            if past:
                dev[j] = reading[j] - float(np.median(past))
                sh[j] = reading[j] - history[j][-1]
                over = abs(dev[j])
                level = "error" if over > fail[j] else "warn" if over > fail[j] / 2 else "ok"
                code = {"error": "ZeroMoved", "warn": "AboveWarnLimit", "ok": ""}[level]
                cause = ("the reference moved with the stop span unchanged: the encoder slipped against the link"
                         if level == "error" else "creeping toward its limit" if level == "warn" else "")
                if len(history[j]) >= 2:
                    names.append(f"spread_rad.{j}")
                    values.append(float(np.std(history[j], ddof=1)))
            else:
                level, code, cause = "unknown", "NoHistory", "first homing: the baseline"
            records.append(DiagnosticRecord(header=header, path=f"sample_arm.homing.{j}", level=level, code=code,
                                            message=cause, mode="operational"))
            names += [f"fail_rad.{j}", f"warn_rad.{j}"]
            values += [fail[j], fail[j] / 2]
            history[j].append(reading[j])
        inputs = {
            "reading": JointState(name=_JOINTS, position=[reading[j] for j in _JOINTS], header=header),
            "limits": Metrics(names=tuple(names), values=values, header=header, path="sample_arm.homing"),
            "verdicts": records,
        }
        if dev:
            inputs["deviation"] = JointState(name=tuple(dev), position=list(dev.values()), header=header)
            inputs["shift"] = JointState(name=tuple(sh), position=list(sh.values()), header=header)
        ticks.append((round(float(t), 3), inputs))
    return ticks


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return list(_inputs())


register(Dashboard(
    key=KEY,
    title="Homing repeatability",
    category="robot state",
    summary="Does each homing land where the earlier ones did? Every joint's reading at its homing reference over the "
    "robot's life: its distance from the baseline as a share of its limit, one plot per joint, and what a move can "
    "blame (an encoder slip, a moved or worn stop).",
    consumes=(JointState, Metrics, DiagnosticRecord),
    inputs={
        "reading": "each joint's encoder reading at its homing reference (rad, latest frame), stamped when it homed",
        "deviation": "reading minus the baseline (median of the last homings), rad",
        "shift": "reading minus the previous homing's, rad",
        "limits": "fail_rad.<joint>, warn_rad.<joint>, spread_rad.<joint>, span_change_rad.<joint>",
        "verdicts": "one DiagnosticRecord per joint: level, code, the cause in words",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        "# one tick per homing; the numbers from robot_diagnostics stock.homing (compare_homing)\n"
        'with dash.stream("homing_repeatability") as live:\n'
        "    live.log(t=t, reading=reading, deviation=deviation, shift=shift, limits=limits, verdicts=records)"
    ),
))  # fmt: skip

"""Touch-off homing: where is the arm told to touch, and when does it feel the surface?

The use case: an arm finds a surface by touch (a conveyor belt, a rail, a bed) with no force sensor at the tool: it
descends slowly, and each drive's torque RESIDUAL (measured minus what the model expects, tared just before contact)
rises when the tool presses on something. The residuals through the arm's Jacobian give the force normal to the
surface; when a watched drive's residual crosses its threshold, the touch triggers, the arm stops and backs off, and the
next touch starts. This dashboard shows that loop as a robot dashboard on the timeline.

Zach 2026-12-01: "a rerun viewer that kind of allows me to see the touch off homing. I kind of want to see the
proposals. I want to see you going down ... the forces increasing in each of the joints, and then ... the Cartesian
direction, like what is the force basically perpendicular to the surface. And then we should see as it increases past
essentially like some threshold, it should kind of trigger".

Inputs per tick (robot_msgs):
- ``joint_state`` (sensor.JointState): positions and measured efforts (N·m);
- ``signals`` (std.Metrics): ``delta.<joint>`` (tared residual, N·m), ``threshold.<joint>`` (the trip level, N·m),
  ``force_normal_n`` (residuals through the nominal Jacobian, along the surface normal), optional ``truth_force_n`` (sim:
  the contact force the physics computes), ``travel_mm`` (along the approach), ``touch`` (index), ``touches``
  (count), ``tripped`` (1 on the trip tick), ``speed_mm_s``, optional ``error_mm`` (sim: contact read minus truth);
- ``arm`` (sensor.PointCloud): the arm's body origins in order, the tool point last;
- ``plan`` (sensor.PointCloud): every proposed touch's start point, in order;
- ``belt`` (shape.Plane, optional): the surface, drawn as a patch.

Views: the arm descending over the proposed touches (3D); the trip card; per-joint torque; the tared residuals against
their thresholds with the trip marked; the normal force (and, in sim, the truth). Angles in degrees on screen.

Sample: the touch-driver lane's data_recorder runs (``ticks_from_runs``): bam_fb_v2 on the sim2real full-arm MuJoCo
contact twin, robot_skills' touch-off controller (bed level calibration agent tools/fivebar_touch_sim.py), five touch
points, three samples each, 2 mm/s, trip at 0.35 N·m; the arm drawn from its FK per tick (skeleton.json).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.sensor import JointState, PointCloud
from robot_msgs.shape import Plane
from robot_msgs.std import Header, Metrics

from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import inner, state

KEY = "touch_off_homing"
# the sample: the touch-driver lane's data_recorder runs (one per touch point) + the arm's body origins per tick
ASSET = Path(__file__).resolve().parents[1] / "assets" / "calibration_evidence" / "fivebar_cell_sim" / "touch_runs"
PHASE = {"descend": 0.0, "hold": 2.0}
# robot_skills touch_off's two trip lines (the touch_trip event's `line`): the stall-gated level, or the ungated one
LINE = {"stall-gated": 1.0, "ungated": 2.0}    # robot_skills touch_off's /touch/force_normal phase -> the card's states
JOINT_LABEL = {"revolute_3": "J1", "revolute_6": "J2", "revolute_7": "C1", "revolute_11": "W1", "revolute_14": "W2",
               "revolute_17": "W3", "revolute_5": "claw"}
JOINT_COLOUR = {"J1": (120, 120, 200), "J2": (90, 170, 240), "C1": (200, 120, 220), "W1": (120, 120, 120),
                "W2": (140, 140, 140), "W3": (160, 160, 160), "claw": (100, 100, 100)}
TOUCH = (80, 190, 110)          # touch-off's colour in belt_calibration (calibration_evidence.COLOURS)
TRIP = (240, 170, 30)           # the trigger instant: a state change worth seeing (not a fault)


def _label(j: str) -> str:
    return JOINT_LABEL.get(j, j)


def log(
    rec: Any,
    joint_state: JointState | None = None,
    signals: Metrics | None = None,
    arm: PointCloud | None = None,
    plan: PointCloud | None = None,
    belt: Plane | None = None,
) -> None:
    stream = inner(rec)
    memo = state(rec).memory.setdefault(KEY, {"trail": [], "touch": None, "done": {}, "styled": False})
    vals = dict(zip(signals.names, (float(v) for v in signals.values))) if signals is not None else {}
    if not memo["styled"]:
        _style(stream, joint_state, vals)
        memo["styled"] = True
    if belt is not None and plan is not None:
        p = np.asarray(plan.points)
        c = p.mean(0)
        a, b, cc, d = belt.coef
        xs = np.array([c[0] - 0.12, c[0] + 0.12])
        ys = np.array([c[1] - 0.12, c[1] + 0.12])
        corners = np.array([[x, y, -(a * x + b * y + d) / cc] for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]),
                                                                            (xs[0], ys[1]))])
        stream.log(f"{KEY}/world/belt", rr.Mesh3D(vertex_positions=corners, triangle_indices=[[0, 1, 2], [0, 2, 3]],
                                                  vertex_colors=[(70, 70, 70, 160)] * 4), static=True)
    touch = int(vals.get("touch", 0))
    if memo["touch"] != touch:
        memo["touch"], memo["trail"] = touch, []
    if arm is not None:
        pts = np.asarray(arm.points)
        rec.log(f"{KEY}/world/arm", rr.LineStrips3D([pts], colors=[(185, 185, 185)], radii=0.004))
        rec.log(f"{KEY}/world/joints", rr.Points3D(pts[:-1], colors=[(220, 220, 220)], radii=0.007))
        tip = pts[-1]
        memo["trail"].append(tip.tolist())
        rec.log(f"{KEY}/world/tool_path", rr.LineStrips3D([memo["trail"]], colors=[TOUCH], radii=0.0012))
        f = vals.get("force_normal_n", 0.0)
        rec.log(f"{KEY}/world/force", rr.Arrows3D(origins=[tip], vectors=[[0, 0, 0.012 * max(f, 0.0)]], colors=[TRIP if
                                                  vals.get("tripped") else TOUCH], radii=0.0018,
                                                  labels=[f"{f:.2f} N"], show_labels=True))
        if vals.get("tripped"):
            memo["done"][touch] = (tip.tolist(), vals.get("travel_mm"), vals.get("error_mm"))
    if plan is not None:
        p = np.asarray(plan.points)
        cols, labels, radii = [], [], []
        for i in range(len(p)):
            if i in memo["done"]:
                err = memo["done"][i][2]
                cols.append(TOUCH)
                labels.append(f"{i + 1} ✓")    # WHY short: four touches sit within 5 cm; the error is on the card
                radii.append(0.006)
            elif i == touch:
                cols.append((240, 240, 240))
                labels.append(f"{i + 1} now")
                radii.append(0.008)
            else:
                cols.append((110, 110, 110))
                labels.append(f"{i + 1}")
                radii.append(0.005)
        rec.log(f"{KEY}/world/plan", rr.Points3D(p, colors=cols, radii=radii, labels=labels, show_labels=True))
        if memo["done"]:
            rec.log(f"{KEY}/world/contacts", rr.Points3D([v[0] for v in memo["done"].values()], colors=[TRIP], radii=0.0035))
    if joint_state is not None:
        for name, effort in zip(joint_state.name, joint_state.effort):
            if _label(name) in ("claw",):
                continue
            rec.log(f"{KEY}/torque/{_label(name)}", rr.Scalars([float(effort)]))
    for k, v in vals.items():
        if k.startswith("delta."):
            j = _label(k.split(".", 1)[1])
            rec.log(f"{KEY}/residual/{j}", rr.Scalars([v]))
            th = vals.get(f"threshold.{k.split('.', 1)[1]}")
            if th is not None:
                rec.log(f"{KEY}/residual/{j}_trip_high", rr.Scalars([th]))
                rec.log(f"{KEY}/residual/{j}_trip_low", rr.Scalars([-th]))
    if "force_normal_n" in vals:
        rec.log(f"{KEY}/force/computed", rr.Scalars([vals["force_normal_n"]]))
    if "truth_force_n" in vals:
        rec.log(f"{KEY}/force/truth", rr.Scalars([vals["truth_force_n"]]))
    if vals.get("tripped"):
        rec.log(f"{KEY}/force/trip", rr.Scalars([vals.get("force_normal_n", 0.0)]))
        rec.log(f"{KEY}/events", rr.TextLog(f"touch {touch + 1}: triggered at {vals.get('travel_mm', float('nan')):.2f} mm "
                                            f"travel, {vals.get('force_normal_n', 0.0):.2f} N", level="INFO"))
    rec.log(f"{KEY}/card", rr.TextDocument(_card(vals, memo, touch), media_type="text/markdown"))


def _card(vals: dict[str, float], memo: dict[str, Any], touch: int) -> str:
    n = int(vals.get("touches", touch + 1))
    watched = sorted({k.split(".", 1)[1] for k in vals if k.startswith("delta.")})
    rows = []
    for j in watched:
        d, th = vals.get(f"delta.{j}", 0.0), vals.get(f"threshold.{j}", float("nan"))
        rows.append(f"| {_label(j)} | {d:+.2f} | {th:.2f} | {100 * abs(d) / th:.0f} % |")
    phase = int(vals.get("phase", 0))
    doing = {0: f"descending at {vals.get('speed_mm_s', float('nan')):.1f} mm/s", 1: "**TRIGGERED**",
             2: "holding, then backing off", 3: "moving to the next touch"}.get(phase, "")
    sample = f" · sample {int(vals['sample']) + 1} of {int(vals['samples'])}" if vals.get("samples", 1) > 1 else ""
    head = f"## Touch {touch + 1} of {n}{sample} · {doing}"
    lines = [head, "", f"travel **{vals.get('travel_mm', 0.0):.2f} mm** · force normal to the belt "
             f"**{vals.get('force_normal_n', 0.0):.2f} N**" + (f" (truth {vals['truth_force_n']:.2f} N, sim)"
                                                               if "truth_force_n" in vals else ""), "",
             "| watched drive | residual (N·m, tared) | trips at | of the trip level |", "|---|---:|---:|---:|", *rows]
    line = int(vals.get("trip_line", 0))
    if vals.get("tripped") and line:
        lines += ["", {1: "Triggered on the **stall-gated** line: the tool stopped moving while a watched drive's filtered "
                          "residual was over its level (the table shows the raw residual at that exchange).",
                       2: "Triggered on the **ungated** line: a watched drive's residual crossed the higher level that "
                          "needs no stall."}[line]]
    if memo["done"]:
        lines += ["", "**Done:** " + " · ".join(f"touch {i + 1} at {v[1]:.2f} mm" + (f" ({v[2]:+.3f} mm vs truth)" if v[2]
                                                                                     is not None else "")
                                              for i, v in sorted(memo["done"].items()))]
    lines += ["", "How it triggers: each watched drive's torque minus the model's, tared just above the belt; when one "
              "crosses its level the arm stops, backs off, and reads the contact from the press ramp."]
    return "\n".join(lines)


def _style(stream, joint_state, vals):
    if joint_state is not None:
        for name in joint_state.name:
            j = _label(name)
            stream.log(f"{KEY}/torque/{j}", rr.SeriesLines(colors=[JOINT_COLOUR.get(j, (150, 150, 150))], names=[j]),
                       static=True)
    for k in vals:
        if k.startswith("delta."):
            j = _label(k.split(".", 1)[1])
            stream.log(f"{KEY}/residual/{j}", rr.SeriesLines(colors=[JOINT_COLOUR.get(j, (150, 150, 150))],
                                                            names=[f"{j} residual"], widths=[2.0]), static=True)
            for side in ("high", "low"):
                stream.log(f"{KEY}/residual/{j}_trip_{side}", rr.SeriesLines(colors=[(*JOINT_COLOUR.get(j, (150, 150, 150)), 140)],
                                                                            names=[f"{j} trips at ±"], widths=[1.0]),
                           static=True)
    stream.log(f"{KEY}/force/computed", rr.SeriesLines(colors=[TOUCH], names=["computed from the residuals"], widths=[2.0]),
               static=True)
    stream.log(f"{KEY}/force/truth", rr.SeriesLines(colors=[(175, 120, 80)], names=["truth (sim)"], widths=[1.0]),
               static=True)
    stream.log(f"{KEY}/force/trip", rr.SeriesPoints(colors=[TRIP], names=["triggered"], marker_sizes=[6.0]), static=True)


def blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(origin=f"/{KEY}/world", name="The arm going down · proposed touches (numbered) · "
                                  "force at the tool",
                                  eye_controls=rrb.EyeControls3D(position=(0.75, -0.80, 0.42), look_target=(0.18, 0.0, 0.25),
                                                                 eye_up=(0.0, 0.0, 1.0))),
                rrb.TextDocumentView(origin=f"/{KEY}/card", name="This touch"),
                row_shares=[3, 2]),
            rrb.Vertical(
                rrb.TimeSeriesView(origin=f"/{KEY}/residual", name="Residual torque per watched drive (N·m, tared) vs "
                                   "its trip level"),
                rrb.TimeSeriesView(origin=f"/{KEY}/force", name="Force normal to the belt (N) · from the residuals "
                                   "through the Jacobian"),
                rrb.TimeSeriesView(origin=f"/{KEY}/torque", name="Measured torque per joint (N·m)"),
                rrb.TextLogView(origin=f"/{KEY}/events", name="Triggers"),
                row_shares=[3, 3, 3, 1]),
            column_shares=[1, 1]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )  # fmt: skip


def _run_rows(folder: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One data_recorder run/1 folder of robot_skills' touch-off (data_recorder docs/RUN_FOLDER.md; the paths the
    touch-driver lane logs: /touch/joints/measured, /touch/residual, /touch/force_normal, /touch/truth, events
    touch_approach / touch_trip / ...) -> per-exchange rows on the run's own clock (s), and its events."""
    from data_recorder.runs import read_messages  # noqa: PLC0415  (the Robot Dashboard's reader of run folders)

    rows: dict[float, dict[str, Any]] = {}
    truth: list[tuple[float, float, float]] = []
    t0 = None
    for topic, t, msg in read_messages(folder):
        t0 = t if t0 is None else t0
        if topic == "/touch/truth":
            truth.append((t - t0, float(msg.get("belt_force_n", 0.0)), float(msg.get("belt_top_m", np.nan))))
            continue
        if topic.startswith("/touch/"):
            rows.setdefault(round(t - t0, 4), {})[topic.rsplit("/", 1)[-1] if "joints" not in topic else topic.split("/")[-1]] = msg
    events = []
    for line in (folder / "events.jsonl").read_text().splitlines() if (folder / "events.jsonl").exists() else []:
        e = json.loads(line)
        fields = e.get("fields", {})
        events.append({"name": e["name"], "t": float(fields.get("t_s", "nan")), "fields": fields})
    out = []
    tt = np.array([r[0] for r in truth]) if truth else np.zeros(0)
    for t in sorted(rows):
        r = rows[t]
        if "measured" not in r or "residual" not in r or "force_normal" not in r:
            continue
        k = int(np.searchsorted(tt, t, side="right")) - 1 if len(tt) else -1
        out.append({"t": t, **r, "truth_force_n": truth[k][1] if k >= 0 else None, "belt_top_m": truth[k][2] if k >= 0 else None})
    return out, events


def ticks_from_runs(folders: list[Path], skeleton: dict[str, Any] | None = None, gap_s: float = 1.0,
                    rate_hz: float = 25.0) -> list[tuple[float, dict[str, Any]]]:
    """Touch-off runs (data_recorder run/1 folders, in touch order) -> dashboard ticks, back to back on one timeline.
    ``skeleton`` (bam-arm-skeleton/0: per run id, the arm's body origins per tick from the arm's FK) draws the arm;
    without it the tool point alone is drawn. Every exchange with a trigger is kept; the rest thinned to ``rate_hz``."""
    head = Header(stamp=0.0, frame_id="world")
    runs = [(_run_rows(Path(f)), Path(f).name) for f in folders]
    starts = []
    for (_, events), _ in runs:
        e = next((e for e in events if e["name"] == "touch_approach"), None)
        starts.append(json.loads(e["fields"]["start_xyz_m"]) if e else [np.nan, np.nan, np.nan])
    plan = PointCloud(points=np.array(starts, float), header=head)
    ticks, offset = [], 0.0
    for i, ((rows, events), run_id) in enumerate(runs):
        trips = [e for e in events if e["name"] == "touch_trip"]
        trip_rows = {min(range(len(rows)), key=lambda k: abs(rows[k]["t"] - e["t"])): e for e in trips} if rows else {}
        sk = (skeleton or {}).get("runs", {}).get(run_id)
        sk_t = np.asarray(sk["t"], float) - (sk["t"][0] if sk else 0.0) if sk else None
        last = -1e9
        n_samples = sum(1 for e in events if e["name"] == "touch_descend")
        for k, r in enumerate(rows):
            if k not in trip_rows and r["t"] - last < 1.0 / rate_hz:
                continue
            last = r["t"]
            res, fn, meas = r["residual"], r["force_normal"], r["measured"]
            trip = trip_rows.get(k)
            vals = {"touch": float(i), "touches": float(len(runs)), "speed_mm_s": 2.0, "sample": float(fn.get("sample", 0)),
                    "samples": float(n_samples), "phase": 1.0 if trip else PHASE.get(fn.get("phase"), 0.0),
                    "travel_mm": float(fn.get("s_m", 0.0)) * 1e3, "force_normal_n": float(fn.get("force_n", 0.0)),
                    "tripped": 1.0 if trip else 0.0}
            spd = next((e for e in events if e["name"] == "touch_descend"), None)
            if spd:
                vals["speed_mm_s"] = float(spd["fields"].get("speed_m_s", 0.002)) * 1e3
            if r.get("truth_force_n") is not None:
                vals["truth_force_n"] = r["truth_force_n"]
            for j, d, th in zip(res["names"], res["delta_nm"], res["threshold_nm"]):
                vals[f"delta.{j}"] = float(d) if res.get("tared", True) else 0.0
                vals[f"threshold.{j}"] = float(th)
            if trip:   # WHY the event's own numbers: the nearest exchange can already be the untared hold after the stop
                for j, d in json.loads(trip["fields"].get("delta_nm", "{}")).items():
                    vals[f"delta.{j}"] = float(d)
                vals["force_normal_n"] = float(trip["fields"].get("force_n", vals["force_normal_n"]))
                vals["trip_line"] = LINE.get(trip["fields"].get("line"), 0.0)
                vals["travel_mm"] = float(trip["fields"].get("s_m", vals["travel_mm"] / 1e3)) * 1e3
            if trip and r.get("belt_top_m") is not None and np.isfinite(r["belt_top_m"]):
                # the trigger's travel read as the contact (the controller's own contact, the press-ramp intercept, is
                # in touch_sample_done; the record carries it): how far the trigger instant sits from the true belt
                vals["error_mm"] = ((starts[i][2] - float(trip["fields"].get("s_m", "nan"))) - r["belt_top_m"]) * 1e3
            tool = np.array([starts[i][0], starts[i][1], float(fn.get("z_m", np.nan))])
            if sk is not None:
                j = int(np.clip(np.searchsorted(sk_t, r["t"]), 0, len(sk_t) - 1))
                pts = np.vstack([np.asarray(sk["positions_m"][j], float), tool])
            else:
                pts = tool[None]
            inputs = {
                "joint_state": JointState(name=list(meas["names"]), position=np.asarray(meas["position"], float),
                                          velocity=np.zeros(len(meas["names"])),
                                          effort=np.asarray(meas.get("effort", [np.nan] * len(meas["names"])), float),
                                          header=head),
                "signals": Metrics.from_mapping(vals, header=head, path=f"touch_off/{run_id}"),
                "arm": PointCloud(points=pts, header=head),
                "plan": plan,
            }
            if not ticks and r.get("belt_top_m") is not None:
                inputs["belt"] = Plane.from_point_normal((starts[i][0], starts[i][1], r["belt_top_m"]), (0.0, 0.0, 1.0))
            ticks.append((round(offset + r["t"], 4), inputs))
        end = offset + (rows[-1]["t"] if rows else 0.0)
        names = list(rows[-1]["measured"]["names"]) if rows else []
        watch = list(rows[-1]["residual"]["names"]) if rows else []
        nan = dict.fromkeys(("force_normal_n", "truth_force_n", *[f"delta.{j}" for j in watch]), float("nan"))
        ticks.append((round(end + 0.04, 4), {   # a gap tick: NaN breaks every plot line between touches
            "joint_state": JointState(name=names, position=np.full(len(names), np.nan), velocity=np.zeros(len(names)),
                                      effort=np.full(len(names), np.nan), header=head),
            "signals": Metrics.from_mapping({**nan, "touch": float(i), "touches": float(len(runs)), "phase": 3.0},
                                            header=head, path="touch_off")}))
        offset = end + gap_s
    return ticks


def load_runs(folder: Path) -> tuple[list[Path], dict[str, Any] | None]:
    """A folder of run folders (+ optional skeleton.json), in name order."""
    folders = sorted(p for p in Path(folder).iterdir() if (p / "run.json").exists())
    sk = Path(folder) / "skeleton.json"
    return folders, (json.loads(sk.read_text()) if sk.exists() else None)


@functools.cache
def _ticks() -> list[tuple[float, dict[str, Any]]]:
    return ticks_from_runs(*load_runs(ASSET))


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return list(_ticks())


register(Dashboard(
    key=KEY,
    title="Touch-off homing",
    category="robot state",
    summary="Where is the arm told to touch, and when does it feel the surface? The arm descending over its proposed "
    "touches, each watched drive's torque residual rising to its trip level, the force normal to the surface computed "
    "from them, and the trigger instant, touch after touch.",
    consumes=(JointState, Metrics, PointCloud, Plane),
    inputs={
        "joint_state": "joint positions and measured efforts",
        "signals": "delta.<joint>, threshold.<joint>, force_normal_n, travel_mm, touch, touches, tripped, ...",
        "arm": "the arm's body origins in order, the tool point last",
        "plan": "every proposed touch's start point",
        "belt": "the surface being touched",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        'with dash.stream("touch_off_homing") as live:\n'
        "    for t, q, signals, arm in touch_off:\n"
        "        live.log(t=t, joint_state=q, signals=signals, arm=arm, plan=proposed)"
    ),
))  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """``python -m robot_dashboards.dashboards.touch_off_homing [--traces touch_off_traces.json] [--save out.rrd]``."""
    import argparse

    import robot_dashboards as dash

    ap = argparse.ArgumentParser(prog="touch_off_homing")
    ap.add_argument("--runs", type=Path, default=ASSET, help="a folder of touch-off data_recorder runs (+ skeleton.json)")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--web", action="store_true")
    a = ap.parse_args(argv)
    ticks = ticks_from_runs(*load_runs(a.runs))
    if a.save:
        print(dash.save(a.save, KEY, ticks=ticks))
        return 0
    dash.show(KEY, ticks=ticks, web=a.web)
    if a.web:
        import time

        while True:
            time.sleep(3600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

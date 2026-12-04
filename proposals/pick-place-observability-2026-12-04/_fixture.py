"""One shared recording for the five pick-and-place layouts (2026-12-04 babble round).

Zach 2026-12-04: "I need to know like what the robot is trying to do, vs what its actually doing" across grasping, path
planning, trajectory generation, trajectory tracking, the behaviour tree and the system communication, live, in ONE
multi-tabbed Pick and Place dashboard in robot_dashboards.

Every layout reads the SAME recording, so only the layout differs:

- the stock pick_and_lift sample (data_recorder/1 paths: /robot, /devices/overhead_d435/*, /lanes/*, /positions_deg/*,
  /notes/cycle/*, /events/*) repeated as five cycles with different outcomes;
- plus the paths a real run would add (proposed, all under one prefix each so a blueprint can point at them):
  /stage/{arm,look}           robot_msgs.viz.pick_dashboard's arm-stage lane (warm = the arm waits on the claw)
  /bt/tree, /bt/status/<leaf>  robot_bt.rerun_view's GraphView tree + Groot-style per-leaf lanes, /bt/now the active path
  /system/graph               like_keras.rerun_view's component graph (ports light up), /system/rate|latency_ms/<port>
  /grasp/*                    the look's candidates: scores (bar chart), chosen score, candidate count
  /plan/*                     planner time, IK solutions found, result lane
  /traj/*                     planned vs measured TCP speed, planned duration
  /tracking/*                 measured minus plan per joint (deg), worst joint
  /session/*                  attempts/min, held rate, where the cycle's time goes (bar chart)
  /intent, /actual            one-line "trying to" / "doing" cards
SIMULATED: the arm is the shipped UR5e stand-in, the numbers are shaped like today's five-bar logs, not read from them.
"""

from __future__ import annotations

import numpy as np
import rerun as rr
from robot_msgs.std import Header, LogRecord, Metrics
from robot_msgs.viz.pick_dashboard import STAGES

import robot_dashboards as dash
from robot_dashboards.viewers.rerun import Timed

PERIOD = 8.5  # s per cycle (twin: 6.75–9.6 s today)
OUTCOMES = ("held", "air close", "held", "slipped at lift", "held")
PLAN_S = (1.25, 1.10, 2.40, 1.30, 1.15)  # planner wall time per cycle; cycle 3's first IK attempt failed
LEAVES = ("Look", "ChooseGrasp", "Plan", "Descend", "Close", "Lift", "CheckHeld", "Release", "Return", "Recover")
STATUS_COLOURS = {"IDLE": (90, 90, 90), "RUNNING": (238, 202, 59), "SUCCESS": (84, 162, 75), "FAILURE": (220, 60, 60)}
COMPONENTS = {  # name: (x, y) in GraphView units
    "camera": (0, 0), "grasp": (260, 0), "bt": (520, 0), "planner": (780, 0),
    "traj_gen": (780, 220), "jtc": (520, 220), "bus": (260, 220), "claw": (0, 220),
}
PORTS = {  # port: (writer, reader, rate label)
    "look": ("camera", "grasp", "0.5 Hz"), "grasps": ("grasp", "bt", "0.5 Hz"), "goal": ("bt", "planner", "per pick"),
    "path": ("planner", "traj_gen", "per pick"), "trajectory": ("traj_gen", "jtc", "per pick"),
    "command": ("jtc", "bus", "100 Hz"), "state": ("bus", "jtc", "100 Hz"), "claw_cmd": ("bus", "claw", "event"),
}


def lane(leaf: str) -> str:
    """`/bt/status/03 Plan`: lanes sort in execution order (Rerun sorts entities by name)."""
    return f"/bt/status/{LEAVES.index(leaf) + 1:02d}_{leaf}"


def leaf_schedule(c: int) -> list[tuple[float, float, str, str]]:
    """(start, end, leaf, final status) inside one cycle."""
    plan_end = 0.75 + 0.25 + PLAN_S[c] * 0.8
    failed = OUTCOMES[c] != "held"
    rows = [(0.0, 0.75, "Look", "SUCCESS"), (0.75, 1.0, "ChooseGrasp", "SUCCESS"), (1.0, plan_end, "Plan", "SUCCESS"),
            (2.0, 4.0, "Descend", "SUCCESS"), (4.0, 5.0, "Close", "SUCCESS"), (5.0, 6.4, "Lift", "SUCCESS"),
            (6.4, 6.5, "CheckHeld", "FAILURE" if failed else "SUCCESS")]
    rows += [(6.5, 7.0, "Recover", "SUCCESS")] if failed else [(6.5, 7.0, "Release", "SUCCESS")]
    return rows + [(7.0, 8.0, "Return", "SUCCESS")]


def arm_stages(c: int) -> list[tuple[float, str]]:
    plan_wait_end = max(2.0, 1.0 + PLAN_S[c])
    return [(0.0, "planner_wait"), (plan_wait_end if c == 2 else 2.0, "moving"), (4.0, "claw_closing"), (4.5, "hold"),
            (5.0, "moving"), (6.5, "claw_opening"), (7.0, "moving"), (8.0, "idle")]


def write(path: str, blueprint, *, app: str = "pick_and_place_observability") -> str:
    rec = rr.RecordingStream(app)
    rec.save(path)
    rec.send_blueprint(blueprint, make_active=True, make_default=True)
    view = dash.get("pick_and_lift").viewers["rerun"]
    timed = Timed(rec)
    rng = np.random.default_rng(20261204)
    sample = dash.get("pick_and_lift").sample()
    plan = sample[0][1]["plan"]
    plan_q = np.degrees(np.asarray(plan.positions, float))

    def at(t: float) -> None:
        rec.set_time("t", duration=float(t))

    # static configuration of the extra lanes
    rec.log("/stage/arm", rr.StateConfiguration(values=[s for s, _, _ in STAGES], colors=[c for _, _, c in STAGES],
                                                labels=[l for _, l, _ in STAGES]), static=True)
    rec.log("/stage/look", rr.StateConfiguration(values=["look", "-"], colors=[(84, 162, 75), (40, 40, 40)]), static=True)
    for leaf in LEAVES:
        rec.log(lane(leaf), rr.StateConfiguration(values=list(STATUS_COLOURS), colors=list(STATUS_COLOURS.values())),
                static=True)
    rec.log("/plan/result", rr.StateConfiguration(values=["ok", "no IK, retry", "-"],
                                                  colors=[(84, 162, 75), (220, 60, 60), (40, 40, 40)]), static=True)
    rec.log("/system/health", rr.StateConfiguration(values=["ok", "late reply", "overrun"],
                                                    colors=[(60, 70, 80), (238, 202, 59), (220, 60, 60)]), static=True)
    rec.log("/outcome", rr.StateConfiguration(values=["held", "air close", "slipped at lift", "running"],
                                              colors=[(84, 162, 75), (220, 60, 60), (228, 87, 86), (60, 70, 80)]), static=True)
    for name, label in (("plan", "planned"), ("measured", "measured")):
        rec.log(f"/traj/tcp_speed/{name}", rr.SeriesLines(names=[label], colors=[(150, 155, 165) if name == "plan" else (76, 120, 168)],
                                                         widths=[2.0]), static=True)
    for series in ("/plan/time_s", "/plan/ik_solutions", "/grasp/chosen_score", "/grasp/candidates", "/session/held_rate",
                 "/session/attempts_per_min"):  # WHY points: one value per cycle; a line between cycles reads as a trend inside one
        rec.log(series, rr.SeriesPoints(names=[series.rsplit("/", 1)[1]], marker_sizes=[5.0]), static=True)
    tree_nodes = ["PickLoop", "Fallback", *LEAVES]
    tree_edges = [("PickLoop", leaf) for leaf in LEAVES[:6]] + [("PickLoop", "Fallback"), ("Fallback", "CheckHeld"),
                                                                ("Fallback", "Recover"), ("PickLoop", "Release"), ("PickLoop", "Return")]
    tree_pos = {n: p for n, p in zip(tree_nodes, [(400, 0), (640, 120), *[(i * 110, 260) for i in range(6)],
                                                  (600, 260), (780, 260), (900, 260), (700, 380)])}
    tree_pos.update({"CheckHeld": (620, 380), "Recover": (780, 380), "Release": (920, 260), "Return": (1030, 260)})
    rec.log("/bt/tree", rr.GraphEdges(tree_edges, graph_type="directed"), static=True)
    comp_nodes = list(COMPONENTS) + [f"port:{p}" for p in PORTS]
    comp_pos = dict(COMPONENTS)
    for p, (w, r, _) in PORTS.items():
        (x0, y0), (x1, y1) = COMPONENTS[w], COMPONENTS[r]
        comp_pos[f"port:{p}"] = ((x0 + x1) / 2, (y0 + y1) / 2)
    comp_pos["port:command"] = (390, 190)
    comp_pos["port:state"] = (390, 250)
    rec.log("/system/graph", rr.GraphEdges([(w, f"port:{p}") for p, (w, _, _) in PORTS.items()]
                                           + [(f"port:{p}", r) for p, (_, r, _) in PORTS.items()], graph_type="directed"), static=True)

    def draw_tree(statuses: dict[str, str]) -> None:
        rec.log("/bt/tree", rr.GraphNodes(tree_nodes, positions=[tree_pos[n] for n in tree_nodes], labels=tree_nodes,
                                          colors=[STATUS_COLOURS[statuses.get(n, "IDLE")] for n in tree_nodes], radii=14))

    def draw_system(active: set[str], late: bool) -> None:
        labels = [f"{n}{' ⚠ late' if late and n == 'bus' else ''}" for n in COMPONENTS]
        labels += [f"{p} · {PORTS[p][2]}" for p in PORTS]
        colours = [(220, 60, 60) if late and n == "bus" else (76, 120, 168) for n in COMPONENTS]
        colours += [(245, 133, 24) if p in active else (70, 75, 85) for p in PORTS]
        rec.log("/system/graph", rr.GraphNodes(comp_nodes, positions=[comp_pos[n] for n in comp_nodes], labels=labels,
                                               colors=colours, radii=[22] * len(COMPONENTS) + [9] * len(PORTS)))

    held = 0
    for c in range(len(OUTCOMES)):
        t0 = c * PERIOD
        outcome = OUTCOMES[c]
        for t, inputs in sample:
            inputs = dict(inputs)
            if outcome == "air close" and "claw" in inputs:
                gap, cmd = inputs["claw"].values
                if t > 4.2:
                    gap = max(0.0, min(gap, 70.0 - (t - 4.0) * 160.0)) if t < 6.8 else gap
                inputs["claw"] = Metrics(header=Header(), path="claw", names=("gap_mm", "cmd_gap_mm"), values=np.array([gap, cmd]))
            if outcome == "slipped at lift" and "claw" in inputs and 5.6 < t < 6.8:
                gap, cmd = inputs["claw"].values
                inputs["claw"] = Metrics(header=Header(), path="claw", names=("gap_mm", "cmd_gap_mm"), values=np.array([2.0, cmd]))
            if "events" in inputs:
                inputs["events"] = tuple(LogRecord(header=Header(), path=e.path, tick=0, level=20,
                                                   message=(f"cycle {c + 1} · {outcome}" if e.message.startswith("cycle") else e.message))
                                         for e in inputs["events"])
            if "outcome" in inputs:
                level = 20 if outcome == "held" else 30
                mark = "✅" if outcome == "held" else "❌"
                inputs["outcome"] = LogRecord(header=Header(), path=f"cycle {c + 1}", tick=c + 1, level=level, message=(
                    f"**Cycle {c + 1} · {mark} {outcome}**\n\n"
                    f"- **trying to:** pick the bottle at score 0.{88 - 7 * c}, 26 mm claw, lift 150 mm\n"
                    f"- **did:** {'held at the lift top' if outcome == 'held' else 'claw closed to ' + ('0 mm (nothing between the pads)' if outcome == 'air close' else '26 mm, then fell to 2 mm at +5.6 s')}\n"
                    f"- look 0.75 s · plan {PLAN_S[c]:.2f} s · motion 6.0 s · worst tracking J2 {0.9 + 0.3 * c:.1f}°"))
            if "plan" in inputs:
                p = inputs["plan"]
                inputs["plan"] = type(p)(t=np.asarray(p.t) + t0, joint_names=p.joint_names, positions=p.positions)
            at(t0 + t)
            view.log(timed, **inputs)
            at(t0 + t)
            # tracking error: measured minus plan, deg
            k = int(round(t / 0.25))
            meas = np.degrees(np.asarray(inputs["joint_state"].position, float))
            err = meas - plan_q[k]
            for j, e in enumerate(err[:3]):
                rec.log(f"/tracking/err_deg/J{j + 1}", rr.Scalars(float(e)))
            rec.log("/tracking/worst_deg", rr.Scalars(float(np.abs(err).max())))
            spd_plan = float(np.linalg.norm(plan_q[min(k + 1, len(plan_q) - 1)] - plan_q[k]) * 9.0)
            rec.log("/traj/tcp_speed/plan", rr.Scalars(spd_plan))
            rec.log("/traj/tcp_speed/measured", rr.Scalars(max(0.0, spd_plan * 0.93 + rng.normal(0, 6))))
            # comms
            late = c == 1 and 3.0 < t < 3.6
            rec.log("/system/rate/state", rr.Scalars(0.0 if late else 100.0 + rng.normal(0, 0.6)))
            rec.log("/system/rate/command", rr.Scalars(0.0 if late else 100.0 + rng.normal(0, 0.6)))
            rec.log("/system/latency_ms/state", rr.Scalars(38.0 if late else 1.6 + abs(rng.normal(0, 0.4))))
            active = {"command", "state"} | ({"look", "grasps"} if t < 1.0 else set()) | (
                {"goal", "path", "trajectory"} if 1.0 <= t < 2.0 else set()) | ({"claw_cmd"} if 4.0 <= t < 4.5 or 6.5 <= t < 7.0 else set())
            draw_system(active, late)
        # per-cycle discrete lanes and cards
        for start, stage in arm_stages(c):
            at(t0 + start)
            rec.log("/stage/arm", rr.StateChange(state=stage))
        for start, state in ((0.0, "look"), (0.75, "-")):
            at(t0 + start)
            rec.log("/stage/look", rr.StateChange(state=state))
        at(t0)
        rec.log("/outcome", rr.StateChange(state="running"))
        at(t0 + 6.5)
        rec.log("/outcome", rr.StateChange(state=outcome))
        if c == 1:
            at(t0 + 3.0)
            rec.log("/system/health", rr.StateChange(state="late reply"))
            rec.log("/events/real", rr.TextLog("bus: fdcanusb reply 38 ms late (state silent 0.6 s)", level="WARN"))
            at(t0 + 3.6)
            rec.log("/system/health", rr.StateChange(state="ok"))
        if c == 0:
            at(0.0)
            rec.log("/system/health", rr.StateChange(state="ok"))
        statuses: dict[str, str] = {}
        at(t0)
        for leaf in LEAVES:  # WHY: Groot shows a finished node as IDLE once its parent restarts; a new cycle resets them all
            rec.log(lane(leaf), rr.StateChange(state="IDLE"))
        for start, end, leaf, final in leaf_schedule(c):
            at(t0 + start)
            statuses = {k: v for k, v in statuses.items()}
            statuses.update({leaf: "RUNNING", "PickLoop": "RUNNING"})
            if leaf in ("CheckHeld", "Recover"):
                statuses["Fallback"] = "RUNNING"
            rec.log(lane(leaf), rr.StateChange(state="RUNNING"))
            draw_tree(statuses)
            bt_path = "PickLoop › " + ("Fallback › " if leaf in ("CheckHeld", "Recover") else "") + leaf
            rec.log("/bt/now", rr.TextDocument(f"### {bt_path}\n\nRUNNING since +{start:.2f} s of cycle {c + 1}", media_type="text/markdown"))
            intent = {"Look": "see the pile and score grasps", "ChooseGrasp": "take the best grasp",
                      "Plan": "find IK + a collision-free path to the pre-grasp", "Descend": "descend 60 mm onto the bottle",
                      "Close": "close the claw to 26 mm", "Lift": "lift 150 mm holding the bottle",
                      "CheckHeld": "confirm the claw still holds something", "Release": "open over the bin",
                      "Recover": "reopen and look again", "Return": "go back to ready"}[leaf]
            rec.log("/intent", rr.TextDocument(f"## trying to\n\n**{leaf}** — {intent}", media_type="text/markdown"))
            at(t0 + end)
            statuses[leaf] = final
            rec.log(lane(leaf), rr.StateChange(state=final))
            draw_tree(statuses)
            stage = [s for s0, s in arm_stages(c) if s0 <= start][-1]
            label = dict((s, l) for s, l, _ in STAGES)[stage]
            did = f"## doing\n\n**{label}**" + (f" — ❌ {outcome}" if leaf == "CheckHeld" and final == "FAILURE" else "")
            rec.log("/actual", rr.TextDocument(did, media_type="text/markdown"))
        at(t0 + 8.2)
        draw_tree({})
        # grasp + plan, once per cycle
        at(t0 + 0.75)
        scores = np.sort(rng.uniform(0.2, 0.88 - 0.07 * c, 12))[::-1]
        rec.log("/grasp/scores", rr.BarChart(scores))
        rec.log("/grasp/chosen_score", rr.Scalars(float(scores[0])))
        rec.log("/grasp/candidates", rr.Scalars(float(40 + 7 * c)))
        at(t0 + 1.0)
        rec.log("/plan/result", rr.StateChange(state="no IK, retry" if c == 2 else "ok"))
        if c == 2:
            at(t0 + 2.2)
            rec.log("/plan/result", rr.StateChange(state="ok"))
        at(t0 + 1.0 + PLAN_S[c])
        rec.log("/plan/time_s", rr.Scalars(PLAN_S[c]))
        rec.log("/plan/ik_solutions", rr.Scalars(float(0 if c == 2 else 4 - c % 2)))
        rec.log("/plan/result", rr.StateChange(state="-"))
        # session roll-up at the end of each cycle
        at(t0 + 8.0)
        held += outcome == "held"
        rec.log("/session/attempts_per_min", rr.Scalars(60.0 / PERIOD))
        rec.log("/session/held_rate", rr.Scalars(100.0 * held / (c + 1)))
        rec.log("/session/time_split_s", rr.BarChart(np.array([0.75, PLAN_S[c], 2.0, 1.0, 1.5, 0.5, 1.0])))
        rec.log("/session/funnel", rr.BarChart(np.array([c + 1, c + 1, c + 1, c + 1, c + 1 - (OUTCOMES[: c + 1].count("air close")),
                                                         held])))
    rec.log("/session/legend", rr.TextDocument(
        "**time split (bars, left → right):** look · plan · descend · close+hold · lift · release · return\n\n"
        "**funnel:** looked · grasp chosen · planned · reached · closed on something · held", media_type="text/markdown"), static=True)
    rec.flush()
    rec.disconnect()
    return path

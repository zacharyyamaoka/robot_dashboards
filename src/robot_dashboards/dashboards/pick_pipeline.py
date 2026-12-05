"""Pick Pipeline: what is the pick trying to do at each stage of the pipeline, and what is it actually doing?

Zach 2026-12-04, picking from the babble round (proposals/pick-place-observability-2026-12-04): "I like the oscilloscope
view ... I also do really like the functional tabs if each one kinda like address one area of the pipeline ... Lets call
this layout Pick Pipeline". One tab per stage of the pick, opened on the oscilloscope:

| tab | answers | reads |
|---|---|---|
| 0 Overview | every stage on one time axis: does the failure line up with its cause? | BT lanes, arm stage, arm/claw lanes, planner, worst tracking error, claw gap, comms health; 3D, camera, card |
| 1 RGBD Camera | what did the camera see? | ``/devices/<camera>/{image,depth,points,frustum}``, the camera lane |
| 2 Grasp Detection | which grasps were offered, how good, which one was taken? | ``/grasp/scores`` (this look), ``/grasp/chosen_score`` · ``/grasp/candidates`` (per look), the gold grasp in 3D |
| 3 Path Planning | did the planner find a path, and how long did the arm wait for it? | planner lane, ``/plan/{time_s,ik_solutions}``, the arm stage |
| 4 Trajectory Generation | what motion was planned? | each joint's plan (target), ``/traj/speed_deg_s/<joint>`` the planned joint speed |
| 5 Trajectory Tracking | did the arm follow it? | ``/tracking/err_deg/<joint>`` measured − plan, each joint's plan · command · measured, drive torque |
| 6 Grasp Hold | did the claw close on something and keep it? | claw gap vs command, arm stage (warm = waiting on the claw), claw + loop lanes, cycle card, drive temperature |
| 7 Behavior Tree | which node is running, which failed? | ``/bt/tree`` (GraphView, from BTState's node paths), ``/bt/now``, ``/bt/status/<NN>_<node>`` lanes |
| 8 System Comms | are the messages flowing on time? | ``/system/graph`` (ports light up), ``/system/rate_hz|latency_ms/<port>``, ``/health/**`` |

Inputs: everything ``pick_and_lift`` takes (its data_recorder/1 paths, drawn by its ``log``), plus
``stage`` (LogRecord: message = a ``robot_msgs.viz.pick_dashboard.STAGES`` key, the arm-stage lane Zach likes),
``bt`` (BTState), ``grasps`` (Metrics: one score per candidate, best first), ``planner`` (Metrics ``time_s`` /
``ik_solutions``), ``comms`` (Metrics named ``<writer>/<port>/<reader>:hz`` or ``…:latency_ms``) and ``health``
(DiagnosticRecord, drawn by robot_msg_viz). Tracking error and planned joint speed are derived here from ``plan`` and
``joint_state``. The sample: five picks (held, air close, held, slipped at lift, held) on the UR5e stand-in.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import rerun.blueprint.archetypes as rba
import robot_msg_viz as viz
from data_recorder import schema
from robot_msgs.behavior import BTState
from robot_msgs.geometry import TransformStamped
from robot_msgs.manipulation import GraspPose
from robot_msgs.sensor import CameraInfo, Image, JointState, PointCloud
from robot_msgs.std import DiagnosticRecord, Header, LogRecord, Metrics
from robot_msgs.trajectory import JointTrajectory
from robot_msgs.viz.pick_dashboard import STAGES

from robot_dashboards.core import Dashboard, RerunView, get, register
from robot_dashboards.dashboards import pick_and_lift as lift
from robot_dashboards.dashboards._motion_state_helpers import inner

KEY = "pick_pipeline"
CAMERA = lift.CAMERA
CLAW = lift.CLAW
JOINTS = lift.SAMPLE_JOINTS
STATUS_COLOURS = {"IDLE": (90, 90, 90), "RUNNING": (238, 202, 59), "SUCCESS": (84, 162, 75), "FAILURE": (220, 60, 60)}
ACTIVE, QUIET, NODE = (245, 133, 24), (70, 75, 85), (76, 120, 168)
DEG = 180.0 / np.pi
DEPTH_RANGE_M = (0.68, 0.78)  # the overhead camera to the belt and the items on it (sample: belt 0.75 m, item 0.72 m)
# WHY numbered (Zach, 2026-12-05: "name the pipelines with like 1 RGBD Camera 2 Grasp Detection 3 Path Planning just so it
# makes it very clear that they are stages in the pipeline"): the number is the stage's place in the pick
STAGE_NAMES = ("Overview", "RGBD Camera", "Grasp Detection", "Path Planning", "Trajectory Generation", "Trajectory Tracking",
               "Grasp Hold", "Behavior Tree", "System Comms")  # fmt: skip
TABS = tuple(f"{i} {name}" for i, name in enumerate(STAGE_NAMES))


# ── inputs -> the recording ───────────────────────────────────────────────────


def _memo(rec: Any) -> dict[str, Any]:
    stream = inner(rec)
    memo = getattr(stream, "_pick_pipeline", None)
    if memo is None:
        memo = stream._pick_pipeline = {"bt_order": [], "plan": None, "ports": {}}  # type: ignore[attr-defined]
        stream.log("/stage/arm", rr.StateConfiguration(values=[s for s, _, _ in STAGES], colors=[c for _, _, c in STAGES],
                                                       labels=[label for _, label, _ in STAGES]), static=True)
        for series in ("/plan/time_s", "/plan/ik_solutions", "/grasp/chosen_score", "/grasp/candidates"):
            # WHY points: one value per look or plan; a line between them reads as a trend inside one
            stream.log(series, rr.SeriesPoints(names=[series.rsplit("/", 1)[1]], marker_sizes=[5.0]), static=True)
    return memo


def _bt_lane(memo: dict[str, Any], node: str) -> str:
    order = memo["bt_order"]
    return f"/bt/status/{order.index(node) + 1:02d}_{node.rsplit('/', 1)[-1]}"


def _log_bt(stream: Any, memo: dict[str, Any], state: BTState) -> None:
    order: list[str] = memo["bt_order"]
    new = [path for path in state.node_status if path not in order]
    if new:
        order.extend(new)
        for path in new:
            stream.log(_bt_lane(memo, path), rr.StateConfiguration(values=list(STATUS_COLOURS),
                                                                   colors=list(STATUS_COLOURS.values())), static=True)
        # the tree from the node paths: a node's parent is its path minus the last part; leaves across, depth down
        depth = {p: p.count("/") for p in order}
        leaves = [p for p in order if not any(q.startswith(p + "/") for q in order)]
        x = {p: 120.0 * i for i, p in enumerate(leaves)}
        for p in sorted(order, key=lambda p: -depth[p]):
            kids = [q for q in order if q.rsplit("/", 1)[0] == p and "/" in q]
            if kids:
                x[p] = float(np.mean([x[k] for k in kids]))
        memo["bt_xy"] = {p: (x[p], 120.0 * depth[p]) for p in order}
        edges = [(p.rsplit("/", 1)[0], p) for p in order if "/" in p and p.rsplit("/", 1)[0] in x]
        stream.log("/bt/tree", rr.GraphEdges(edges, graph_type="directed"), static=True)
    for path, status in state.node_status.items():
        if memo.get(("bt", path)) != status:
            memo[("bt", path)] = status
            stream.log(_bt_lane(memo, path), rr.StateChange(state=status))
    stream.log("/bt/tree", rr.GraphNodes(order, positions=[memo["bt_xy"][p] for p in order],
                                         labels=[p.rsplit("/", 1)[-1] for p in order],
                                         colors=[STATUS_COLOURS.get(state.node_status.get(p, "IDLE"), STATUS_COLOURS["IDLE"]) for p in order]))
    running = [p for p in order if state.node_status.get(p) == "RUNNING"]
    if running:
        stream.log("/bt/now", rr.TextDocument(f"### {running[-1].replace('/', ' › ')}\n\nRUNNING · tick {state.tick}",
                                              media_type="text/markdown"))


def _log_comms(stream: Any, memo: dict[str, Any], comms: Metrics) -> None:
    ports: dict[str, tuple[str, str]] = memo["ports"]
    values = comms.as_dict()
    changed = False
    for name, value in values.items():
        route, _, kind = name.partition(":")
        writer, port, reader = route.split("/")
        if port not in ports:
            ports[port] = (writer, reader)
            changed = True
        stream.log(f"/system/{'rate_hz' if kind == 'hz' else kind}/{port}", rr.Scalars(float(value)))
    components = sorted({c for pair in ports.values() for c in pair})
    if changed:
        stream.log("/system/graph", rr.GraphEdges([(w, f"port:{p}") for p, (w, _) in ports.items()]
                                                  + [(f"port:{p}", r) for p, (_, r) in ports.items()], graph_type="directed"),
                   static=True)
    late = {route.split("/")[1] for route, v in values.items() if route.endswith(":latency_ms") and v > 10.0}
    flowing = {route.split("/")[1] for route, v in values.items() if route.endswith(":hz") and v > 0.0}
    if changed:
        memo["comms_xy"] = _pipeline_layout(ports)
    xy = memo["comms_xy"]
    nodes = components + [f"port:{p}" for p in ports]
    labels = components + [p + (" ⚠ late" if p in late else "") for p in ports]
    colours = [NODE] * len(components) + [(220, 60, 60) if p in late else ACTIVE if p in flowing else QUIET for p in ports]
    stream.log("/system/graph", rr.GraphNodes(nodes, positions=[xy[n] for n in nodes], labels=labels, colors=colours,
                                              radii=[20.0] * len(components) + [8.0] * len(ports)))


def _pipeline_layout(ports: dict[str, tuple[str, str]]) -> dict[str, tuple[float, float]]:
    """Components in the order the data flows (first writer first), laid out as a loop: the first half left → right on top,
    the rest right → left underneath; each port sits between its writer and reader.
    WHY fixed (Zach, 2026-12-04, pointing at the round's Plumbing tab): the pipeline reads as a pipeline; a force layout
    folds it into a knot that changes every time a port appears."""
    order: list[str] = []
    for writer, reader in ports.values():
        for component in (writer, reader):
            if component not in order:
                order.append(component)
    top = (len(order) + 1) // 2
    xy = {c: (260.0 * i, 0.0) if i < top else (260.0 * (len(order) - 1 - i), 240.0) for i, c in enumerate(order)}
    for port, (writer, reader) in ports.items():
        (x0, y0), (x1, y1) = xy[writer], xy[reader]
        # a return path (reader before writer in the flow) sits below its pair so the two arrows don't overlap
        back = order.index(reader) < order.index(writer) and y0 == y1
        xy[f"port:{port}"] = ((x0 + x1) / 2, (y0 + y1) / 2 + (45.0 if back else -45.0 if y0 == y1 and y0 > 0 else 0.0))
    return xy


def _log_plan(stream: Any, memo: dict[str, Any], plan: JointTrajectory) -> None:
    t = np.asarray(plan.t, dtype=float)
    q = np.asarray(plan.positions, dtype=float)
    memo["plan"] = (t, q, tuple(map(str, plan.joint_names)))
    speed = np.gradient(q, t, axis=0) * DEG if len(t) > 1 else np.zeros_like(q)
    for k, joint in enumerate(plan.joint_names[:3]):
        stream.send_columns(f"/traj/speed_deg_s/{schema.path_part(str(joint))}", indexes=[rr.TimeColumn("t", duration=t)],
                            columns=rr.Scalars.columns(scalars=speed[:, k]))


def _log_tracking(stream: Any, memo: dict[str, Any], measured: JointState, now: float | None) -> None:
    if memo["plan"] is None or now is None:
        return
    t, q, names = memo["plan"]
    if not t[0] <= now <= t[-1]:
        return
    position = dict(zip(map(str, measured.name), map(float, measured.position), strict=True))
    errors = []
    for k, joint in enumerate(names):
        if joint in position:
            error = (position[joint] - float(np.interp(now, t, q[:, k]))) * DEG
            errors.append(abs(error))
            if k < 3:
                stream.log(f"/tracking/err_deg/{schema.path_part(joint)}", rr.Scalars(error))
    if errors:
        stream.log("/tracking/worst_deg", rr.Scalars(max(errors)))


def log(rec: Any, *, stage: LogRecord | None = None, bt: BTState | None = None, grasps: Metrics | None = None,
        planner: Metrics | None = None, comms: Metrics | None = None,
        health: DiagnosticRecord | tuple[DiagnosticRecord, ...] | None = None, **standard: Any) -> None:  # fmt: skip
    stream = inner(rec)
    memo = _memo(rec)
    plan = standard.pop("plan", None)
    lift.log(rec, **standard)
    if standard.get("joint_state") is not None:
        # WHY the stamp: log() is told no time, and the error is measured minus the plan AT that moment on the plan's clock
        stamp = standard["joint_state"].header.stamp
        _log_tracking(stream, memo, standard["joint_state"], None if stamp is None else float(stamp))
    if stage is not None:
        stream.log("/stage/arm", rr.StateChange(state=stage.message))
    if bt is not None:
        _log_bt(stream, memo, bt)
    if grasps is not None:
        scores = np.asarray(grasps.values, dtype=float)
        stream.log("/grasp/scores", rr.BarChart(scores))
        if len(scores):
            stream.log("/grasp/chosen_score", rr.Scalars(float(scores.max())))
        stream.log("/grasp/candidates", rr.Scalars(float(len(scores))))
    if planner is not None:
        for name, value in planner.as_dict().items():
            stream.log(f"/plan/{name}", rr.Scalars(float(value)))
    if comms is not None:
        _log_comms(stream, memo, comms)
    for record in (health,) if isinstance(health, DiagnosticRecord) else (health or ()):
        viz.log(record, "health", recording=rec)
    if plan is not None:
        # WHY last: pick_and_lift logs a plan sample by sample on its own times, which moves the stream's clock to the plan's
        # end; anything logged after it in this tick would land there (the BT, stage and comms did, 8 s late)
        _log_plan(stream, memo, plan)
        lift.log(rec, plan=plan)


# ── the layout ────────────────────────────────────────────────────────────────

_STILL = dict(force_link=rba.ForceLink(enabled=False), force_many_body=rba.ForceManyBody(enabled=False),
              force_center=rba.ForceCenter(enabled=False), force_collision_radius=rba.ForceCollisionRadius(enabled=False),
              force_position=rba.ForcePosition(enabled=False))


def _window(before: float = 9.0, after: float = 1.5) -> dict[str, Any]:
    """The last ``before`` s and the next ``after`` s around the playhead: a cycle and a bit, so every band reads."""
    start = rrb.TimeRangeBoundary.cursor_relative(seconds=-before)
    end = rrb.TimeRangeBoundary.cursor_relative(seconds=after)
    return dict(time_ranges=rrb.VisibleTimeRange("t", start=start, end=end))


def _lanes(origin: str, name: str, contents: Any = None, before: float = 9.0) -> rrb.StateTimelineView:
    span = rrb.TimeRange(start=rrb.TimeRangeBoundary.cursor_relative(seconds=-before),
                         end=rrb.TimeRangeBoundary.cursor_relative(seconds=1.5))
    extra = {"contents": contents} if contents else {}
    return rrb.StateTimelineView(origin=origin, name=name, time_view=rrb.TimeAxis(view_range=span), **_window(before), **extra)


def _plot(origin: str, name: str, contents: Any = None, before: float = 9.0) -> rrb.TimeSeriesView:
    extra = {"contents": contents} if contents else {}
    return rrb.TimeSeriesView(origin=origin, name=name, plot_legend=rrb.PlotLegend(visible=True, corner="RightBottom"),
                              **_window(before), **extra)


def _cell(name: str = "3D · the arm as measured · cloud · gold = the grasp taken") -> rrb.Spatial3DView:
    return rrb.Spatial3DView(origin="/", name=name, contents=[f"+ /{schema.URDF_ENTITY}/**", "+ /world/**",
                             f"+ /devices/{CAMERA}/points/**", f"+ /devices/{CAMERA}/frustum/**"],
                             eye_controls=rrb.EyeControls3D(position=[1.25, -1.05, 0.95], look_target=[0.3, 0.1, 0.25], eye_up=[0, 0, 1]))


def _image(name: str = f"{CAMERA} · the look") -> rrb.Spatial2DView:
    return rrb.Spatial2DView(origin=f"/devices/{CAMERA}/image", name=name)


def _card() -> rrb.TextDocumentView:
    return rrb.TextDocumentView(origin="/notes/cycle", name="this cycle: trying to · did · times")


def _stage() -> rrb.StateTimelineView:
    return _lanes("/stage", "arm stage (warm = the arm waits on the claw)")


def _joints(title: str, kinds: tuple[str, ...] | None = None) -> rrb.Vertical:
    views = []
    for i, joint in enumerate(JOINTS[:3]):
        root = f"/{schema.JOINT_FIELDS['positions']}/{schema.path_part(joint)}"
        contents = None if kinds is None else [f"+ {root}/{schema.series('real', k) if k != 'measured' else 'real'}" for k in kinds]
        views.append(_plot(root, f"J{i + 1} {joint.removesuffix('_joint')} [deg] · {title}", contents))
    return rrb.Vertical(*views)


def blueprint(active_tab: int = 0) -> rrb.Blueprint:
    overview = rrb.Horizontal(
        rrb.Vertical(_lanes("/bt/status", "① behaviour tree: what it is trying to do"),
                     _lanes("/stage", "② arm stage"),
                     _lanes("/lanes", "③ arm · claw", contents=["+ /lanes/arm/**", "+ /lanes/claw/**"]),
                     _lanes("/lanes", "④ planner", contents=["+ /lanes/planner/**"]),
                     _plot("/tracking", "⑤ worst tracking error [deg]", contents=["+ /tracking/worst_deg"]),
                     _plot("/devices", "⑥ claw opening [mm]", contents=[f"+ /devices/{CLAW}/gap_mm/**"]),
                     _lanes("/health", "⑦ comms health"),
                     row_shares=[3.6, 0.9, 1.0, 0.9, 0.9, 0.9, 1.0]),
        rrb.Vertical(_cell("3D"), _image(), _card(), row_shares=[1.3, 1.0, 1.0]),
        column_shares=[2.6, 1.0], name=TABS[0])  # fmt: skip
    camera = rrb.Horizontal(
        rrb.Vertical(_image(f"{CAMERA} · colour"), rrb.Spatial2DView(
            origin=f"/devices/{CAMERA}/depth", name="depth (m) · colour range = the belt's band",
            # WHY a range: Rerun's default maps 0 → the farthest point, so a pick zone 0.70–0.80 m away is one flat colour
            defaults=[rr.DepthImage.from_fields(depth_range=DEPTH_RANGE_M)])),
        rrb.Vertical(_cell("3D · the cloud from the depth, the camera's frustum"),
                     _lanes("/lanes", "camera", contents=["+ /lanes/camera/**"]), row_shares=[3.0, 0.7]),
        name=TABS[1])  # fmt: skip
    grasp = rrb.Horizontal(
        rrb.Vertical(_image("the look the grasps came from"), _cell("3D · gold = the grasp taken")),
        rrb.Vertical(rrb.BarChartView(origin="/grasp/scores", name="this look's candidates · score, best first"),
                     rrb.TimeSeriesView(origin="/grasp", contents=["+ /grasp/chosen_score"], name="score of the grasp taken, per look"),
                     rrb.TimeSeriesView(origin="/grasp", contents=["+ /grasp/candidates"], name="candidates offered, per look")),
        name=TABS[2])  # fmt: skip
    planning = rrb.Horizontal(
        rrb.Vertical(_lanes("/lanes", "planner", contents=["+ /lanes/planner/**"]), _stage(),
                     rrb.TimeSeriesView(origin="/plan", contents=["+ /plan/time_s"], name="planner time per plan [s]"),
                     rrb.TimeSeriesView(origin="/plan", contents=["+ /plan/ik_solutions"], name="IK solutions found per plan"),
                     row_shares=[0.7, 0.9, 1.2, 1.2]),
        _cell("3D · where the arm is going"), column_shares=[1.2, 1.0], name=TABS[3])  # fmt: skip
    generation = rrb.Horizontal(
        _joints("the plan (target)", kinds=("target",)),
        rrb.Vertical(*(_plot(f"/traj/speed_deg_s/{schema.path_part(j)}", f"J{i + 1} planned speed [deg/s]")
                       for i, j in enumerate(JOINTS[:3]))),
        name=TABS[4])  # fmt: skip
    tracking = rrb.Horizontal(
        rrb.Vertical(_plot("/tracking/err_deg", "measured − plan per joint [deg]"),
                     _plot("/tracking", "worst joint [deg]", contents=["+ /tracking/worst_deg"]),
                     rrb.TimeSeriesView(origin="/devices", contents=["+ /devices/*/torque/**", "+ /efforts/**"], name="drive torque [N·m]")),
        _joints("plan · command · measured"), name=TABS[5])  # fmt: skip
    hold = rrb.Vertical(
        _plot("/devices", "claw opening [mm] · measured vs command", contents=[f"+ /devices/{CLAW}/gap_mm/**"]),
        _stage(),
        _lanes("/lanes", "claw · loop (each cycle's outcome)", contents=["+ /lanes/claw/**", "+ /lanes/loop/**"]),
        rrb.Horizontal(_card(), rrb.TextLogView(origin="/events", name="every cycle's outcome · warnings"),
                       rrb.TimeSeriesView(origin="/devices", contents=[f"+ /devices/{CLAW}/temp_c/**"], name="claw drive temperature [°C]")),
        row_shares=[1.6, 0.7, 1.0, 1.2], name=TABS[6])  # fmt: skip
    tree = rrb.Vertical(
        rrb.Horizontal(rrb.GraphView(origin="/bt/tree", name="the tree now · yellow running · green ok · red failed", **_STILL),
                       rrb.TextDocumentView(origin="/bt/now", name="running now"), column_shares=[3.0, 1.0]),
        # WHY 45 s (about five cycles; Zach pointed at the round's whole-run lanes): a node that fails every few picks
        # shows as a repeating red mark, which one cycle cannot show
        _lanes("/bt/status", "one lane per node (Groot's timeline) · the last ~5 cycles", before=45.0), row_shares=[1.3, 1.2], name=TABS[7])  # fmt: skip
    comms = rrb.Horizontal(
        rrb.GraphView(origin="/system/graph", name="components and ports · orange = flowing · red = late", **_STILL),
        rrb.Vertical(_plot("/system/rate_hz", "port rate [Hz]", before=12.0), _plot("/system/latency_ms", "reply latency [ms]", before=12.0),
                     _lanes("/health", "health per component · the last ~5 cycles", before=45.0)),
        column_shares=[1.3, 1.0], name=TABS[8])  # fmt: skip
    pages = (overview, camera, grasp, planning, generation, tracking, hold, tree, comms)
    return rrb.Blueprint(
        rrb.Tabs(*pages, active_tab=active_tab),
        rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline="t", play_state="paused"), collapse_panels=False,
    )  # fmt: skip


# ── sample: five picks on the UR5e stand-in ──────────────────────────────────

PERIOD = 8.5
OUTCOMES = ("held", "air close", "held", "slipped at lift", "held")
PLAN_S = (1.25, 1.10, 2.40, 1.30, 1.15)  # cycle 3's first IK attempt failed
TREE = ("PickLoop", "PickLoop/Look", "PickLoop/ChooseGrasp", "PickLoop/Plan", "PickLoop/Descend", "PickLoop/Close",
        "PickLoop/Lift", "PickLoop/Held", "PickLoop/Held/CheckHeld", "PickLoop/Held/Recover", "PickLoop/Release",
        "PickLoop/Return")  # fmt: skip
PORTS = (("camera", "look", "grasp"), ("grasp", "grasps", "bt"), ("bt", "goal", "planner"), ("planner", "path", "traj_gen"),
         ("traj_gen", "trajectory", "jtc"), ("jtc", "command", "bus"), ("bus", "state", "jtc"), ("bus", "claw_cmd", "claw"))  # fmt: skip


def _leaves(c: int) -> list[tuple[float, float, str, str]]:
    failed = OUTCOMES[c] != "held"
    rows = [(0.0, 0.75, "Look", "SUCCESS"), (0.75, 1.0, "ChooseGrasp", "SUCCESS"), (1.0, 2.0, "Plan", "SUCCESS"),
            (2.0, 4.0, "Descend", "SUCCESS"), (4.0, 5.0, "Close", "SUCCESS"), (5.0, 6.4, "Lift", "SUCCESS"),
            (6.4, 6.5, "Held/CheckHeld", "FAILURE" if failed else "SUCCESS")]
    rows += [(6.5, 7.0, "Held/Recover", "SUCCESS")] if failed else [(6.5, 7.0, "Release", "SUCCESS")]
    return rows + [(7.0, 8.0, "Return", "SUCCESS")]


def _stages(c: int) -> dict[float, str]:
    return {0.0: "planner_wait", (1.0 + PLAN_S[c] if c == 2 else 2.0): "moving", 4.0: "claw_closing", 4.5: "hold",
            5.0: "moving", 6.5: "claw_opening", 7.0: "moving", 8.0: "idle"}


def _bt_at(c: int, t: float) -> dict[str, str]:
    status = {p: "IDLE" for p in TREE}
    status["PickLoop"] = "RUNNING" if t < 8.0 else "IDLE"
    for start, end, leaf, final in _leaves(c):
        path = f"PickLoop/{leaf}"
        if start <= t < end:
            status[path] = "RUNNING"
            if leaf.startswith("Held/"):
                status["PickLoop/Held"] = "RUNNING"
        elif t >= end and t < 8.0:
            status[path] = final
            if leaf.startswith("Held/") and end <= t:
                status["PickLoop/Held"] = "SUCCESS"
    return status


@functools.cache
def _sample() -> tuple[tuple[float | None, dict[str, Any]], ...]:
    rng = np.random.default_rng(20261204)
    one = lift.sample()
    out: list[tuple[float | None, dict[str, Any]]] = []
    for c, outcome in enumerate(OUTCOMES):
        t0 = c * PERIOD
        last_bt: dict[str, str] = {}
        for t, inputs in one:
            inputs = dict(inputs)
            js = inputs["joint_state"]
            inputs["joint_state"] = JointState(header=Header(stamp=round(t0 + float(t), 3)), name=js.name, position=js.position, effort=js.effort)
            gap, cmd = inputs["claw"].values
            if outcome == "air close" and 4.2 < t < 6.8:
                gap = max(0.0, min(gap, 70.0 - (t - 4.0) * 160.0))
            if outcome == "slipped at lift" and 5.6 < t < 6.8:
                gap = 2.0
            inputs["claw"] = Metrics(header=Header(), path="claw", names=("gap_mm", "cmd_gap_mm"), values=np.array([gap, cmd]))
            if "events" in inputs:
                inputs["events"] = tuple(LogRecord(header=Header(), path=e.path, tick=0, level=20,
                                                   message=f"cycle {c + 1} · {outcome}" if e.message.startswith("cycle") else e.message)
                                         for e in inputs["events"])  # fmt: skip
            if "outcome" in inputs:
                mark = "✅" if outcome == "held" else "❌"
                did = ("held at the lift top" if outcome == "held" else "claw closed to 0 mm: nothing between the pads"
                       if outcome == "air close" else "claw closed to 26 mm, then fell to 2 mm at +5.6 s")  # fmt: skip
                inputs["outcome"] = LogRecord(header=Header(), path=f"cycle {c + 1}", tick=c + 1, level=20 if outcome == "held" else 30,
                                              message=f"**Cycle {c + 1} · {mark} {outcome}**\n\n- **trying to:** pick the bottle, "
                                                      f"26 mm claw, lift 150 mm\n- **did:** {did}\n- look 0.75 s · plan {PLAN_S[c]:.2f} s · motion 6.0 s")  # fmt: skip
                inputs["grasps"] = Metrics(header=Header(), path="grasp", names=tuple(f"c{i:02d}" for i in range(12)),
                                           values=np.round(np.sort(rng.uniform(0.2, 0.88 - 0.07 * c, 12))[::-1], 3))
            if "plan" in inputs:
                p = inputs["plan"]
                inputs["plan"] = JointTrajectory(t=np.asarray(p.t) + t0, joint_names=p.joint_names, positions=p.positions)
            if t == 2.0:
                inputs["planner"] = Metrics(header=Header(), path="planner", names=("time_s", "ik_solutions"),
                                            values=np.array([PLAN_S[c], 0.0 if c == 2 else 4.0 - c % 2]))
            stage = [s for s0, s in sorted(_stages(c).items()) if s0 <= t]
            if stage and (t == 0.0 or t in _stages(c)):
                inputs["stage"] = LogRecord(header=Header(), path="stage", tick=0, level=20, message=stage[-1])
            bt = _bt_at(c, t)
            if bt != last_bt:
                inputs["bt"] = BTState(tree_id="PickLoop", node_status=bt, tick=c * 40 + int(t * 4), clock_s=t0 + t)
                last_bt = bt
            late = c == 1 and 3.0 <= t < 3.6
            flowing = {"command", "state"} | ({"look", "grasps"} if t < 1.0 else set()) | (
                {"goal", "path", "trajectory"} if 1.0 <= t < 2.0 else set()) | ({"claw_cmd"} if 4.0 <= t < 4.5 or 6.5 <= t < 7.0 else set())
            names, values = [], []
            for writer, port, reader in PORTS:
                hz = (0.0 if late else 100.0 + rng.normal(0, 0.6)) if port in ("command", "state") else (2.0 if port in flowing else 0.0)
                names.append(f"{writer}/{port}/{reader}:hz")
                values.append(round(hz, 2))
            names.append("bus/state/jtc:latency_ms")
            values.append(38.0 if late else round(1.6 + abs(rng.normal(0, 0.4)), 2))
            inputs["comms"] = Metrics(header=Header(), path="comms", names=tuple(names), values=np.array(values))
            if t in (0.0, 3.0, 3.75) and (t == 0.0 or c == 1):
                level = "warn" if (c == 1 and t == 3.0) else "ok"
                inputs["health"] = DiagnosticRecord(header=Header(stamp=1_764_892_800.0 + t0 + t), path="pick_cell.bus", level=level,
                                                    code="ReplyLate" if level == "warn" else "Ok",
                                                    message="fdcanusb reply 38 ms late" if level == "warn" else "replies on time",
                                                    mode="operational", expected_period_s=1.0)  # fmt: skip
            out.append((round(t0 + float(t), 3), inputs))
    return tuple(out)


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return [(t, dict(inputs)) for t, inputs in _sample()]


_LIFT_INPUTS = {**get(lift.KEY).inputs, "joint_state": "the measured joints (URDF names; header.stamp on the plan's clock "
                                                             "gives the tracking error)"}

register(Dashboard(
    key=KEY,
    title="Pick Pipeline",
    category="manipulation",
    summary="What is the pick trying to do at each stage of the pipeline (camera, grasp, plan, trajectory, tracking, hold, "
            "behaviour tree, comms), and what is it actually doing?",
    consumes=(JointState, Metrics, Image, CameraInfo, TransformStamped, PointCloud, GraspPose, JointTrajectory, LogRecord,
              BTState, DiagnosticRecord),
    inputs={**_LIFT_INPUTS,
            "stage": "LogRecord: message = the arm's stage (robot_msgs.viz.pick_dashboard STAGES)",
            "bt": "BTState: the pick tree's node statuses",
            "grasps": "Metrics: one score per grasp candidate of this look",
            "planner": "Metrics time_s / ik_solutions of one plan",
            "comms": "Metrics <writer>/<port>/<reader>:hz and …:latency_ms",
            "health": "DiagnosticRecord(s): a component's ok / warn / error"},
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        "with dash.stream(\"pick_pipeline\") as live:\n"
        "    live.log(t=t, joint_state=measured, stage=LogRecord(path=\"stage\", message=\"claw_closing\", ...), bt=tree_state)"
    ),
))  # fmt: skip

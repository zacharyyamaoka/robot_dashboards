"""Pick and lift: where is the arm in each pick, what did it see and plan, did each joint follow its command, and why did
each cycle end the way it did?

The pick-and-place layout without the place: the real five-bar's repick sessions grasp an item, lift it, open and let it
drop, then look again (Zach, 2026-12-01: "a robot dashboard standard layout for when we're just doing pick and place
work, so I can just kind of, see what I need to see"). ``pick_and_place`` asks "did each phase follow its waypoint
plan", which needs a WaypointAction these runs do not have; this layout asks what a real session can answer.

**A blueprint over data_recorder's schema** (``data-recorder/1``; Zach, 2026-12-01: "please make sure you are logging
using the standard data recorder"). Every input is written by a ``data_recorder.Recorder`` - never a second logger - so
a real run (``data-recorder import repick``), a kinematic or MuJoCo run and the live recorder (producers sending through
``data_recorder.tap.Publisher``) land on the same paths and this one layout reads them all:

| view | path |
|---|---|
| 3D: the arm, the cloud, the camera's frustum, the grasp | ``/robot`` (URDF), ``/devices/<camera>/{points,frustum}/<domain>``, ``/world/<domain>/grasp`` |
| the camera: the look, the depth | ``/devices/<camera>/image``, ``/devices/<camera>/depth`` |
| one lane per component: arm, claw, camera, planner, loop | ``/lanes/<component>/<domain>`` (pick_loop_agent's lanes) |
| the cycle's card and every outcome | ``/notes/cycle/<domain>``, ``/events/<domain>`` |
| plan / commanded / measured per joint (degrees) | ``/positions_deg/<joint>/{<domain>.target, <domain>.command, <domain>}`` |
| the claw's gap, the drives' torque and temperature | ``/devices/<claw>/gap_mm``, ``/devices/*/torque``, ``/devices/*/temp_c``, ``/efforts`` |

Inputs (robot_msgs; every one optional on a tick): ``joint_state`` (`JointState`, URDF names: plotted and moves the arm),
``linkage`` (`JointState`: a closed linkage's passive hinges, posed only), ``command`` (`JointState`), ``plan``
(`JointTrajectory`, absolute times), ``claw`` (`Metrics` ``gap_mm`` / ``cmd_gap_mm``), ``temperature`` (`Metrics`, by
device), ``image`` / ``depth`` / ``camera`` / ``camera_pose`` / ``cloud`` / ``chosen`` (the look), ``events`` (`LogRecord`:
``path`` the component, ``message`` its new state) and ``outcome`` (`LogRecord`: the cycle's card, markdown).

The robot is ``URDF`` (the UR5e in the sample); ``use_robot(rec, urdf)`` draws another. Real runs:
``python -m robot_dashboards.repick_runs <run folder>``.
"""

from __future__ import annotations

import functools
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import rerun.blueprint as rrb
from data_recorder import schema
from data_recorder.recorder import Recorder
from data_recorder.robots import joint_label
from data_recorder.sinks import StreamSink
from robot_msgs.geometry import Pose, Transform, TransformStamped
from robot_msgs.manipulation import GraspPose
from robot_msgs.sensor import CameraInfo, Image, JointState, PointCloud
from robot_msgs.std import Header, LogRecord, Metrics
from robot_msgs.trajectory import JointTrajectory

from robot_dashboards.assets import UR5E_URDF
from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._motion_state_helpers import inner

KEY = "pick_and_lift"
DOMAIN = "real"
CAMERA = "overhead_d435"
CLAW = "can_17"  # the device whose gap_mm is the claw's opening (bam_fb_v2's claw board)
URDF: str | Path = UR5E_URDF
# WHY collision geometry for the shipped UR5e: its visuals are .dae, which Rerun 0.40 cannot draw; its collision meshes are STL
URDF_COLLISION = True
LANES = ("arm", "claw", "camera", "planner", "loop")  # pick_loop_agent's lanes, its gripper named claw
SAMPLE_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                 "wrist_3_joint")  # fmt: skip
_LEVEL = {10: "INFO", 20: "INFO", 30: "WARN", 40: "ERROR", 50: "ERROR"}


# ── inputs -> data_recorder ──────────────────────────────────────────────────


def recorder(rec: Any, domain: str = DOMAIN) -> Recorder:
    """The data_recorder Recorder that draws into ``rec`` at the caller's time (one per stream)."""
    stream = inner(rec)
    found = getattr(stream, "_pick_and_lift_recorder", None)
    if found is None:
        found = Recorder(domain=domain, sinks=[StreamSink(stream)], blueprint=False, source="robot_dashboards.pick_and_lift")
        found._pick_and_lift_urdf = None  # type: ignore[attr-defined]
        stream._pick_and_lift_recorder = found  # type: ignore[attr-defined]
        stream._pick_and_lift_look = {}  # type: ignore[attr-defined]
    return found


def use_robot(rec: Any, urdf: str | Path, collision: bool = False) -> None:
    """Draw this recording's arm from ``urdf`` instead of the module's ``URDF`` (``collision``: its collision meshes too)."""
    recorder(rec)._pick_and_lift_urdf = (str(urdf), collision)  # type: ignore[attr-defined]


def _arm(dr: Recorder) -> None:
    if getattr(dr, "_tree", None) is None:
        urdf, collision = getattr(dr, "_pick_and_lift_urdf", None) or (URDF, URDF_COLLISION)
        dr.arm(urdf, collision=collision)


def log(rec: Any, *, joint_state: JointState | None = None, linkage: JointState | None = None,
        command: JointState | None = None, claw: Metrics | None = None, temperature: Metrics | None = None,
        image: Image | None = None, depth: Image | None = None, camera: CameraInfo | None = None,
        camera_pose: TransformStamped | None = None, cloud: PointCloud | None = None, chosen: GraspPose | None = None,
        events: LogRecord | tuple[LogRecord, ...] | None = None, outcome: LogRecord | None = None,
        plan: JointTrajectory | None = None) -> None:  # fmt: skip
    dr = recorder(rec)
    memo = inner(rec)._pick_and_lift_look
    if joint_state is not None:
        names = [str(n) for n in joint_state.name]
        efforts = None if joint_state.effort is None else dict(zip(names, map(float, joint_state.effort), strict=True))
        dr.joints(dict(zip(names, map(float, joint_state.position), strict=True)), efforts=efforts)
    if joint_state is not None or linkage is not None:
        _arm(dr)
        for message in (joint_state, linkage):
            if message is not None:
                dr.arm_pose(dict(zip(map(str, message.name), map(float, message.position), strict=True)))
    if command is not None:
        dr.joints(dict(zip(map(str, command.name), map(float, command.position), strict=True)), kind="command")
    if claw is not None:
        values = claw.as_dict()
        if "gap_mm" in values:
            dr.device(CLAW, gap=values["gap_mm"] / 1000.0)
        if "cmd_gap_mm" in values:
            dr.device(CLAW, kind="command", gap=values["cmd_gap_mm"] / 1000.0)
    if temperature is not None:
        for device, value in temperature.as_dict().items():
            dr.device(device, temp_c=value)
    if camera is not None:
        memo["camera"] = camera
    if camera_pose is not None:
        memo["pose"] = camera_pose.transform.to_matrix()
    if (camera is not None or camera_pose is not None) and "camera" in memo and "pose" in memo:
        info = memo["camera"]
        k = np.asarray(info.k, dtype=float).reshape(3, 3)
        dr.frustum(CAMERA, k[0, 0], k[1, 1], k[0, 2], k[1, 2], info.width, info.height, memo["pose"])
    if image is not None:
        dr.image(CAMERA, np.asarray(image.data).reshape(image.height, image.width, -1)[..., :3].astype(np.uint8))
    if depth is not None:
        values = np.asarray(depth.data, dtype=np.float32).reshape(depth.height, depth.width)
        dr.depth(CAMERA, values / 1000.0 if depth.encoding == "16UC1" else values)
    if cloud is not None:
        dr.points(CAMERA, np.asarray(cloud.points))
    if chosen is not None:
        dr.grasp("grasp", chosen.pose.to_matrix(), chosen.width)
    for event in (events,) if isinstance(events, LogRecord) else (events or ()):
        dr.lane(event.path, event.message)
    if outcome is not None:
        dr.note("cycle", outcome.message)
        dr.event(outcome.message.splitlines()[0].replace("**", ""), level=_LEVEL.get(outcome.level, "INFO"))
    if plan is not None:
        # WHY last and per sample: a plan spans its own times; this moves the stream's clock, which the caller sets again
        stream = inner(rec)
        for t, row in zip(np.asarray(plan.t, dtype=float), np.asarray(plan.positions, dtype=float), strict=True):
            stream.set_time(schema.TIMELINE_T, duration=float(t))
            dr.joints(dict(zip(map(str, plan.joint_names), map(float, row), strict=True)), kind="target")


# ── the layout over data-recorder/1 ──────────────────────────────────────────


def layout(joints: Collection[str] = SAMPLE_JOINTS, devices: Mapping[str, Collection[str]] | None = None,
           cameras: Collection[str] = (CAMERA,), videos: Collection[str] = (), names: Mapping[str, str] | None = None,
           eye: rrb.EyeControls3D | None = None, span: tuple[float, float] | None = None) -> rrb.Blueprint:  # fmt: skip
    """The fixed layout, also a ``Recorder(blueprint=...)`` callable: the cell and the camera on the left; the lanes and, in
    tabs, the cycle, the joints (plan · command · measured), the claw and the drives on the right. ``span`` (t from, to):
    the lanes show the whole run, every cycle at once, whatever the time panel's range."""
    devices = devices or {}
    whole = rrb.TimeAxis(link="LinkToGlobal")
    camera = next(iter(sorted(cameras)), CAMERA)
    world = rrb.Spatial3DView(
        origin="/", name="3D · the arm as measured · cloud from the depth · gold = the grasp the pick takes",
        contents=[f"+ /{schema.URDF_ENTITY}/**", "+ /world/**",
                  # WHY one line per camera: Rerun 0.40's entity filters take no wildcard in the middle of a path
                  *(f"+ {schema.device_root(c)}/{part}/**" for c in sorted(set(cameras) | {CAMERA}) for part in ("points", "frustum"))],
        **({"eye_controls": eye} if eye is not None else {}),
    )  # fmt: skip
    look = rrb.Tabs(rrb.Spatial2DView(origin=f"{schema.device_root(camera)}/image", name=f"{camera} · the look / the hover"),
                    rrb.Spatial2DView(origin=f"{schema.device_root(camera)}/depth", name="depth (m)"), name="camera")  # fmt: skip
    lane_axis = whole if span is None else rrb.TimeAxis(link="Independent", view_range=rrb.TimeRange(
        start=rrb.TimeRangeBoundary.absolute(seconds=float(span[0])), end=rrb.TimeRangeBoundary.absolute(seconds=float(span[1]))))
    lanes = rrb.StateTimelineView(origin="/lanes", name="what each part is doing: arm · claw · camera · planner · loop",
                                  time_view=lane_axis)  # fmt: skip
    plots = rrb.Grid(*(
        rrb.TimeSeriesView(origin=f"/{schema.JOINT_FIELDS['positions']}/{schema.path_part(joint)}",
                           name=f"{joint_label(joint)} · {joint} [deg] · target = plan · command · measured",
                           plot_legend=rrb.PlotLegend(visible=True, corner="RightBottom"), axis_x=whole)
        for joint in joints
    ), grid_columns=2, name="joints: plan · command · measured")  # fmt: skip
    gap_devices = sorted(d for d, fields in devices.items() if "gap_mm" in fields) or [CLAW]
    claw = rrb.TimeSeriesView(origin="/devices", contents=[f"+ {schema.device_root(d)}/gap_mm/**" for d in gap_devices],
                              name="claw opening [mm] · measured · command", axis_x=whole,
                              plot_legend=rrb.PlotLegend(visible=True, corner="RightBottom"))  # fmt: skip
    drives = rrb.Vertical(
        rrb.TimeSeriesView(origin="/devices", contents=[f"+ {schema.device_root(d)}/torque/**" for d in sorted(devices)]
                           or ["+ /devices/**"], name="drive torque [N·m]", axis_x=whole),
        rrb.TimeSeriesView(origin="/devices", contents=[f"+ {schema.device_root(d)}/temp_c/**" for d in sorted(devices)]
                           or ["+ /devices/**"], name="temperature [°C]", axis_x=whole),
        name="drives",
    )  # fmt: skip
    cycle = rrb.Vertical(
        rrb.TextDocumentView(origin="/notes/cycle", name="this cycle: outcome and why"),
        rrb.TextLogView(origin="/events", name="every cycle's outcome · warnings"),
        row_shares=[2.0, 1.0], name="cycle",
    )  # fmt: skip
    right = rrb.Vertical(lanes, rrb.Tabs(cycle, plots, claw, drives, active_tab=0), row_shares=[1.35, 2.2])
    return rrb.Blueprint(
        rrb.Horizontal(rrb.Vertical(world, look, row_shares=[1.5, 1.0]), right, column_shares=[1.0, 1.15]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=schema.TIMELINE_T, play_state="paused"),
        collapse_panels=False,
    )


def blueprint() -> rrb.Blueprint:
    from robot_dashboards.dashboards._motion_state_helpers import eye

    # WHY an eye: Rerun frames the 3D view on its contents' bounds, which the grasp glyph alone can fill
    return layout(SAMPLE_JOINTS, {CLAW: ("gap_mm", "temp_c"), "can_11": ("temp_c",), "can_12": ("temp_c",)}, (CAMERA,), eye=eye(np.array([[-0.2, -0.4, 0.0], [0.6, 0.5, 0.75]])))


# ── sample: one synthetic pick and lift on the UR5e ─────────────────────────


@functools.cache
def _sample() -> tuple[tuple[float | None, dict[str, Any]], ...]:
    """A UR5e looks, plans, descends, closes, lifts and opens over 8 s: deterministic, small, on the shipped URDF."""
    rng = np.random.default_rng(20261201)
    ready = np.radians([0.0, -100.0, 100.0, -90.0, -90.0, 0.0])
    grasp = np.radians([20.0, -75.0, 110.0, -125.0, -90.0, 20.0])
    lift = np.radians([20.0, -88.0, 105.0, -107.0, -90.0, 20.0])
    keys = np.array([0.0, 2.0, 4.0, 5.0, 6.5, 8.0])  # look+plan, descend, close, lift, open, back
    poses = np.stack([ready, ready, grasp, grasp, lift, ready])
    t = np.round(np.arange(0.0, 8.01, 0.25), 3)
    plan_q = np.stack([np.interp(t, keys, poses[:, j]) for j in range(6)], axis=1)
    lag = np.stack([np.interp(t - 0.12, keys, poses[:, j]) for j in range(6)], axis=1)
    measured = lag + rng.normal(0.0, np.radians(0.15), lag.shape)
    effort = 4.0 * np.cos(measured) + rng.normal(0.0, 0.05, measured.shape)  # gravity-ish, N·m
    gap_cmd = np.where(t < 4.0, 70.0, np.where(t < 6.5, 18.0, 70.0))
    gap = np.interp(t - 0.3, t, gap_cmd)
    gap = np.where((t > 4.2) & (t < 6.8), np.maximum(gap, 26.0), gap)  # the item stops the jaws at 26 mm
    plan = JointTrajectory(t=t, joint_names=SAMPLE_JOINTS, positions=plan_q)
    camera = CameraInfo.from_intrinsics(110.0, 110.0, 63.5, 47.5, 128, 96, header=Header(frame_id="camera_optical"))
    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down
    pose_matrix[:3, 3] = (0.45, 0.15, 0.75)
    camera_pose = TransformStamped(Header(frame_id="base_link"), "camera_optical", Transform.from_matrix(pose_matrix))
    v, u = np.mgrid[0:96, 0:128]
    item = (np.abs(u - 64) < 14) & (np.abs(v - 48) < 7)
    depth_m = np.where(item, 0.72, 0.75).astype(np.float32)
    rgb = np.zeros((96, 128, 3), dtype=np.uint8)
    rgb[...] = (60, 62, 66)
    rgb[item] = (200, 210, 220)
    cloud = PointCloud(points=np.column_stack([0.45 + (u[::4, ::4].ravel() - 63.5) / 110.0 * 0.75,
                                               0.15 - (v[::4, ::4].ravel() - 47.5) / 110.0 * 0.75,
                                               0.75 - depth_m[::4, ::4].ravel()]))  # fmt: skip
    top = np.eye(4)
    top[:3, :3] = np.diag([1.0, -1.0, -1.0])
    top[:3, 3] = (0.45, 0.15, 0.03)
    chosen = GraspPose(pose=Pose.from_matrix(top), width=0.026, pre_grasp_width=0.07, score=0.9, object_id="vial",
                       header=Header(frame_id="base_link"))  # fmt: skip

    def event(lane: str, what: str) -> LogRecord:
        return LogRecord(header=Header(), path=lane, tick=0, level=20, message=what)

    changes = {0.0: ("camera look", "arm idle", "claw open", "planner idle", "loop cycle 1 · success"),
               0.75: ("camera idle", "planner plan"), 2.0: ("planner idle", "arm descend"), 4.0: ("arm close", "claw closing"),
               4.5: ("claw closed",), 5.0: ("arm lift",), 6.5: ("arm release at the lift", "claw opening"),
               7.0: ("arm return", "claw open"), 8.0: ("arm idle", "loop end")}  # fmt: skip
    out: list[tuple[float | None, dict[str, Any]]] = []
    for k, now in enumerate(t):
        inputs: dict[str, Any] = {
            "joint_state": JointState(name=SAMPLE_JOINTS, position=measured[k], effort=effort[k]),
            "command": JointState(name=SAMPLE_JOINTS, position=lag[k]),
            "claw": Metrics(header=Header(), path="claw", names=("gap_mm", "cmd_gap_mm"), values=np.array([gap[k], gap_cmd[k]])),
            "temperature": Metrics(header=Header(), path="drives", names=("can_11", "can_12", "can_17"),
                                   values=np.round(31.0 + np.array([0.0, 0.8, 1.6]) + 0.3 * now, 2)),
        }  # fmt: skip
        if float(now) in changes:
            inputs["events"] = tuple(event(*text.split(" ", 1)) for text in changes[float(now)])
        if k == 0:
            inputs.update(image=Image.from_array(rgb), depth=Image.from_array(depth_m), camera=camera,
                          camera_pose=camera_pose, cloud=cloud, chosen=chosen,
                          outcome=LogRecord(header=Header(), path="cycle 1", tick=1, level=20,
                                            message="**Cycle 1 · ✅ success** · held at the lift top, claw empty after the "
                                                    "open\n\nlook 0.75 s · plan 1.25 s · motion 6.0 s"),
                          plan=plan)  # fmt: skip
        out.append((float(now), inputs))
    return tuple(out)


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return [(t, dict(inputs)) for t, inputs in _sample()]


register(Dashboard(
    key=KEY,
    title="Pick and lift",
    category="manipulation",
    summary="Where is the arm in each pick, what did it see and plan, did each joint follow its command, and why did "
            "each cycle end the way it did?",
    consumes=(JointState, Metrics, Image, CameraInfo, TransformStamped, PointCloud, GraspPose, JointTrajectory, LogRecord),
    inputs={
        "joint_state": "the measured joints (URDF names): plotted and moves the arm",
        "linkage": "passive joints the arm needs (a closed linkage's hinges): posed, not plotted",
        "command": "the commanded joints (URDF names): command over measured per joint",
        "plan": "the planned JointTrajectory, its t on the session's clock: each joint's target",
        "claw": "the claw's opening as Metrics gap_mm / cmd_gap_mm",
        "temperature": "drive temperatures (°C) as Metrics named by device",
        "image": "the look's colour picture",
        "depth": "the depth image aligned to it (32FC1 m or 16UC1 mm)",
        "camera": "the camera's intrinsics (CameraInfo)",
        "camera_pose": "base_link -> the camera's optical frame (TransformStamped)",
        "cloud": "a point cloud in base_link",
        "chosen": "the GraspPose the pick takes",
        "events": "LogRecord(s): path = the component (its lane), message = its new state",
        "outcome": "LogRecord: a cycle's card (markdown) and its outcome line",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        "with dash.stream(\"pick_and_lift\") as live:      # paths: data_recorder's schema\n"
        "    live.log(t=t, joint_state=measured, command=commanded, events=LogRecord(path=\"arm\", message=\"lift\", ...))"
    ),
))  # fmt: skip

"""Use-case layouts: every robot_dashboards dashboard, and the other packages' views, as layouts over run folders.

A dashboard takes robot_msgs keyword inputs, not runs; an adapter here maps a selection of runs to its inputs. Three
have one today (trajectory_comparison, robot_state, sim2real_arm). Every other view is listed with what it lacks
(inventory of 2026-11-30 across the robot_* packages), so the switcher shows it, greyed, with the reason.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from robot_dashboards.layouts import CUSTOM, STANDARD, USE_CASE, Layout, joint_tracking, composed_robot  # noqa: F401
from robot_dashboards.layouts import spec as L


# ── adapters: a selection of runs -> a dashboard's ticks ───────────────────────────────────────────────────────


def _streams(entry: Any) -> dict[str, Any]:
    from robot_dashboards.dashboard import catalog

    streams = catalog.read(entry)
    starts = [float(t[0]) for t, _ in streams.topics.values() if len(t)]
    return catalog.trajectories(streams, min(starts) if starts else 0.0)


def _joint(traj: Any) -> Any:
    from robot_msgs.trajectory import JointTrajectory

    return JointTrajectory(t=traj.t, joint_names=traj.joint_names, positions=traj.positions,
                           velocities=getattr(traj, "velocities", None))  # fmt: skip


def _state(made: dict[str, Any]) -> Any | None:
    from robot_msgs.trajectory import JointTrajectory, ServoStateTrajectory

    return next((v for v in made.values() if isinstance(v, (ServoStateTrajectory, JointTrajectory))), None)


def _command(made: dict[str, Any]) -> Any | None:
    from robot_msgs.trajectory import ServoCommandTrajectory

    return next((v for v in made.values() if isinstance(v, ServoCommandTrajectory)), None)


def _ur5e_joints() -> set[str]:
    from robot_dashboards.robot_viewer.tree import parts_of
    from robot_dashboards.dashboards.trajectory_comparison import URDF

    return set(parts_of(URDF).joint_parts())


def _needs_ur5e(info: L.Inputs) -> str | None:
    joints = set(info.joints)
    if not joints:
        return "no joint topics in these runs"
    if not joints <= _ur5e_joints():
        return "draws on the shipped UR5e; these runs' joints are not the UR5e's (set the dashboard's URDF)"
    return None


def trajectory_comparison_ticks(entries: Sequence[Any]) -> list:
    """One run: target = its command, run = its measured. Two runs: target = the first's measured, run = the second's."""
    made = [_streams(e) for e in entries]
    if len(made) == 1:
        target, run = _command(made[0]), _state(made[0])
    else:
        target, run = _state(made[0]), _state(made[1])
    if target is None or run is None:
        raise ValueError("needs a commanded and a measured joint stream (one run) or two measured runs")
    return [(None, {"target": _joint(target), "run": _joint(run)})]


def robot_state_ticks(entries: Sequence[Any]) -> list:
    from robot_msgs.control import ServoState
    from robot_msgs.sensor import JointState

    traj = _state(_streams(entries[0]))
    if traj is None:
        raise ValueError("no joint stream")
    ticks = []
    for k, t in enumerate(np.asarray(traj.t)):
        q = traj.positions[k]
        qd = None if getattr(traj, "velocities", None) is None else traj.velocities[k]
        tau = None if getattr(traj, "effort", None) is None else traj.effort[k]
        ticks.append((float(t), {"joint_state": JointState(name=traj.joint_names, position=q, velocity=qd, effort=tau),
                                 "servos": ServoState(name=traj.joint_names, position=q, velocity=qd, effort=tau)}))
    return ticks


def sim2real_arm_ticks(entries: Sequence[Any]) -> list:
    """real (the run whose backend is real, the reference), sim (the other), target (real's command as a state)."""
    from robot_msgs.compare import Dataset, Recording, Run
    from robot_msgs.std import Header
    from robot_msgs.trajectory import ServoStateTrajectory

    by_backend = {str(e.manifest.get("backend")): e for e in entries}
    real = by_backend.get("real")
    sims = [e for e in entries if e is not real]
    if real is None or len(sims) != 1:
        raise ValueError("takes one real run and one sim run")
    real_made, sim_made = _streams(real), _streams(sims[0])
    command = _command(real_made)
    if command is None:
        raise ValueError("the real run has no command stream (the target)")
    target = ServoStateTrajectory(t=command.t, joint_names=command.joint_names, positions=command.positions)

    def rec(made: dict[str, Any], title: str) -> Recording:
        streams = {}
        if (s := _state(made)) is not None:
            streams["servo_state"] = s
        if (c := _command(made)) is not None:
            streams["servo_command"] = c
        return Recording(streams=streams, header=Header(meta={"backend": title}))

    dataset = Dataset(runs=(Run(name=str(real.manifest.get("name")), recordings={
        "real": rec(real_made, "real"), "sim": rec(sim_made, str(sims[0].manifest.get("backend"))),
        "target": Recording(streams={"servo_state": target}, header=Header(meta={"backend": "the command"}))}),))  # fmt: skip
    return [(None, {"dataset": dataset})]


def _needs_real_and_sim(info: L.Inputs) -> str | None:
    if "real" not in info.backends or info.runs != 2:
        return "takes two runs: one with backend real (the reference) and one sim"
    return _needs_ur5e(info)


ADAPTERS: dict[str, tuple[Callable[[Sequence[Any]], list], Callable[[L.Inputs], str | None], int, int, Any]] = {
    # key: (ticks, needs, takes_min, takes_max, Foxglove spec)
    "trajectory_comparison": (trajectory_comparison_ticks, _needs_ur5e, 1, 2, joint_tracking),
    "robot_state": (robot_state_ticks, lambda i: None if i.joints else "no joint topics in these runs", 1, 1,
                    joint_tracking),
    "sim2real_arm": (sim2real_arm_ticks, _needs_real_and_sim, 2, 2, composed_robot),
}

# what each dashboard without an adapter lacks (inventory 2026-11-30)
MISSING = {
    "trajectory_generation": "needs a waypoints topic (Waypoint / WaypointAction) and a trajectory with JointLimits",
    "pick_and_place": "needs waypoints, a GraspPose and a tool PoseTrajectory topic (assumes a UR5e)",
    "grasping": "needs colour/depth Image, a score heatmap Image, item masks + Detection2DArray and GraspPose candidates per "
    "frame (run folders carry no grasp proposals yet; bam_grasp_viewer tools/grasp_rerun.py streams them from saved frames)",
    "object_detection": "needs Image + Detection2DArray topics (camera frames live in media/*.mp4, not the MCAP)",
    "detection_3d": "needs PointCloud, Detection3DArray, CameraInfo topics",
    "rgbd_camera": "needs rgb/depth Image + CameraInfo topics (camera frames live in media/*.mp4)",
    "felt_vs_seen_plane": "needs touch-probe contacts + a depth camera's cloud of one surface (bed_compare in the hand-eye box builds them)",
    "hand_eye_calibration": "needs a hand-eye calibration's stops (marker corners found and reprojected per stop, the "
    "fitted camera, the arm's link poses), not one run's topics (the hand-eye box's calibration tool builds them)",
    "homing_repeatability": "needs the robot's homing history, not one run (robot_diagnostics stock.homing's log; examples/homing/bam_fb_homing.py)",
    "sim2real_pendulum": "needs a Dataset adapter: servo_state + link_angle + imu streams per backend",
    "sim2real_five_bar": "needs a Dataset adapter: servo_state + tool streams per backend",
    "sim2real_diff_drive": "needs a Dataset adapter: wheels + imu + pose streams per backend",
}

# the other packages' views (inventory 2026-11-30): (key, label, where, what is missing)
OTHER_VIEWS = (
    ("trajectory_coverage", "Trajectory coverage", "traj_compare.coverage",
     "needs adapter: the coverage page takes JointTrajectory lists; a run/1 → trajectories loader and a served page"),
    ("comparison_report", "A/B comparison report", "traj_compare.report",
     "needs adapter: builds from a traj_compare Comparison of Situations"),
    ("grasp_coverage", "Grasp coverage", "traj_compare.grasp_coverage", "needs adapter: needs a GraspPose topic + outcomes"),
    ("robot_tree", "Robot tree (per level)", "robot_model_viz.runs.node_of + its levels blueprint",
     "needs adapter in the app; in the Rerun catalog it is the per-run layout \"Robot tree (per level)\" "
     "(robot-dashboard catalog)"),
    ("deployments_workbench", "Deployments workbench", "sim2real.deployments_page",
     "needs adapter: reads campaign scorecards, not run folders"),
    ("calibration_result", "Calibration result", "sim2real.result", "needs adapter: shows a CalibrationResult (an output of calibrate())"),
    ("recorder_blueprint", "Cell blueprint (recorder)", "data_recorder.blueprint",
     "needs adapter: lays out the recorder's own .rrd entities; superseded by the composed viewer for run folders"),
    ("handeye_view", "Hand-eye check", "data_recorder.handeye_view", "needs adapter: capture/evidence JSON + mp4 of the bam_fb_v2 cell"),
    ("activity_dashboard", "Fleet activity day", "robot_activity.views.html", "not run data: robot_activity's Store and Queue"),
    ("reach_viewer", "Reach / rest-pose explorer", "robot_reach.viewer", "not run data: a design-time ReachResult (Viser)"),
)  # fmt: skip


def _dashboard_layouts() -> list[Layout]:
    import robot_dashboards as dash

    out = []
    for board in dash.all_dashboards():
        if board.key in ADAPTERS:
            _, needs, lo, hi, spec = ADAPTERS[board.key]
            out.append(Layout(board.key, board.title, USE_CASE, board.summary, spec=spec, draw=f"dashboard:{board.key}",
                              takes_min=lo, takes_max=hi, needs=needs))  # fmt: skip
        else:
            reason = MISSING.get(board.key, "needs adapter: no mapping from run topics to its inputs yet")
            out.append(Layout(board.key, board.title, USE_CASE, board.summary, draw=f"dashboard:{board.key}",
                              adapter=reason if reason.startswith("needs adapter") else f"needs adapter: {reason}"))  # fmt: skip
    for key, label, where, reason in OTHER_VIEWS:
        out.append(Layout(key, label, USE_CASE, f"{label} ({where})", draw="none", adapter=reason))
    # traj_compare's dataset views, fed from run folders (robot_dashboards.traj_compare_views): HTML pages, drawn in the app
    from robot_dashboards.traj_compare_views import _needs_pairs

    out.append(Layout("dataset_report", "Dataset report (traj_compare)", USE_CASE,
                      "traj_compare's dataset report over the selected runs: targets, the league, every run's page.",
                      draw="html:dataset_report", takes_max=None, needs=_needs_pairs))  # fmt: skip
    out.append(Layout("runs_workbench", "Runs workbench (traj_compare)", USE_CASE,
                      "traj_compare's runs workbench (dataset · target · playback) over the selected runs.",
                      draw="html:runs_workbench", takes_max=None, needs=_needs_pairs))  # fmt: skip
    return out


USE_CASE_LAYOUTS: tuple[Layout, ...] = tuple(_dashboard_layouts())


def save(out: Path, layout: Layout, entries: Sequence[Any]) -> list[str]:
    """Draw a use-case layout over these runs with the dashboard's own Rerun renderer (layout inside)."""
    import robot_dashboards as dash

    key = layout.draw.split(":", 1)[1]
    ticks_of = ADAPTERS[key][0]
    out.parent.mkdir(parents=True, exist_ok=True)
    dash.save(out, key, ticks_of(entries))
    return []

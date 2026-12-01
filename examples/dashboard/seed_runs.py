"""Seed realistic run/1 folders for the Robot Dashboard, through data_recorder's own `record()` (never hand-written files).

    ROBOT_RUNS_ROOT=/tmp/runs /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/examples/dashboard/seed_runs.py
    ... seed_runs.py --root /tmp/runs            # the same, root given explicitly

What it writes (every message logged tick by tick, as a live driver would):

- E001, the CAN 11 pendulum's +2° step, one run per backend: real (archived rack evidence) plus the MuJoCo twin, remote,
  frictionless, analytical and kinematic replays: hardware_interface_agent's real traces, read by its own exporter.
- The UR5e on trajectory_tracking_agent's workspace dev task 029 (the real 3.2 s multi-waypoint trajectory shipped in
  robot_dashboards/assets): commanded = the plan, a "real" and a "mujoco" run with their own lag, noise and effort,
  the UR5e URDF and meshes attached, so the robot viewer draws the arm.
- A fault dump, a calibration run (kept) and a run left open (ended_utc null), so Home has faults and a crash to show.

WHY refuse /archive/datasets/runs: that is the real root; test runs never go there (task brief, 2026-11-30).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from data_recorder.runs import DEFAULT_ROOT, record
from robot_msgs.control import ServoCommand, ServoState
from robot_msgs.sensor import JointState

from robot_dashboards.assets import UR5E_TRAJECTORY, UR5E_URDF

# WHY off: test runs must not stream into the always-on live viewer (data_recorder.live, ROBOT_RUNS_LIVE)
os.environ.setdefault("ROBOT_RUNS_LIVE", "off")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robot_viewer"))

E001_BACKENDS = ("real", "mujoco_twin", "remote", "mujoco_frictionless", "analytical", "kinematic")


def _log_servo(run, t: np.ndarray, names: tuple[str, ...], q: np.ndarray, qd: np.ndarray | None,
               tau: np.ndarray | None, cmd_t: np.ndarray | None = None, cmd_q: np.ndarray | None = None,
               cmd_qd: np.ndarray | None = None, fault_at: float | None = None) -> None:  # fmt: skip
    for k, tk in enumerate(t):
        fault = None
        if fault_at is not None:
            fault = np.full(len(names), 33 if tk >= fault_at else 0)
        run.log("/servo/state", ServoState(name=names, position=q[k], velocity=None if qd is None else qd[k],
                                           effort=None if tau is None else tau[k], fault=fault, seq=k), t=float(tk))
    if cmd_t is not None:
        for k, tk in enumerate(cmd_t):
            run.log("/servo/command", ServoCommand(name=names, position=cmd_q[k],
                                                   velocity=None if cmd_qd is None else cmd_qd[k]), t=float(tk))


def seed_e001(root: Path) -> list[str]:
    from e001 import e001_run

    data, _ = e001_run()
    made = []
    for backend in E001_BACKENDS:
        rec = data.recordings[backend]
        title = str(rec.header.meta.get("backend", ""))
        kind = "evidence" if backend == "real" else "sim"
        with record("E001 pendulum +2° step", kind=kind, deployment="pendulum_can11", robot="bam_pendulum_1",
                    backend=backend, root=root, tags={"target": "step_+2deg", "suite": "E001", "backend_title": title}) as run:  # fmt: skip
            run.attach(Path.home() / "hardware_interface_agent" / "assets" / "pendulum_can11.urdf")
            state = rec.streams.get("servo_state")
            if state is not None:
                cmd = rec.streams["servo_command"]
                _log_servo(run, state.t, state.joint_names, state.positions, state.velocities, state.effort,
                           cmd.t, cmd.positions, cmd.velocities)  # fmt: skip
            else:  # the real rack trace is joint angle only
                traj = rec.streams["joint_angle"]
                for k, tk in enumerate(traj.t):
                    run.log("/joints/state", JointState(name=traj.joint_names, position=traj.positions[k]), t=float(tk))
        made.append(run.run_id)
    return made


def _ur5e_run(root: Path, name: str, backend: str, lag_s: float, noise_deg: float, seed: int, *, kind: str = "dev",
              fault_at: float | None = None, keep: bool = False, tags: dict | None = None, close: bool = True):  # fmt: skip
    data = np.load(UR5E_TRAJECTORY)
    t, q, qd, qdd = data["t"], data["q"], data["qd"], data["qdd"]
    names = tuple(str(n) for n in data["names"])
    rng = np.random.default_rng(seed)
    measured_t = t + lag_s
    q_meas = np.stack([np.interp(t - lag_s, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    q_meas += np.deg2rad(noise_deg) * rng.standard_normal(q_meas.shape)
    qd_meas = np.gradient(q_meas, t, axis=0)
    inertia = np.array([3.0, 3.0, 1.6, 0.3, 0.3, 0.2])
    gravity = np.array([0.0, 28.0, 9.0, 1.2, 0.0, 0.0])
    tau = inertia * qdd + gravity * np.cos(q_meas) + 0.4 * rng.standard_normal(q.shape)
    run = record(name, kind=kind, deployment="ur5e_workspace", robot="ur5e_sim_1" if backend != "real" else "ur5e_cell_1",
                 backend=backend, root=root, keep=keep, tags={"target": "workspace-dev-029", **(tags or {})})  # fmt: skip
    run.attach(UR5E_URDF)
    for mesh in sorted((UR5E_URDF.parent / "meshes").glob("*.stl")):
        run.attach(mesh, f"meshes/{mesh.name}")
    _log_servo(run, t - t[0], names, q_meas, qd_meas, tau, t - t[0], q, qd,
               fault_at=fault_at)  # fmt: skip
    del measured_t
    if close:
        run.close()
    return run


def seed_ur5e(root: Path) -> list[str]:
    runs = [
        _ur5e_run(root, "workspace dev 029", "real", 0.018, 0.05, 1),
        _ur5e_run(root, "workspace dev 029", "mujoco", 0.006, 0.01, 2, kind="sim"),
        _ur5e_run(root, "workspace dev 029 fast", "real", 0.025, 0.08, 3, kind="fault", fault_at=2.1,
                  tags={"fault": "33 (overcurrent) on wrist_1_joint"}),  # fmt: skip
        _ur5e_run(root, "hand-eye capture", "real", 0.0, 0.02, 4, kind="calibration", keep=True,
                  tags={"twin": "ur5e_twin_v3"}),  # fmt: skip
    ]
    # left open: shows as recording, then crashed after 10 min. WHY flush every log: the seeder writes 3 s of samples in
    # well under data_recorder's 1 s flush period; a live run that long would be on disk all but its last second
    import data_recorder.runs as recorder_runs

    flush, recorder_runs.FLUSH_EVERY_S = recorder_runs.FLUSH_EVERY_S, 0.0
    try:
        runs.append(_ur5e_run(root, "jerk ladder r7", "real", 0.03, 0.12, 5, close=False))
    finally:
        recorder_runs.FLUSH_EVERY_S = flush
    return [r.run_id for r in runs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=None, help="default: $ROBOT_RUNS_ROOT")
    args = parser.parse_args(argv)
    root = args.root or (Path(os.environ["ROBOT_RUNS_ROOT"]) if os.environ.get("ROBOT_RUNS_ROOT") else None)
    if root is None or root.resolve() == Path(DEFAULT_ROOT).resolve():
        parser.error(f"give --root or ROBOT_RUNS_ROOT, and never {DEFAULT_ROOT} (the real runs root)")
    root.mkdir(parents=True, exist_ok=True)
    made = seed_e001(root)
    time.sleep(1.1)  # WHY: run ids carry the second; distinct start times keep the newest-first order meaningful
    made += seed_ur5e(root)
    print(f"seeded {len(made)} runs under {root}")
    for run_id in made:
        print(" ", run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())

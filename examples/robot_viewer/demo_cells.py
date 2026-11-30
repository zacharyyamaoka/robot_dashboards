"""The robot viewer on two multi-part descriptions from bam_robot_descriptions, with SYNTHETIC backends.

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/examples/robot_viewer/demo_cells.py fb_cell
    ... demo_cells.py grip_ur5e [--save out.rrd] [--sources real,mujoco]

- ``fb_cell``: the BAM FB rack with two bam_fb_arm_cad arms (each composed with ``prefix``), their JMC / wrist drives
  (Actuators), a conveyor belt and an overhead camera (a Sensor) composed in by ``combine`` / ``add_interface``;
- ``grip_ur5e``: Grip's UR5e with three two-finger grippers (bam_robot_descriptions benchmark/grip.py), as built.

The descriptions are real; the data is NOT: the command is a smooth made-up motion (grip_ur5e: the real bam_ruckig UR5e
trajectory in robot_dashboards' assets), and the three "backends" are that command lagged, sagged and noised by
different amounts, standing in for real / MuJoCo / analytical until the cells have recorded runs. The five-bar's passive
joints (l2, c2) are not solved, so its 3D linkage does not close. The camera's frames are a top-down drawing of the
links' forward kinematics per backend. Nothing opens a device.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageDraw

DESCRIPTIONS = Path("/home/bam/bam_ws/src/core/bam_robot_descriptions/src")
RATE_HZ, SECONDS = 50.0, 6.0
T = np.round(np.arange(0.0, SECONDS + 1e-9, 1.0 / RATE_HZ), 6)
# (lag s, sag scale, noise rad, title) per synthetic backend
BACKENDS = {
    "real": (0.09, 1.0, 0.0012, "SYNTHETIC stand-in for the real cell: command lagged 90 ms, gravity sag, encoder noise"),
    "mujoco": (0.06, 0.6, 0.0, "SYNTHETIC stand-in for MuJoCo: lagged 60 ms, 60 % of the sag"),
    "analytical": (0.03, 0.3, 0.0, "SYNTHETIC stand-in for an analytical model: lagged 30 ms, 30 % of the sag"),
}


def _import_descriptions(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


# ── the descriptions ───────────────────────────────────────────────────────────────────────────────────────────────


def fb_cell():
    """Two BAM FB arms on the rack + their drives + a conveyor + an overhead camera: composed, never hand-laid-out."""
    from bam_robot_descriptions import builders
    from bam_robot_descriptions.pick_place_cells import fivebar_jmc_actuator
    from bam_robot_descriptions.urdf import (Actuator, Box, FixedJoint, Link, PrismaticJoint, RobotDescription, Sensor,
                                             Visual)  # fmt: skip

    arms = ("front_right", "front_left")
    cell = builders.build_bam_fb_rack(arms=arms)
    drives = []
    for arm in arms:
        drives += [fivebar_jmc_actuator(f"{arm}_shoulder_drive", f"{arm}_shoulder_joint"),
                   fivebar_jmc_actuator(f"{arm}_l1_drive", f"{arm}_l1_joint"),
                   fivebar_jmc_actuator(f"{arm}_crank_drive", f"{arm}_c1_joint")]
        drives += [Actuator(f"{arm}_wrist_{k}_drive", joint=f"{arm}_wrist_{k}_joint", torque_limit_nm=2.5)
                   for k in (1, 2, 3)]
    belt = RobotDescription("conveyor", elements=(
        Link("conveyor_frame", visuals=(Visual(Box(size=(0.35, 2.0, 0.04)), xyz=(0.0, 0.0, 0.0)),)),
        FixedJoint("world_to_conveyor", "world", "conveyor_frame", xyz=(0.0, 0.0, 0.17)),
        Link("conveyor_belt_marker", visuals=(Visual(Box(size=(0.3, 0.05, 0.02)), xyz=(0.0, 0.0, 0.03)),)),
        PrismaticJoint("conveyor_belt_joint", "conveyor_frame", "conveyor_belt_marker", axis=(0.0, 1.0, 0.0),
                       lower=-1.0, upper=1.0, effort=200.0, velocity=1.0),
    ), interfaces=(Actuator("conveyor_drive", joint="conveyor_belt_joint", driver="vfd"),))  # fmt: skip
    camera = Sensor("overhead_camera", frame="rack_base_link", kind="camera", driver="realsense-d435", rate_hz=10.0,
                    xyz=(0.0, 0.0, 1.6), rpy=(math.pi, 0.0, 0.0), fovy_deg=58.0)  # fmt: skip
    return cell.combine(belt, name="fb_cell").add_interface(*drives, camera)


def grip_ur5e():
    from bam_robot_descriptions.benchmark import grip

    return grip.GripThreeGripperArm().build()


# ── the synthetic runs ─────────────────────────────────────────────────────────────────────────────────────────────


def _commands_fb(joints: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for i, joint in enumerate(joints):
        if joint == "conveyor_belt_joint":  # 0.2 m/s from 1 s, stops at 4 s: travel in metres
            speed = np.where((T > 1.0) & (T < 4.0), 0.2, 0.0)
            out[joint] = np.cumsum(speed) / RATE_HZ - 0.3
            continue
        amp = math.radians(20 if "wrist" in joint else 25)
        phase = 0.7 * i
        ramp = np.clip(T / 1.0, 0, 1)
        out[joint] = amp * np.sin(2 * math.pi * 0.25 * T + phase) * ramp
    return out


def _commands_grip(joints: list[str]) -> dict[str, np.ndarray]:
    from robot_dashboards.assets import UR5E_TRAJECTORY

    data = np.load(UR5E_TRAJECTORY)
    names = [str(n) for n in data["names"]]
    local = np.clip(T * (data["t"][-1] / SECONDS), data["t"][0], data["t"][-1])
    out = {}
    for joint in joints:
        if joint in names:
            out[joint] = np.interp(local, data["t"], data["q"][:, names.index(joint)])
        else:  # a finger: closes at 2 s, opens at 4.5 s (gripper k a little later than k-1)
            k = int(joint.split("_")[1])
            sign = 1.0 if joint.endswith("a_joint") else -1.0
            closed = ((T > 2.0 + 0.4 * k) & (T < 4.5 + 0.4 * k)).astype(float)
            out[joint] = sign * 0.5 * np.convolve(closed, np.ones(10) / 10, mode="same")
    return out


def run_for(description, commands: dict[str, np.ndarray], camera: str | None = None, urdf: Path | None = None):
    from robot_msgs.trajectory import ImageTrajectory, ServoCommandTrajectory, ServoStateTrajectory

    from robot_dashboards import robot_viewer as rv

    joints = list(commands)
    cmd_q = np.stack([commands[j] for j in joints], axis=1)
    cmd_qd = np.gradient(cmd_q, T, axis=0)
    rng = np.random.default_rng(29)
    recordings, titles = {}, {}
    for source, (lag, sag, noise, title) in BACKENDS.items():
        q = np.stack([np.interp(T - lag, T, cmd_q[:, i]) for i in range(len(joints))], axis=1)
        gravity = np.array([0.0 if ("belt" in j or "finger" in j) else (0.03 if ("l1" in j or "lift" in j) else 0.01)
                            for j in joints])  # fmt: skip
        q = q - sag * gravity * np.cos(q) + rng.normal(0.0, noise, q.shape) if noise else q - sag * gravity * np.cos(q)
        qd = np.gradient(q, T, axis=0)
        effort = 8.0 * gravity[None, :] * 30 * np.cos(q) + 2.0 * (cmd_q - q) * 10 + rng.normal(0, 0.05, q.shape)
        streams = {"servo_state": ServoStateTrajectory(t=T, joint_names=tuple(joints), positions=q, velocities=qd,
                                                       effort=effort)}  # fmt: skip
        if camera and urdf is not None:
            frames = _overhead_frames(urdf, joints, q[::5])
            streams[camera] = ImageTrajectory(t=T[::5], encoding="rgb8", frames=frames)
        streams["servo_command"] = ServoCommandTrajectory(t=T, joint_names=tuple(joints), positions=cmd_q,
                                                          velocities=cmd_qd)  # fmt: skip
        recordings[source], titles[source] = streams, title
    return rv.run_of(recordings, name="synthetic", titles=titles,
                     title=f"{description.name}: SYNTHETIC backends (lag / sag / noise on one command)")  # fmt: skip


def _overhead_frames(urdf: Path, joints: list[str], q: np.ndarray) -> np.ndarray:
    """A top-down drawing of every link origin (what an overhead camera would see of the arms), 320x240."""
    from robot_dashboards.dashboards._motion_state_helpers import forward_kinematics

    poses = forward_kinematics(urdf, tuple(joints), q)
    every = np.concatenate([pose[:, :3, 3] for pose in poses.values()])
    centre, half = every[:, :2].mean(axis=0), max(float(np.abs(every[:, :2] - every[:, :2].mean(axis=0)).max()), 0.1)
    scale = 110.0 / half  # px per metre: the whole cell fills the frame
    frames = []
    for k in range(len(q)):
        img = PILImage.new("RGB", (320, 240), (34, 37, 44))
        draw = ImageDraw.Draw(img)
        for x in range(0, 320, 32):
            draw.line([(x, 0), (x, 240)], fill=(55, 60, 70))
        points = {name: pose[k, :3, 3] for name, pose in poses.items()}
        for name, p in points.items():
            u, v = 160 + scale * (p[1] - centre[1]), 120 + scale * (p[0] - centre[0])
            colour = (255, 200, 90) if "belt" in name else (215, 220, 230)
            r = 6 if "belt" in name else 3
            draw.ellipse([u - r, v - r, u + r, v + r], fill=colour)
        frames.append(np.asarray(img))
    return np.stack(frames)


def build(which: str, root: Path = DESCRIPTIONS):
    _import_descriptions(root)
    description = fb_cell() if which == "fb_cell" else grip_ur5e()
    driven = sorted({a.joint for a in description.actuators.values()},
                    key=list(description.joints).index)  # fmt: skip
    urdf = Path(tempfile.mkdtemp(prefix="robot_viewer_")) / f"{description.name}.urdf"
    urdf.write_text(description.to_urdf_string(), encoding="utf-8")
    commands = _commands_fb(driven) if which == "fb_cell" else _commands_grip(driven)
    camera = "overhead_camera" if which == "fb_cell" else None
    return description, run_for(description, commands, camera, urdf), urdf


def main(argv: list[str]) -> int:
    from robot_dashboards import robot_viewer as rv

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cell", choices=("fb_cell", "grip_ur5e"))
    parser.add_argument("--descriptions", type=Path, default=DESCRIPTIONS)
    parser.add_argument("--sources")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--tab", type=int, default=0)
    args = parser.parse_args(argv)
    description, run, urdf = build(args.cell, args.descriptions)
    options = dict(sources=tuple(args.sources.split(",")) if args.sources else None, urdf=urdf, active_tab=args.tab)
    if args.save:
        print(rv.save(args.save, description, run, **options))
        return 0
    rv.show(description, run, **options)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

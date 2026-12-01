"""BAM's five-bar repick: every grasp candidate and IK solution of a saved look, into the ``grasp_candidates`` dashboard.

Two halves, two interpreters (the layer rule: robot_dashboards never imports the arm's dev package):

- ``bam_repick_extract.py`` runs in the PLANNER's venv (bam_rack_twin): it replays the run's ``--plan-only`` argv up to the static
  preflight, records every candidate the planner judged and ``full_arm_pan.solve_all``'s every IK solution of each, and writes
  ``candidates.json`` + ``candidates.npz`` (schema ``bam-repick-candidates/1``);
- ``ticks(folder)`` here reads that pair into robot_msgs messages, one tick per solution, for ``dash.save("...", "grasp_candidates")``.

``python -m robot_dashboards.repick_candidates`` does both (``__main__``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import CollisionElement, CollisionScene, GraspPose
from robot_msgs.sensor import JointState, PointCloud
from robot_msgs.shape import Mesh, Plane, SolidPrimitive
from robot_msgs.std import DiagnosticRecord, Header

SCHEMA = "bam-repick-candidates/1"
JOINTS = ("J1", "J2", "C1", "W1", "W2", "W3", "claw")
JAW_THICKNESS_M = 0.001  # the thin gripper: each jaw outline extruded this thick along the hinge axis
ELBOW_WORDS = {-1: "working branch", 1: "other RR branch"}
_LEVEL = {True: "ok", False: "error", None: "unknown"}


def _pose(matrix) -> Pose:
    return Pose.from_matrix(np.asarray(matrix, float))


def _ribbon(points_yz, x: float) -> Mesh:
    """A jaw outline (hard_stop_3's (y, z), an open polyline) as a thin strip ``JAW_THICKNESS_M`` across x."""
    pts = np.asarray(points_yz, float)
    half = 0.5 * JAW_THICKNESS_M
    verts = np.vstack([[(x - half, y, z), (x + half, y, z)] for y, z in pts])
    tris = []
    for k in range(1, len(pts)):
        a = 2 * (k - 1)
        tris += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    return Mesh(vertices=verts, triangles=np.asarray(tris, np.int64))


def jaws_at(claw: dict, theta: float) -> tuple[Mesh, Mesh]:
    """(fixed jaw, moving jaw) in hard_stop_3's frame with the claw at ``theta`` (rad): the moving outline turned +theta about the hinge
    axis (x through hinge_yz) - full_arm_pan.tcp_in_hs3's rule."""
    hinge = np.asarray(claw["hinge_yz_m"], float)
    c, s = math.cos(theta), math.sin(theta)
    moving = np.asarray(claw["moving_yz_m"], float) - hinge
    moving = moving @ np.array(((c, s), (-s, c))) + hinge  # (y, z) turned by +theta
    return _ribbon(claw["fixed_yz_m"], claw["pad_x_m"]), _ribbon(moving, claw["pad_x_m"])


def solution_path(row: dict) -> str:
    opening = (row.get("opening") or {}).get("gap_mm")
    return (f"{'' if opening is None else f'{opening:.1f} mm · '}yaw {row['psi_deg']:+.1f}° ({row['side']}) · "
            f"family {row['family']:+d} · {ELBOW_WORDS.get(row['elbow'], row['elbow'])}")


def solution_read(row: dict) -> str:
    """One line: why it fails (every failed check), or that it passes."""
    failed = [f"{name}: {row['checks'][name]['why']}" for name in row["failed"] if row["checks"][name].get("why")]
    joints = row.get("joints_deg")
    wrist = "" if not joints else f" [W1 {joints['W1']:.1f}°, W2 {joints['W2']:.1f}°, W3 {joints['W3']:.1f}°]"
    if row.get("chosen"):
        return "CHOSEN: the plan the planner took" + wrist
    if not failed:
        unplanned = row["checks"].get("plan", {}).get("ok") is None
        return ("passes every check it was given" + (" (never planned: " + row["checks"]["plan"]["why"] + ")" if unplanned else "")) + wrist
    return "; ".join(failed) + wrist


def verdict_of(row: dict, header: Header) -> DiagnosticRecord:
    level = "ok" if not row["failed"] else "error"
    code = "Chosen" if row.get("chosen") else ("Passes" if level == "ok" else "".join(p.title() for p in row["failed"][0].split("_")))
    return DiagnosticRecord(header=header, path=solution_path(row), level=level, code=code, message=solution_read(row), mode="operational")


def ticks(folder: Path, *, look_name: str | None = None) -> list[tuple[float | None, dict[str, Any]]]:
    """One look's solutions as the dashboard's ticks: a static header (every verdict, the joint limits), then one tick per solution."""
    folder = Path(folder)
    data = json.loads((folder / "candidates.json").read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{folder}: not a {SCHEMA} folder (schema {data.get('schema')!r})")
    arrays = np.load(folder / "candidates.npz")
    header = Header(frame_id="base_link")
    rows = data["solutions"]
    claw = data["claw"]
    meshes = [Mesh(vertices=np.asarray(arrays[f"mesh{m['index']}_v"], float), triangles=np.asarray(arrays[f"mesh{m['index']}_f"], np.int64))
              for m in data["meshes"]]
    names = [m["body"] for m in data["meshes"]]
    limits_deg = data["limits_deg"]
    limits = JointState(name=("W1", "W2", "W3", "J1"),
                        position=np.radians([limits_deg["W1"], limits_deg["W2"], limits_deg["W3"], -30.0]), header=header)
    cloud = PointCloud(points=np.asarray(arrays["cloud_xyz"], float), channels={"rgb": np.asarray(arrays["cloud_rgb"], np.uint8)},
                       header=header)
    elements = [CollisionElement(id="belt", source="scene", label="belt (measured plane)", why=data["belt"].get("source", ""),
                                 planes=(Plane.from_point_normal(data["belt"]["point_base"], data["belt"]["normal_base"]),),
                                 plane_poses=(Pose.identity(),))]
    for k, n in enumerate(data["look"].get("neighbours_base") or ()):
        major = np.asarray(n["major"], float)
        yaw = math.atan2(major[1], major[0])
        size = (2 * n["half_length_m"], 2 * n["half_width_m"], max(n["top_m"], 0.005))
        centre = np.asarray(n["centre"], float)
        elements.append(CollisionElement(id=f"neighbour_{k}", source="object", label=f"neighbour: {n['item']}", motion="moving",
                                         pose=Pose.from_xyz_rpy(*centre, 0.0, 0.0, yaw), margin=0.008,
                                         primitives=(SolidPrimitive.box(*size),), primitive_poses=(Pose.identity(),)))
    scene = CollisionScene(name=look_name or Path(data["run"]).name, header=header, elements=tuple(elements),
                           why=f"the look on {data.get('background')}")
    verdicts = tuple(verdict_of(row, header) for row in rows)
    out: list[tuple[float | None, dict[str, Any]]] = [(None, {"candidates": verdicts, "limits": limits})]
    item = data["look"]
    for k, row in enumerate(rows):
        inputs: dict[str, Any] = {"verdict": verdicts[k]}
        inputs["checks"] = tuple(DiagnosticRecord(header=header, path=f"{verdicts[k].path}.{name}", level=_LEVEL[check.get("ok")],
                                                  code="Failed" if check.get("ok") is False else "", message=check.get("why") or "",
                                                  mode="operational")
                                 for name, check in row["checks"].items())
        if k == 0:
            inputs.update(cloud=cloud, scene=scene)
        if row.get("gripper_hs3_base") is not None:
            hs3 = np.asarray(row["gripper_hs3_base"], float)
            theta = math.radians(row["theta_deg"])
            fixed, moving = jaws_at(claw, theta)
            inputs["jaws"] = CollisionElement(id="claw", source="self", label="crab claw (fixed jaw slate)", pose=_pose(hs3),
                                              meshes=(fixed, moving), mesh_poses=(Pose.identity(), Pose.identity()))
            # the target as a GraspPose: x the jaws' closing line (hard_stop_3's z at the open claw), z the approach (its bisector, down)
            tool = np.eye(4)
            half = 0.5 * theta
            bisector = hs3[:3, :3] @ np.array((0.0, math.cos(half), math.sin(half)))
            closing = hs3[:3, :3] @ np.array((0.0, -math.sin(half), math.cos(half)))
            tool[:3, 0], tool[:3, 2] = closing, bisector
            tool[:3, 1] = np.cross(bisector, closing)
            tool[:3, 3] = row["target_tcp_base"]
            gap = (row.get("opening") or {}).get("gap_mm")
            width = float(item.get("extent_minor_mm") or 0.0) * 1e-3
            inputs["grasp"] = GraspPose(pose=_pose(tool), width=width, pre_grasp_width=max(width, 1e-3 * gap) if gap else None,
                                        object_id=str((item.get("item") or {}).get("item", "item")), header=header)
        if row.get("links_key") and row["links_key"] in arrays:
            links = np.asarray(arrays[row["links_key"]], float)
            inputs["arm"] = CollisionScene(name="arm", header=header, elements=tuple(
                CollisionElement(id=names[j], source="self", link=names[j], pose=_pose(links[j]), meshes=(meshes[j],),
                                 mesh_poses=(Pose.identity(),))
                for j in range(len(names))))  # fmt: skip
            inputs["joints"] = JointState(name=JOINTS, position=np.radians([row["joints_deg"][j] for j in JOINTS]), header=header)
        out.append((float(k), inputs))
    return out


def looks_ticks(folders: list[Path]) -> list[tuple[float | None, dict[str, Any]]]:
    """Several looks one after another on the ``candidate`` timeline (``look`` steps at each one's first solution)."""
    out: list[tuple[float | None, dict[str, Any]]] = []
    statics: list[DiagnosticRecord] = []
    limits = None
    offset = 0.0
    for folder in folders:
        part = ticks(folder)
        for t, inputs in part:
            if t is None:
                statics.extend(inputs["candidates"])
                limits = inputs["limits"]
            else:
                out.append((offset + t, inputs))
        offset = (out[-1][0] + 1.0) if out else 0.0
    return [(None, {"candidates": tuple(statics), "limits": limits}), *out]

"""Grasp candidates: for one look, which grasp poses (and which IK solutions of each) did the planner try, which pass every check,
and why does each one fail?

WHY (Zach, 2026-12-01): "make a small viewer to inspect such grasps. It should have like the pointcloud for the grasp, that target grasp as
thin gripper, then the arm and scene in there, and now I want to see like all of the solutions and be able to click through them" - and
then "make sure we show all the IK solutions. and then just mark them afterwards if they were like self collision, joint limits, etc."
So one tick is ONE IK solution of one candidate grasp: the arm at that solution (or no arm, where the solution does not exist), the target
grasp as the real claw's two thin jaws, every check it passes or fails, and the planner's own verdict. The ``candidate`` sequence steps
through every solution of every look; ``look`` steps between looks; scrub either.

Inputs, per tick (every one optional, so a look's scenery is given once, on its first solution):

- ``cloud`` (sensor.PointCloud, base frame): the depth around the item and its neighbours; ``scene`` (manipulation.CollisionScene): the
  belt, the work area, the neighbours the claw must keep off;
- ``grasp`` (manipulation.GraspPose): the target - tool frame at the grasp centre (x the jaws' closing line, z the approach),
  ``pre_grasp_width`` the planned opening, ``width`` the item across the jaws;
- ``jaws`` (manipulation.CollisionElement): the claw's two jaws as thin meshes at the target - ``meshes[0]`` the FIXED jaw (drawn slate),
  ``meshes[1]`` the moving one (drawn in the verdict's colour);
- ``arm`` (manipulation.CollisionScene): one element per link, its mesh at the solution's pose; ``None`` / absent: no arm (out of reach);
- ``joints`` (sensor.JointState): the solution's joints (rad), plotted in degrees against ``limits`` (sensor.JointState: the limit per
  joint, rad, given once);
- ``verdict`` (std.DiagnosticRecord): this solution - level ``ok`` (every check passed) or ``error``; code ``Chosen`` for the plan the
  planner took; message the one-line read; ``checks`` (tuple of std.DiagnosticRecord): every check, ``path`` ``...<check>``, level ok /
  error / unknown (not judged), message why;
- ``candidates`` (tuple of std.DiagnosticRecord): every solution's verdict, the overview table (give it once, static).

Colour: green = passes every check, red = fails one, gold = the chosen plan; the fixed jaw is always slate so the jaw sides read.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import robot_msg_viz as viz
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import CollisionElement, CollisionScene, GraspPose
from robot_msgs.sensor import JointState, PointCloud
from robot_msgs.shape import Mesh, Plane, SolidPrimitive
from robot_msgs.std import DiagnosticRecord, Header

from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import drawing, inner, state

KEY = "grasp_candidates"
CANDIDATE, LOOK = "candidate", "look"
GREEN, RED, GOLD, SLATE, GREY = (40, 170, 90), (215, 60, 50), (255, 190, 0), (70, 80, 100), (150, 150, 150)
JOINT_PLOTS = ("W1", "W2", "W3", "J1")
ARM_ALPHA = 150  # WHY see-through: the arm is 10x the claw; opaque, it hid the jaws and the item it reaches for


def verdict_colour(verdict: DiagnosticRecord | None) -> tuple[int, int, int]:
    if verdict is None:
        return GREY
    if verdict.code == "Chosen":
        return GOLD
    return GREEN if verdict.level == "ok" else RED


def _mark(level: str) -> str:
    return {"ok": "✓", "error": "✗"}.get(level, "–")


def card(verdict: DiagnosticRecord | None, checks: tuple[DiagnosticRecord, ...], joints: JointState | None, index: int) -> str:
    """This solution in words: the verdict, every check, the joints in degrees."""
    lines = [f"### Candidate {index}" + (f" · {verdict.path}" if verdict is not None else "")]
    if verdict is not None:
        head = {"Chosen": "**CHOSEN** - the plan the planner took", "": ""}.get(verdict.code, "")
        lines += ["", head or ("**passes every check**" if verdict.level == "ok" else f"**refused** ({verdict.code})"), "", verdict.message]
    if checks:
        lines += ["", "| check | | why |", "|---|---|---|"]
        for check in checks:
            lines.append(f"| {check.path.rsplit('.', 1)[-1]} | {_mark(check.level)} | {check.message or ''} |")
    if joints is not None:
        lines += ["", "| joint | deg |", "|---|---|"]
        lines += [f"| {name} | {math.degrees(float(q)):.1f} |" for name, q in zip(joints.name, joints.position, strict=False)]
    else:
        lines += ["", "_No arm: this IK solution does not exist (see reach / assembly)._"]
    return "\n".join(lines)


def overview(candidates: tuple[DiagnosticRecord, ...]) -> str:
    """Every solution, one row each: its index on the ``candidate`` timeline, the verdict, the read."""
    passed = sum(1 for c in candidates if c.level == "ok")
    lines = [f"### {len(candidates)} solutions · {passed} pass every check", "",
             "Scrub the **candidate** timeline (or press ← →) to step through them.", "",
             "| # | | solution | read |", "|---|---|---|---|"]
    for k, c in enumerate(candidates):
        mark = "★" if c.code == "Chosen" else _mark(c.level)
        lines.append(f"| {k} | {mark} | {c.path} | {c.message} |")
    return "\n".join(lines)


def _mesh3d(mesh: Mesh, colour, alpha: int = 255) -> rr.Mesh3D:
    return rr.Mesh3D(vertex_positions=np.asarray(mesh.vertices, np.float32), triangle_indices=np.asarray(mesh.triangles, np.uint32),
                     albedo_factor=(*colour, alpha))


def _transform(pose: Pose, scale: float = 1.0) -> rr.Transform3D:
    q = pose.orientation
    return rr.Transform3D(translation=pose.position.as_array(), quaternion=[q.x, q.y, q.z, q.w], scale=scale)


def log(
    rec: Any,
    cloud: PointCloud | None = None,
    scene: CollisionScene | None = None,
    grasp: GraspPose | None = None,
    jaws: CollisionElement | None = None,
    arm: CollisionScene | None = None,
    joints: JointState | None = None,
    limits: JointState | None = None,
    verdict: DiagnosticRecord | None = None,
    checks: tuple[DiagnosticRecord, ...] | None = None,
    candidates: tuple[DiagnosticRecord, ...] | None = None,
) -> None:
    raw = inner(rec)
    memo = state(rec).memory.setdefault(KEY, {"candidate": -1, "look": -1, "links": set()})
    if candidates is not None:
        # the overview: once, static (a tick that carries only it is the static header of a recording)
        raw.log(f"{KEY}/overview", rr.TextDocument(overview(tuple(candidates)), media_type="text/markdown"), static=True)
    if limits is not None:
        for name, q in zip(limits.name, limits.position, strict=False):
            if name in JOINT_PLOTS:
                raw.log(f"{KEY}/joints/{name}/limit", rr.SeriesLines(colors=[GREY], names=[f"{name} limit"]), static=True)
                raw.log(f"{KEY}/joints/{name}/value", rr.SeriesPoints(colors=[(30, 110, 200)], names=[name], markers="circle",
                                                                      marker_sizes=4.0), static=True)  # fmt: skip
        memo["limits"] = {name: math.degrees(float(q)) for name, q in zip(limits.name, limits.position, strict=False)}
    if not any(v is not None for v in (cloud, scene, grasp, jaws, arm, joints, verdict, checks)):
        return
    if cloud is not None:
        memo["look"] += 1
    memo["candidate"] += 1
    raw.set_time(CANDIDATE, sequence=memo["candidate"])
    raw.set_time(LOOK, sequence=max(memo["look"], 0))
    draw = drawing(rec)
    colour = verdict_colour(verdict)

    if cloud is not None:
        viz.log(cloud, "cloud", recording=draw)
    if scene is not None:
        viz.log(scene, "scene", recording=draw)
    if grasp is not None:
        viz.log(grasp, "target", recording=draw)  # the stock glyph: tool frame, opening, approach
    if jaws is not None:
        raw.log("world/jaws", _transform(jaws.pose))
        for k, (mesh, place) in enumerate(zip(jaws.meshes, jaws.mesh_poses, strict=False)):
            jaw_colour = SLATE if k == 0 else colour
            # WHY a line through the mesh too: a 1 mm jaw is a hairline at the look's scale; the strip keeps a screen width
            raw.log(f"world/jaws/{'fixed' if k == 0 else 'moving'}", _transform(place), _mesh3d(mesh, jaw_colour),
                    rr.LineStrips3D([np.asarray(mesh.vertices, np.float32)], radii=rr.Radius.ui_points(2.0), colors=[jaw_colour]))
    # the arm: each link's mesh logged once, then only its pose and colour per solution; no pose -> the links shrunk away
    present = set()
    for element in (arm.elements if arm is not None else ()):
        path = f"world/arm/{element.id}"
        if element.id not in memo["links"] and element.meshes:
            memo["links"].add(element.id)
            raw.log(path, _mesh3d(element.meshes[0], colour, ARM_ALPHA))
        raw.log(path, _transform(element.pose), rr.Mesh3D.from_fields(albedo_factor=(*colour, ARM_ALPHA)))
        present.add(element.id)
    # WHY shrunk at the claw, not cleared: a Clear drops the mesh, which would then be re-sent (~2 MB) at every solution that has one;
    # shrunk where the claw is, the arm-less solution keeps the view framed on the look (a 0 scale draws the mesh at the origin, measured)
    hidden = jaws.pose if jaws is not None else (grasp.pose if grasp is not None else Pose.identity())
    for link in memo["links"] - present:
        raw.log(f"world/arm/{link}", _transform(hidden, scale=1e-6))
    if verdict is not None:
        where = grasp.pose.position.as_array() if grasp is not None else (jaws.pose.position.as_array() if jaws is not None else np.zeros(3))
        raw.log("world/label", rr.Points3D([where + np.array((0.0, 0.0, 0.06))], radii=0.002, colors=[colour],
                                           labels=[f"#{memo['candidate']} {verdict.code}"]))  # fmt: skip
    raw.log(f"{KEY}/card", rr.TextDocument(card(verdict, tuple(checks or ()), joints, memo["candidate"]), media_type="text/markdown"))
    if joints is not None:
        limit = memo.get("limits", {})
        for name, q in zip(joints.name, joints.position, strict=False):
            if name in JOINT_PLOTS:
                raw.log(f"{KEY}/joints/{name}/value", rr.Scalars(math.degrees(float(q))))
                if name in limit:
                    raw.log(f"{KEY}/joints/{name}/limit", rr.Scalars(limit[name] if name == "J1" else -abs(limit[name])))
    else:
        for name in JOINT_PLOTS:
            raw.log(f"{KEY}/joints/{name}/value", rr.Clear(recursive=False))


def blueprint() -> rrb.Blueprint:
    world = rrb.Spatial3DView(origin="/world", name="the arm at this solution", contents=["/world/**"])
    # WHY a second, arm-less view: the arm is ~10x the claw, so a view framed on everything shows the arm and a speck of item; without
    # the arm the viewer frames the look, and the thin jaws sit on the cloud at a readable size
    closeup = rrb.Spatial3DView(origin="/world", name="the target claw on the look", contents=["/world/**", "- /world/arm/**", "- /world/origin",
                                                                                         "- /world/scene/**/label", "- /world/scene/belt/**"])
    plots = rrb.Vertical(*[rrb.TimeSeriesView(origin=f"/{KEY}/joints/{name}", name=f"{name} [deg] vs its limit") for name in ("W3", "W1")])
    right = rrb.Vertical(
        rrb.TextDocumentView(origin=f"/{KEY}/card", name="this solution: every check"),
        rrb.Tabs(rrb.TextDocumentView(origin=f"/{KEY}/overview", name="all solutions"), plots, active_tab=0),
        row_shares=[1.2, 1.0],
    )
    return rrb.Blueprint(
        rrb.Horizontal(rrb.Vertical(closeup, world, row_shares=[1.0, 1.0]), right, column_shares=[1.4, 1.0]),
        rrb.TimePanel(timeline=CANDIDATE, state="expanded"),
        collapse_panels=True,
    )


# ── sample: three solutions of a small synthetic look ──────────────────────


def _box_mesh(x: float, y: float, z: float, at=(0.0, 0.0, 0.0)) -> Mesh:
    mesh = SolidPrimitive.box(x, y, z).to_mesh(4)
    return Mesh(vertices=np.asarray(mesh.vertices, float) + np.asarray(at, float), triangles=np.asarray(mesh.triangles))


def _jaw(sign: float) -> Mesh:
    """A thin jaw, 106 mm from the hinge to the tip along -z, 1 mm thick across x, bent toward the centre line."""
    pts = np.array([(0.0, 0.0), (0.012 * sign, -0.05), (0.004 * sign, -0.106)])
    verts, tris = [], []
    for k, (y, z) in enumerate(pts):
        verts += [(-0.0005, y, z), (0.0005, y, z)]
        if k:
            a = 2 * (k - 1)
            tris += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    return Mesh(vertices=np.array(verts), triangles=np.array(tris))


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    """One look at a vial on a belt: three solutions - one chosen, one past W3's stop, one the five-bar does not reach."""
    rng = np.random.default_rng(7)
    header = Header(frame_id="base_link")
    belt = rng.uniform((-0.15, -0.1), (0.15, 0.1), size=(4000, 2))
    vial = rng.normal((0.0, 0.0), (0.012, 0.004), size=(800, 2))
    points = np.vstack([np.column_stack((belt, rng.normal(0.0, 0.0008, len(belt)))),
                        np.column_stack((vial, 0.02 + rng.normal(0.0, 0.001, len(vial))))])
    rgb = np.vstack([np.tile((60, 60, 65), (len(belt), 1)), np.tile((200, 220, 235), (len(vial), 1))]).astype(np.uint8)
    cloud = PointCloud(points=points, channels={"rgb": rgb}, header=header)
    scene = CollisionScene(name="belt", header=Header(frame_id="base_link"), elements=(
        CollisionElement(id="belt", source="scene", planes=(Plane.from_point_normal((0, 0, 0), (0, 0, 1)),), plane_poses=(Pose.identity(),), label="belt (measured)"),
        CollisionElement(id="neighbour", source="object", pose=Pose.from_xyz_rpy(0.06, 0.05, 0.012, 0, 0, 0.3),
                         primitives=(SolidPrimitive.box(0.025, 0.025, 0.024),), primitive_poses=(Pose.identity(),), motion="moving",
                         margin=0.008, label="neighbour + 8 mm keep-out"),
    ))  # fmt: skip
    links = (("l1", (0.04, 0.04, 0.25), (0.0, 0.0, 0.125)), ("l2", (0.03, 0.03, 0.22), (0.0, 0.0, 0.11)),
             ("wrist", (0.05, 0.05, 0.06), (0.0, 0.0, 0.03)))  # fmt: skip
    names = ("J1", "J2", "C1", "W1", "W2", "W3", "claw")
    limits = JointState(name=names, position=np.radians([-30.0, 211.0, 180.0, 170.0, 165.8, 165.8, 41.1]))
    out: list[tuple[float | None, dict[str, Any]]] = []
    solutions = (("family +1 · working branch · yaw -11°", "error", "WristLimits", "W3 -169.6 deg past 165.8", -11.0, (-18, 123, -101, 86, 88, -169.6)),
                 ("family -1 · working branch · yaw 169°", "ok", "Chosen", "admitted: every check passes; the planner took it", 169.0,
                  (-18, 110, -136, -113, -88, 10.4)),
                 ("family +1 · other branch · yaw -11°", "error", "Reach", "the five-bar does not reach: 7.3 mm out", -11.0, None))  # fmt: skip
    verdicts = tuple(DiagnosticRecord(header=header, path=path, level=level, code=code, message=msg, mode="operational")
                     for path, level, code, msg, _, _ in solutions)  # fmt: skip
    out.append((None, {"candidates": verdicts, "limits": limits}))
    for k, (path, level, code, msg, yaw, q) in enumerate(solutions):
        target = Pose.from_xyz_rpy(0.0, 0.0, 0.012, math.pi, 0.0, math.radians(yaw))
        grasp = GraspPose(pose=target, width=0.027, pre_grasp_width=0.06, score=None, object_id="clear_vial", header=header)
        jaws = CollisionElement(id="claw", source="self", pose=Pose.from_xyz_rpy(0.0, 0.0, 0.118, 0.0, 0.0, math.radians(yaw)),
                                meshes=(_jaw(-1.0), _jaw(1.0)), mesh_poses=(Pose.identity(), Pose.identity()), label="crab claw")
        arm = None
        joints = None
        if q is not None:
            base = np.array((-0.25 if k == 0 else 0.25, 0.0, 0.45))
            arm = CollisionScene(name="arm", header=header, elements=tuple(
                CollisionElement(id=name, source="self", link=name, pose=Pose.from_xyz_rpy(*(base + (0.0, 0.0, -0.12 * j)), 0.0, 0.6 - 0.4 * j, 0.0),
                                 meshes=(_box_mesh(*size, at=at),), mesh_poses=(Pose.identity(),))
                for j, (name, size, at) in enumerate(links)))  # fmt: skip
            joints = JointState(name=names, position=np.radians([*q, 33.0]), header=header)
        checks = tuple(DiagnosticRecord(header=header, path=f"{path}.{name}", level=lv, code="" if lv != "error" else "Failed",
                                        message=why, mode="operational")
                       for name, lv, why in (("reach", "error" if q is None else "ok", msg if q is None else ""),
                                             ("wrist_limits", "error" if code == "WristLimits" else ("unknown" if q is None else "ok"),
                                              msg if code == "WristLimits" else ""),
                                             ("plan", "ok" if code == "Chosen" else "unknown", msg if code == "Chosen" else "not planned")))
        inputs: dict[str, Any] = {"grasp": grasp, "jaws": jaws, "verdict": verdicts[k], "checks": checks}
        if k == 0:
            inputs.update(cloud=cloud, scene=scene)
        if arm is not None:
            inputs.update(arm=arm, joints=joints)
        out.append((float(k), inputs))
    return out


register(Dashboard(
    key=KEY,
    title="Grasp candidates",
    category="manipulation",
    summary="For one look: every grasp the planner tried and every IK solution of each - the arm at it, the target as the claw's thin "
            "jaws - and every check it passes or fails, one click apart.",
    consumes=(PointCloud, CollisionScene, CollisionElement, GraspPose, JointState, DiagnosticRecord),
    inputs={
        "cloud": "the depth around the item and its neighbours (base frame), once per look",
        "scene": "the belt, the work area and the neighbours the claw keeps off, once per look",
        "grasp": "the target grasp: tool frame at the grasp centre, the planned opening",
        "jaws": "the claw's two thin jaws at the target: meshes[0] the fixed jaw, meshes[1] the moving one",
        "arm": "one element per link at this IK solution (absent: the solution does not exist)",
        "joints": "this solution's joints (rad)",
        "limits": "each joint's limit (rad), once",
        "verdict": "this solution: ok / error, code Chosen for the plan taken, a one-line read",
        "checks": "every check of this solution (path ...<check>, level ok / error / unknown, why)",
        "candidates": "every solution's verdict, the overview table, once",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "python -m robot_dashboards.repick_candidates <run folder>   # BAM's five-bar: recomputed with the planner's own functions\n\n"
        "import robot_dashboards as dash\n"
        "dash.show(\"grasp_candidates\", ticks=ticks)"
    ),
))  # fmt: skip

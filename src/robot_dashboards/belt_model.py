"""A conveyor belt as a model fitted to points: what the Belt Fit dashboard draws for every source.

Zach 2026-12-01: every source of a belt calibration (a depth image, a ChArUco board, touch-off, more later) is "raw
measurement points + the fitted thing", and the belt "need not be a plane": a wire surface, compared source by source
"at each of those levels". So one shape for all of them:

- `BeltFit`: heights on ONE grid of belt coordinates (t along travel, a across; the CAD's), a mask of the nodes the
  source's points actually support, the plane through the same points (what is drawn beyond the support, thin), the
  travel direction and the rails where the source measured them.
- `fit_points`: the SIMPLE fit this viewer makes when a record carries no fit of its own (a binned mean per node for a
  dense cloud, a least-squares plane for a sparse one, a line through the rail-face points). It is marked as the
  viewer's (`BeltFit.by`); a record's own fit (`source.fit`, see docs/calibration-evidence.md) replaces it.
- the conveyor as a URDF of boxes <-> robot_msgs `CollisionScene` (`scene_from_urdf`, `fit_urdf`): the drawing, the
  ground truth in sim, and a fit all load and draw the same way.
- `read_glb`: the arm's real CAD, one small GLB per link (positions, vertex colours, triangles).

No dependency beyond numpy and robot_msgs; nothing here knows Rerun.
"""

from __future__ import annotations

import json
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.geometry import Pose
from robot_msgs.manipulation.collision_scene import CollisionElement, CollisionScene
from robot_msgs.shape import SolidPrimitive
from robot_msgs.std import Header

# the grid every source is compared on, in belt coordinates (m): 6 cm along, 4.2 cm across on a 0.9 x 0.45 m belt
GRID_T = np.linspace(-0.42, 0.42, 15)
GRID_A = np.linspace(-0.21, 0.21, 11)
# touch surfaces as numbers in a PointCloud channel (calibration_evidence.to_messages)
SURFACE_CODE = {"belt": 0.0, "rail_left": 1.0, "rail_left_top": 1.0, "rail_right": 2.0, "rail_right_top": 2.0,
                "rail_left_side": 4.0, "rail_right_side": 5.0}
SURFACE_NAME = {0: "belt", 1: "left rail, top", 2: "right rail, top", 3: "other", 4: "left rail, side face",
                5: "right rail, side face"}
VIEWER_FIT = "the viewer's simple fit"


@dataclass(frozen=True)
class Frame:
    """The CAD's belt coordinates: `ref` is the belt top's centre, t along travel, a across (+ toward the right rail)."""

    ref: np.ndarray
    t_dir: np.ndarray
    a_dir: np.ndarray
    half_width: float
    rail_top: float = 0.025
    rail_width: float = 0.030
    length: float = 0.9

    @classmethod
    def from_cad(cls, cad: dict[str, Any]) -> Frame:
        yaw = float(cad.get("travel_yaw_rad", 0.0))
        return cls(np.asarray(cad["ref_xyz_m"], float), np.array([math.cos(yaw), math.sin(yaw), 0.0]),
                   np.array([math.sin(yaw), -math.cos(yaw), 0.0]), float(cad["half_width_m"]),
                   float(cad.get("rail_top_above_belt_m", 0.025)), float(cad.get("rail_top_width_m", 0.030)),
                   float(cad.get("belt_length_m", 0.9)))

    def ta(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points (n, 3) in the cell frame -> (t, a, height above the CAD belt top)."""
        d = np.asarray(points, float) - self.ref
        return d[..., :2] @ self.t_dir[:2], d[..., :2] @ self.a_dir[:2], d[..., 2]

    def xyz(self, t, a, h) -> np.ndarray:
        t, a, h = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float), np.asarray(h, float))
        xy = self.ref[:2] + t[..., None] * self.t_dir[:2] + a[..., None] * self.a_dir[:2]
        return np.concatenate([xy, (self.ref[2] + h)[..., None]], -1)


@dataclass(frozen=True)
class BeltFit:
    """One source's belt. Heights are above the CAD belt top (m)."""

    source: str
    by: str                                   # who fitted it: VIEWER_FIT, or the record's own words
    kind: str                                 # "mesh" (a height per node) | "plane"
    h: np.ndarray                             # (len(GRID_T), len(GRID_A)) node heights, the plane where unsupported
    measured: np.ndarray                      # (len(GRID_T), len(GRID_A)) bool: the source's points support this node
    plane: tuple[float, float, float]         # h = h0 + slope_t * t + slope_a * a, through the same points
    extent: tuple[float, float, float, float]  # the support's t0, t1, a0, a1
    yaw: float | None = None                  # travel direction minus CAD's (rad); None = not measured
    rails: dict[str, dict[str, float]] = field(default_factory=dict)   # side -> {"face_a", "top_h"} (what it measured)
    n_points: int = 0
    rms: float = float("nan")                 # the belt points' RMS distance from the fit (m)

    def height(self, t, a) -> np.ndarray:
        """The fit at any (t, a): bilinear in the grid for a mesh (held at the grid's edge beyond it), else the plane."""
        t, a = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float))
        flat = self.plane[0] + self.plane[1] * t + self.plane[2] * a
        if self.kind != "mesh":
            return flat
        it = np.clip(np.searchsorted(GRID_T, t) - 1, 0, len(GRID_T) - 2)
        ia = np.clip(np.searchsorted(GRID_A, a) - 1, 0, len(GRID_A) - 2)
        ft = np.clip((t - GRID_T[it]) / (GRID_T[it + 1] - GRID_T[it]), 0, 1)
        fa = np.clip((a - GRID_A[ia]) / (GRID_A[ia + 1] - GRID_A[ia]), 0, 1)
        h = (self.h[it, ia] * (1 - ft) * (1 - fa) + self.h[it + 1, ia] * ft * (1 - fa)
             + self.h[it, ia + 1] * (1 - ft) * fa + self.h[it + 1, ia + 1] * ft * fa)
        return h          # unsupported nodes already hold the plane, so beyond the support this is the plane

    def supported(self, t, a) -> np.ndarray:
        t0, t1, a0, a1 = self.extent
        t, a = np.asarray(t, float), np.asarray(a, float)
        return (t >= t0) & (t <= t1) & (a >= a0) & (a <= a1)

    def quantities(self) -> dict[str, float]:
        """The six numbers of bam-calibration-evidence/1 this fit can say (deltas from CAD)."""
        q = {"height_m": float(self.plane[0]), "tilt_along_rad": math.atan(self.plane[1]),
             "tilt_across_rad": math.atan(self.plane[2])}
        if self.yaw is not None:
            q["yaw_rad"] = self.yaw
        return q


def _plane(t: np.ndarray, a: np.ndarray, h: np.ndarray) -> tuple[float, float, float]:
    if len(h) >= 3 and np.ptp(t) > 1e-6 and np.ptp(a) > 1e-6:
        c, *_ = np.linalg.lstsq(np.c_[np.ones(len(h)), t, a], h, rcond=None)
        return float(c[0]), float(c[1]), float(c[2])
    return (float(np.mean(h)) if len(h) else 0.0), 0.0, 0.0


def split_parts(frame: Frame, points: np.ndarray) -> np.ndarray:
    """A dense cloud's points by where they sit against the CAD: 0 belt, 1 left rail top, 2 right rail top, 3 other.
    WHY against the CAD: a simple fit needs a seed, and the drawing is the seed every source already has."""
    t, a, h = frame.ta(points)
    part = np.full(len(points), 3.0)
    inside = np.abs(t) < frame.length / 2
    part[inside & (np.abs(a) < frame.half_width - 0.02) & (np.abs(h) < 0.012)] = 0.0
    top = inside & (np.abs(h - frame.rail_top) < 0.012)
    part[top & (a < -frame.half_width + 0.01) & (a > -frame.half_width - frame.rail_width - 0.01)] = 1.0
    part[top & (a > frame.half_width - 0.01) & (a < frame.half_width + frame.rail_width + 0.01)] = 2.0
    return part


def fit_points(source: str, frame: Frame, points: np.ndarray, part: np.ndarray | None = None, *, dense_min: int = 400,
               node_min: int = 8, direction_points: np.ndarray | None = None, lift: float = 0.0) -> BeltFit | None:
    """The viewer's simple fit of one source's points (cell frame, m).

    `part` per point: 0 belt, 1 / 2 a rail's top (left / right), 4 / 5 a rail's inner side face; None = split a dense
    cloud against the CAD. `direction_points`: points known to lie along the travel direction (a jogged board's origin
    frame by frame). `lift`: the points sit this far above the belt (a board's thickness).
    """
    points = np.asarray(points, float).reshape(-1, 3)
    if part is None:
        part = split_parts(frame, points)
    part = np.asarray(part, float)
    t, a, h = frame.ta(points)
    h = h - lift
    belt = part == 0
    if belt.sum() < 3:
        return None
    tb, ab, hb = t[belt], a[belt], h[belt]
    plane = _plane(tb, ab, hb)
    extent = (float(tb.min()), float(tb.max()), float(ab.min()), float(ab.max()))
    tg, ag = np.meshgrid(GRID_T, GRID_A, indexing="ij")
    grid = plane[0] + plane[1] * tg + plane[2] * ag
    dt, da = GRID_T[1] - GRID_T[0], GRID_A[1] - GRID_A[0]
    measured = (tg >= extent[0] - dt / 2) & (tg <= extent[1] + dt / 2) & (ag >= extent[2] - da / 2) & (ag <= extent[3] + da / 2)
    kind = "plane"
    if belt.sum() >= dense_min:
        # WHY a mean per node and not a plane: a belt sags between idlers and crowns across its width (Klipper's
        # bed_mesh; bed level ruler v2's stage), and a dense cloud can say so
        kind = "mesh"
        it = np.rint((tb - GRID_T[0]) / dt).astype(int)
        ia = np.rint((ab - GRID_A[0]) / da).astype(int)
        ok = (it >= 0) & (it < len(GRID_T)) & (ia >= 0) & (ia < len(GRID_A))
        count = np.zeros(grid.shape)
        total = np.zeros(grid.shape)
        np.add.at(count, (it[ok], ia[ok]), 1.0)
        np.add.at(total, (it[ok], ia[ok]), hb[ok])
        measured = count >= node_min
        grid = np.where(measured, total / np.maximum(count, 1.0), grid)
    fit = BeltFit(source, VIEWER_FIT, kind, grid, measured, plane, extent, n_points=int(belt.sum()))
    rms = float(np.sqrt(np.mean((hb - fit.height(tb, ab)) ** 2)))
    rails: dict[str, dict[str, float]] = {}
    slopes = []
    for side, top_code, side_code, sign in (("left", 1, 4, -1.0), ("right", 2, 5, 1.0)):
        got: dict[str, float] = {}
        on_top = part == top_code
        if on_top.sum() >= 1:
            got["top_h"] = float(np.median(h[on_top] + lift))     # above the CAD belt top
            got["top_n"] = float(on_top.sum())
        face = part == side_code
        if face.sum() >= 1:        # touched side faces: a line through them
            if face.sum() >= 2 and np.ptp(t[face]) > 0.05:
                s, a0 = np.polyfit(t[face], a[face], 1)
                slopes.append(float(s))
            else:
                a0 = float(np.mean(a[face]))
            got["face_a"], got["face_n"] = float(a0), float(face.sum())
        elif on_top.sum() >= 40:   # a dense cloud's rail top: its inner edge, bin by bin along the belt
            edge_t, edge_a = [], []
            for t0 in np.arange(-0.36, 0.361, 0.06):
                m = on_top & (np.abs(t - t0) < 0.03)
                if m.sum() >= 6:
                    edge_t.append(t0)
                    edge_a.append(float(np.percentile(sign * a[m], 4) * sign))
            if len(edge_t) >= 4:
                s, a0 = np.polyfit(edge_t, edge_a, 1)
                slopes.append(float(s))
                got["face_a"], got["face_n"] = float(a0), float(len(edge_t))
        if got:
            rails[side] = got
    yaw = None
    if direction_points is not None and len(direction_points) >= 2:
        td, ad, _ = frame.ta(np.asarray(direction_points, float))
        if np.ptp(td) > 0.02:
            yaw = -math.atan(float(np.polyfit(td, ad, 1)[0]))
    elif slopes:
        yaw = -math.atan(float(np.mean(slopes)))     # a grows to the right: a rail drifting right = yaw clockwise
    return BeltFit(source, VIEWER_FIT, kind, grid, measured, plane, extent, yaw, rails, int(belt.sum()), rms)


def fit_from_grid(source: str, frame: Frame, xyz: np.ndarray, by: str, yaw: float | None = None,
                  rails: dict[str, dict[str, float]] | None = None) -> BeltFit:
    """A record's own fit: its surface on a grid of points (rows along travel, columns across; NaN = not measured),
    resampled on this viewer's grid."""
    xyz = np.asarray(xyz, float)
    pts = xyz.reshape(-1, 3)
    good = np.isfinite(pts).all(1)
    t, a, h = frame.ta(pts[good])
    plane = _plane(t, a, h)
    extent = (float(t.min()), float(t.max()), float(a.min()), float(a.max()))
    tg, ag = np.meshgrid(GRID_T, GRID_A, indexing="ij")
    grid = plane[0] + plane[1] * tg + plane[2] * ag
    measured = np.zeros(grid.shape, bool)
    for i in range(grid.shape[0]):          # nearest submitted node within one cell
        for j in range(grid.shape[1]):
            d = np.hypot((t - GRID_T[i]) / (GRID_T[1] - GRID_T[0]), (a - GRID_A[j]) / (GRID_A[1] - GRID_A[0]))
            k = int(np.argmin(d))
            if d[k] <= 0.75:
                grid[i, j], measured[i, j] = h[k], True
    return BeltFit(source, by, "mesh", grid, measured, plane, extent, yaw, rails or {}, int(good.sum()), float("nan"))


def fit_from_quantities(source: str, frame: Frame, q: dict[str, float], by: str) -> BeltFit:
    """Numbers only (no points submitted): the plane the six numbers describe, supported nowhere."""
    plane = (q.get("height_m", 0.0), math.tan(q.get("tilt_along_rad", 0.0)), math.tan(q.get("tilt_across_rad", 0.0)))
    tg, ag = np.meshgrid(GRID_T, GRID_A, indexing="ij")
    rails = {side: {"face_a": sign * frame.half_width + q[f"rail_{side}_m"]} for side, sign in (("left", -1.0), ("right", 1.0))
             if f"rail_{side}_m" in q}
    return BeltFit(source, by, "plane", plane[0] + plane[1] * tg + plane[2] * ag, np.zeros(tg.shape, bool), plane,
                   (0.0, 0.0, 0.0, 0.0), q.get("yaw_rad"), rails, 0, float("nan"))


def wire(frame: Frame, fit: BeltFit, lift: float = 1.0, only_measured: bool = True) -> list[np.ndarray]:
    """The fit's surface as grid lines (cell frame), heights above the CAD belt top multiplied by `lift`; lines run
    only between supported nodes. A support smaller than a cell (a few touches) is drawn as its own outline."""
    nodes = frame.xyz(*np.meshgrid(GRID_T, GRID_A, indexing="ij"), fit.h * lift)
    ok = fit.measured if only_measured else np.ones(fit.measured.shape, bool)
    lines: list[np.ndarray] = []

    def runs(mask_row, pts_row):
        start = None
        for k, good in enumerate(list(mask_row) + [False]):
            if good and start is None:
                start = k
            elif not good and start is not None:
                if k - start >= 2:
                    lines.append(pts_row[start:k])
                start = None

    for i in range(ok.shape[0]):
        runs(ok[i], nodes[i])
    for j in range(ok.shape[1]):
        runs(ok[:, j], nodes[:, j])
    if only_measured and fit.kind == "plane" and fit.n_points:
        t0, t1, a0, a1 = fit.extent
        ring_t = np.array([t0, t1, t1, t0, t0])
        ring_a = np.array([a0, a0, a1, a1, a0])
        lines.append(frame.xyz(ring_t, ring_a, fit.height(ring_t, ring_a) * lift))
    return lines


# ---- the conveyor as a URDF of boxes ------------------------------------------------------------------------------


def _floats(text: str | None, default: str) -> list[float]:
    return [float(v) for v in (text or default).split()]


def scene_from_urdf(path: str | Path, name: str | None = None) -> CollisionScene:
    """A conveyor URDF (a file, or its text; links with box visuals, fixed joints) as a `CollisionScene`: one element per link, in the root
    link's frame. Mesh visuals and moving joints are not read (a belt model has neither); a link without a box is
    skipped."""
    if str(path).lstrip().startswith("<"):        # the URDF's text itself (a fit written by `fit_urdf`)
        robot, path = ET.fromstring(str(path)), Path("fit.urdf")
    else:
        path = Path(path)
        robot = ET.parse(path).getroot()
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), j) for j in robot.findall("joint")}

    def link_pose(link: str) -> Pose:
        if link not in parent:
            return Pose.identity()
        up, joint = parent[link]
        o = joint.find("origin")
        here = Pose.from_xyz_rpy(*_floats(o.get("xyz") if o is not None else None, "0 0 0"),
                                 *_floats(o.get("rpy") if o is not None else None, "0 0 0"))
        return link_pose(up) @ here

    elements = []
    for link in robot.findall("link"):
        shapes, poses = [], []
        for vis in link.findall("visual"):
            box = vis.find("geometry/box")
            if box is None:
                continue
            o = vis.find("origin")
            shapes.append(SolidPrimitive.box(*_floats(box.get("size"), "0 0 0")))
            poses.append(Pose.from_xyz_rpy(*_floats(o.get("xyz") if o is not None else None, "0 0 0"),
                                           *_floats(o.get("rpy") if o is not None else None, "0 0 0")))
        if shapes:
            elements.append(CollisionElement(id=link.get("name"), source="scene", pose=link_pose(link.get("name")),
                                             primitives=tuple(shapes), primitive_poses=tuple(poses),
                                             label=link.get("name"), why=str(path.name)))
    root = next((ln.get("name") for ln in robot.findall("link") if ln.get("name") not in parent), "world")
    return CollisionScene(elements=tuple(elements), header=Header(frame_id=root), name=name or robot.get("name", path.stem),
                          why=f"read from {path.name}")


def scene_boxes(scene: CollisionScene) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Every box of a scene as (element id, centre (3), quaternion xyzw (4), size (3)) in the scene's frame."""
    out = []
    for e in scene.elements:
        for shape, pose in zip(e.primitives, e.primitive_poses):
            world = e.pose @ pose
            size = shape.size
            out.append((e.id, world.position.as_array(), world.orientation.as_array(),
                        np.array([size.x, size.y, size.z], float)))
    return out


def fit_urdf(frame: Frame, fit: BeltFit, name: str | None = None, thickness: float = 0.03) -> str:
    """A fit as the same URDF of boxes a drawing or a ground truth is given in: the belt slab on the fit's plane, and
    the rails the source measured (a rail it did not measure is left out)."""
    yaw = math.atan2(frame.t_dir[1], frame.t_dir[0]) + (fit.yaw or 0.0)
    a_dir = np.array([math.sin(yaw), -math.cos(yaw)])
    roll, pitch = math.atan(fit.plane[2]), -math.atan(fit.plane[1])
    left = fit.rails.get("left", {}).get("face_a", -frame.half_width)
    right = fit.rails.get("right", {}).get("face_a", frame.half_width)

    def link(part: str, a_mid: float, across: float, top_h: float, height: float) -> str:
        xy = frame.ref[:2] + a_mid * a_dir
        z = frame.ref[2] + top_h - height / 2
        return (f'  <link name="{part}">\n    <visual>\n      <origin xyz="{xy[0]:.6f} {xy[1]:.6f} {z:.6f}" '
                f'rpy="{-roll:.8f} {pitch:.8f} {yaw:.8f}"/>\n      <geometry><box size="{frame.length:.4f} {across:.6f} {height:.4f}"/>'
                f'</geometry>\n    </visual>\n  </link>\n'
                f'  <joint name="world_to_{part}" type="fixed"><parent link="world"/><child link="{part}"/></joint>\n')

    mid = (left + right) / 2
    body = link("belt", mid, right - left, float(fit.plane[0] + fit.plane[2] * mid), thickness)
    for side, face, sign in (("left", left, -1.0), ("right", right, 1.0)):
        rail = fit.rails.get(side)
        if rail and "face_a" in rail:
            top = rail.get("top_h", fit.plane[0] + frame.rail_top)
            body += link(f"rail_{side}", face + sign * frame.rail_width / 2, frame.rail_width, float(top), float(top - fit.plane[0]) + thickness)
    return (f'<?xml version="1.0"?>\n<!-- fitted by: {fit.by}; {fit.n_points} belt points -->\n'
            f'<robot name="{name or "conveyor_" + fit.source}">\n  <link name="world"/>\n{body}</robot>\n')


# ---- the arm's CAD: one GLB per link ------------------------------------------------------------------------------


def read_glb(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """A binary glTF with one triangle mesh -> (positions (n, 3) float, triangles (m, 3) int, RGBA (n, 4) uint8 or None).
    Reads what a calibration tool writes (POSITION, optional COLOR_0 as normalised bytes, uint32 indices)."""
    raw = Path(path).read_bytes()
    magic, _, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError(f"{path} is not a binary glTF")
    n_json, _ = struct.unpack_from("<I4s", raw, 12)
    doc = json.loads(raw[20:20 + n_json])
    blob = raw[20 + n_json + 8:]
    prim = doc["meshes"][0]["primitives"][0]

    def read(index: int, dtype: str, width: int) -> np.ndarray:
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"] * width
        return np.frombuffer(blob, dtype=dtype, count=count, offset=start).reshape(-1, width) if width > 1 else \
            np.frombuffer(blob, dtype=dtype, count=count, offset=start)

    pos = read(prim["attributes"]["POSITION"], "<f4", 3).astype(float)
    idx_acc = doc["accessors"][prim["indices"]]
    idx = read(prim["indices"], {5125: "<u4", 5123: "<u2"}[idx_acc["componentType"]], 1).reshape(-1, 3).astype(np.int64)
    col = None
    if "COLOR_0" in prim["attributes"]:
        acc = doc["accessors"][prim["attributes"]["COLOR_0"]]
        if acc["componentType"] == 5121:
            col = read(prim["attributes"]["COLOR_0"], "u1", 4 if acc["type"] == "VEC4" else 3)
    return pos, idx, col


def vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (a viewer shades a mesh only when it has them)."""
    a, b, c = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 0, length, 1.0)

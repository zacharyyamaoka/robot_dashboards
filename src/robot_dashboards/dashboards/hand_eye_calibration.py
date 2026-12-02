"""Hand-eye calibration: where did the hand stop, did the camera see its marker there, and how far off is the fitted
camera, at each stop and across the workspace?

The use case: a camera fixed over the cell (eye-to-hand) is calibrated against the arm. The hand carries a marker; the
arm moves it through a set of stops that face the camera, the camera finds the marker's four corners at each, and a
solver fits the camera's pose in the robot's base frame to every stop at once. That fit's own error flatters it (every
stop pulled the fit toward itself), so each stop is also predicted by a fit that LEFT IT OUT: that error is what a pick
in that part of the workspace will see. Then the belt: the arm's touches on it (felt) against the camera's own points
on it (seen) through the fitted pose.

Zach 2026-12-02: "in 3D ... error bars in voxels ... to show error across the xy".

Inputs (robot_msgs; all optional except what a view needs; positions in base_link, SI). Once (the time-None tick):
- ``arm_links`` (list of shape.MeshResource): one mesh file per link (.glb read here like touch_off_homing's arm;
  .stl / .obj / .gltf through Rerun), named by its link: the file stem is the link's name;
- ``camera`` (sensor.CameraInfo): the camera's intrinsics and image size;
- ``camera_pose`` (geometry.TransformStamped): the fitted camera, base_link <- its optical frame;
- ``camera_truth`` (geometry.TransformStamped, sim only): the hidden true camera, a faint second frustum;
- ``stops`` (sensor.PointCloud): every stop's marker centre, channels ``fit_mm``, ``left_out_mm``, ``facing_deg``,
  ``kind`` (0 grid, 1 random), optional ``truth_mm``; NaN where the marker was not seen;
- ``felt`` (sensor.PointCloud): the arm's touches on the belt, channel ``felt_minus_seen_mm``;
- ``seen`` (sensor.PointCloud): the camera's points on the belt (downsampled);
- ``belt_map`` (sensor.PointCloud): felt minus seen on a grid over the belt, channel ``deviation_mm``;
- ``summary`` (std.Metrics): the verdict's numbers: ``stops_seen``, ``left_out_rms_mm``, ``left_out_p95_mm``,
  ``belt_worst_mm``, ``passed`` (1/0), optional ``stops``, ``truth_at_belt_max_mm``, ``left_out_limit_mm``,
  ``belt_limit_mm``; any other number is listed under its own name.
Per stop (t = seconds on the run's clock):
- ``arm_poses`` (list of geometry.TransformStamped): each link's pose, child_frame_id = the link's name (when no name
  matches a mesh, the poses pair with ``arm_links`` in order);
- ``joint_state`` (sensor.JointState); ``image`` (sensor.Image): the camera's picture;
- ``detected`` (fiducial.FiducialArray): the marker's corners as found (no detections: not seen);
- ``reprojected`` (fiducial.FiducialArray): where the fit on all stops puts them;
- ``left_out`` (fiducial.FiducialArray, optional): where the fit that left this stop out puts them;
- ``stop`` (std.Metrics): ``fit_px``, ``fit_mm``, ``left_out_px``, ``left_out_mm``, ``facing_deg``, optional
  ``truth_mm`` and ``index`` (this stop's row in ``stops``; default: the number of stops logged before it).

Views:
- 3D: the arm at this stop; the fitted camera's frustum with its picture (the truth's faint over it); every stop
  coloured by its error, this stop ringed; a bar of voxels per xy cell of stops standing on the belt (one voxel per
  0.1 mm of the cell's worst error, each coloured by its own height); the belt's touches coloured by felt minus seen,
  the seen points (cyan) and the felt-minus-seen map;
- the camera's picture: the marker as found (green), where the fit puts it (cyan), where the fit without this stop
  puts it (orange); beside it the marker up close, each corner's offset drawn 20 times longer;
- the error per stop over the run (the fit on all stops, left out one stop at a time, and the truth in sim), and how
  far the marker faced away from the camera;
- the verdict, this stop's card, one line per stop.

WHY one fixed colour scale (inferno, 0 to 1 mm, brighter is worse, above 1 mm stays brightest, grey = not seen) for the
stops, the bars, the touches and the belt map: one colour then means one error everywhere in the 3D view and on every
run, so a bright spot is always worth a look. The belt is coloured by the size of felt minus seen; its sign is in the
hover label. WHY the left-out error colours the stops (when given): it is the one a new pick there will see.
Angles in degrees on screen; data stays SI.

Sample (public, so synthetic): a toy four-joint arm drawn from boxes, a down-looking 480 x 270 mono camera 1.05 m over
a belt, 16 stops (12 on a grid at two heights, 4 random; one random stop turned away and not seen). The arm's base sits
off its nominal place, which no stop can show: the fitted camera absorbs it and lands 0.3 mm and 0.05 deg off the truth
while its own error stays under 0.3 mm. The arm also droops with reach, which the camera barely sees from above but the
belt's touches do (felt minus seen up to 0.8 mm at the far end).
"""

from __future__ import annotations

import functools
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import robot_msg_viz
from robot_msg_viz._engine import part
from robot_msgs.fiducial import FiducialArray, FiducialDetection, marker_object_points
from robot_msgs.geometry import Transform, TransformStamped
from robot_msgs.sensor import CameraInfo, Image, JointState, PointCloud
from robot_msgs.shape import MeshResource
from robot_msgs.std import Header, Metrics

from robot_dashboards import belt_model as bm
from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import drawing, inner, state
from robot_dashboards.dashboards.felt_vs_seen_plane import inferno

KEY = "hand_eye_calibration"
CAMERA, TRUTH = "camera", "camera_truth"
ERROR_MAX_MM = 1.0  # the colour scale's top: errors above it stay brightest
VOXEL_MM = 0.1  # one voxel of a bar per 0.1 mm of error
VOXEL_M = 0.008  # its height in the 3D view: a bar is 8 cm tall per mm
BAR_CAP_MM = 2.0  # taller bars stop here (their label still says the error)
CLOSEUP_X = 20.0  # the close-up draws each corner's offset this many times longer
DETECTED, REPROJECTED, LEFT_OUT = (60, 200, 90), (40, 200, 230), (245, 140, 30)
NOT_SEEN = (125, 125, 125)
SEEN = (40, 190, 220)  # felt_vs_seen_plane's seen cyan
TRUTH_LINE = (200, 200, 200)
FACING = (160, 150, 230)
_IMAGE_PLANE_EXTRAS = ("grid", "uv", "principal_point")
_ROLES = (("detected", DETECTED), ("left_out", LEFT_OUT), ("reprojected", REPROJECTED))
_STAMP = 1_764_676_800.0  # 2025-12-02 12:00 UTC: the sample's start


# ── colours and cells ────────────────────────────────────────────────────────────────────────────────────────────


def error_colours(mm: Any) -> np.ndarray:
    """(n, 3) uint8: inferno over 0..ERROR_MAX_MM (above stays brightest), grey where NaN.
    WHY from 0.15 of the ramp: inferno starts at black, and a black stop vanishes on the viewer's dark background."""
    mm = np.atleast_1d(np.asarray(mm, float))
    share = np.clip(np.nan_to_num(np.abs(mm), nan=0.0) / ERROR_MAX_MM, 0.0, 1.0)
    colours = inferno(0.15 + 0.85 * share, 0.0, 1.0)
    colours[~np.isfinite(mm)] = NOT_SEEN
    return colours


def channel(cloud: PointCloud | None, name: str) -> np.ndarray | None:
    if cloud is None or name not in cloud.channels:
        return None
    return np.asarray(cloud.channels[name], float)


def stop_names(stops: PointCloud) -> list[str]:
    """g01, g02, ... for grid stops and r01, ... for random ones, numbered in order."""
    kind = channel(stops, "kind")
    kind = np.zeros(len(stops.points)) if kind is None else np.nan_to_num(kind)
    counts: dict[int, int] = {}
    names = []
    for k in kind.astype(int):
        counts[k] = counts.get(k, 0) + 1
        names.append(f"{ {0: 'g', 1: 'r'}.get(k, 's') }{counts[k]:02d}")
    return names


def error_of(stops: PointCloud) -> tuple[np.ndarray, str]:
    """The error that colours the map: left out one stop at a time when given, else the fit's own."""
    for name, words in (("left_out_mm", "left out one stop at a time"), ("fit_mm", "the fit on all stops")):
        values = channel(stops, name)
        if values is not None:
            return values, words
    return np.full(len(stops.points), np.nan), "no error given"


def xy_cells(points: np.ndarray, errors: np.ndarray, cell: float | None = None) -> list[dict[str, Any]]:
    """The stops binned into square xy cells (side ``cell``; default the stops' median nearest-neighbour spacing in xy,
    3 to 15 cm). Per cell: its centre, the worst error of its seen stops (NaN when none was seen), and its members."""
    xy = np.asarray(points, float)[:, :2]
    if len(xy) == 0:
        return []
    if cell is None:
        if len(xy) > 1:
            gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2)
            np.fill_diagonal(gaps, np.inf)
            cell = float(np.median(gaps.min(axis=1)))
        cell = float(np.clip(cell or 0.05, 0.03, 0.15))
    origin = xy.min(axis=0)
    ij = np.round((xy - origin) / cell).astype(int)
    cells = []
    for key in sorted({tuple(row) for row in ij}):
        members = np.flatnonzero((ij == key).all(axis=1))
        seen = errors[members][np.isfinite(errors[members])]
        cells.append({"centre": origin + np.asarray(key) * cell, "side": cell, "members": members,
                      "worst": float(seen.max()) if len(seen) else float("nan"), "seen": len(seen)})  # fmt: skip
    return cells


def bar_voxels(cells: list[dict[str, Any]], floor_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's bar as a stack of voxels (centres, half sizes, colours): one voxel per VOXEL_MM of its worst error,
    the top one cut to the remainder, each coloured by its own height (so a tall bar ends bright). A cell no stop was
    seen in is one flat grey tile."""
    centres, halves, colours = [], [], []
    for c in cells:
        foot = 0.3 * c["side"]
        x, y = c["centre"]
        worst = c["worst"]
        if not np.isfinite(worst):
            centres.append((x, y, floor_z + 0.001))
            halves.append((foot, foot, 0.001))
            colours.append(NOT_SEEN)
            continue
        level, z = 0.0, floor_z
        top = min(worst, BAR_CAP_MM)
        while level < top - 1e-9:
            step = min(VOXEL_MM, top - level)
            h = VOXEL_M * step / VOXEL_MM
            gap = min(0.0012, 0.25 * h)
            centres.append((x, y, z + h / 2))
            halves.append((foot, foot, max(h / 2 - gap / 2, 1e-4)))
            level += step
            colours.append(tuple(error_colours(level)[0]))
            z += h
    return np.array(centres).reshape(-1, 3), np.array(halves).reshape(-1, 3), np.array(colours, np.uint8).reshape(-1, 3)


def _values(metrics: Metrics | None) -> dict[str, float]:
    return dict(zip(metrics.names, (float(v) for v in metrics.values))) if metrics is not None else {}


def _mm(value: float | None, digits: int = 2) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{value:.{digits}f} mm"


def _px(value: float | None) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{value:.2f} px"


# ── the renderer ─────────────────────────────────────────────────────────────────────────────────────────────────


def log(
    rec: Any,
    arm_links: list[MeshResource] | None = None,
    camera: CameraInfo | None = None,
    camera_pose: TransformStamped | None = None,
    camera_truth: TransformStamped | None = None,
    stops: PointCloud | None = None,
    felt: PointCloud | None = None,
    seen: PointCloud | None = None,
    belt_map: PointCloud | None = None,
    summary: Metrics | None = None,
    arm_poses: list[TransformStamped] | None = None,
    joint_state: JointState | None = None,
    image: Image | None = None,
    detected: FiducialArray | None = None,
    reprojected: FiducialArray | None = None,
    left_out: FiducialArray | None = None,
    stop: Metrics | None = None,
) -> None:
    draw = drawing(rec)
    scene = inner(rec)
    memo = state(rec).memory.setdefault(KEY, {"links": [], "count": 0, "stops": None, "names": [], "belt_z": None,
                                              "camera": None, "pose": None, "truth": None, "summary": {},
                                              "styled": False, "framed": False, "side": None})  # fmt: skip
    if not memo["styled"]:
        _style(scene)
        memo["styled"] = True
    # the camera: the fitted one through the stock views, the truth as a faint frustum of the same intrinsics
    if camera_pose is not None:
        robot_msg_viz.log(camera_pose, CAMERA, recording=draw)
        memo["pose"] = camera_pose
    if camera is not None:
        robot_msg_viz.log(camera, CAMERA, recording=draw)
        memo["camera"] = camera
    if camera_truth is not None:
        memo["truth"] = camera_truth
        _truth(scene, camera_truth, memo["camera"])
    if arm_links:
        _arm_links(scene, arm_links, memo)
    belt_z = _belt_height(belt_map, felt, seen)
    if belt_z is not None:
        memo["belt_z"] = belt_z
    _belt(scene, felt, seen, belt_map)
    if stops is not None:
        _stops(scene, stops, memo)
    if summary is not None:
        memo["summary"] = _values(summary)
        scene.log(f"{KEY}/verdict", rr.TextDocument(_verdict(memo), media_type="text/markdown"), static=True)
    # one stop
    if arm_poses:
        _poses(rec, arm_poses, memo)
    if image is not None:
        robot_msg_viz.log(image, CAMERA, recording=draw)
        if not memo["framed"]:  # the picture in the pinhole's image frame, so the camera view shows it under the marks
            scene.log(f"image/{CAMERA}", rr.CoordinateFrame(f"tf#/world/{CAMERA}/image"), static=True)
            memo["framed"] = True
    if any(x is not None for x in (detected, reprojected, left_out, stop)):
        _stop(rec, draw, memo, image, detected, reprojected, left_out, stop, joint_state)


def _style(scene: Any) -> None:
    for name, colour, label in (("fit", REPROJECTED, "the fit on all stops"),
                                ("left_out", LEFT_OUT, "left out one stop at a time"),
                                ("truth", TRUTH_LINE, "truth (sim)"), ("limit", (230, 80, 70), "limit")):  # fmt: skip
        scene.log(f"{KEY}/error_mm/{name}", rr.SeriesLines(colors=[colour], names=[label], widths=[1.5]),
                  rr.SeriesPoints(colors=[colour], names=[label], marker_sizes=[3.5]), static=True)  # fmt: skip
    scene.log(f"{KEY}/facing_deg/facing", rr.SeriesLines(colors=[FACING], names=["facing away from the camera"]),
              rr.SeriesPoints(colors=[FACING], names=["facing away from the camera"], marker_sizes=[3.5]), static=True)


def _truth(scene: Any, truth: TransformStamped, camera: CameraInfo | None) -> None:
    """WHY not the stock TransformStamped view: its triad and name label would sit on the fitted camera's (they are
    a millimetre apart), so the truth is only its frustum, faint."""
    tf = truth.transform
    scene.log(f"world/{TRUTH}", rr.Transform3D(translation=tf.translation.as_array(),
                                                quaternion=rr.Quaternion(xyzw=tf.rotation.as_array())), static=True)
    if camera is not None:
        scene.log(f"world/{TRUTH}/image", rr.Pinhole(image_from_camera=np.asarray(camera.k), width=camera.width,
                                                       height=camera.height, image_plane_distance=0.4,
                                                       color=(*TRUTH_LINE, 140), line_width=0.0015), static=True)


def _local(filename: str) -> Path:
    return Path(filename.removeprefix("file://"))


def _arm_links(scene: Any, links: list[MeshResource], memo: dict[str, Any]) -> None:
    for link in links:
        path = _local(link.filename)
        name = part(path.stem)
        if name in memo["links"]:
            continue
        memo["links"].append(name)
        scale = np.array([link.scale.x, link.scale.y, link.scale.z])
        if path.suffix.lower() == ".glb":
            try:
                verts, tris, cols = bm.read_glb(path)
            except (ValueError, KeyError, IndexError, struct.error):  # a GLB read_glb cannot parse: Rerun's loader
                verts = None
            if verts is not None:
                verts = verts * scale
                scene.log(f"world/arm/{name}/mesh", rr.Mesh3D(vertex_positions=verts, triangle_indices=tris,
                                                                vertex_normals=bm.vertex_normals(verts, tris),
                                                                vertex_colors=cols), static=True)  # fmt: skip
                continue
        scene.log(f"world/arm/{name}/mesh", rr.Transform3D(scale=scale), rr.Asset3D(path=path), static=True)


def _poses(rec: Any, poses: list[TransformStamped], memo: dict[str, Any]) -> None:
    links = memo["links"]
    for i, pose in enumerate(poses):
        name = part(pose.child_frame_id)
        if links and name not in links and i < len(links):
            name = links[i]
        tf = pose.transform
        rec.log(f"world/arm/{name}", rr.Transform3D(translation=tf.translation.as_array(),
                                                     quaternion=rr.Quaternion(xyzw=tf.rotation.as_array())))


def _belt_height(*clouds: PointCloud | None) -> float | None:
    for cloud in clouds:
        if cloud is not None and len(cloud.points):
            return float(np.median(np.asarray(cloud.points)[:, 2]))
    return None


def _spacing(points: np.ndarray) -> float:
    p = np.asarray(points, float)[:400, :2]
    if len(p) < 2:
        return 0.02
    gaps = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(gaps, np.inf)
    return float(np.median(gaps.min(axis=1)))


def _belt(scene: Any, felt: PointCloud | None, seen: PointCloud | None, belt_map: PointCloud | None) -> None:
    if seen is not None:
        pts = np.asarray(seen.points)
        if len(pts) > 20_000:  # WHY: enough to show the surface; a full camera cloud makes the page slow
            pts = pts[np.random.default_rng(0).choice(len(pts), 20_000, replace=False)]
        scene.log("world/belt/seen", rr.Points3D(pts, colors=[SEEN], radii=0.0015), static=True)
    if belt_map is not None:
        dev = channel(belt_map, "deviation_mm")
        pts = np.asarray(belt_map.points)
        dev = np.full(len(pts), np.nan) if dev is None else dev
        scene.log("world/belt/map", rr.Points3D(pts, colors=error_colours(dev), radii=0.35 * _spacing(pts),
                                                labels=[f"felt − seen {d:+.2f} mm" for d in dev], show_labels=False),
                  static=True)  # fmt: skip
    if felt is not None:
        dev = channel(felt, "felt_minus_seen_mm")
        pts = np.asarray(felt.points)
        dev = np.full(len(pts), np.nan) if dev is None else dev
        scene.log("world/belt/felt", rr.Points3D(pts + [0.0, 0.0, 0.004], colors=error_colours(dev), radii=0.007,
                                                 labels=[f"touch {i + 1}: felt − seen {d:+.2f} mm"
                                                         for i, d in enumerate(dev)], show_labels=False),
                  static=True)  # fmt: skip
        scene.log("world/belt/felt_rings", rr.Points3D(pts + [0.0, 0.0, 0.002], colors=[(235, 235, 235)], radii=0.0095),
                  static=True)  # fmt: skip


def _stops(scene: Any, stops: PointCloud, memo: dict[str, Any]) -> None:
    pts = np.asarray(stops.points, float)
    names = stop_names(stops)
    memo["stops"], memo["names"] = stops, names
    err, _ = error_of(stops)
    fit, facing, truth = channel(stops, "fit_mm"), channel(stops, "facing_deg"), channel(stops, "truth_mm")
    labels = []
    for i, name in enumerate(names):
        text = f"{name}: " + ("not seen" if not np.isfinite(err[i]) else f"{err[i]:.2f} mm")
        if fit is not None and np.isfinite(fit[i]):
            text += f" (fit {fit[i]:.2f} mm)"
        if truth is not None and np.isfinite(truth[i]):
            text += f" · truth {truth[i]:.2f} mm"
        if facing is not None and np.isfinite(facing[i]):
            text += f" · facing {facing[i]:.0f}°"
        labels.append(text)
    scene.log("world/stops/points", rr.Points3D(pts, colors=error_colours(err), radii=0.007, labels=labels,
                                                show_labels=False), static=True)  # fmt: skip
    floor = memo["belt_z"] if memo["belt_z"] is not None else float(pts[:, 2].min()) - 0.1
    cells = xy_cells(pts, err)
    centres, halves, colours = bar_voxels(cells, floor)
    scene.log("world/stops/bars", rr.Boxes3D(centers=centres, half_sizes=halves, colors=colours, fill_mode="solid"),
              static=True)  # fmt: skip
    # WHY one label (the worst cell's): a label per bar piles up over a dense grid; every bar's number is on hover
    tops, texts = [], []
    for c in cells:
        height = VOXEL_M * min(c["worst"], BAR_CAP_MM) / VOXEL_MM if np.isfinite(c["worst"]) else 0.002
        tops.append((*c["centre"], floor + height + 0.006))
        names_in = ", ".join(names[i] for i in c["members"])
        texts.append((f"{c['worst']:.2f} mm" if np.isfinite(c["worst"]) else "not seen") + f" ({names_in})")
    scene.log("world/stops/bars/hover", rr.Points3D(tops, radii=0.004, colors=[(0, 0, 0, 0)], labels=texts,
                                                    show_labels=False), static=True)  # fmt: skip
    worst = [i for i, c in enumerate(cells) if np.isfinite(c["worst"])]
    if worst:
        i = max(worst, key=lambda j: cells[j]["worst"])
        scene.log("world/stops/bars/worst", rr.Points3D([tops[i]], radii=0.001, colors=[(235, 235, 235)],
                                                        labels=[f"worst cell {texts[i]}"], show_labels=True),
                  static=True)  # fmt: skip
    # the drop lines tie each stop to its cell's bar
    scene.log("world/stops/drops", rr.LineStrips3D([[p, (p[0], p[1], floor)] for p in pts], colors=[(90, 90, 90)],
                                                   radii=0.0006), static=True)  # fmt: skip


def _verdict(memo: dict[str, Any]) -> str:
    v = dict(memo["summary"])
    lines = []
    passed = v.pop("passed", None)
    seen, total = v.pop("stops_seen", None), v.pop("stops", None)
    if total is None and memo["stops"] is not None:
        total = float(len(memo["stops"].points))
    gates = []
    for name, limit in (("left_out_p95_mm", "left_out_limit_mm"), ("belt_worst_mm", "belt_limit_mm")):
        if name in v and limit in v:
            gates.append((name, v[name] <= v[limit]))
    if passed is not None:
        colour = "Green" if passed >= 0.5 else "Red"
        failed = [n for n, ok in gates if not ok]
        named = {"left_out_p95_mm": "left out one stop at a time (p95)", "belt_worst_mm": "the belt (worst felt − seen)"}
        why = ("every gate passed" if passed >= 0.5 else
               ("over the limit: " + ", ".join(named[n] for n in failed) if failed else "the calibration's own gate failed"))
        lines.append(f"## {colour}: {why}")
    else:
        lines.append("## The fitted camera")
    if "left_out_p95_mm" in v:
        lines.append(f"A pick lands within **{v['left_out_p95_mm']:.2f} mm** of where the camera puts it, 95 times in "
                     "100. (\"Left out\": each stop predicted by a fit that left it out, one stop at a time.)")
    if seen is not None:
        lines.append(f"The camera saw the marker at **{int(seen)}" + (f" of {int(total)}" if total is not None else "")
                     + "** stops.")
    rows = [("left out, RMS", "left_out_rms_mm", None),
            ("left out, p95", "left_out_p95_mm", "left_out_limit_mm"),
            ("belt, worst felt − seen", "belt_worst_mm", "belt_limit_mm"),
            ("truth (sim), worst on the belt", "truth_at_belt_max_mm", None)]  # fmt: skip
    table = ["", "| | measured | limit |", "|---|---:|---:|"]
    used = set()
    for label, key, limit in rows:
        if key in v:
            table.append(f"| {label} | {_mm(v[key])} | {_mm(v.get(limit)) if limit else ''} |")
            used |= {key, limit}
    if memo["pose"] is not None and memo["truth"] is not None:
        fit, truth = memo["pose"].transform.to_matrix(), memo["truth"].transform.to_matrix()
        delta = np.linalg.inv(truth) @ fit
        angle = math.degrees(math.acos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1.0, 1.0)))
        table.append(f"| fitted vs true camera (sim) | {1e3 * np.linalg.norm(delta[:3, 3]):.2f} mm, {angle:.3f}° | |")
    others = [k for k in v if k not in used]
    table += [f"| {k} | {v[k]:.4g} | |" for k in others]
    if len(table) > 3:
        lines += table
    lines += ["", f"**Colour** (stops, bars, touches, belt map): inferno from 0 mm (dark) to {ERROR_MAX_MM:g} mm "
              "(bright); above stays brightest; grey = the marker was not seen.",
              f"**Bars**: one per xy cell of stops, its worst stop; one voxel per {VOXEL_MM:g} mm "
              f"({100 * VOXEL_M / VOXEL_MM:.0f} cm tall per mm)."]
    return "\n".join(lines)


def _marks(rec: Any, base: str, array: FiducialArray | None, colour: tuple[int, int, int], order: float,
           offset: np.ndarray = np.zeros(2)) -> None:  # noqa: B008
    """A FiducialArray's markers as outlines (the printed top-left corner big), or nothing when it has none.
    WHY not robot_msg_viz's FiducialArray view: it colours a marker by its id, and the three arrays here are one
    marker, told apart only by colour.
    WHY + 0.5: a FiducialDetection's pixels are OpenCV's (a pixel's centre at whole numbers), Rerun's image space puts
    a pixel's top-left corner there."""
    if array is None or not len(array):
        rec.log(base, rr.Clear(recursive=True))
        return
    corners = [np.asarray(d.corners, float) + 0.5 - offset for d in array.detections]
    rec.log(f"{base}/outline", rr.LineStrips2D([np.vstack([c, c[:1]]) for c in corners], colors=[colour], radii=-1.5,
                                               draw_order=order))  # fmt: skip
    rec.log(f"{base}/corners", rr.Points2D(np.vstack(corners), colors=[colour], radii=[-4.0, -2.0, -2.0, -2.0] * len(corners),
                                           draw_order=order))  # fmt: skip


def _closeup(rec: Any, draw: Any, memo: dict[str, Any], image: Image | None, arrays: dict[str, FiducialArray | None]) -> None:
    """The marker up close: a square crop of the picture around it (the same size at every stop, so the view holds
    still), the found outline, and each corner's offset to where each fit puts it, CLOSEUP_X times longer."""
    found = arrays["detected"] if arrays["detected"] is not None and len(arrays["detected"]) else None
    anchor = found or (arrays["reprojected"] if arrays["reprojected"] is not None and len(arrays["reprojected"]) else None)
    if image is None or anchor is None:
        rec.log("image/closeup", rr.Clear(recursive=True))
        return
    corners = np.asarray(anchor.detections[0].corners, float)
    if memo["side"] is None:
        span = float(np.ptp(corners, axis=0).max())
        memo["side"] = int(np.clip(round(2.4 * span), 32, min(image.width, image.height)))
    side = min(memo["side"], image.width, image.height)
    centre = corners.mean(axis=0)
    x0 = int(np.clip(round(centre[0] - side / 2), 0, image.width - side))
    y0 = int(np.clip(round(centre[1] - side / 2), 0, image.height - side))
    robot_msg_viz.log(image.crop(x0, y0, side, side), "closeup", recording=draw)
    offset = np.array([x0, y0], float)
    _marks(rec, "image/closeup/marks/detected", found, DETECTED, 30.0, offset)
    # not seen: the outline where the fit expects the marker, at true scale (there is nothing to draw offsets from)
    _marks(rec, "image/closeup/marks/expected", None if found is not None else anchor, REPROJECTED, 30.0, offset)
    for role, colour in (("reprojected", REPROJECTED), ("left_out", LEFT_OUT)):
        other = arrays[role]
        path = f"image/closeup/marks/{role}"
        if found is None or other is None or not len(other):
            rec.log(path, rr.Clear(recursive=True))
            continue
        starts, vectors = [], []
        for d in found.detections:
            match = next((o for o in other.detections if o.key == d.key), None)
            if match is not None:
                starts.append(np.asarray(d.corners, float) + 0.5 - offset)
                vectors.append((np.asarray(match.corners, float) - np.asarray(d.corners, float)) * CLOSEUP_X)
        if not starts:
            rec.log(path, rr.Clear(recursive=True))
            continue
        rec.log(path, rr.Arrows2D(origins=np.vstack(starts), vectors=np.vstack(vectors), colors=[colour], radii=-2.5,
                                  draw_order=31.0))  # fmt: skip


def _stop(rec: Any, draw: Any, memo: dict[str, Any], image: Image | None, detected: FiducialArray | None,
          reprojected: FiducialArray | None, left_out: FiducialArray | None, stop: Metrics | None,
          joint_state: JointState | None) -> None:
    v = _values(stop)
    index = int(v["index"]) if "index" in v and np.isfinite(v["index"]) else memo["count"]
    memo["count"] = index + 1
    names = memo["names"]
    name = names[index] if index < len(names) else f"stop {index + 1}"
    total = len(names) or None
    seen = (len(detected) > 0) if detected is not None else np.isfinite(v.get("fit_px", np.nan))
    # the picture: found (green) under the fit without this stop (orange) under the fit on all stops (cyan)
    arrays = {"detected": detected, "reprojected": reprojected, "left_out": left_out}
    for order, (role, colour) in enumerate(_ROLES):
        _marks(rec, f"world/{CAMERA}/image/marker/{role}", arrays[role], colour, 30.0 + order)
    _closeup(rec, draw, memo, image, arrays)
    # this stop in 3D: a ring around it and its name
    stops = memo["stops"]
    if stops is not None and index < len(stops.points):
        p = np.asarray(stops.points[index], float)
        a = np.linspace(0, 2 * np.pi, 33)
        rec.log("world/stops/current", rr.LineStrips3D([np.column_stack([p[0] + 0.016 * np.cos(a), p[1] + 0.016 *
                                                                          np.sin(a), np.full(33, p[2])])],
                                                       colors=[(255, 255, 255)], radii=0.0012))  # fmt: skip
        rec.log("world/stops/current/name", rr.Points3D([p + [0.0, 0.0, 0.03]], radii=0.001, colors=[(255, 255, 255)],
                                                        labels=[name], show_labels=True))  # fmt: skip
    # the plots
    for key, series in (("fit_mm", "fit"), ("left_out_mm", "left_out"), ("truth_mm", "truth")):
        if key in v:
            rec.log(f"{KEY}/error_mm/{series}", rr.Scalars([v[key]]))
    limit = memo["summary"].get("left_out_limit_mm")
    if limit is not None:
        rec.log(f"{KEY}/error_mm/limit", rr.Scalars([limit]))
    if "facing_deg" in v:
        rec.log(f"{KEY}/facing_deg/facing", rr.Scalars([v["facing_deg"]]))
    # the words
    facing = f"facing {v['facing_deg']:.0f}° away" if np.isfinite(v.get("facing_deg", np.nan)) else ""
    if seen:
        line = f"stop {name}: seen, {facing}, left out {_mm(v.get('left_out_mm'))} (fit {_mm(v.get('fit_mm'))}"
        line += f", truth {_mm(v['truth_mm'])})" if "truth_mm" in v else ")"
    else:
        line = f"stop {name}: NOT seen" + (f", {facing}" if facing else "")
    rec.log(f"{KEY}/log", rr.TextLog(line.replace(", ,", ","), level="INFO" if seen else "WARN"))
    rec.log(f"{KEY}/stop", rr.TextDocument(_card(name, index, total, seen, v, detected, joint_state),
                                           media_type="text/markdown"))


def _card(name: str, index: int, total: int | None, seen: bool, v: dict[str, float], detected: FiducialArray | None,
          joint_state: JointState | None) -> str:
    of = f" of {total}" if total else ""
    head = f"## Stop {name} · {index + 1}{of} · " + ("seen" if seen else "**not seen**")
    lines = [head, ""]
    if seen:
        lines += ["| | picture | marker |", "|---|---:|---:|",
                  f"| the fit | {_px(v.get('fit_px'))} | {_mm(v.get('fit_mm'))} |",
                  f"| left out | {_px(v.get('left_out_px'))} | {_mm(v.get('left_out_mm'))} |"]
        if "truth_mm" in v:
            lines.append(f"| truth (sim) | | {_mm(v['truth_mm'])} |")
    else:
        lines.append("The camera did not find the marker here; cyan is where the fit expects it.")
    if np.isfinite(v.get("facing_deg", np.nan)):
        lines += ["", f"The marker faced **{v['facing_deg']:.1f}°** away from the camera."]
    if detected is not None and len(detected):
        d = detected.detections[0]
        lines.append(f"Marker #{d.id} ({d.dictionary.removeprefix('DICT_')}), {float(np.mean(d.side_lengths_px)):.0f} px "
                     "across.")
    if joint_state is not None:
        lines += ["", "Joints: " + " · ".join(f"{n} {math.degrees(float(q)):.1f}°" for n, q in
                                              zip(joint_state.name, joint_state.position))]
    lines += ["", "The fit: on all stops (cyan in the picture). Left out: the fit without this stop (orange). Green: "
              f"the marker as found. Close-up: each corner's offset drawn {CLOSEUP_X:g} times longer."]
    return "\n".join(lines)


def blueprint() -> rrb.Blueprint:
    without = [f"- /world/{CAMERA}/image/{extra}/**" for extra in _IMAGE_PLANE_EXTRAS]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="/world", name="3D · stops and bars by error, 0–1 mm · belt felt vs seen (cyan)",
                    contents=["/world/**", f"/image/{CAMERA}", *without],
                    eye_controls=rrb.EyeControls3D(position=(-0.2, -1.0, 0.9), look_target=(0.48, 0.0, 0.26),
                                                   eye_up=(0.0, 0.0, 1.0)),
                    line_grid=False,
                ),
                rrb.Horizontal(
                    rrb.TextDocumentView(origin=f"/{KEY}/verdict", name="The verdict"),
                    rrb.TextDocumentView(origin=f"/{KEY}/stop", name="This stop"),
                ),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial2DView(
                        origin=f"/world/{CAMERA}/image", name="Camera · found green · fit cyan · left out orange",
                        contents=[f"/world/{CAMERA}/image/marker/**", f"/image/{CAMERA}"],
                    ),
                    rrb.Spatial2DView(origin="/image/closeup", name=f"Up close · offsets × {CLOSEUP_X:g}"),
                    column_shares=[2, 1],
                ),
                rrb.TimeSeriesView(origin=f"/{KEY}/error_mm", name="Error per stop (mm) · the fit on all stops, left "
                                   "out one stop at a time, truth (sim)",
                                   plot_legend=rrb.PlotLegend(corner="LeftTop", visible=True)),
                rrb.TimeSeriesView(origin=f"/{KEY}/facing_deg", name="How far the marker faced away from the camera (°)",
                                   plot_legend=rrb.PlotLegend(visible=False)),
                rrb.TextLogView(origin=f"/{KEY}/log", name="Every stop", columns=rrb.archetypes.TextLogColumns(
                    text_log_columns=[rrb.encodings.TextLogColumn("Body"),
                                      rrb.encodings.TextLogColumn("EntityPath", visible=False),
                                      rrb.encodings.TextLogColumn("LogLevel", visible=False)])),
                row_shares=[3, 2, 1, 1],
            ),
            column_shares=[1, 1],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )  # fmt: skip


# ── the sample: a toy arm, a down-looking camera, 16 stops ───────────────────────────────────────────────────────

TOY_ARM = Path(__file__).resolve().parents[1] / "assets" / "hand_eye_calibration" / "toy_arm"
LINKS = ("base", "turret", "upper_arm", "forearm", "hand")
JOINTS = ("shoulder_yaw", "shoulder_pitch", "elbow", "wrist_pitch")
SHOULDER_Z, UPPER, FORE = 0.30, 0.38, 0.34
MARKER_ID, MARKER_LENGTH = 20, 0.05
MARKER_IN_HAND = np.array([0.045, 0.0, 0.0184])  # the marker's centre on the hand's top face
BELT_Z = 0.10
OPTICAL = "camera_optical_frame"
_BITS = ((1, 0, 1, 1), (0, 1, 0, 0), (1, 1, 0, 1), (0, 0, 1, 0))  # the marker's inner 4 x 4 cells (1 = white)


def _rot(axis: Any, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _pose(rotation: np.ndarray, translation: Any) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, translation
    return m


def _box(centre: Any, half: Any, grey: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A box as 6 faces of 4 vertices each (so every face shades flat), outward-wound triangles."""
    c, h = np.asarray(centre, float), np.asarray(half, float)
    verts, tris = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u, w = [(axis + 1) % 3, (axis + 2) % 3]
            quad = []
            for du, dw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[w] = sign, du, dw
                quad.append(c + p * h)
            base = len(verts)
            verts += quad
            tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]] if sign > 0 else \
                [[base, base + 2, base + 1], [base, base + 3, base + 2]]
    return np.array(verts), np.array(tris), np.full((len(verts), 4), [grey, grey, grey, 255], np.uint8)


def _quad(x0: float, x1: float, y0: float, y1: float, z: float, grey: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return verts, np.array([[0, 1, 2], [0, 2, 3]]), np.full((4, 4), [grey, grey, grey, 255], np.uint8)


def _cylinder(radius: float, z0: float, z1: float, grey: int, n: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([radius * np.cos(a), radius * np.sin(a)])
    verts = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)]),
                       np.column_stack([ring, np.full(n, z1)]), [[0.0, 0.0, z1]]])  # fmt: skip
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, j, n + j], [i, n + j, n + i], [2 * n + i, 2 * n + j, 3 * n]]
    return verts, np.array(tris), np.full((len(verts), 4), [grey, grey, grey, 255], np.uint8)


def _merge(*parts: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, tris, cols, offset = [], [], [], 0
    for v, t, c in parts:
        verts.append(v)
        tris.append(t + offset)
        cols.append(c)
        offset += len(v)
    return np.vstack(verts), np.vstack(tris), np.vstack(cols)


def toy_arm_meshes() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The sample's arm: link name -> (vertices in the link's frame, triangles, RGBA per vertex). Boxes and a
    cylinder; the hand carries a white plate with marker #20 (a 6 x 6 grid: black border, 4 x 4 bits)."""
    marker = [_quad(-0.037, 0.037, -0.037, 0.037, 0.0182, 240)]
    half = MARKER_LENGTH / 2
    marker.append(_quad(-half, half, -half, half, 0.0184, 18))
    cell = MARKER_LENGTH / 6
    for r, row in enumerate(_BITS):
        for c, bit in enumerate(row):
            if bit:
                x0, y1 = -half + (c + 1) * cell, half - (r + 1) * cell
                marker.append(_quad(x0, x0 + cell, y1 - cell, y1, 0.0186, 240))
    shift = np.array([MARKER_IN_HAND[0], MARKER_IN_HAND[1], 0.0])
    marker = [(v + shift, t, col) for v, t, col in marker]
    return {
        "base": _cylinder(0.075, 0.0, 0.20, 70),
        "turret": _box((0.0, 0.0, 0.25), (0.06, 0.065, 0.05), 150),
        "upper_arm": _box((UPPER / 2, 0.0, 0.0), (UPPER / 2 + 0.035, 0.04, 0.035), 205),
        "forearm": _box((FORE / 2, 0.0, 0.0), (FORE / 2 + 0.03, 0.032, 0.03), 205),
        "hand": _merge(_box((MARKER_IN_HAND[0], 0.0, 0.0), (0.06, 0.048, 0.018), 110), *marker),
    }


def glb_bytes(vertices: np.ndarray, triangles: np.ndarray, colours: np.ndarray) -> bytes:
    """One triangle mesh as a binary glTF: POSITION (float), COLOR_0 (normalised bytes), uint32 indices
    (what belt_model.read_glb reads)."""
    pos = np.asarray(vertices, "<f4").tobytes()
    col = np.asarray(colours, "u1").tobytes()
    idx = np.asarray(triangles, "<u4").tobytes()
    blob = pos + col + idx
    v = np.asarray(vertices, float)
    doc = {"asset": {"version": "2.0", "generator": "robot_dashboards hand_eye_calibration toy arm"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
           "buffers": [{"byteLength": len(blob)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                           {"buffer": 0, "byteOffset": len(pos), "byteLength": len(col)},
                           {"buffer": 0, "byteOffset": len(pos) + len(col), "byteLength": len(idx), "target": 34963}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
                          "min": v.min(0).tolist(), "max": v.max(0).tolist()},
                         {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(v), "type": "VEC4"},
                         {"bufferView": 2, "componentType": 5125, "count": int(np.size(triangles)), "type": "SCALAR"}]}  # fmt: skip
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def write_toy_arm(folder: Path = TOY_ARM) -> list[Path]:
    """The sample's arm as one GLB per link (the committed files under assets/ are this function's output)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, mesh in toy_arm_meshes().items():
        path = folder / f"{name}.glb"
        path.write_bytes(glb_bytes(*mesh))
        out.append(path)
    return out


def _fk(q: np.ndarray) -> dict[str, np.ndarray]:
    """Each link's pose in base_link (4 x 4) at joint angles q (yaw, then three pitches; a pitch lifts +x)."""
    yaw = _rot((0, 0, 1), q[0])

    def lift(angle: float) -> np.ndarray:
        return yaw @ _rot((0, 1, 0), -angle)

    elbow = np.array([0.0, 0.0, SHOULDER_Z]) + lift(q[1]) @ [UPPER, 0.0, 0.0]
    wrist = elbow + lift(q[1] + q[2]) @ [FORE, 0.0, 0.0]
    return {"base": np.eye(4), "turret": _pose(yaw, (0, 0, 0)), "upper_arm": _pose(lift(q[1]), (0, 0, SHOULDER_Z)),
            "forearm": _pose(lift(q[1] + q[2]), elbow), "hand": _pose(lift(q[1] + q[2] + q[3]), wrist)}  # fmt: skip


def _ik(marker: np.ndarray, pitch: float) -> np.ndarray:
    """Joint angles that put the marker's centre at ``marker`` with the hand pitched ``pitch`` (elbow up)."""
    yaw = math.atan2(marker[1], marker[0])
    wrist = marker - _rot((0, 0, 1), yaw) @ _rot((0, 1, 0), -pitch) @ MARKER_IN_HAND
    r, z = math.hypot(wrist[0], wrist[1]), wrist[2] - SHOULDER_Z
    elbow = -math.acos(np.clip((r * r + z * z - UPPER**2 - FORE**2) / (2 * UPPER * FORE), -1.0, 1.0))
    shoulder = math.atan2(z, r) + math.atan2(FORE * math.sin(-elbow), UPPER + FORE * math.cos(elbow))
    return np.array([yaw, shoulder, elbow, pitch - shoulder - elbow])


def _project(camera: np.ndarray, k: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """base_link points -> (pixels (OpenCV: a pixel's centre at whole numbers), depth along the optical axis)."""
    local = (np.asarray(points, float) - camera[:3, 3]) @ camera[:3, :3]
    uv = local[:, :2] / local[:, 2:3] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    return uv, local[:, 2]


def _render(camera: np.ndarray, k: np.ndarray, width: int, height: int,
            meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]], supersample: int = 2) -> np.ndarray:
    """A mono picture of base_link triangle meshes: a z-buffer, flat shading lit from above, 2 x supersampled."""
    w, h = width * supersample, height * supersample
    grey = np.full((h, w), 30.0)
    depth = np.full((h, w), np.inf)
    light = np.array([0.25, -0.35, 1.0]) / np.linalg.norm([0.25, -0.35, 1.0])
    for verts, tris, cols in meshes:
        tri = verts[tris]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        shade = cols[tris[:, 0], 0] * (0.45 + 0.55 * np.abs(normal @ light))
        uv, z = _project(camera, k, tri.reshape(-1, 3))
        uv = ((uv + 0.5) * supersample - 0.5).reshape(-1, 3, 2)
        z = z.reshape(-1, 3)
        for (p0, p1, p2), (z0, z1, z2), value in zip(uv, z, shade):
            if min(z0, z1, z2) <= 0.01:
                continue
            x0, x1 = max(int(math.floor(min(p0[0], p1[0], p2[0]))), 0), min(int(math.ceil(max(p0[0], p1[0], p2[0]))), w - 1)
            y0, y1 = max(int(math.floor(min(p0[1], p1[1], p2[1]))), 0), min(int(math.ceil(max(p0[1], p1[1], p2[1]))), h - 1)
            if x0 > x1 or y0 > y1:
                continue
            den = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(den) < 1e-12:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            a = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / den
            b = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / den
            c = 1.0 - a - b
            zz = a * z0 + b * z1 + c * z2
            win = depth[y0:y1 + 1, x0:x1 + 1]
            hit = (a >= 0) & (b >= 0) & (c >= 0) & (zz < win)
            win[hit] = zz[hit]
            grey[y0:y1 + 1, x0:x1 + 1][hit] = value
    small = grey.reshape(height, supersample, width, supersample).mean(axis=(1, 3))
    return np.clip(np.round(small), 0, 255).astype(np.uint8)


def _scene() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The cell around the arm, in base_link: the floor, the belt (ribbed) and its two rails."""
    parts = [_quad(-0.8, 1.8, -1.2, 1.2, 0.0, 45), _quad(0.12, 0.88, -0.2, 0.2, BELT_Z, 105)]
    parts += [_quad(x, x + 0.006, -0.2, 0.2, BELT_Z + 0.0002, 80) for x in np.arange(0.125, 0.875, 0.025)]
    parts += [_box((0.5, s * 0.215, BELT_Z - 0.01), (0.38, 0.012, 0.03), 160) for s in (-1, 1)]
    return parts


@functools.cache
def _ticks() -> list[tuple[float | None, dict[str, Any]]]:
    rng = np.random.default_rng(20)
    w, h, f = 480, 270, 400.0
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    truth = _pose(_rot((0, 1, 0), math.radians(2.0)) @ _rot((1, 0, 0), math.radians(-1.5)) @ np.diag([1.0, -1.0, -1.0]),
                  (0.47, 0.01, BELT_Z + 1.05))  # fmt: skip
    # the fit is off the truth by what the stops cannot show: the arm's base sits a little off its nominal place, and
    # a camera moved the same way explains every stop equally well (so the fit's own error never sees it)
    fit = truth @ _pose(_rot((0.1, 0.15, 1.0), math.radians(0.05)), (0.00018, -0.00012, 0.0002))

    def camera_error(points: np.ndarray) -> np.ndarray:  # base_link points -> where the fitted camera puts them, minus
        local = (np.asarray(points, float) - truth[:3, 3]) @ truth[:3, :3]
        return local @ fit[:3, :3].T + fit[:3, 3] - points

    def arm_error(points: np.ndarray) -> np.ndarray:  # what no rigid camera move explains: the arm droops with reach
        p = np.atleast_2d(points)
        reach = np.linalg.norm(p[:, :2], axis=1)
        radial = p[:, :2] / reach[:, None]
        s = (reach - 0.48) / 0.22
        return np.column_stack([radial * (0.00022 * s)[:, None], -0.0003 * s**2 + 0.0001])

    def real_of(nominal: np.ndarray) -> np.ndarray:  # where the marker really is when the arm's model says `nominal`
        return nominal - camera_error(nominal) + arm_error(nominal)

    # the stops: a 4 x 3 grid at two heights (checkered), then four random ones; r02 turned away (not seen)
    grid = [(x, y, 0.22 if (i + j) % 2 else 0.34) for i, x in enumerate((0.30, 0.43, 0.56, 0.69))
            for j, y in enumerate((-0.15, 0.0, 0.15))]  # fmt: skip
    rand = np.column_stack([rng.uniform(0.32, 0.68, 4), rng.uniform(-0.16, 0.16, 4), rng.uniform(0.2, 0.36, 4)])
    targets = np.vstack([grid, rand])
    kind = np.array([0.0] * len(grid) + [1.0] * len(rand))
    away = len(grid) + 1
    centre = targets[:, :2].mean(axis=0)
    edge = np.linalg.norm(targets[:, :2] - centre, axis=1) / np.linalg.norm(targets[:, :2] - centre, axis=1).max()
    meshes = toy_arm_meshes()
    head = Header(stamp=_STAMP, frame_id="base_link")
    cam_head = Header(stamp=_STAMP, frame_id=OPTICAL)
    scenery = _scene()
    rows, timed = [], []
    for s, target in enumerate(targets):
        t = 3.0 + 4.0 * s
        to_camera = truth[:3, 3] - target
        to_camera /= np.linalg.norm(to_camera)
        yaw = math.atan2(target[1], target[0])
        radial = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        pitch = math.atan2(-(to_camera @ radial), to_camera[2]) + math.radians(rng.normal(0, 3 if kind[s] == 0 else 9))
        if s == away:
            pitch += math.radians(60.0)
        q = _ik(target, pitch)
        poses = _fk(q)
        hand = poses["hand"]
        normal = hand[:3, 2]
        facing = math.degrees(math.acos(np.clip(normal @ to_camera, -1.0, 1.0)))
        corners_hand = np.asarray(marker_object_points(MARKER_LENGTH)) + MARKER_IN_HAND
        nominal = corners_hand @ hand[:3, :3].T + hand[:3, 3]
        real = real_of(nominal) + rng.normal(0, 0.00006, 3)
        found, depth = _project(truth, k, real)
        found = found + rng.normal(0, 0.05, found.shape)
        reproj, _ = _project(fit, k, nominal)
        # the fit without this stop: pulled further the more leverage the stop had (the workspace's edge)
        lo_move = _pose(_rot(rng.normal(size=3), math.radians(0.006 * (0.4 + 2.0 * edge[s] ** 2))),
                        rng.normal(size=3) * 0.00013 * (0.4 + 3.0 * edge[s] ** 2))  # fmt: skip
        lo, _ = _project(fit @ lo_move, k, nominal)
        z = float(depth.mean())
        seen = s != away
        fit_px = float(np.sqrt(((found - reproj) ** 2).sum(axis=1).mean()))
        lo_px = float(np.sqrt(((found - lo) ** 2).sum(axis=1).mean()))
        truth_mm = 1e3 * float(np.linalg.norm(camera_error(real.mean(axis=0, keepdims=True))))
        nan = float("nan")
        row = {"fit_px": fit_px if seen else nan, "fit_mm": fit_px * z / f * 1e3 if seen else nan,
               "left_out_px": lo_px if seen else nan, "left_out_mm": lo_px * z / f * 1e3 if seen else nan,
               "facing_deg": facing, "truth_mm": truth_mm}  # fmt: skip
        rows.append(row)
        world = [(v @ poses[n][:3, :3].T + poses[n][:3, 3], tr, c) for n, (v, tr, c) in meshes.items()]
        picture = _render(truth, k, w, h, scenery + world)
        stamp = Header(stamp=_STAMP + t, frame_id=OPTICAL)

        def array(corners: np.ndarray, stamp: Header = stamp) -> FiducialArray:
            return FiducialArray(header=stamp, detections=(FiducialDetection(
                id=MARKER_ID, dictionary="DICT_4X4_50", corners=corners, marker_length=MARKER_LENGTH),))

        inputs = {
            "arm_poses": [TransformStamped(head, n, Transform.from_matrix(poses[n])) for n in LINKS],
            "joint_state": JointState(name=JOINTS, position=q, velocity=np.zeros(4), header=head),
            "image": Image.from_array(picture, header=stamp),
            "detected": array(found) if seen else FiducialArray(header=stamp),
            "reprojected": array(reproj),
        }
        if seen:
            inputs["left_out"] = array(lo)
        inputs["stop"] = Metrics.from_mapping({**row, "index": float(s)}, header=stamp, path="hand_eye/stop")
        timed.append((t, inputs))
    table = {name: np.array([r[name] for r in rows]) for name in rows[0]}
    stops = PointCloud(points=targets, header=head, channels={"fit_mm": table["fit_mm"], "left_out_mm":
                       table["left_out_mm"], "facing_deg": table["facing_deg"], "truth_mm": table["truth_mm"], "kind": kind})  # fmt: skip
    # the belt: the arm's touches (through its model, so they carry its droop and its base's offset) vs the camera's
    # points (through the fit, which carries the same offset): felt - seen is the droop alone
    def felt_of(real: np.ndarray) -> np.ndarray:
        return real + camera_error(real) - arm_error(real)

    fx, fy = np.meshgrid(np.linspace(0.25, 0.75, 5), (-0.12, 0.0, 0.12))
    touch = np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, BELT_Z)])
    felt_pts = felt_of(touch) + np.column_stack([np.zeros((len(touch), 2)), rng.normal(0, 0.00004, len(touch))])
    felt_minus_seen = (felt_pts[:, 2] - (touch + camera_error(touch))[:, 2]) * 1e3
    gx, gy = np.meshgrid(np.linspace(0.15, 0.85, 29), np.linspace(-0.18, 0.18, 13))
    gxy = np.column_stack([gx.ravel(), gy.ravel()])
    gpts = np.column_stack([gxy, np.full(len(gxy), BELT_Z)])
    deviation = (felt_of(gpts)[:, 2] - (gpts + camera_error(gpts))[:, 2]) * 1e3
    sxy = np.column_stack([rng.uniform(0.13, 0.87, 2500), rng.uniform(-0.195, 0.195, 2500)])
    spts = np.column_stack([sxy, np.full(len(sxy), BELT_Z)])
    seen_pts = spts + camera_error(spts) + np.column_stack([np.zeros((len(sxy), 2)), rng.normal(0, 0.0004, len(sxy))])
    left = table["left_out_mm"][np.isfinite(table["left_out_mm"])]
    summary = {"stops_seen": float(len(left)), "stops": float(len(targets)),
               "left_out_rms_mm": float(np.sqrt((left**2).mean())), "left_out_p95_mm": float(np.percentile(left, 95)),
               "belt_worst_mm": float(np.abs(deviation).max()),
               "truth_at_belt_max_mm": 1e3 * float(np.linalg.norm(camera_error(gpts), axis=1).max()),
               "left_out_limit_mm": 1.0, "belt_limit_mm": 1.0}  # fmt: skip
    summary["passed"] = float(summary["left_out_p95_mm"] <= 1.0 and summary["belt_worst_mm"] <= 1.0)
    static = {
        "arm_links": [MeshResource(filename=str(TOY_ARM / f"{n}.glb")) for n in LINKS],
        "camera": CameraInfo.from_intrinsics(f, f, k[0, 2], k[1, 2], w, h, d=np.zeros(5), header=cam_head),
        "camera_pose": TransformStamped(head, OPTICAL, Transform.from_matrix(fit)),
        "camera_truth": TransformStamped(head, OPTICAL, Transform.from_matrix(truth)),
        "stops": stops,
        "felt": PointCloud(points=felt_pts, header=head, channels={"felt_minus_seen_mm": felt_minus_seen}),
        "seen": PointCloud(points=seen_pts, header=head),
        "belt_map": PointCloud(points=gpts, header=head, channels={"deviation_mm": deviation}),
        "summary": Metrics.from_mapping(summary, header=head, path="hand_eye/summary"),
    }
    return [(None, static), *timed]


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return list(_ticks())


register(Dashboard(
    key=KEY,
    title="Hand-eye calibration",
    category="perception",
    summary="Where did the hand stop for hand-eye calibration, did the camera see the hand's marker there, and how far "
    "off is the fitted camera at each stop and across the workspace? The arm at each stop, the marker as found and "
    "where the fit (and the fit without that stop) puts it, every stop and a bar of voxels per cell coloured by its "
    "error, and the belt felt against seen.",
    consumes=(MeshResource, CameraInfo, TransformStamped, PointCloud, Metrics, JointState, Image, FiducialArray),
    inputs={
        "arm_links": "the arm, one mesh file per link, named by the link (once)",
        "camera": "the camera's intrinsics",
        "camera_pose": "the fitted camera: base_link <- its optical frame",
        "camera_truth": "the true camera (sim only), a faint second frustum",
        "stops": "every stop's marker centre, channels fit_mm, left_out_mm, facing_deg, kind, optional truth_mm",
        "felt": "the arm's touches on the belt, channel felt_minus_seen_mm",
        "seen": "the camera's points on the belt",
        "belt_map": "felt - seen on a grid over the belt, channel deviation_mm",
        "summary": "the verdict: stops_seen, left_out_rms_mm, left_out_p95_mm, belt_worst_mm, passed, ...",
        "arm_poses": "each link's pose at this stop",
        "joint_state": "the joints at this stop",
        "image": "the camera's picture at this stop",
        "detected": "the marker's corners as found (none: not seen)",
        "reprojected": "where the fit on all stops puts them",
        "left_out": "where the fit without this stop puts them",
        "stop": "fit_px, fit_mm, left_out_px, left_out_mm, facing_deg, optional truth_mm, index",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        "ticks = [(None, dict(arm_links=meshes, camera=info, camera_pose=fitted, camera_truth=truth, stops=stops,\n"
        "                     felt=touches, seen=cloud, belt_map=grid, summary=verdict))]\n"
        "for t, s in calibration_stops:                    # one tick per stop, t in seconds\n"
        "    ticks.append((t, dict(arm_poses=s.links, joint_state=s.q, image=s.picture, detected=s.found,\n"
        "                          reprojected=s.fit, left_out=s.left_out, stop=s.numbers)))\n"
        'dash.save("hand_eye.rrd", "hand_eye_calibration", ticks)'
    ),
))  # fmt: skip

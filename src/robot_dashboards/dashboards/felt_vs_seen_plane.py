"""Felt vs seen plane: does the surface the arm FEELS sit where the camera SEES it?

The use case: a flat surface near where the robot works (a conveyor bed, a table) measured twice, by touch (an arm's
probe: joint readings at contact, turned into points through the arm's nominal kinematics) and by a camera (depth
through its hand-eye calibration). Their difference, felt minus seen, is the error a camera-guided pick makes on that
surface, and its shape says which calibration to suspect.

Inputs (all optional except what each view needs; points and planes in the robot's base frame):
- ``rgb`` (sensor.Image), ``camera`` (sensor.CameraInfo), ``camera_pose`` (geometry.TransformStamped: the camera's
  optical frame in base_link, i.e. the hand-eye ESTIMATE the seen points went through);
- ``felt`` (sensor.PointCloud): the touch points, with a ``residual_m`` channel (felt minus seen at each touch);
- ``felt_edges`` / ``seen_edges`` (sensor.PointCloud): the surface's side edges, touched and seen;
- ``seen`` (sensor.PointCloud): the camera's points on the surface;
- ``felt_plane`` / ``seen_plane`` (shape.Plane): a plane fitted to each;
- ``residual`` (sensor.PointCloud): felt minus seen on a grid over the surface, channel ``residual_m``;
- ``summary`` (std.Metrics): the numbers (``offset_m``, ``tilt_x_rad``, ``tilt_y_rad``, ``bend_rms_m``, ``shift_y_m``,
  ``yaw_rad``, ``width_m``, ``residual_p95_m``, ``touches``, ``seen_points``; optional ``expected.<name>`` for a
  simulation's hidden truth, shown beside each number). With ``tolerance_m`` in it the page is a TOLERANCE page: every
  felt-minus-seen colour is the dental deviation scale (below), and ``within``, ``median_m``, ``worst_m``,
  ``map_within_frac`` are read as the point-by-point verdict;
- ``seen_at_felt`` (sensor.PointCloud): POINT BY POINT, the seen surface under each touch (same order as ``felt``; the
  camera's own pixels around that spot, channel ``n_seen``), so each touch has its own felt-minus-seen gap; ``felt``
  may carry a ``name`` channel (str) for the callouts.

Views:
- 3D: the camera's frustum and picture, the seen cloud and edges (cyan), the touches coloured by residual and the
  touched edges (orange), each fitted plane's outline, and the residual as a heat field on the surface; a tolerance page
  numbers every touch ("1 · t35 · -2.08 mm") and draws its gap to the seen surface;
- the camera: its picture with the same 3D content projected through the hand-eye estimate (Rerun's 3D-in-2D);
- the residual from above (inferno: dark = felt BELOW seen, bright = felt ABOVE), every touch marked; on a tolerance
  page the DEVIATION MAP: each cell of the seen surface coloured by felt plane minus seen, the touches numbered;
- point by point (tolerance page): a cross-section along a path through every touch, the seen surface against the felt
  plane, each touch with a numbered callout of its own felt-minus-seen (panel (d) of a dental-scan deviation report);
- the numbers, each with what it can and cannot blame: a rigid camera error moves a plane rigidly, so the bend and the
  width are the arm's own signature, while offset, tilt, shift and yaw are a sum of both.

The dental deviation scale (Zach, 2026-12-02, his reference: a dental scan's comparison map): GREEN inside the
tolerance, then stepped warm colours (yellow -> red) for felt ABOVE seen and cool ones (cyan -> navy) for felt BELOW,
fixed at +-3x the tolerance so two pages compare by colour. WHY diverging and not inferno here: the question is "inside
the band or not, and which way out", which a sequential ramp cannot show; inferno stays for the untoleranced page.

Static figures for reports: ``figures(inputs, points_png, map_png)`` draws the same two views with matplotlib (lazy
import). ``inputs_from_comparison(result)`` turns robot_skills' ``compare_felt_seen`` result (plain JSON) into these
inputs, so a caller never builds the messages by hand.

Prior art: Klipper's bed_mesh (a probed surface as a heat map), the detection_3d dashboard's projected 3D in the
camera view, dental scan deviation maps (Geomagic Control X-style colour maps with a tolerance band and callouts).
Angles in degrees on screen; data stays SI.

Sample: a down-looking camera 1.3 m over a 0.4 m belt; the felt points carry a 1.5 mm offset and a 0.05 deg tilt, on a
tolerance page of 1 mm (so every touch is out of it, on the warm side).
"""

from __future__ import annotations

import functools
import math
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import robot_msg_viz
from robot_msgs.geometry import Transform, TransformStamped
from robot_msgs.sensor import CameraInfo, Image, PointCloud
from robot_msgs.shape import Plane
from robot_msgs.std import Header, Metrics

from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import drawing, inner

KEY = "felt_vs_seen_plane"
CAMERA = "camera"
FELT, SEEN = (230, 120, 20), (40, 190, 220)
_IMAGE_PLANE_EXTRAS = ("image/grid", "image/uv", "image/principal_point")
_TF_EXTRAS = ("name", "link", "parent")
_STAMP = 1_764_590_400.0  # 2025-12-01 12:00 UTC: the sample's one moment


def inferno(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Matplotlib's inferno, sampled at 9 stops (uint8 rgb); values outside [low, high] clamp."""
    stops = np.array([[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51],
                      [249, 140, 10], [249, 201, 50], [252, 255, 164]], float)  # fmt: skip
    s = np.clip((np.asarray(values, float) - low) / max(high - low, 1e-12), 0.0, 1.0) * (len(stops) - 1)
    i = np.minimum(s.astype(int), len(stops) - 2)
    f = (s - i)[..., None]
    return np.round(stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


# the dental scale's colours: four steps out from the tolerance to 3x it, then a fifth for everything beyond
_WARM = np.array([[250, 230, 30], [250, 190, 20], [248, 140, 20], [236, 84, 22], [190, 20, 20]], float)
_COOL = np.array([[40, 215, 235], [60, 160, 245], [40, 100, 235], [30, 55, 175], [12, 25, 100]], float)
_GREEN = np.array([60, 200, 80], float)
SCALE_STEPS = 4  # steps between the tolerance and the scale's end (3x the tolerance)


def dental_edges(tolerance: float, limit: float | None = None) -> np.ndarray:
    """The scale's band edges on one side: tolerance, ..., limit (default 3x the tolerance), SCALE_STEPS steps."""
    limit = 3.0 * tolerance if limit is None else limit
    return np.linspace(tolerance, limit, SCALE_STEPS + 1)


def dental(values: np.ndarray, tolerance: float, limit: float | None = None) -> np.ndarray:
    """Stepped diverging colours (uint8 rgb): green inside +-tolerance, warm steps above, cool below, the last step past
    the limit. NaN is grey."""
    v = np.asarray(values, float)
    edges = dental_edges(tolerance, limit)
    step = np.clip(np.searchsorted(edges, np.abs(v), side="right") - 1, 0, SCALE_STEPS)  # 0 = first step out
    out = np.where((v > 0)[..., None], _WARM[step], _COOL[step])
    out = np.where((np.abs(v) <= tolerance)[..., None], _GREEN, out)
    out = np.where(np.isnan(v)[..., None], 150.0, out)
    return out.astype(np.uint8)


def _span(*arrays: np.ndarray) -> tuple[float, float]:
    """The colour range: the residuals' own min..max, at least 0.2 mm wide. WHY not symmetric about zero: a residual
    that is all offset (the common case) would then use only the top of the ramp and its pattern would vanish."""
    values = np.concatenate([np.ravel(a) for a in arrays if a is not None and len(a)] or [np.zeros(1)])
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    mid, half = 0.5 * (low + high), max(0.5 * (high - low), 1e-4)
    return mid - half, mid + half


def _outline(plane: Plane, xy_box: tuple[float, float, float, float], n: int = 5) -> list[np.ndarray]:
    """The plane over an x-y box as a rectangle plus an n x n grid of lines (z from the plane equation)."""
    x0, x1, y0, y1 = xy_box
    a, b, c, d = plane.coef

    def z(x, y):
        return -(a * x + b * y + d) / c

    lines = []
    for x in np.linspace(x0, x1, n):
        ys = np.linspace(y0, y1, 20)
        lines.append(np.column_stack([np.full_like(ys, x), ys, z(x, ys)]))
    for y in np.linspace(y0, y1, n):
        xs = np.linspace(x0, x1, 20)
        lines.append(np.column_stack([xs, np.full_like(xs, y), z(xs, y)]))
    return lines


def log(
    rec: Any,
    rgb: Image | None = None,
    camera: CameraInfo | None = None,
    camera_pose: TransformStamped | None = None,
    felt: PointCloud | None = None,
    felt_edges: PointCloud | None = None,
    seen: PointCloud | None = None,
    seen_edges: PointCloud | None = None,
    felt_plane: Plane | None = None,
    seen_plane: Plane | None = None,
    residual: PointCloud | None = None,
    summary: Metrics | None = None,
    seen_at_felt: PointCloud | None = None,
) -> None:
    draw = drawing(rec)
    tolerance = _tolerance(summary)
    if tolerance is not None:
        _log_tolerance(rec, draw, tolerance, rgb, camera, camera_pose, felt, seen, felt_plane, seen_plane, residual,
                       summary, seen_at_felt)
        for name, cloud, colour in (("seen/edges", seen_edges, SEEN), ("felt/edges", felt_edges, FELT)):
            if cloud is not None:
                draw.log(f"world/{name}", rr.Points3D(np.asarray(cloud.points), colors=[colour], radii=0.004))
        return
    if camera_pose is not None:
        robot_msg_viz.log(camera_pose, CAMERA, recording=draw)
    if camera is not None:
        robot_msg_viz.log(camera, CAMERA, recording=draw)
    if rgb is not None:
        robot_msg_viz.log(rgb, CAMERA, recording=draw)
        # the picture in the pinhole's image frame, so the camera view shows it under the projected 3D
        inner(rec).log(f"image/{CAMERA}", rr.CoordinateFrame(f"tf#/world/{CAMERA}/image"), static=True)
    felt_r = np.asarray(felt.channels["residual_m"], float) if felt is not None and "residual_m" in felt.channels else None
    grid_r = np.asarray(residual.channels["residual_m"], float) if residual is not None else None
    low, high = _span(felt_r, grid_r)
    if seen is not None:
        pts = np.asarray(seen.points)
        if len(pts) > 40_000:  # WHY: enough to show the surface; a full 1280 x 720 cloud makes the page slow
            pts = pts[np.random.default_rng(0).choice(len(pts), 40_000, replace=False)]
        draw.log("world/seen/points", rr.Points3D(pts, colors=[SEEN], radii=0.0012))
    for name, cloud, colour in (("seen/edges", seen_edges, SEEN), ("felt/edges", felt_edges, FELT)):
        if cloud is not None:
            draw.log(f"world/{name}", rr.Points3D(np.asarray(cloud.points), colors=[colour], radii=0.004))
    if felt is not None:
        pts = np.asarray(felt.points)
        colours = inferno(felt_r, low, high) if felt_r is not None else [FELT]
        labels = [f"{1e3 * r:+.2f} mm" for r in felt_r] if felt_r is not None else None
        draw.log("world/felt/touches", rr.Points3D(pts, colors=colours, radii=0.006, labels=labels,
                                                   show_labels=False))
        draw.log("world/felt/rings", rr.Points3D(pts, colors=[FELT], radii=0.009))
    box = None
    for cloud in (residual, felt):
        if cloud is not None and len(cloud):
            p = np.asarray(cloud.points)
            box = (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
            break
    for name, plane, colour in (("felt/plane", felt_plane, FELT), ("seen/plane", seen_plane, SEEN)):
        if plane is not None and box is not None:
            draw.log(f"world/{name}", rr.LineStrips3D(_outline(plane, box), colors=[colour], radii=0.0008))
    if residual is not None:
        pts = np.asarray(residual.points)
        draw.log("world/residual", rr.Points3D(pts, colors=inferno(grid_r, low, high), radii=0.0035))
        draw.log(f"{KEY}/from_above", rr.Image(_from_above(pts, grid_r, felt, low, high)))
    if summary is not None:
        draw.log(f"{KEY}/numbers", rr.TextDocument(_numbers(summary, low, high), media_type="text/markdown"))


# ── the tolerance page: the dental deviation scale, point by point and the deviation map ─────────────────────────────

SECTION_EXAGGERATION = 10.0  # the cross-section's heights are drawn 10x: a 2 mm gap over a 300 mm belt is otherwise flat
_PIN_M = 0.03  # the 3D callout pin above each touch
# WHY labels in light grey on their own points: Rerun draws a label in its point's colour, and the scale's navy end is
# unreadable on the viewer's dark background; the coloured marker sits under it
_LABEL = [235, 235, 235]


def _tolerance(summary: Metrics | None) -> float | None:
    if summary is None or "tolerance_m" not in summary.names:
        return None
    value = float(summary["tolerance_m"])
    return value if math.isfinite(value) and value > 0 else None


def _names(felt: PointCloud) -> list[str]:
    if "name" in felt.channels:
        return [str(n) for n in felt.channels["name"]]
    return [f"touch {i + 1}" for i in range(len(felt))]


def _callouts(felt: PointCloud | None) -> list[str]:
    """``1 · t35 · -2.08 mm`` per touch (number, name, felt minus seen)."""
    if felt is None:
        return []
    gaps = np.asarray(felt.channels["residual_m"], float) if "residual_m" in felt.channels else np.full(len(felt), np.nan)
    return [f"{i + 1} · {name} · {1e3 * g:+.2f} mm" for i, (name, g) in enumerate(zip(_names(felt), gaps))]


def section_path(felt_xy: np.ndarray, extend: float = 0.04, step: float = 0.002) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A path through every touch (ordered along their main direction, extended ``extend`` past both ends), sampled every
    ``step``: (xy samples (N,2), distance along the path at each sample (N,), each touch's distance along it)."""
    xy = np.asarray(felt_xy, float).reshape(-1, 2)
    if len(xy) == 1:
        axis = np.array([1.0, 0.0])
    else:
        axis = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
    order = np.argsort((xy - xy.mean(0)) @ axis)
    knots = xy[order]
    knots = np.vstack([knots[0] - extend * axis, knots, knots[-1] + extend * axis])
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    s = np.arange(0.0, lengths[-1] + 1e-9, step)
    samples = np.column_stack([np.interp(s, lengths, knots[:, 0]), np.interp(s, lengths, knots[:, 1])])
    at_touch = np.empty(len(xy))
    at_touch[order] = lengths[1:-1]
    return samples, s, at_touch


def section_profile(residual: PointCloud, samples: np.ndarray, cell: float | None = None) -> np.ndarray:
    """The seen surface relative to the felt plane (m, + = seen ABOVE the felt plane) at each path sample: minus the map's
    felt-minus-seen at the nearest map cell, NaN where no cell is within one cell size."""
    xy = np.asarray(residual.points, float)[:, :2]
    values = np.asarray(residual.channels["residual_m"], float)
    if cell is None:
        gaps = np.diff(np.unique(np.round(xy[:, 0], 6)))
        cell = float(np.median(gaps)) if len(gaps) else 0.005
    out = np.full(len(samples), np.nan)
    for i in range(0, len(samples), 128):
        d2 = ((samples[i:i + 128, None, :] - xy[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        near = d2[np.arange(len(j)), j] <= cell ** 2
        out[i:i + 128] = np.where(near, -values[j], np.nan)
    return out


def _log_tolerance(rec, draw, tolerance, rgb, camera, camera_pose, felt, seen, felt_plane, seen_plane, residual, summary,
                   seen_at_felt) -> None:
    """The tolerance page (``summary`` carries ``tolerance_m``): the dental scale everywhere, numbered touches, the
    point-by-point cross-section and the deviation map from above."""
    tol_mm = 1e3 * tolerance
    if camera_pose is not None:
        robot_msg_viz.log(camera_pose, CAMERA, recording=draw)
    if camera is not None:
        robot_msg_viz.log(camera, CAMERA, recording=draw)
    if rgb is not None:
        robot_msg_viz.log(rgb, CAMERA, recording=draw)
        inner(rec).log(f"image/{CAMERA}", rr.CoordinateFrame(f"tf#/world/{CAMERA}/image"), static=True)
    if residual is not None:
        pts = np.asarray(residual.points)
        mm = 1e3 * np.asarray(residual.channels["residual_m"], float)
        draw.log("world/residual", rr.Points3D(pts, colors=dental(mm, tol_mm), radii=0.0022))
    if seen is not None:
        pts = np.asarray(seen.points)
        if len(pts) > 40_000:  # WHY: enough to show the surface; a full frame makes the page slow
            pts = pts[np.random.default_rng(0).choice(len(pts), 40_000, replace=False)]
        draw.log("world/seen/points", rr.Points3D(pts, colors=[SEEN], radii=0.0006))
    labels = _callouts(felt)
    if felt is not None:
        pts = np.asarray(felt.points, float)
        gaps = 1e3 * np.asarray(felt.channels.get("residual_m", np.full(len(pts), np.nan)), float)
        colours = dental(gaps, tol_mm)
        draw.log("world/felt/touches", rr.Points3D(pts, colors=colours, radii=0.004))
        draw.log("world/felt/rings", rr.Points3D(pts, colors=[FELT], radii=0.0065))
        # a pin up from each touch with its numbered callout on top (the gap itself is mm, too small to see at this scale)
        tops = pts + np.array([0.0, 0.0, _PIN_M])
        draw.log("world/felt/callouts", rr.LineStrips3D(np.stack([pts, tops], axis=1), colors=colours, radii=0.0008))
        draw.log("world/felt/callouts/tops", rr.Points3D(tops, colors=colours, radii=0.0025))
        draw.log("world/felt/callouts/labels", rr.Points3D(tops, colors=[_LABEL], radii=0.0001, labels=labels, show_labels=True))
        if seen_at_felt is not None:
            feet = np.asarray(seen_at_felt.points, float)
            draw.log("world/seen/at_touches", rr.Points3D(feet, colors=[SEEN], radii=0.003))
            draw.log("world/felt/gaps", rr.LineStrips3D(np.stack([pts, feet], axis=1), colors=colours, radii=0.0012))
    box = None
    for cloud in (residual, felt):
        if cloud is not None and len(cloud):
            p = np.asarray(cloud.points)
            box = (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
            break
    for name, plane, colour in (("felt/plane", felt_plane, FELT), ("seen/plane", seen_plane, SEEN)):
        if plane is not None and box is not None:
            draw.log(f"world/{name}", rr.LineStrips3D(_outline(plane, box), colors=[colour], radii=0.0006))
    if residual is not None:
        _log_map(draw, residual, felt, labels, tol_mm)
    if felt is not None and residual is not None:
        _log_section(draw, residual, felt, labels, tol_mm)
    if residual is not None:
        _log_scale(draw, residual, tol_mm)
    draw.log(f"{KEY}/numbers", rr.TextDocument(_point_table(felt, seen_at_felt, summary, tol_mm), media_type="text/markdown"))


def _log_map(draw, residual: PointCloud, felt: PointCloud | None, labels: list[str], tol_mm: float) -> None:
    """From above, in mm: x right = base x, up = base y (Rerun's 2D y points down, so y is flipped)."""
    pts = np.asarray(residual.points, float)
    mm = 1e3 * np.asarray(residual.channels["residual_m"], float)
    gaps = np.diff(np.unique(np.round(pts[:, 0], 6)))
    half = 0.5e3 * (float(np.median(gaps)) if len(gaps) else 0.005)
    # WHY discs and not boxes: Rerun 0.40's Boxes2D draws outlines only; discs 1.45x the half cell overlap into a solid map
    draw.log(f"{KEY}/from_above/cells", rr.Points2D(np.column_stack([1e3 * pts[:, 0], -1e3 * pts[:, 1]]),
                                                    radii=1.45 * half, colors=dental(mm, tol_mm), draw_order=-10))
    if felt is not None:
        fp = np.asarray(felt.points, float)
        uv = np.column_stack([1e3 * fp[:, 0], -1e3 * fp[:, 1]])
        gap = 1e3 * np.asarray(felt.channels.get("residual_m", np.full(len(fp), np.nan)), float)
        if len(fp) >= 3:
            draw.log(f"{KEY}/from_above/touch_outline", rr.LineStrips2D([np.vstack([uv, uv[:1]])], colors=[[255, 255, 255]],
                                                                        radii=0.8))
        draw.log(f"{KEY}/from_above/touches", rr.Points2D(uv, colors=dental(gap, tol_mm), radii=4.0))
        draw.log(f"{KEY}/from_above/touch_labels", rr.Points2D(uv + np.array([0.0, 9.0]), colors=[_LABEL], radii=0.01,
                                                               labels=labels, show_labels=True))
        draw.log(f"{KEY}/from_above/touch_rings", rr.Points2D(uv, colors=[[20, 20, 20]], radii=5.5, draw_order=-1))


def _log_section(draw, residual: PointCloud, felt: PointCloud, labels: list[str], tol_mm: float) -> None:
    """Point by point along a path through every touch: x = mm along the path, up = height x SECTION_EXAGGERATION."""
    fp = np.asarray(felt.points, float)
    samples, s, at_touch = section_path(fp[:, :2])
    profile_mm = 1e3 * section_profile(residual, samples)
    k = SECTION_EXAGGERATION
    ok = np.isfinite(profile_mm)
    sx = 1e3 * s
    band = np.array([[sx[0], -k * tol_mm], [sx[-1], -k * tol_mm], [sx[-1], k * tol_mm], [sx[0], k * tol_mm], [sx[0], -k * tol_mm]])
    draw.log(f"{KEY}/section/tolerance_band", rr.LineStrips2D([band], colors=[_GREEN.astype(np.uint8)], radii=0.4))
    draw.log(f"{KEY}/section/felt_plane", rr.LineStrips2D([[[sx[0], 0.0], [sx[-1], 0.0]]], colors=[FELT], radii=0.8,
                                                          labels=["felt plane (through the touches)"], show_labels=True))
    draw.log(f"{KEY}/section/seen", rr.Points2D(np.column_stack([sx[ok], -k * profile_mm[ok]]),
                                                colors=dental(-profile_mm[ok], tol_mm), radii=1.2))
    gap = 1e3 * np.asarray(felt.channels.get("residual_m", np.full(len(fp), np.nan)), float)
    colours = dental(gap, tol_mm)
    tx = 1e3 * at_touch
    # felt point at its height off the felt plane (0 for a plane through 3 touches); the seen surface under it at -gap
    felt_h = np.zeros(len(fp))
    draw.log(f"{KEY}/section/gaps", rr.LineStrips2D([[[x, -k * h], [x, -k * (h - g)]] for x, h, g in zip(tx, felt_h, gap)],
                                                    colors=colours, radii=1.0))
    draw.log(f"{KEY}/section/seen_at_touches", rr.Points2D(np.column_stack([tx, -k * (felt_h - gap)]), colors=[SEEN], radii=2.5))
    lift = k * max(3.0 * tol_mm, float(np.nanmax(np.abs(gap))) if len(gap) else 0.0) + 25.0
    rank = np.argsort(np.argsort(tx))  # alternate the callouts' heights along the path, so neighbours never overlap
    levels = 2 if len(tx) <= 6 else 4
    tops = np.column_stack([tx, np.full(len(tx), -lift) - 30.0 * (rank % levels)])
    draw.log(f"{KEY}/section/leaders", rr.LineStrips2D([[[x, -k * h], top] for x, h, top in zip(tx, felt_h, tops)],
                                                       colors=[[90, 90, 90]], radii=0.3))
    draw.log(f"{KEY}/section/touches", rr.Points2D(np.column_stack([tx, -k * felt_h]), colors=colours, radii=3.0))
    draw.log(f"{KEY}/section/callout_marks", rr.Points2D(tops, colors=colours, radii=3.0))
    draw.log(f"{KEY}/section/callouts", rr.Points2D(tops - np.array([0.0, 8.0]), colors=[_LABEL], radii=0.01, labels=labels,
                                                    show_labels=True))


def _log_scale(draw, residual: PointCloud, tol_mm: float) -> None:
    """The scale as labelled swatches beside the map, in its mm coordinates, warm on top (as the reference's bar)."""
    pts = np.asarray(residual.points, float)
    right, top, bottom = 1e3 * pts[:, 0].max(), -1e3 * pts[:, 1].max(), -1e3 * pts[:, 1].min()
    edges = dental_edges(tol_mm)
    rows = [(f"> {edges[-1]:+.1f} mm", edges[-1] + 1)]
    rows += [(f"{edges[i]:+.1f} to {edges[i + 1]:+.1f} mm", 0.5 * (edges[i] + edges[i + 1])) for i in range(SCALE_STEPS)][::-1]
    rows += [(f"within ±{tol_mm:.1f} mm", 0.0)]
    rows += [(f"{-edges[i + 1]:+.1f} to {-edges[i]:+.1f} mm", -0.5 * (edges[i] + edges[i + 1])) for i in range(SCALE_STEPS)]
    rows += [(f"< {-edges[-1]:+.1f} mm", -edges[-1] - 1)]
    pitch = (bottom - top) / len(rows)
    centers = np.array([[right + 25.0, top + pitch * (i + 0.5)] for i in range(len(rows))])
    draw.log(f"{KEY}/from_above/scale/swatches", rr.Points2D(centers, radii=0.42 * pitch,
                                                             colors=dental([v for _, v in rows], tol_mm)))
    draw.log(f"{KEY}/from_above/scale/labels", rr.Points2D(centers + np.array([55.0, 0.0]), radii=0.01, colors=[_LABEL],
                                                           labels=[label for label, _ in rows], show_labels=True))
    # an invisible corner so the view's fit holds the labels, which Rerun draws centred on their points
    draw.log(f"{KEY}/from_above/scale/frame", rr.Points2D([[right + 115.0, top]], radii=0.01, colors=[[0, 0, 0, 0]]))


def _point_table(felt: PointCloud | None, seen_at_felt: PointCloud | None, summary: Metrics, tol_mm: float) -> str:
    values = dict(zip(summary.names, (float(v) for v in summary.values)))
    gaps_all = (1e3 * np.asarray(felt.channels["residual_m"], float) if felt is not None and "residual_m" in felt.channels
                else np.zeros(0))
    n = int(values.get("touches", len(gaps_all)))
    within = int(values["within"]) if "within" in values else int(np.sum(np.abs(gaps_all) <= tol_mm))
    worst = 1e3 * values["worst_m"] if "worst_m" in values else (float(gaps_all[np.argmax(np.abs(gaps_all))]) if len(gaps_all) else math.nan)
    median = 1e3 * values["median_m"] if "median_m" in values else (float(np.median(gaps_all)) if len(gaps_all) else math.nan)
    lead = (f"**{within} of {n} touches are within ±{tol_mm:.1f} mm of where the camera sees the surface** "
            f"(worst {worst:+.2f} mm, median {median:+.2f} mm; + = the arm felt it ABOVE where the camera sees it, − = below).")
    lines = [lead, "", "| # | touch | felt − seen | within? | seen points under it |", "|---:|---|---:|:---:|---:|"]
    if felt is not None:
        gaps = 1e3 * np.asarray(felt.channels.get("residual_m", np.full(len(felt), np.nan)), float)
        counts = (np.asarray(seen_at_felt.channels["n_seen"]) if seen_at_felt is not None and "n_seen" in seen_at_felt.channels
                  else [None] * len(felt))
        for i, (name, g, c) in enumerate(zip(_names(felt), gaps, counts)):
            ok = "yes" if abs(g) <= tol_mm else "**no**"
            used = "the seen plane" if c is not None and int(c) == 0 else ("–" if c is None else f"{int(c):,}")
            lines.append(f"| {i + 1} | {name} | {g:+.2f} mm | {ok} | {used} |")
    frac = values.get("map_within_frac")
    if frac is not None and math.isfinite(frac):
        lines += ["", f"**Deviation map:** {100 * frac:.0f} % of the seen belt is within ±{tol_mm:.1f} mm of the felt plane "
                  "(the plane through the touches; outside their outline it is extrapolated)."]
    edges = dental_edges(tol_mm)
    lines += ["", f"Colour: green within ±{tol_mm:.1f} mm; yellow → red as the arm feels the belt ABOVE the camera's, "
              f"cyan → navy BELOW, in steps of {edges[1] - edges[0]:.1f} mm to ±{edges[-1]:.1f} mm (fixed scale). "
              f"Cross-section heights ×{SECTION_EXAGGERATION:.0f}."]
    blame = _blame_table(values)
    if blame:
        lines += ["", "**Plane against plane**, and what each number can blame:", "", *blame, "", _RIGID]
    return "\n".join(lines)


def _from_above(pts: np.ndarray, values: np.ndarray, felt: PointCloud | None, low: float, high: float) -> np.ndarray:
    """The residual grid as a top-down picture (x right = along travel, y up), 8 px per grid cell, touches in white."""
    xs, ys = np.unique(np.round(pts[:, 0], 6)), np.unique(np.round(pts[:, 1], 6))
    cell = 8
    img = np.zeros((len(ys) * cell, len(xs) * cell, 3), np.uint8)
    ix = np.searchsorted(xs, np.round(pts[:, 0], 6))
    iy = len(ys) - 1 - np.searchsorted(ys, np.round(pts[:, 1], 6))
    colours = inferno(values, low, high)
    for i, j, c in zip(iy, ix, colours):
        img[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = c
    if felt is not None and len(xs) > 1 and len(ys) > 1:
        for x, y, _ in np.asarray(felt.points):
            u = int(round((x - xs[0]) / (xs[-1] - xs[0]) * (len(xs) - 1) * cell + cell / 2))
            v = int(round((ys[-1] - y) / (ys[-1] - ys[0]) * (len(ys) - 1) * cell + cell / 2))
            img[max(v - 3, 0):v + 4, max(u - 1, 0):u + 2] = 255
            img[max(v - 1, 0):v + 2, max(u - 3, 0):u + 4] = 255
    return img


# what each number can blame: (label, metric, unit scale, unit, camera error makes it?, arm error makes it?)
_ROWS = (
    ("offset at the centre", "offset_m", 1e3, "mm", "yes", "yes"),
    ("tilt about x", "tilt_x_rad", 180 / math.pi, "°", "yes", "yes"),
    ("tilt about y", "tilt_y_rad", 180 / math.pi, "°", "yes", "yes"),
    ("lateral shift", "shift_y_m", 1e3, "mm", "yes", "yes"),
    ("yaw", "yaw_rad", 180 / math.pi, "°", "yes", "yes"),
    ("width", "width_m", 1e3, "mm", "**no**", "yes"),
    ("bend (plane removed, RMS)", "bend_rms_m", 1e3, "mm", "**no**", "yes"),
)


_RIGID = ("A rigid camera error moves the whole plane rigidly: it can make every row but the width and the "
          "bend. So a width or bend above the noise is the arm's own (kinematic) error; the other rows are a sum "
          "of both and one flat surface cannot split them.")


def _blame_table(values: dict[str, float]) -> list[str]:
    """The plane-vs-plane numbers with what each can blame (empty when the summary carries none of them)."""
    if not any(key in values for _, key, *_ in _ROWS):
        return []
    expected = any(k.startswith("expected.") for k in values)
    head = "| felt − seen | measured |" + (" truth |" if expected else "") + " camera error makes it? | arm error makes it? |"
    lines = [head, "|---|---:|" + ("---:|" if expected else "") + "---|---|"]
    for label, key, scale, unit, cam, arm in _ROWS:
        if key not in values:
            continue
        row = f"| {label} | {values[key] * scale:+.3f} {unit} |"
        if expected:
            e = values.get(f"expected.{key}")
            row += f" {e * scale:+.3f} {unit} |" if e is not None else " – |"
        lines.append(row + f" {cam} | {arm} |")
    return lines


def _numbers(summary: Metrics, low: float, high: float) -> str:
    values = dict(zip(summary.names, (float(v) for v in summary.values)))
    lines = _blame_table(values)
    p95 = values.get("residual_p95_m")
    lead = []
    if p95 is not None:
        lead.append(f"**A camera-guided pick on this surface lands within {p95 * 1e3:.2f} mm of it** (p95 of "
                    f"|felt − seen| over {int(values.get('touches', 0))} touches; "
                    f"{int(values.get('seen_points', 0)):,} seen points).")
    lead.append("")
    tail = ["", f"Colour: inferno from {low * 1e3:+.2f} mm (dark) to {high * 1e3:+.2f} mm (bright); + means the arm "
            "feels the surface ABOVE where the camera sees it.",
            "", _RIGID]
    return "\n".join(lead + lines + tail)


def framing(**inputs: Any) -> rrb.EyeControls3D | None:
    """The 3D eye on the record: looking at the map (else the touches) from the -y side, a little above and to +x, back
    far enough to hold it. None without either (the fixed eye then, framed on the sample)."""
    cloud = inputs.get("residual") if inputs.get("residual") is not None else inputs.get("felt")
    if cloud is None or not len(cloud):
        return None
    p = np.asarray(cloud.points, float)
    centre = p.mean(axis=0)
    span = max(float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])), 0.15)
    position = centre + span * np.array([0.35, -1.25, 0.85])
    return rrb.EyeControls3D(position=tuple(float(v) for v in position), look_target=tuple(float(v) for v in centre),
                             eye_up=(0.0, 0.0, 1.0))


def save(path: str | Path, inputs: dict[str, Any]) -> Path:
    """An .rrd of ``inputs`` with the layout inside, the 3D eye framed on them (``framing``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(f"robot_dashboards_{KEY}")
    rec.save(str(path))
    rec.send_blueprint(blueprint(framing(**inputs)), make_active=True, make_default=True)
    log(rec, **inputs)
    rec.flush()
    rec.disconnect()
    return path


def blueprint(eye: rrb.EyeControls3D | None = None) -> rrb.Blueprint:
    without = [f"- /world/{CAMERA}/{extra}/**" for extra in _IMAGE_PLANE_EXTRAS]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Tabs(
                    rrb.Spatial3DView(
                        origin="/world", name="3D · felt (orange rings) vs seen, numbered touches",
                        contents=["/world/**", *without],
                        eye_controls=eye or rrb.EyeControls3D(
                            position=(-0.55, -1.45, 0.95), look_target=(0.45, 0.0, 0.2), eye_up=(0.0, 0.0, 1.0)
                        ),
                    ),
                    rrb.Spatial2DView(
                        origin=f"/world/{CAMERA}/image", name="camera · felt and seen projected through the hand-eye",
                        contents=["/world/**", "- /world/seen/points/**", "- /world/residual/**", f"/image/{CAMERA}",
                                  *without, *[f"- /world/{CAMERA}/{extra}/**" for extra in _TF_EXTRAS]],
                        defaults=[rr.Image.from_fields(magnification_filter="Linear")],
                    ),
                ),
                rrb.TextDocumentView(origin=f"/{KEY}/numbers", name="felt − seen in numbers, point by point"),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Spatial2DView(origin=f"/{KEY}/section",
                                  name=f"point by point · cross-section through every touch (heights ×{SECTION_EXAGGERATION:.0f})"),
                rrb.Spatial2DView(origin=f"/{KEY}/from_above",
                                  name="deviation map from above · felt plane − seen, mm (base x right, y up) · scale on the right"),
                row_shares=[2, 3],
            ),
            column_shares=[1, 1],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )  # fmt: skip


# ── the sample: a down-looking camera over a belt, the felt plane 1.5 mm high and tilted 0.05 deg ───────────────


@functools.cache
def _inputs() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    w, h, f = 640, 360, 460.0
    optical = "camera_color_optical_frame"
    camera = CameraInfo.from_intrinsics(f, f, (w - 1) / 2, (h - 1) / 2, w, h, d=np.zeros(5),
                                        header=Header(stamp=_STAMP, frame_id=optical))
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down, image x along base x
    pose[:3, 3] = (0.45, 0.0, 1.15)
    z_belt = -0.15

    def surface(x, y):
        return z_belt + 0.0005 * (x - 0.45) - 0.0003 * y

    # the picture: a ribbed belt (|y| < 0.2) over a dark floor
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = 0.45 + (u - (w - 1) / 2) / f * (1.15 - z_belt)
    y = -(v - (h - 1) / 2) / f * (1.15 - z_belt)
    on = np.abs(y) < 0.2
    grey = np.where(on, 0.45 + 0.05 * np.cos(2 * np.pi * x / 0.025), 0.17)
    rgb = (np.repeat(grey[..., None], 3, 2) * 255).astype(np.uint8)
    xs, ys = np.meshgrid(np.linspace(0.27, 0.63, 4), np.linspace(-0.15, 0.15, 4))
    felt_xy = np.column_stack([xs.ravel(), ys.ravel()])
    felt_extra = 0.0015 + math.tan(math.radians(0.05)) * felt_xy[:, 1]
    felt_z = surface(felt_xy[:, 0], felt_xy[:, 1]) + felt_extra + rng.normal(0, 2e-5, len(felt_xy))
    seen_xy = np.column_stack([rng.uniform(0.15, 0.75, 6000), rng.uniform(-0.19, 0.19, 6000)])
    seen_z = surface(seen_xy[:, 0], seen_xy[:, 1]) + rng.normal(0, 0.002, len(seen_xy))
    gx, gy = np.meshgrid(np.linspace(0.25, 0.65, 21), np.linspace(-0.17, 0.17, 15))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    grid_r = 0.0015 + math.tan(math.radians(0.05)) * grid[:, 1]
    edge_x = np.linspace(0.27, 0.6, 4)
    base = Header(stamp=_STAMP, frame_id="base_link")
    seen_ex = np.linspace(0.2, 0.7, 12)
    return {
        "camera_pose": TransformStamped(base, optical, Transform.from_matrix(pose)),
        "camera": camera,
        "rgb": Image.from_array(rgb, header=Header(stamp=_STAMP, frame_id=optical)),
        "seen": PointCloud(points=np.column_stack([seen_xy, seen_z]), header=base),
        "seen_edges": PointCloud(points=np.vstack([np.column_stack([seen_ex, np.full(12, s * 0.2), np.full(12, z_belt)])
                                                   for s in (1, -1)]), header=base),
        "felt": PointCloud(points=np.column_stack([felt_xy, felt_z]), header=base,
                           channels={"residual_m": felt_extra, "name": np.array([f"p{i + 1}" for i in range(len(felt_xy))])}),
        "felt_edges": PointCloud(points=np.vstack([np.column_stack([edge_x, np.full(4, s * 0.2006), np.full(4, z_belt)])
                                                   for s in (1, -1)]), header=base),
        "felt_plane": Plane.from_point_normal((0.45, 0.0, z_belt + 0.0015), (-0.0005, 0.0003 - 0.00087, 1.0)),
        "seen_plane": Plane.from_point_normal((0.45, 0.0, z_belt), (-0.0005, 0.0003, 1.0)),
        "residual": PointCloud(points=np.column_stack([grid, surface(grid[:, 0], grid[:, 1])]),
                               channels={"residual_m": grid_r}, header=base),
        "summary": Metrics.from_mapping({"offset_m": 0.0015, "tilt_x_rad": math.radians(0.05), "tilt_y_rad": 0.0,
                                         "bend_rms_m": 0.0, "shift_y_m": 0.0, "yaw_rad": 0.0, "width_m": 0.0012,
                                         "residual_p95_m": float(np.percentile(np.abs(felt_extra), 95)),
                                         "touches": 16.0, "seen_points": 6000.0, "tolerance_m": 0.001},
                                        header=base, path="sample.bed"),
        "seen_at_felt": PointCloud(points=np.column_stack([felt_xy, felt_z - felt_extra]), header=base,
                                   channels={"n_seen": np.full(len(felt_xy), 120)}),
    }  # fmt: skip


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    inputs = _inputs()
    order = ("camera_pose", "camera", "rgb", "seen", "seen_edges", "felt", "felt_edges", "felt_plane", "seen_plane",
             "residual", "summary", "seen_at_felt")
    return [(None, {name: inputs[name] for name in order})]


# ── robot_skills' compare_felt_seen result -> these inputs, and the same two views as static figures ───────────────


def inputs_from_comparison(result: dict[str, Any], *, stamp: float = 0.0, frame_id: str = "base_link",
                           seen: PointCloud | None = None, seen_plane: Plane | None = None) -> dict[str, Any]:
    """The tolerance page's inputs from a ``compare_felt_seen`` result (plain JSON: points, felt_plane, map, summary).
    Map cells sit on the seen surface: z = the felt plane's z at the cell minus the cell's felt-minus-seen."""
    header = Header(stamp=stamp, frame_id=frame_id)
    rows = result["points"]
    out: dict[str, Any] = {}
    if rows:
        out["felt"] = PointCloud(points=np.array([r["xyz_base_m"] for r in rows], float), header=header,
                                 channels={"residual_m": 1e-3 * np.array([r["felt_minus_seen_mm"] for r in rows], float),
                                           "name": np.array([str(r["name"]) for r in rows])})
        out["seen_at_felt"] = PointCloud(points=np.array([r["seen_xyz_base_m"] for r in rows], float), header=header,
                                         channels={"n_seen": np.array([int(r["n_seen"]) for r in rows])})
    plane = result.get("felt_plane")
    if plane is not None:
        out["felt_plane"] = Plane.from_point_normal(tuple(plane["point"]), tuple(plane["normal"]))
        if result.get("map"):
            xy = np.asarray(result["map"]["xy_m"], float).reshape(-1, 2)
            gap = 1e-3 * np.asarray(result["map"]["deviation_mm"], float)
            p, n = np.asarray(plane["point"], float), np.asarray(plane["normal"], float)
            felt_z = p[2] - (n[0] * (xy[:, 0] - p[0]) + n[1] * (xy[:, 1] - p[1])) / n[2]
            out["residual"] = PointCloud(points=np.column_stack([xy, felt_z - gap / n[2]]), header=header,
                                         channels={"residual_m": gap})
    if seen is not None:
        out["seen"] = seen
    if seen_plane is not None:
        out["seen_plane"] = seen_plane
    s = result["summary"]
    numbers = {"tolerance_m": 1e-3 * s["tolerance_m"] if "tolerance_m" in s else 1e-3 * s["tolerance_mm"],
               "touches": float(s["n_points"]), "within": float(s["within"])}
    for key, name in (("median_mm", "median_m"), ("worst_mm", "worst_m")):
        if s.get(key) is not None:
            numbers[name] = 1e-3 * s[key]
    if s.get("map_within_frac") is not None:
        numbers["map_within_frac"] = s["map_within_frac"]
    out["summary"] = Metrics.from_mapping(numbers, header=header, path="felt_vs_seen")
    return out


def _scale_bar(ax, tol_mm: float) -> None:
    """The dental colour bar (as the reference's: stepped, warm on top, labelled at the band edges)."""
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    edges = dental_edges(tol_mm)
    bounds = np.r_[-edges[::-1] - (edges[1] - edges[0]), -edges[::-1], edges, edges[-1] + (edges[1] - edges[0])]
    bounds = np.unique(bounds)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ax.add_patch(Rectangle((0, lo), 1, hi - lo, color=dental(np.array([0.5 * (lo + hi)]), tol_mm)[0] / 255.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(bounds[0], bounds[-1])
    ax.set_xticks([])
    ax.yaxis.tick_right()
    ax.set_yticks(np.r_[-edges[::-1], edges])
    ax.set_yticklabels([f"{v:+.1f}" for v in np.r_[-edges[::-1], edges]])
    ax.set_title("felt − seen,\nmm", fontsize=8)


def figures(inputs: dict[str, Any], points_png: str | None = None, map_png: str | None = None, *, title: str = "",
            dpi: int = 130) -> list[str]:
    """The tolerance page as two matplotlib PNGs for reports: POINT BY POINT (the cross-section with a numbered callout
    per touch, and the touches from above) and the DEVIATION MAP (the seen surface coloured by felt plane minus seen,
    the dental scale, the touches numbered). Returns the paths written."""
    import matplotlib  # noqa: PLC0415  (matplotlib is robot_msgs' plot extra; only the static figures need it)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    summary, felt, residual = inputs["summary"], inputs.get("felt"), inputs.get("residual")
    tol_mm = 1e3 * (_tolerance(summary) or 0.001)
    names = _names(felt) if felt is not None else []
    fp = np.asarray(felt.points, float) if felt is not None else np.zeros((0, 3))
    gap = 1e3 * np.asarray(felt.channels["residual_m"], float) if felt is not None else np.zeros(0)
    cols = dental(gap, tol_mm) / 255.0
    lines = _point_table(felt, inputs.get("seen_at_felt"), summary, tol_mm).split("\n")
    headline = lines[0].replace("**", "")
    written = []

    if points_png and felt is not None:
        fig = plt.figure(figsize=(13, 8.2), dpi=dpi)
        grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.6, 1])
        ax = fig.add_subplot(grid[0, :])
        if residual is not None:
            samples, s, at_touch = section_path(fp[:, :2])
            prof = 1e3 * section_profile(residual, samples)
            ok = np.isfinite(prof)
            ax.scatter(1e3 * s[ok], prof[ok], c=dental(-prof[ok], tol_mm) / 255.0, s=9, lw=0, zorder=2,
                       label="the seen belt along the path (camera), coloured by felt − seen")
            ax.plot(1e3 * s[ok], prof[ok], color="#555555", lw=0.6, zorder=1)
        else:
            at_touch = np.arange(len(fp)) * 50.0 / 1e3
            s = at_touch
        sx = 1e3 * np.asarray(s)
        ax.axhspan(-tol_mm, tol_mm, color=_GREEN / 255.0, alpha=0.14, lw=0, label=f"within ±{tol_mm:.1f} mm")
        ax.axhline(0, color=np.array(FELT) / 255.0, lw=2, label="the felt plane (through the touches)")
        top = max(3.0 * tol_mm, float(np.nanmax(np.abs(gap)))) * 1.25
        rank = np.argsort(np.argsort(at_touch))
        for i, (x, g, c) in enumerate(zip(1e3 * at_touch, gap, cols)):
            ax.plot([x, x], [0, -g], color=c, lw=3, solid_capstyle="butt", zorder=4)
            ax.scatter([x], [0], s=110, color=c, edgecolor=np.array(FELT) / 255.0, lw=2.5, zorder=5)
            ax.scatter([x], [-g], s=40, color=np.array(SEEN) / 255.0, edgecolor="black", zorder=5)
            y_box = top * (0.92 if rank[i] % 2 == 0 else 0.70)
            ax.annotate(f"{i + 1}  {names[i]}\n{g:+.2f} mm", xy=(x, 0), xytext=(x, y_box), ha="center", va="center",
                        fontsize=10, bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=c, lw=2),
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8), zorder=6)
        ax.set_ylim(-top * 1.05, top * 1.12)
        ax.set_xlim(sx.min(), sx.max())
        ax.set_xlabel("along a path through every touch, mm")
        ax.set_ylabel("height relative to the felt plane, mm\n(the camera's belt above (+) or below (−) it)")
        ax.set_title("POINT BY POINT: each touch (big dot, filled with its colour on the scale) against the camera's belt "
                     "right under it (small cyan dot); the bar is felt − seen", fontsize=10)
        ax.legend(loc="lower left", fontsize=8, ncol=2)
        ax.grid(alpha=0.25)
        top_ax = fig.add_subplot(grid[1, 0])
        if residual is not None:
            rp = np.asarray(residual.points, float)
            top_ax.scatter(1e3 * rp[:, 0], 1e3 * rp[:, 1], c="#d9d9d9", s=6, lw=0, marker="s")
            top_ax.plot(1e3 * samples[:, 0], 1e3 * samples[:, 1], color="#888888", lw=1, ls="--", label="the cross-section's path")
        top_ax.scatter(1e3 * fp[:, 0], 1e3 * fp[:, 1], s=120, color=cols, edgecolor="black", zorder=4)
        for i, (x, y, g) in enumerate(zip(1e3 * fp[:, 0], 1e3 * fp[:, 1], gap)):
            top_ax.annotate(f"{i + 1}  {g:+.2f}", (x, y), xytext=(10, 10 if i % 2 == 0 else -16), textcoords="offset points",
                            fontsize=9, bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=cols[i], lw=1.5))
        top_ax.set_aspect("equal")
        top_ax.set_xlabel("arm base x, mm")
        top_ax.set_ylabel("arm base y, mm")
        top_ax.set_title("from above: where each touch is", fontsize=10)
        top_ax.legend(loc="lower left", fontsize=8)
        top_ax.grid(alpha=0.25)
        text_ax = fig.add_subplot(grid[1, 1])
        text_ax.axis("off")
        rows = [ln for ln in lines if ln.startswith("| ") and not ln.startswith("| #")]
        cells = [[c.strip().replace("**", "") for c in r.strip("|").split("|")] for r in rows]
        if cells:
            table = text_ax.table(cellText=cells, colLabels=["#", "touch", "felt − seen", "within?", "seen points"],
                                  loc="upper center", cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.5)
            for i, c in enumerate(cols):
                table[i + 1, 2].set_facecolor(np.r_[c, 0.45])
        text_ax.text(0.5, 0.12, "+ = the arm felt the belt ABOVE where the camera sees it\n− = below "
                     "(a camera-guided pick stops short of it)", ha="center", fontsize=9, transform=text_ax.transAxes)
        fig.suptitle((title + "\n" if title else "") + "\n".join(textwrap.wrap(headline, 130)), fontsize=11)
        fig.tight_layout()
        fig.savefig(points_png)
        plt.close(fig)
        written.append(str(points_png))

    if map_png and residual is not None:
        rp = np.asarray(residual.points, float)
        mm = 1e3 * np.asarray(residual.channels["residual_m"], float)
        xs, ys = np.unique(np.round(rp[:, 0], 6)), np.unique(np.round(rp[:, 1], 6))
        img = np.full((len(ys), len(xs), 3), 1.0)
        ix = np.searchsorted(xs, np.round(rp[:, 0], 6))
        iy = np.searchsorted(ys, np.round(rp[:, 1], 6))
        img[iy, ix] = dental(mm, tol_mm) / 255.0
        cell = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.005
        fig = plt.figure(figsize=(13, 6.6), dpi=dpi)
        grid = fig.add_gridspec(1, 2, width_ratios=[30, 1])
        ax = fig.add_subplot(grid[0, 0])
        ax.imshow(img, origin="lower", interpolation="nearest",
                  extent=(1e3 * (xs[0] - cell / 2), 1e3 * (xs[-1] + cell / 2), 1e3 * (ys[0] - cell / 2), 1e3 * (ys[-1] + cell / 2)))
        if len(fp) >= 3:
            ring = np.vstack([fp[:, :2], fp[:1, :2]]) * 1e3
            ax.plot(ring[:, 0], ring[:, 1], color="black", lw=1.2, ls="--",
                    label="the touches' outline: the felt plane is measured inside it, extrapolated outside")
        ax.scatter(1e3 * fp[:, 0], 1e3 * fp[:, 1], s=150, color=cols, edgecolor="black", lw=1.5, zorder=4)
        for i, (x, y, g) in enumerate(zip(1e3 * fp[:, 0], 1e3 * fp[:, 1], gap)):
            ax.annotate(f"{i + 1}  {names[i]}  {g:+.2f} mm", (x, y), xytext=(12, 12 if i % 2 == 0 else -18),
                        textcoords="offset points", fontsize=9, bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="black", lw=0.8))
        frac = dict(zip(summary.names, summary.values)).get("map_within_frac")
        ax.set_xlabel("arm base x, mm")
        ax.set_ylabel("arm base y, mm")
        ax.set_aspect("equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
        ax.set_title("DEVIATION MAP: the camera's belt coloured by the felt plane minus it (each cell: the camera's pixels within "
                     "15 mm)" + (f"; {100 * float(frac):.0f} % within ±{tol_mm:.1f} mm" if frac is not None else "")
                     + "\nnumbers at the touches are POINT BY POINT (the camera's belt right under each touch)", fontsize=10)
        _scale_bar(fig.add_subplot(grid[0, 1]), tol_mm)
        if title:
            fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(map_png)
        plt.close(fig)
        written.append(str(map_png))
    return written



register(Dashboard(
    key=KEY,
    title="Felt vs seen plane",
    category="perception",
    summary="Does the surface the arm feels sit where the camera sees it? Touch points and the camera's cloud of one "
    "flat surface, their residual as a heat map in 3D, in the camera's picture and from above, and which "
    "calibration (camera or arm) each part of it can blame.",
    consumes=(Image, CameraInfo, TransformStamped, PointCloud, Plane, Metrics),
    inputs={
        "rgb": "the camera's picture",
        "camera": "its intrinsics",
        "camera_pose": "the hand-eye estimate: the optical frame in base_link",
        "felt": "touch points (nominal FK of the contact joints), channel residual_m = felt - seen",
        "felt_edges": "touched side edges",
        "seen": "the camera's points on the surface, base_link through the hand-eye estimate",
        "seen_edges": "the surface's side edges found in the picture",
        "felt_plane": "a plane fitted to the touches",
        "seen_plane": "a plane fitted to the seen points",
        "residual": "felt - seen on a grid over the surface, channel residual_m",
        "summary": "the numbers (offset_m, tilt_x_rad, ..., optional expected.<name>; tolerance_m makes it a tolerance page)",
        "seen_at_felt": "point by point: the seen surface under each touch, same order as felt, channel n_seen",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        'dash.show("felt_vs_seen_plane", rgb=frame, camera=info, camera_pose=hand_eye, felt=touches, seen=cloud,\n'
        "          residual=grid, summary=numbers)\n\n"
        "# robot_skills' compare_felt_seen result (point by point + deviation map, a tolerance page):\n"
        "from robot_dashboards.dashboards import felt_vs_seen_plane as fvs\n"
        'dash.show("felt_vs_seen_plane", **fvs.inputs_from_comparison(result))\n'
        'fvs.figures(fvs.inputs_from_comparison(result), "points.png", "map.png")'
    ),
))  # fmt: skip

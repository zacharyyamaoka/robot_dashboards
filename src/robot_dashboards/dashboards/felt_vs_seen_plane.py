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
  simulation's hidden truth, shown beside each number).

Views:
- 3D: the camera's frustum and picture, the seen cloud and edges (cyan), the touches coloured by residual and the
  touched edges (orange), each fitted plane's outline, and the residual as a heat field on the surface;
- the camera: its picture with the same 3D content projected through the hand-eye estimate (Rerun's 3D-in-2D);
- the residual from above (inferno: dark = felt BELOW seen, bright = felt ABOVE), every touch marked;
- the numbers, each with what it can and cannot blame: a rigid camera error moves a plane rigidly, so the bend and the
  width are the arm's own signature, while offset, tilt, shift and yaw are a sum of both.

Prior art: Klipper's bed_mesh (a probed surface as a heat map), the detection_3d dashboard's projected 3D in the
camera view. Angles in degrees on screen; data stays SI.

Sample: a down-looking camera 1.3 m over a 0.4 m belt; the felt points carry a 1.5 mm offset and a 0.05 deg tilt.
"""

from __future__ import annotations

import functools
import math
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
) -> None:
    draw = drawing(rec)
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


def _numbers(summary: Metrics, low: float, high: float) -> str:
    values = dict(zip(summary.names, (float(v) for v in summary.values)))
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
    p95 = values.get("residual_p95_m")
    lead = []
    if p95 is not None:
        lead.append(f"**A camera-guided pick on this surface lands within {p95 * 1e3:.2f} mm of it** (p95 of "
                    f"|felt − seen| over {int(values.get('touches', 0))} touches; "
                    f"{int(values.get('seen_points', 0)):,} seen points).")
    lead.append("")
    tail = ["", f"Colour: inferno from {low * 1e3:+.2f} mm (dark) to {high * 1e3:+.2f} mm (bright); + means the arm "
            "feels the surface ABOVE where the camera sees it.",
            "", "A rigid camera error moves the whole plane rigidly: it can make every row but the width and the "
            "bend. So a width or bend above the noise is the arm's own (kinematic) error; the other rows are a sum "
            "of both and one flat surface cannot split them."]
    return "\n".join(lead + lines + tail)


def blueprint() -> rrb.Blueprint:
    without = [f"- /world/{CAMERA}/{extra}/**" for extra in _IMAGE_PLANE_EXTRAS]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="/world", name="3D · felt (orange) vs seen (cyan), residual on the surface",
                    contents=["/world/**", *without],
                    eye_controls=rrb.EyeControls3D(
                        position=(-0.55, -1.45, 0.95), look_target=(0.45, 0.0, 0.2), eye_up=(0.0, 0.0, 1.0)
                    ),
                ),
                rrb.TextDocumentView(origin=f"/{KEY}/numbers", name="felt − seen in numbers, and what each can blame"),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Spatial2DView(
                    origin=f"/world/{CAMERA}/image", name="camera · felt and seen projected through the hand-eye",
                    contents=["/world/**", "- /world/seen/points/**", f"/image/{CAMERA}", *without,
                              *[f"- /world/{CAMERA}/{extra}/**" for extra in _TF_EXTRAS]],
                    defaults=[rr.Image.from_fields(magnification_filter="Linear")],
                ),
                rrb.Spatial2DView(origin=f"/{KEY}/from_above", name="felt − seen from above · inferno, dark low → bright high"),
                row_shares=[3, 2],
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
        "felt": PointCloud(points=np.column_stack([felt_xy, felt_z]), channels={"residual_m": felt_extra}, header=base),
        "felt_edges": PointCloud(points=np.vstack([np.column_stack([edge_x, np.full(4, s * 0.2006), np.full(4, z_belt)])
                                                   for s in (1, -1)]), header=base),
        "felt_plane": Plane.from_point_normal((0.45, 0.0, z_belt + 0.0015), (-0.0005, 0.0003 - 0.00087, 1.0)),
        "seen_plane": Plane.from_point_normal((0.45, 0.0, z_belt), (-0.0005, 0.0003, 1.0)),
        "residual": PointCloud(points=np.column_stack([grid, surface(grid[:, 0], grid[:, 1])]),
                               channels={"residual_m": grid_r}, header=base),
        "summary": Metrics.from_mapping({"offset_m": 0.0015, "tilt_x_rad": math.radians(0.05), "tilt_y_rad": 0.0,
                                         "bend_rms_m": 0.0, "shift_y_m": 0.0, "yaw_rad": 0.0, "width_m": 0.0012,
                                         "residual_p95_m": float(np.percentile(np.abs(felt_extra), 95)),
                                         "touches": 16.0, "seen_points": 6000.0}, header=base, path="sample.bed"),
    }  # fmt: skip


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    inputs = _inputs()
    order = ("camera_pose", "camera", "rgb", "seen", "seen_edges", "felt", "felt_edges", "felt_plane", "seen_plane",
             "residual", "summary")
    return [(None, {name: inputs[name] for name in order})]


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
        "summary": "the numbers (offset_m, tilt_x_rad, ..., optional expected.<name>)",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        'dash.show("felt_vs_seen_plane", rgb=frame, camera=info, camera_pose=hand_eye, felt=touches, seen=cloud,\n'
        "          residual=grid, summary=numbers)"
    ),
))  # fmt: skip

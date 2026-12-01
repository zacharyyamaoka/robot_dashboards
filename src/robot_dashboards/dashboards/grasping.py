"""Grasping: what does the grasp model propose on each frame, which grasp does the pick take, and how does that change
as the belt moves?

WHY a timeline first (Zach, 2026-12-01): "I like this viewer [the Viser Grasp Viewer] for doing a deep dive, but in
rerun it's more for the entire streaming thing: we want to see how it's changing with time as it continues to predict
new grasps as the images are moving. That's the key difference: in rerun we add the time element." So every input is
one frame of a stream, logged at its capture time (the ``t`` timeline, plus a ``frame`` sequence and, when the
messages carry a stamp, a ``capture_time`` clock), and the plots below the board are the signals only time shows: how
many items and valid grasps, the best and the chosen score, whether the pick target jumped, how long the model took.

Inputs, per frame (every one optional; a tick may carry only some of them):

- ``image`` (sensor.Image, rgb8) and ``depth`` (sensor.Image, 16UC1 mm or 32FC1 m) aligned to it, ``camera``
  (sensor.CameraInfo, their intrinsics) and ``camera_pose`` (geometry.TransformStamped, base_link -> optical frame);
- ``heatmap`` (sensor.Image, 32FC1): the per-pixel grasp score, best over closing yaws, NaN where nothing was scored;
- ``masks`` (sensor.Image, 8UC1 / 16UC1 / mono8): item labels, pixel value ``k`` is the item whose Detection2D.id is
  ``str(k)``, 0 is no item; ``items`` (vision.Detection2DArray): those items (id, class, confidence, box);
- ``grasps`` (tuple of manipulation.GraspPose, in base_link or the camera's frame): every candidate, each with its
  score and ``object_id`` (the item id: give a tracker's id, stable across frames, so "did the pick go to another
  item" means the same item; without ids a jump of more than 25 mm stands in); ``reference`` (tuple of
  GraspPose): a reference planner's grasps, drawn white; ``chosen`` (GraspPose): the grasp the pick takes, drawn
  gold;
- ``cloud`` (sensor.PointCloud in base_link): optional, else the depth is back-projected (at most ~40k points);
- ``metrics`` (std.Metrics): the model's own numbers; a name ending in ``_s`` is a latency, plotted in ms.

The grasp board (the Viser Grasp Viewer's board, Zach 2026-12-01), each tile over the colour image:
(1) colour + item masks, (2) the score heatmap, (3) the best grasp per 20 mm xy cell, (4) the top-1 grasp per
object. Every candidate is also logged (``image/camera/grasps/all``, ``world/grasps/all``), hidden by default: tick it
on in the blueprint panel. Right: the cloud in base_link with each grasp as a parallel-jaw gripper and the camera
frustum, and the depth. Colour = score everywhere on one ramp: inferno, dark purple low, yellow high.

Three tabs (Zach, 2026-12-01: "add 2 more tabs each one focused on a different aspect"): **overview** (the board, 3D,
the time series), **3D** (the scene large, the board's pick tiles beside it) and **over time** (the plots large).

The sample: 10 looks at 2 Hz of a top-down camera over a belt carrying a bottle, a small box, a can and a coffee cup
too wide for the claw (it gets no valid grasp), with dense top-down candidates scored by a small fit / antipodal /
centring rule, a reference grasp per item across its narrow side, and the pick going to the most confident item, so
the target changes twice as the confidences wander and the can leaves the view.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import robot_msg_viz as viz
from robot_msg_viz.views.manipulation import FINGER_DEPTH
from robot_msgs.geometry import Pose, Transform, TransformStamped
from robot_msgs.manipulation import GraspPose
from robot_msgs.sensor import CameraInfo, Image, PointCloud
from robot_msgs.std import Header, Metrics
from robot_msgs.vision import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesis, ObjectHypothesisWithPose

from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import (
    PALETTE,
    Thing,
    bottle,
    box,
    can,
    cup,
    drawing,
    inner,
    look_at,
    render,
    srgb,
    state,
)

KEY = "grasping"
CAMERA, DEPTH = "camera", "depth"
FRAME_TIMELINE, CLOCK_TIMELINE = "frame", "capture_time"
CELL_M = 0.020  # the per-cell tile's xy cell: the Grasp Viewer's default voxel size
MAX_CLOUD_POINTS = 40_000  # a back-projected cloud is strided down to about this many points per frame
TARGET_JUMP_M = 0.025  # without object ids: the chosen grasp moving further than this counts as a new target
JAW_FACE_M = 0.015  # the jaw-face tick drawn across each 2D jaw line (the Grasp Viewer's 15 mm)
APPROACH_STUB_M = 0.03
CHOSEN, REFERENCE = (255, 196, 0), (255, 255, 255)  # gold, white: the Grasp Viewer's colours for them
_IMAGE_PLANE_EXTRAS = ("image/grid", "image/uv", "image/principal_point")  # robot_msg_viz's, clutter here
GRASP_SETS = ("all", "per_cell", "top1_per_object", "reference", "chosen")


# ── score colour ─────────────────────────────────────────────────────────────


#: matplotlib's inferno at 33 even stops (sampled from matplotlib 3.11, linearly interpolated between them).
_INFERNO = np.array([
    (0, 0, 4), (4, 3, 18), (11, 7, 36), (21, 11, 55), (33, 12, 74), (47, 10, 91),
    (61, 9, 101), (74, 12, 107), (87, 16, 110), (100, 21, 110), (113, 25, 110), (125, 30, 109),
    (138, 34, 106), (151, 39, 102), (163, 44, 97), (176, 49, 91), (188, 55, 84), (199, 62, 76),
    (210, 70, 68), (219, 80, 59), (228, 90, 49), (235, 102, 40), (241, 115, 29), (246, 128, 19),
    (249, 142, 9), (251, 157, 7), (252, 172, 17), (251, 188, 33), (249, 203, 53), (245, 219, 76),
    (242, 234, 105), (243, 246, 138), (252, 255, 164),
], dtype=float)  # fmt: skip


def inferno(values: Any) -> np.ndarray:
    """(..., 3) uint8 on matplotlib's inferno for values in [0, 1].

    WHY inferno, not turbo (Zach, 2026-12-01: "update the rerun heat map to be more like inferno ... right now it's
    like jet, which doesn't make sense as it doesn't just go from cool to hot"): a perceptually uniform ramp whose
    brightness rises with the score, so higher always reads hotter. A table, not matplotlib: the dashboard keeps no
    plotting dependency at runtime (matplotlib is the test's oracle only)."""
    x = np.clip(np.asarray(values, dtype=float), 0.0, 1.0) * (len(_INFERNO) - 1)
    low = np.minimum(np.floor(x).astype(int), len(_INFERNO) - 2)
    t = (x - low)[..., None]
    return np.round(_INFERNO[low] * (1.0 - t) + _INFERNO[low + 1] * t).astype(np.uint8)


#: Grasps start this far up the ramp: inferno's first tenth is near-black and a low-score jaw line vanished on the
#: dark belt. The heatmap uses the full ramp.
GRASP_RAMP_FLOOR = 0.15


def grasp_colours(scores: Any) -> np.ndarray:
    return inferno(GRASP_RAMP_FLOOR + (1.0 - GRASP_RAMP_FLOOR) * np.clip(np.asarray(scores, dtype=float), 0.0, 1.0))


def item_colour(item_id: int) -> tuple[int, int, int]:
    return tuple(PALETTE[(item_id - 1) % len(PALETTE)]) if item_id > 0 else (140, 140, 140)


# ── grasps as arrays, and the board's two filters ────────────────────────────


def grasp_arrays(grasps: tuple[GraspPose, ...]) -> dict[str, np.ndarray]:
    """Column arrays of the grasps: centre, closing (x), face (y), approach (z) axes, drawn opening, score, item."""
    n = len(grasps)
    matrices = np.array([g.pose.to_matrix() for g in grasps], dtype=float).reshape(n, 4, 4)
    return {
        "centre": matrices[:, :3, 3],
        "closing": matrices[:, :3, 0],
        "face": matrices[:, :3, 1],
        "approach": matrices[:, :3, 2],
        "opening": np.array([g.pre_grasp_width or g.width for g in grasps], dtype=float).reshape(n),
        "score": np.array([g.score if g.score is not None else 0.0 for g in grasps], dtype=float).reshape(n),
        "item": np.array([g.object_id for g in grasps], dtype=object).reshape(n),
    }


def best_first(score: np.ndarray) -> np.ndarray:
    return np.argsort(-score, kind="stable")


def per_cell(order: np.ndarray, centres: np.ndarray, cell_m: float = CELL_M) -> np.ndarray:
    """The best grasp (first in ``order``) in each ``cell_m`` square of the xy plane (the Grasp Viewer's voxel_top1)."""
    if len(order) == 0:
        return order
    keys = np.floor(centres[order, :2] / cell_m).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return order[np.sort(first)]


def per_object(order: np.ndarray, items: np.ndarray) -> np.ndarray:
    """The best grasp (first in ``order``) on each object (the Grasp Viewer's item_top1)."""
    if len(order) == 0:
        return order
    _, first = np.unique(items[order].astype(str), return_index=True)
    return order[np.sort(first)]


# ── log ──────────────────────────────────────────────────────────────────────


def log(
    rec: Any,
    image: Image | None = None,
    depth: Image | None = None,
    camera: CameraInfo | None = None,
    camera_pose: TransformStamped | None = None,
    heatmap: Image | None = None,
    masks: Image | None = None,
    items: Detection2DArray | None = None,
    grasps: tuple[GraspPose, ...] | None = None,
    reference: tuple[GraspPose, ...] | None = None,
    chosen: GraspPose | None = None,
    cloud: PointCloud | None = None,
    metrics: Metrics | None = None,
) -> None:
    draw = drawing(rec)
    memo = state(rec).memory.setdefault(KEY, {"frame": -1, "styled": False, "previous": None})
    memo["frame"] += 1
    # WHY set here, on top of the caller's "t": a frame index steps one look at a time whatever the cadence, and the
    # capture clock reads as wall time (Zach, 2026-12-01: the time element is the point of this dashboard)
    inner(rec).set_time(FRAME_TIMELINE, sequence=memo["frame"])
    stamp = next((m.header.stamp for m in (image, depth, heatmap, masks, items, chosen, metrics)
                  if m is not None and m.header.stamp), 0.0)  # fmt: skip
    if stamp:
        inner(rec).set_time(CLOCK_TIMELINE, timestamp=float(stamp))
    if not memo["styled"]:
        memo["styled"] = True
        _styles(inner(rec))

    if camera_pose is not None:
        viz.log(camera_pose, CAMERA, recording=draw)
        memo["pose"] = camera_pose.transform.to_matrix()
    if camera is not None:
        viz.log(camera, CAMERA, recording=draw)
        memo["camera"] = camera
    if image is not None:
        viz.log(image, CAMERA, recording=draw)  # /image/camera
    if depth is not None:
        viz.log(depth, DEPTH, recording=draw)  # /image/depth
        near_far = _near_far(depth)
        if near_far is not None:
            draw.log(f"image/{DEPTH}", rr.DepthImage.from_fields(depth_range=near_far))
    if heatmap is not None:
        draw.log(f"image/{CAMERA}/heatmap", rr.Image(_heat_rgba(heatmap), color_model="RGBA", draw_order=2.0))
    if masks is not None or items is not None:
        _log_items(draw, masks, items, memo)
    if cloud is not None:
        draw.log("world/cloud", rr.Points3D(np.asarray(cloud.points), colors=_cloud_colours(cloud),
                                            radii=rr.Radius.ui_points(1.5)))  # fmt: skip
    elif depth is not None and memo.get("camera") is not None:
        _log_cloud(draw, depth, image, memo)

    summary: dict[str, Any] = {}
    if grasps is not None or reference is not None or chosen is not None:
        summary = _log_grasps(draw, tuple(grasps or ()), tuple(reference or ()), chosen, memo)
    n_items = None if items is None else len(items.detections)
    if n_items is not None:
        draw.log(f"{KEY}/items/count", rr.Scalars(float(n_items)))
    if metrics is not None:
        for name, value in metrics.as_dict().items():
            if name.endswith("_s"):
                draw.log(f"{KEY}/latency/{name[:-2]}", rr.Scalars(1000.0 * value))
            else:
                draw.log(f"{KEY}/metric/{name}", rr.Scalars(value))
    draw.log(f"{KEY}/frame", rr.TextDocument(_card(memo["frame"], stamp, items, summary, metrics),
                                             media_type="text/markdown"))  # fmt: skip


def _styles(rec: rr.RecordingStream) -> None:
    """Series names and colours, once (static)."""
    ink, warm, grey = (37, 99, 160), (220, 110, 20), (120, 120, 120)
    for path, name, colour, step in (
        ("items/count", "items", grey, True),
        ("grasps/valid", "valid grasps", ink, True),
        ("score/best", "best score", ink, False),
        ("score/chosen", "chosen score", CHOSEN, False),
        ("target/moved_mm", "chosen moved since last frame (mm)", ink, False),
    ):  # fmt: skip
        rec.log(f"{KEY}/{path}", rr.SeriesLines(colors=[colour], names=[name], widths=[2.0],
                                                interpolation_mode="StepAfter" if step else "Linear"),
                rr.SeriesPoints(colors=[colour], names=[name], markers=["circle"], marker_sizes=[3.0]),
                static=True)  # fmt: skip
    # WHY points only, at the distance moved: a 0/1 line beside a mm line is unreadable on one axis; an orange
    # ring on the frames where the pick went to another item reads at a glance (NaN on the others)
    rec.log(f"{KEY}/target/changed", rr.SeriesPoints(colors=[warm], names=["pick went to another item"],
                                                     markers=["circle"], marker_sizes=[7.0]), static=True)  # fmt: skip


def _near_far(depth: Image) -> tuple[float, float] | None:
    values = depth.data.astype(float)
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return None
    near, far = np.percentile(values, [1.0, 99.0])
    return (float(near), float(far)) if far > near else None


def _heat_rgba(heatmap: Image) -> np.ndarray:
    """The score heatmap on inferno, transparent where nothing was scored (the colour image shows through)."""
    heat = np.asarray(heatmap.data, dtype=float).reshape(heatmap.height, heatmap.width)
    shown = np.isfinite(heat)
    rgba = np.zeros((*heat.shape, 4), dtype=np.uint8)
    rgba[..., :3] = inferno(np.nan_to_num(heat))
    rgba[..., 3] = np.where(shown, 215, 0)
    return rgba


def _log_items(draw: Any, masks: Image | None, items: Detection2DArray | None, memo: dict) -> None:
    detections = items.detections if items is not None else ()
    ids = []
    for detection in detections:
        try:
            ids.append(int(detection.id))
        except ValueError:
            ids.append(0)
    if masks is not None:
        # WHY an RGBA image, not a SegmentationImage (Zach's screenshot, 2026-12-01): the native viewer painted the
        # "no item" class pink over the whole tile while the web viewer drew no mask at all; a picture we colour
        # ourselves (no item = alpha 0) looks the same in both
        labels = np.asarray(masks.data).reshape(masks.height, masks.width).astype(np.int64)
        rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
        for i in np.unique(labels):
            if i > 0:
                rgba[labels == i] = (*item_colour(int(i)), 115)
        draw.log(f"image/{CAMERA}/masks", rr.Image(rgba, color_model="RGBA", draw_order=1.0))
    corners = [[d.bbox.to_xyxy()[0], d.bbox.to_xyxy()[1]] for d in detections]
    texts = [f"#{d.id} {d.class_id or 'item'} {d.score:.2f}" for d in detections]
    draw.log(f"image/{CAMERA}/items", rr.Points2D(corners, labels=texts, colors=[item_colour(i) for i in ids],
                                                  radii=rr.Radius.ui_points(3.0), draw_order=20.0))  # fmt: skip


def _cloud_colours(cloud: PointCloud) -> np.ndarray | None:
    rgb = (cloud.channels or {}).get("rgb")
    return None if rgb is None else np.asarray(rgb)


def _log_cloud(draw: Any, depth: Image, image: Image | None, memo: dict) -> None:
    camera: CameraInfo = memo["camera"]
    if (depth.width, depth.height) != (camera.width, camera.height):
        return
    stride = max(1, math.ceil(math.sqrt(depth.width * depth.height / MAX_CLOUD_POINTS)))
    metres = depth.data.astype(float) / (1000.0 if depth.encoding == "16UC1" else 1.0)
    rows, cols = np.mgrid[0 : depth.height : stride, 0 : depth.width : stride]
    z = metres[rows, cols]
    keep = np.isfinite(z) & (z > 0.0)
    pixels = np.column_stack([cols[keep], rows[keep]]).astype(float)
    points = camera.unproject(pixels, z[keep])
    pose = memo.get("pose")
    if pose is not None:
        points = points @ pose[:3, :3].T + pose[:3, 3]
    colours = None
    if image is not None and (image.width, image.height) == (depth.width, depth.height):
        colours = image.to_rgb()[rows[keep], cols[keep]]
    draw.log("world/cloud", rr.Points3D(points, colors=colours, radii=rr.Radius.ui_points(1.5)))


def _project(memo: dict, points: np.ndarray) -> np.ndarray | None:
    """(N, 3) grasp-frame points -> (N, 2) pixels, or None with no camera yet. Grasps are in the camera pose's parent
    frame (base_link) when there is a pose, else in the optical frame."""
    camera = memo.get("camera")
    if camera is None:
        return None
    pose = memo.get("pose")
    optical = points if pose is None else (points - pose[:3, 3]) @ pose[:3, :3]
    pixels = camera.project(optical)
    return np.where(optical[:, 2:3] > 1e-6, pixels, np.nan)


def _jaw_lines(memo: dict, a: dict[str, np.ndarray], index: np.ndarray) -> np.ndarray | None:
    """(3 K, 2, 2) pixel strips: per grasp the jaw line at its opening and a jaw-face tick at each end."""
    if len(index) == 0:
        return np.zeros((0, 2, 2))
    c, x, y = a["centre"][index], a["closing"][index], a["face"][index]
    half = (a["opening"][index] / 2.0)[:, None]
    ends_a, ends_b = c - x * half, c + x * half
    tick = y * (JAW_FACE_M / 2.0)
    segments = np.stack([
        np.stack([ends_a, ends_b], axis=1),
        np.stack([ends_a - tick, ends_a + tick], axis=1),
        np.stack([ends_b - tick, ends_b + tick], axis=1),
    ], axis=1).reshape(-1, 2, 3)  # fmt: skip
    pixels = _project(memo, segments.reshape(-1, 3))
    return None if pixels is None else pixels.reshape(-1, 2, 2)


def _grippers(a: dict[str, np.ndarray], index: np.ndarray) -> np.ndarray:
    """(2 K, 4, 3) strips: per grasp the open jaws (tips at the grasp, palm FINGER_DEPTH back along the approach,
    robot_msg_viz's glyph) and a short approach stub behind the palm (padded to 4 points)."""
    if len(index) == 0:
        return np.zeros((0, 4, 3))
    c, x, z = a["centre"][index], a["closing"][index], a["approach"][index]
    half = (a["opening"][index] / 2.0)[:, None]
    tip_a, tip_b = c - x * half, c + x * half
    palm = z * FINGER_DEPTH
    jaws = np.stack([tip_a, tip_a - palm, tip_b - palm, tip_b], axis=1)
    back, behind = c - palm, c - z * (FINGER_DEPTH + APPROACH_STUB_M)
    stub = np.stack([back, behind, behind, behind], axis=1)
    return np.stack([jaws, stub], axis=1).reshape(-1, 4, 3)


def _draw_set(draw: Any, memo: dict, name: str, a: dict[str, np.ndarray], index: np.ndarray,
              colour: tuple[int, int, int] | None, width_2d: float, radius_3d: float) -> None:  # fmt: skip
    """One grasp set in 2D (jaw lines on the image) and 3D (grippers in the cloud); low scores drawn first."""
    index = index[np.argsort(a["score"][index], kind="stable")] if len(index) else index
    colours = np.repeat(grasp_colours(a["score"][index]), 3, axis=0) if colour is None else [colour]
    lines = _jaw_lines(memo, a, index)
    if lines is not None:
        draw.log(f"image/{CAMERA}/grasps/{name}", rr.LineStrips2D(lines, colors=colours,
                                                                  radii=rr.Radius.ui_points(width_2d),
                                                                  draw_order=10.0 + GRASP_SETS.index(name)))  # fmt: skip
    colours_3d = np.repeat(grasp_colours(a["score"][index]), 2, axis=0) if colour is None else [colour]
    draw.log(f"world/grasps/{name}", rr.LineStrips3D(_grippers(a, index), colors=colours_3d, radii=radius_3d))


def _log_grasps(draw: Any, grasps: tuple[GraspPose, ...], reference: tuple[GraspPose, ...], chosen: GraspPose | None,
                memo: dict) -> dict[str, Any]:  # fmt: skip
    a = grasp_arrays(grasps)
    valid = np.nonzero(a["score"] > 0.0)[0]
    order = valid[best_first(a["score"][valid])]
    cells, tops = per_cell(order, a["centre"]), per_object(order, a["item"])
    _draw_set(draw, memo, "all", a, order, None, 0.6, 0.0004)
    _draw_set(draw, memo, "per_cell", a, cells, None, 1.2, 0.0008)
    _draw_set(draw, memo, "top1_per_object", a, tops, None, 2.0, 0.0015)
    ref = grasp_arrays(reference)
    _draw_set(draw, memo, "reference", ref, np.arange(len(reference)), REFERENCE, 1.6, 0.0012)
    picked = grasp_arrays((chosen,) if chosen is not None else ())
    _draw_set(draw, memo, "chosen", picked, np.arange(len(picked["score"])), CHOSEN, 3.0, 0.0025)

    best = float(a["score"][order[0]]) if len(order) else math.nan
    draw.log(f"{KEY}/grasps/valid", rr.Scalars(float(len(order))))
    draw.log(f"{KEY}/score/best", rr.Scalars(best))
    summary: dict[str, Any] = {"valid": len(order), "candidates": len(grasps), "best": best, "cells": len(cells),
                               "tops": [(str(a["item"][i]), float(a["score"][i])) for i in tops]}  # fmt: skip
    if chosen is None:
        draw.log(f"{KEY}/score/chosen", rr.Scalars(math.nan))  # WHY NaN: a gap shows a frame with no pick
        return summary
    centre, item = picked["centre"][0], str(chosen.object_id)
    previous = memo.get("previous")
    moved = math.nan if previous is None else float(np.linalg.norm(centre - previous[0]))
    # WHY the item first: on a moving belt the same item's grasp moves every frame; with ids from a tracker a change of
    # item is the jump that matters. Without ids, a move past TARGET_JUMP_M stands in for it.
    if previous is None:
        changed = False
    elif item and previous[1]:
        changed = item != previous[1]
    else:
        changed = moved > TARGET_JUMP_M
    memo["previous"] = (centre, item)
    draw.log(f"{KEY}/score/chosen", rr.Scalars(float(chosen.score or 0.0)))
    if math.isfinite(moved):
        draw.log(f"{KEY}/target/moved_mm", rr.Scalars(1000.0 * moved))
        draw.log(f"{KEY}/target/changed", rr.Scalars(1000.0 * moved if changed else math.nan))
    summary.update(chosen=chosen, moved=moved, changed=changed)
    return summary


def _card(frame: int, stamp: float, items: Detection2DArray | None, summary: dict[str, Any],
          metrics: Metrics | None) -> str:  # fmt: skip
    """Markdown: this frame's pick, its items and their best grasps, the model's numbers."""
    lines = [f"### Frame {frame}" + (f" · {_clock(stamp)}" if stamp else ""), ""]
    chosen: GraspPose | None = summary.get("chosen")
    if chosen is not None:
        score = "no score" if chosen.score is None else f"score {chosen.score:.2f}"
        moved = summary.get("moved", math.nan)
        jump = ("first pick" if not math.isfinite(moved) else
                f"**went to another item** (moved {1000 * moved:.0f} mm)" if summary.get("changed") else
                f"same item (moved {1000 * moved:.0f} mm)")  # fmt: skip
        lines += [f"**Pick:** item {chosen.object_id or '?'} · {score} · close to {chosen.width * 1000:.0f} mm · {jump}",
                  ""]  # fmt: skip
    elif summary:
        lines += ["**No pick this frame.**", ""]
    if summary:
        best = summary["best"]
        shown = "–" if not math.isfinite(best) else f"{best:.2f}"
        lines += [(f"{summary['valid']:,} valid grasps of {summary['candidates']:,} candidates · best {shown} · "
                   f"{summary['cells']} cells of {CELL_M * 1000:.0f} mm"), ""]
    tops = dict(summary.get("tops", []))
    if items is not None and items.detections:
        lines += ["| item | class | confidence | its best grasp |", "|---|---|---:|---:|"]
        for d in items.detections:
            top = tops.get(d.id)
            lines.append(f"| #{d.id} | {d.class_id or '–'} | {d.score:.2f} | {'none' if top is None else f'{top:.2f}'} |")
        lines.append("")
    if metrics is not None:
        lines.append(" · ".join(f"{n[:-2]} {1000 * v:.0f} ms" if n.endswith("_s") else f"{n} {v:g}"
                                for n, v in metrics.as_dict().items()))  # fmt: skip
    return "\n".join(lines)


def _clock(stamp: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(stamp, tz=dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


# ── blueprint ────────────────────────────────────────────────────────────────


def _tile(name: str, *extra: str, hide: tuple[str, ...] = (), dim: bool = False) -> rrb.Spatial2DView:
    origin = f"/image/{CAMERA}"
    overrides: dict[str, Any] = {f"{origin}/grasps/{h}": rrb.EntityBehavior(visible=False) for h in hide}
    if dim:  # the picture at 60 %: the jaw lines read over it
        overrides[origin] = rr.Image.from_fields(opacity=0.6)
    return rrb.Spatial2DView(origin=origin, name=name, contents=["$origin", *[f"$origin/{e}" for e in extra],
                                                                 "$origin/grasps/chosen"],
                             overrides=overrides or None,
                             defaults=[rr.Image.from_fields(magnification_filter="Linear")])  # fmt: skip


def blueprint() -> rrb.Blueprint:
    board = rrb.Grid(
        _tile("colour + item masks · gold = the pick", "masks", "items"),
        _tile("score heatmap · best over yaws · dark low → yellow high", "heatmap", dim=True),
        _tile(f"best grasp per {CELL_M * 1000:.0f} mm cell · white = reference", "grasps/per_cell", "grasps/all",
              "grasps/reference", hide=("all",), dim=True),
        _tile("top-1 grasp per object", "grasps/top1_per_object", "grasps/reference", "items", dim=True),
        grid_columns=2,
        name="grasp board",
    )
    scene = rrb.Spatial3DView(
        origin="/world", name="3D · cloud in base_link, grippers coloured by score, gold = the pick",
        contents=["/world/**", *[f"- /world/{CAMERA}/{extra}/**" for extra in _IMAGE_PLANE_EXTRAS]],
        overrides={"/world/grasps/all": rrb.EntityBehavior(visible=False)},
    )  # fmt: skip
    right = rrb.Vertical(
        scene,
        rrb.Tabs(rrb.Spatial2DView(origin=f"/image/{DEPTH}", name="depth · near blue → far red"),
                 rrb.TextDocumentView(origin=f"/{KEY}/frame", name="this frame")),
        row_shares=[3, 2],
    )
    # WHY the whole run on every plot: the history is the point (Zach, 2026-12-01); Rerun's default x range follows
    # the playhead with a narrow window, so a 17 min pick run showed one minute at a time
    whole = rrb.TimeAxis(view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(),
                                                  end=rrb.TimeRangeBoundary.infinite()))  # fmt: skip

    def plot(path: str, name: str, legend: Any, **extra: Any) -> rrb.TimeSeriesView:
        return rrb.TimeSeriesView(origin=f"/{KEY}/{path}", name=name, plot_legend=legend, axis_x=whole, **extra)

    series = rrb.Horizontal(
        plot("items", "items", rrb.PlotLegend(visible=False)),
        plot("grasps", "valid grasps", rrb.PlotLegend(visible=False)),
        plot("score", "best and chosen score", rrb.PlotLegend("LeftBottom"), axis_y=rrb.ScalarAxis(range=(0.0, 1.0))),
        plot("target", "did the pick target change? (orange = yes)", rrb.PlotLegend("RightTop")),
        plot("latency", "model latency (ms)", rrb.PlotLegend("LeftTop")),
        column_shares=[1, 1, 1.4, 1.4, 1.2],
    )  # fmt: skip
    overview = rrb.Vertical(rrb.Horizontal(board, right, column_shares=[3, 2]), series, row_shares=[3, 1], name="overview")
    # WHY a 3D tab and an over-time tab (Zach, 2026-12-01: "2 more tabs each focused on a different aspect ... the next
    # tab should be more focused on 3D, it should have the 3D viewer bigger"); views can't be shared across tabs, so each
    # tab builds its own
    big_scene = rrb.Spatial3DView(
        origin="/world", name="3D · grippers coloured by score (inferno), gold = the pick, white = reference",
        contents=["/world/**", *[f"- /world/{CAMERA}/{extra}/**" for extra in _IMAGE_PLANE_EXTRAS]],
        overrides={"/world/grasps/all": rrb.EntityBehavior(visible=False)},
    )  # fmt: skip
    three_d = rrb.Horizontal(
        big_scene,
        rrb.Vertical(_tile("top-1 grasp per object", "grasps/top1_per_object", "grasps/reference", "items", dim=True),
                     _tile("colour + item masks · gold = the pick", "masks", "items"),
                     rrb.TextDocumentView(origin=f"/{KEY}/frame", name="this frame")),
        column_shares=[3, 1], name="3D",
    )  # fmt: skip
    over_time = rrb.Grid(
        plot("score", "best and chosen score", rrb.PlotLegend("LeftBottom"), axis_y=rrb.ScalarAxis(range=(0.0, 1.0))),
        plot("target", "did the pick target change? (orange = yes)", rrb.PlotLegend("RightTop")),
        _tile("top-1 grasp per object (at the playhead)", "grasps/top1_per_object", "grasps/reference", "items", dim=True),
        plot("items", "items", rrb.PlotLegend(visible=False)),
        plot("grasps", "valid grasps", rrb.PlotLegend(visible=False)),
        plot("latency", "model latency (ms)", rrb.PlotLegend("LeftTop")),
        grid_columns=3, name="over time",
    )  # fmt: skip
    return rrb.Blueprint(
        rrb.Tabs(overview, three_d, over_time, active_tab=0),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),  # the play bar only: scrub with it, the plots carry the history
        collapse_panels=False,
    )


# ── sample: a belt under a top-down camera, looked at 10 times ───────────────

STAMP = 1_764_028_800.0
OPTICAL_FRAME = "camera_color_optical_frame"
LOOK_HZ, LOOKS = 2.0, 10
BELT_SPEED = 0.06  # m/s along base +x
CLAW_SPAN, SIDE_CLEARANCE, MARGIN_FULL = 0.095, 0.006, 0.010
SAMPLE_CAMERA = CameraInfo.from_intrinsics(230.0, 230.0, 119.5, 89.5, 240, 180,
                                           header=Header(stamp=STAMP, frame_id=OPTICAL_FRAME))  # fmt: skip
SAMPLE_POSE = look_at((0.0, 0.0, 0.62), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))  # 0.62 m over the belt, looking down
YAWS = np.arange(12) * math.pi / 12.0  # the Grasp Viewer's 12 closing yaws over 180 deg
# (id, maker, start x, y, yaw deg, confidence, how much it wanders)
_ITEMS = (
    ("1", lambda x, y, yaw: bottle(x, y, yaw), -0.20, 0.07, 15.0, 0.92, 0.05),
    ("2", lambda x, y, yaw: box(x, y, yaw, (0.05, 0.03, 0.03)), 0.02, -0.08, -15.0, 0.90, 0.05),
    ("3", lambda x, y, yaw: can(x, y), 0.17, 0.10, 0.0, 0.84, 0.03),
    ("4", lambda x, y, yaw: cup(x, y), -0.30, -0.12, 0.0, 0.80, 0.03),
)


def _belt(offset: float) -> Any:
    rubber, cleat, edge = srgb((54, 56, 60)), srgb((74, 76, 82)), srgb((150, 154, 160))

    def paint(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.tile(rubber, (len(x), 1))
        out[np.mod(x - offset, 0.10) < 0.008] = cleat
        out[np.abs(y) > 0.21] = edge
        return out

    return paint


def _extent(thing: Thing, closing: np.ndarray) -> np.ndarray:
    """The item's extent along each closing direction (K, 2) in the xy plane."""
    yaw = thing.box_yaw
    major = np.array([math.cos(yaw), math.sin(yaw)])
    minor = np.array([-major[1], major[0]])
    length, width = thing.box_size[0], thing.box_size[1]
    return np.abs(closing @ major) * length + np.abs(closing @ minor) * width


def _score(thing: Thing, confidence: float, xy: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """A small top-down rule: fits the claw, closes across the narrow side, centred: (P,) per sample (xy, closing)."""
    width = _extent(thing, closing)
    narrowest = min(thing.box_size[0], thing.box_size[1])
    margin = CLAW_SPAN - (width + 2 * SIDE_CLEARANCE)
    fit = np.clip(margin / MARGIN_FULL, 0.0, 1.0)
    antipodal = (narrowest / width) ** 2
    offset = xy - np.asarray(thing.box_centre[:2])
    face = np.column_stack([-closing[:, 1], closing[:, 0]])
    along = np.abs(np.einsum("pd,pd->p", offset, closing)) / (width / 2.0)
    across = np.abs(np.einsum("pd,pd->p", offset, face)) / (_extent(thing, face) / 2.0)
    centring = np.clip(1.0 - along**2, 0.0, 1.0) * np.clip(1.0 - across**2, 0.0, 1.0)
    return confidence * fit * antipodal * centring


def _top_down(centre: np.ndarray, closing: np.ndarray) -> Pose:
    x = np.array([closing[0], closing[1], 0.0])
    z = np.array([0.0, 0.0, -1.0])
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    matrix[:3, 3] = centre
    return Pose.from_matrix(matrix)


def _grasp(thing: Thing, item: str, centre_xy: np.ndarray, closing: np.ndarray, score: float, header: Header) -> GraspPose:
    width = float(_extent(thing, closing[None, :])[0])
    centre = np.array([centre_xy[0], centre_xy[1], thing.box_centre[2]])
    return GraspPose(pose=_top_down(centre, closing), width=round(width, 4),
                     pre_grasp_width=round(width + 2 * SIDE_CLEARANCE, 4), score=round(float(score), 4), object_id=item,
                     header=header)  # fmt: skip


@functools.cache
def _looks() -> tuple[tuple[float, dict[str, Any]], ...]:
    noise = np.random.default_rng(20261201)
    wobble = {item: 0.0 for item, *_ in _ITEMS}
    pose = TransformStamped(Header(stamp=STAMP, frame_id="base_link"), OPTICAL_FRAME, Transform.from_matrix(SAMPLE_POSE))
    out = []
    for look in range(LOOKS):
        t = look / LOOK_HZ
        shift = BELT_SPEED * t
        stamp = STAMP + t
        header = Header(stamp=stamp, frame_id="base_link")
        camera_header = Header(stamp=stamp, frame_id=OPTICAL_FRAME)
        things = [make(x0 + shift, y, math.radians(yaw)) for _, make, x0, y, yaw, _, _ in _ITEMS]
        picture = render(SAMPLE_CAMERA, SAMPLE_POSE, things, _belt(shift), supersample=2, projector_baseline=0.04)
        depth = picture.depth.astype(float)
        depth_mm = np.where(depth > 0, np.round((depth + noise.normal(0.0, 0.0008, depth.shape)) * 1000.0), 0)
        heat = np.full(depth.shape, np.nan, dtype=np.float32)
        labels = np.zeros(depth.shape, dtype=np.uint8)
        detections, grasps, reference = [], [], []
        for index, (item, _, _, _, _, base, spread) in enumerate(_ITEMS):
            rows, cols = np.nonzero(picture.owner == index)
            if len(rows) < 30:
                continue  # out of view (or nearly)
            wobble[item] = 0.6 * wobble[item] + spread * noise.normal()
            confidence = float(np.clip(base + wobble[item], 0.3, 0.99))
            thing = things[index]
            labels[rows, cols] = int(item)
            # every item pixel, back-projected onto the item's top, scored at each closing yaw
            optical = SAMPLE_CAMERA.unproject(np.column_stack([cols, rows]).astype(float), depth[rows, cols])
            xy = (optical @ SAMPLE_POSE[:3, :3].T + SAMPLE_POSE[:3, 3])[:, :2]
            closings = np.column_stack([np.cos(YAWS), np.sin(YAWS)])
            scores = np.stack([_score(thing, confidence, xy, np.repeat(c[None, :], len(xy), axis=0)) for c in closings])
            heat[rows, cols] = scores.max(axis=0)
            sampled = np.nonzero((rows % 3 == 0) & (cols % 3 == 0))[0]
            for k, closing in enumerate(closings):
                for p in sampled:
                    if scores[k, p] > 0.0:
                        grasps.append(_grasp(thing, item, xy[p], closing, scores[k, p], header))
            # the reference planner: the item's centre, closing across its narrow side
            across = np.array([-math.sin(thing.box_yaw), math.cos(thing.box_yaw)])
            if thing.box_size[0] < thing.box_size[1]:
                across = np.array([math.cos(thing.box_yaw), math.sin(thing.box_yaw)])
            centre = np.asarray(thing.box_centre[:2])
            ref_score = float(_score(thing, confidence, centre[None, :], across[None, :])[0])
            reference.append(_grasp(thing, item, centre, across, ref_score, header))
            x0, y0, x1, y1 = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
            hypothesis = ObjectHypothesisWithPose(hypothesis=ObjectHypothesis(thing.cls, round(confidence, 3)), pose=Pose())
            detections.append(Detection2D(header=camera_header, results=(hypothesis,), id=item,
                                          bbox=BoundingBox2D.from_xyxy(float(x0), float(y0), float(x1), float(y1))))  # fmt: skip
        fitting = [g for g in reference if (g.score or 0.0) > 0.0]
        chosen = max(fitting, key=lambda g: g.score or 0.0) if fitting else None
        latency = 0.042 + 0.004 * len(grasps) / 400.0 + abs(noise.normal(0.0, 0.004))
        inputs: dict[str, Any] = {
            "image": Image.from_array(picture.rgb, header=camera_header),
            "depth": Image.from_array(depth_mm.astype(np.uint16), header=camera_header),
            "heatmap": Image.from_array(heat, header=camera_header),
            "masks": Image.from_array(labels, encoding="8UC1", header=camera_header),
            "items": Detection2DArray(header=camera_header, detections=tuple(detections)),
            "grasps": tuple(grasps),
            "reference": tuple(reference),
            "metrics": Metrics(header=header, path="grasp_model", names=("propose_s",), values=np.array([latency])),
        }
        if chosen is not None:
            inputs["chosen"] = chosen
        if look == 0:  # the camera is fixed: its intrinsics and pose once, as a latched tf / camera_info would be
            inputs["camera"] = SAMPLE_CAMERA
            inputs["camera_pose"] = pose
        out.append((round(t, 3), inputs))
    return tuple(out)


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return [(t, dict(inputs)) for t, inputs in _looks()]


register(Dashboard(
    key=KEY,
    title="Grasping",
    category="manipulation",
    summary="What does the grasp model propose on each frame, which grasp does the pick take, and how does that "
    "change over time? The grasp board (colour + masks, score heatmap, best grasp per cell, top-1 per object), the "
    "cloud with grippers coloured by score, and items, valid grasps, scores, target changes and latency per frame.",
    consumes=(Image, CameraInfo, TransformStamped, Detection2DArray, GraspPose, PointCloud, Metrics),
    inputs={
        "image": "the colour frame (rgb8)",
        "depth": "the depth aligned to it (16UC1 mm or 32FC1 m)",
        "camera": "their intrinsics (CameraInfo)",
        "camera_pose": "base_link -> the camera's optical frame (TransformStamped); grasps are in base_link",
        "heatmap": "the per-pixel grasp score, best over yaws (32FC1, NaN where not scored)",
        "masks": "item labels (8UC1 / 16UC1): pixel k is the item whose Detection2D.id is str(k), 0 none",
        "items": "the detected items (Detection2DArray: id, class, confidence, box)",
        "grasps": "every candidate (tuple of GraspPose with score and object_id = the item id)",
        "reference": "a reference planner's grasps, drawn white (tuple of GraspPose)",
        "chosen": "the grasp the pick takes, drawn gold (GraspPose)",
        "cloud": "a PointCloud in base_link (optional; else the depth is back-projected)",
        "metrics": "the model's numbers (Metrics); names ending in _s are latencies, plotted in ms",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n\n"
        'with dash.stream("grasping") as live:                       # one look per frame, on the timeline\n'
        "    for t, look in looks:\n"
        "        live.log(t=t, image=look.rgb, depth=look.depth, heatmap=look.heat, masks=look.labels,\n"
        "                 items=look.items, grasps=look.grasps, chosen=look.pick)"
    ),
))  # fmt: skip

"""Belt fit: what did each source measure on the conveyor belt, what belt was fitted to it, and where do the fits differ?

Zach 2026-12-01, on the five belt-calibration proposals: "I think you are trying to compare too much"; every source (a
depth image, a ChArUco board, touch-off, more later) is "raw measurement points + the fitted thing"; the belt as "a
mesh wire surface (it need not be a plane)"; "line charts of orthogonal slices ... so at a glance you see the shape";
"CAD nominal must show as ... a solid block"; "the ChArUco just shows as the rectangle"; "I kinda see multiple tabs".

So: one tab per source (its points and its fit), and one tab that compares the fits, with three line charts that are
the three orthographic views of the belt: a cross-belt slice (looking along travel), an along-belt slice (from the
side) and the top view (the travel direction). One line per source. Nothing is fused or scored here; the answer to
"which source do I use" stays with `belt_calibration` and the calibration card.

Inputs: ``calibration_evidence.load("evidence.json").to_fit_messages()`` (robot_msgs; every one optional except
``numbers``; a layer appears only when its input was submitted).

How to read it:
- 3D is to scale, EXCEPT heights above the drawing, which are multiplied by ``LIFT`` (on screen in every 3D title):
  the sources differ by millimetres on a 0.45 m belt, and to scale every sheet is the same sheet.
- A source's fit is a wire sheet on one shared grid, drawn only where that source has points. Beyond them, the charts
  carry its plane on as a THIN line: a fit said where nothing was measured.
- The fit is the record's own (``source.fit``) when it carries one; otherwise `belt_model.fit_points`, this viewer's
  simple fit, and the card says which.
- The charts' x axis is a position in millimetres on the sequence timeline ``position_mm`` (WHY: Rerun's line chart
  plots against a timeline; millimetres across or along the belt are that timeline here). Angles in degrees.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.geometry import TransformStamped
from robot_msgs.manipulation.collision_scene import CollisionScene
from robot_msgs.sensor import CameraInfo, Image, PointCloud
from robot_msgs.shape import MeshResource
from robot_msgs.std import Metrics

from robot_dashboards import belt_model as bm
from robot_dashboards import calibration_evidence as ce
from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import inner

KEY = "belt_fit"
LIFT = 5.0                       # heights above the drawing, multiplied in 3D only
TIMELINE = "position_mm"         # the charts' x axis: millimetres across or along the belt
ASSET = Path(__file__).resolve().parents[1] / "assets" / "calibration_evidence" / "fivebar_cell_rails" / "evidence.json"
SOURCES = ("depth", "charuco", "touch")
BELT_GREY, RAIL_GREY = (58, 60, 64), (150, 153, 158)
CROSS_RANGE, ALONG_RANGE = (-4.0, 12.0), (-4.0, 12.0)      # mm above the drawing: the belt band (rails run off the top)
PROFILE_RANGE = (-4.0, 34.0)                               # a source tab's cross slice: the belt AND the rails
AXIS_END_MM = 2000                                         # where the viewer's time cursor rests: off every chart
RECORD_FIT = "the record's own fit"
POINTS_NAME = {"depth": "depth points", "charuco": "board corners", "touch": "touch points"}


def _dim(colour: tuple[int, int, int], alpha: int = 110) -> tuple[int, int, int, int]:
    return (*colour, alpha)


# ── the fits: the record's own, else this viewer's simple one ──────────────────────────────────────────────────


def source_points(sid: str, frame: bm.Frame, seen: PointCloud | None, board_frames: PointCloud | None,
                  board_outlines: PointCloud | None, touches: PointCloud | None, lift_m: float = 0.0):
    """One source's raw points (cell frame), each point's part (0 belt, 1 / 2 rail top, 4 / 5 rail side face, 3 other),
    and the points known to lie along travel (a jogged board's origin, frame by frame). None when not submitted."""
    if sid == "depth" and seen is not None:
        pts = np.asarray(seen.points, float)
        return pts, bm.split_parts(frame, pts), None
    if sid == "charuco" and board_frames is not None:
        pts = np.asarray(board_frames.points, float)
        origins = np.asarray(board_outlines.points, float).reshape(-1, 4, 3)[:, 0] if board_outlines is not None else None
        return pts, np.zeros(len(pts)), origins
    if sid == "touch" and touches is not None:
        return np.asarray(touches.points, float), np.asarray(touches.channels.get("surface", np.zeros(len(touches.points)))), None
    return None


def build_fits(ev: ce.Evidence, frame: bm.Frame, vals: dict[str, float], seen, board_frames, board_outlines, touches,
               fits, truth_surface) -> tuple[dict[str, bm.BeltFit], dict[str, tuple], bm.BeltFit | None]:
    order = [s.id for s in ev.sources]
    carried = {}
    for cloud in fits or ():
        k = int(np.asarray(cloud.channels["source"])[0])
        ok = np.asarray(cloud.channels.get("measured", np.ones(len(cloud.points)))) > 0
        rows, cols = int(np.asarray(cloud.channels["row"]).max()) + 1, int(np.asarray(cloud.channels["col"]).max()) + 1
        carried[order[k]] = np.where(ok[:, None], np.asarray(cloud.points, float), np.nan).reshape(rows, cols, 3)
    out, points = {}, {}
    for s in ev.sources:
        q = ce.values(s.estimates)
        lift_m = vals.get("charuco.board_thickness_m", 0.0) if s.id == "charuco" else 0.0
        got = source_points(s.id, frame, seen, board_frames, board_outlines, touches)
        if got is not None:
            points[s.id] = got
        simple = bm.fit_points(s.id, frame, got[0], got[1], direction_points=got[2], lift=lift_m) if got is not None else None
        fit = simple
        if s.id in carried:
            # the record's own fit: its surface, its direction and rails (its own numbers when it says them, else the
            # source's estimates). WHERE the source has points still comes from the points: a fitted model covers the
            # whole belt, the measurement does not
            fq = {k.split(".", 2)[2]: v for k, v in vals.items() if k.startswith(f"fit.{s.id}.")} or q
            rails = {side: {"face_a": sign * frame.half_width + fq[f"rail_{side}_m"]} for side, sign in
                     (("left", -1.0), ("right", 1.0)) if f"rail_{side}_m" in fq}
            fit = bm.fit_from_grid(s.id, frame, carried[s.id], RECORD_FIT, fq.get("yaw_rad"), rails)
            for side, r in rails.items():
                if f"rail_top_{side}_m" in fq:
                    r["top_h"] = fq[f"rail_top_{side}_m"] + float(fit.height(0.0, r["face_a"]))
            if simple is not None:
                t, a, h = frame.ta(got[0][got[1] == 0])
                rms = float(np.sqrt(np.mean((h - lift_m - fit.height(t, a)) ** 2)))
                fit = bm.BeltFit(**{**fit.__dict__, "measured": simple.measured, "extent": simple.extent,
                                    "n_points": simple.n_points, "rms": rms})
        if fit is None and q:
            fit = bm.fit_from_quantities(s.id, frame, q, "the record's six numbers (no points submitted)")
        if fit is not None:
            out[s.id] = fit
    truth = None
    tq = dict(ev.truth.get("quantities", {})) if ev.truth else {}
    if truth_surface is not None:
        rows = int(np.asarray(truth_surface.channels["row"]).max()) + 1
        rails = {side: {"face_a": sign * frame.half_width + tq[f"rail_{side}_m"]} for side, sign in
                 (("left", -1.0), ("right", 1.0)) if f"rail_{side}_m" in tq}
        truth = bm.fit_from_grid("truth", frame, np.asarray(truth_surface.points, float).reshape(rows, -1, 3),
                                 "the simulator's hidden truth", tq.get("yaw_rad"), rails)
    elif tq:
        truth = bm.fit_from_quantities("truth", frame, tq, "the simulator's hidden truth")
    return out, points, truth


def slice_positions(fits: dict[str, bm.BeltFit]) -> tuple[float, float]:
    """Where the two slices cut (m): the cross-belt slice through the smallest support along the belt (so every source
    that has points is cut where it has them), the along-belt slice down the belt's centre line."""
    small = [f for f in fits.values() if f.n_points and (f.extent[1] - f.extent[0]) < 0.3]
    t0 = round(float(np.mean([(f.extent[0] + f.extent[1]) / 2 for f in small])), 2) if small else 0.0
    return t0, 0.0


# ── 3D ───────────────────────────────────────────────────────────────────────────────────────────────────────


def lifted(frame: bm.Frame, points: np.ndarray, part: np.ndarray, lift: float = LIFT) -> np.ndarray:
    """Points with their height above the DRAWING multiplied: belt points about the belt top, rail-top points about the
    rail top; side-face points (their information is sideways) and everything else stay where they are."""
    p = np.array(points, float, copy=True)
    h = p[:, 2] - frame.ref[2]
    belt, top = part == 0, (part == 1) | (part == 2)
    p[belt, 2] = frame.ref[2] + h[belt] * lift
    p[top, 2] = frame.ref[2] + frame.rail_top + (h[top] - frame.rail_top) * lift
    return p


def _boxes(stream, path: str, scene: CollisionScene, solid: bool, colours: dict[str, tuple]) -> None:
    rows = bm.scene_boxes(scene)
    if not rows:
        return
    # WHY by role word, not the first word: a fitter's URDF prefixes its links ("conveyor_cad_belt", the first real
    # record 2026-12-02), and the first-word match painted that belt in the rail's grey
    def role(name: str) -> str:
        words = name.split("_")
        return next((w for w in ("rail", "belt") if w in words), "*")

    cols = [colours.get(role(r[0]), colours["*"]) for r in rows]
    stream.log(path, rr.Boxes3D(centers=[r[1] for r in rows], half_sizes=[r[3] / 2 for r in rows],
                                quaternions=[rr.Quaternion(xyzw=r[2]) for r in rows], colors=cols,
                                fill_mode="solid" if solid else "majorwireframe", radii=None if solid else 0.0009),
               static=True)


def _log_world(stream, ev, frame, fits, points, truth, t0, a0, belt_cad, belt_truth, board_outlines, touches, arm_links,
               arm_pose, vals) -> None:
    cad_scene = belt_cad or bm.scene_from_urdf(bm.fit_urdf(frame, bm.fit_from_quantities(
        "cad", frame, {"rail_left_m": 0.0, "rail_right_m": 0.0}, "the drawing's numbers"), "conveyor_cad"))
    # WHY see-through when a fit sits under the drawing (the first real record, 2026-12-02: the touched belt 5.4 mm below
    # the planner's drawing, x LIFT in 3D, lay inside the solid block and could not be seen): the drawing stays a solid
    # block (Zach 2026-12-01), only thin enough to show what was measured inside it
    below = any(float(np.nanmin(np.where(f.measured, f.h, np.nan))) < -5e-4 for f in fits.values() if np.any(f.measured))
    belt_grey = (*BELT_GREY, 70) if below else BELT_GREY
    _boxes(stream, "world/cad/conveyor", cad_scene, True, {"belt": belt_grey, "rail": RAIL_GREY, "*": RAIL_GREY})
    half = frame.length / 2
    stream.log("world/cad/travel", rr.Arrows3D(origins=[frame.xyz(-half - 0.02, frame.half_width + 0.075, 0.0)],
                                               vectors=[frame.t_dir * 0.22], colors=[(200, 200, 200)], radii=0.003,
                                               labels=["belt travel"], show_labels=True), static=True)
    eps = 0.0008
    aa = np.array([-frame.half_width - frame.rail_width, frame.half_width + frame.rail_width])
    ends = [frame.xyz(np.full(2, t0), aa, np.full(2, frame.rail_top + eps)), frame.xyz(np.array([-half, half]), np.full(2, a0), eps)]
    stream.log("world/slices", rr.LineStrips3D(ends, colors=[(245, 245, 245)], radii=0.0011), static=True)
    stream.log("world/slices/names", rr.Points3D([ends[0][1], ends[1][1]], colors=[(245, 245, 245)], radii=0.003,
                                                 labels=["cross-belt slice", "along-belt slice"], show_labels=True), static=True)
    if belt_truth is not None:
        brown = ce.colour("truth")
        _boxes(stream, "world/truth/conveyor", belt_truth, False, {"*": brown})
    if truth is not None:
        stream.log("world/truth/surface", rr.LineStrips3D(bm.wire(frame, truth, LIFT), colors=[_dim(ce.colour("truth"), 200)],
                                                          radii=0.0006), static=True)
    for sid, fit in fits.items():
        col = ce.colour(sid)
        lines = bm.wire(frame, fit, LIFT)
        if lines:
            stream.log(f"world/{sid}/surface", rr.LineStrips3D(lines, colors=[col], radii=0.0013), static=True)
        rails = []
        for side, sign in (("left", -1.0), ("right", 1.0)):
            r = fit.rails.get(side, {})
            if "face_a" not in r:
                continue
            top = frame.rail_top + (r["top_h"] - frame.rail_top) * LIFT if "top_h" in r else frame.rail_top
            slope = -math.tan(fit.yaw) if fit.yaw is not None else 0.0
            tt = np.array([-half, half])
            inner_a, outer_a = r["face_a"] + slope * tt, r["face_a"] + slope * tt + sign * frame.rail_width
            foot = fit.height(tt, inner_a) * LIFT
            rails.append(np.vstack([frame.xyz(tt, inner_a, foot), frame.xyz(tt[::-1], inner_a[::-1], top),
                                    frame.xyz(tt, inner_a, foot)[:1]]))                     # the inner face
            if "top_h" in r:
                rails.append(np.vstack([frame.xyz(tt, inner_a, top), frame.xyz(tt[::-1], outer_a[::-1], top),
                                        frame.xyz(tt, inner_a, top)[:1]]))                  # the top
        if rails:
            stream.log(f"world/{sid}/rails", rr.LineStrips3D(rails, colors=[col], radii=0.0011), static=True)
        if sid in points:
            pts, part, _ = points[sid]
            keep = (part != 3) | (np.abs(pts[:, 2] - frame.ref[2]) < 0.04)
            pts, part = pts[keep], part[keep]
            if len(pts) > 6000:
                pick = np.random.default_rng(0).choice(len(pts), 6000, replace=False)
                pts, part = pts[pick], part[pick]
            big = len(pts) < 500
            stream.log(f"world/{sid}/points", rr.Points3D(lifted(frame, pts, part), colors=[_dim(col, 255 if big else 190)],
                                                          radii=0.004 if sid == "touch" else (0.0024 if big else 0.0016)),
                       static=True)
    if board_outlines is not None:
        rings = np.asarray(board_outlines.points, float).reshape(-1, 4, 3)
        th = vals.get("charuco.board_thickness_m", 0.0)
        strips = []
        for ring in rings:
            ring = ring - [0, 0, th]
            strips.append(lifted(frame, np.vstack([ring, ring[:1]]), np.zeros(5)))
        stream.log("world/charuco/boards", rr.LineStrips3D(strips, colors=[_dim(ce.colour("charuco"), 255)], radii=0.0016,
                                                           labels=[f"board, frame {k + 1}" for k in range(len(strips))],
                                                           show_labels=False), static=True)
    if touches is not None and "approach.x" in touches.channels:
        pts = np.asarray(touches.points, float)
        part = np.asarray(touches.channels["surface"])
        ap = np.c_[touches.channels["approach.x"], touches.channels["approach.y"], touches.channels["approach.z"]]
        tip = lifted(frame, pts, part)
        stream.log("world/touch/approach", rr.Arrows3D(origins=tip - ap * 0.035, vectors=ap * 0.031,
                                                       colors=[ce.colour("touch")], radii=0.0016), static=True)
    if arm_links and arm_pose:
        pose = {p.child_frame_id: p.transform for p in arm_pose}
        for link in arm_links:
            name = Path(link.filename).stem
            if name not in pose:
                continue
            verts, tris, cols = bm.read_glb(link.filename)
            path = f"world/arm/{name}"
            stream.log(path, rr.Mesh3D(vertex_positions=verts, triangle_indices=tris, vertex_normals=bm.vertex_normals(verts, tris),
                                       vertex_colors=cols), static=True)
            tf = pose[name]
            stream.log(path, rr.Transform3D(translation=tf.translation.as_array(), quaternion=rr.Quaternion(xyzw=tf.rotation.as_array())),
                       static=True)


# ── the slices: line charts on the position timeline ──────────────────────────────────────────────────────────────


def cross_profile(frame: bm.Frame, fit: bm.BeltFit, t0: float, a: np.ndarray, rails: bool) -> tuple[np.ndarray, np.ndarray]:
    """The fit cut across the belt at t0: (heights where the source has points, heights over the whole belt), m above
    the drawing, NaN where there is nothing to draw. With `rails`, a measured rail's top continues the line."""
    h = fit.height(t0, a)
    left = fit.rails.get("left", {}).get("face_a", -frame.half_width)
    right = fit.rails.get("right", {}).get("face_a", frame.half_width)
    slope = -math.tan(fit.yaw) if fit.yaw is not None else 0.0
    left, right = left + slope * t0, right + slope * t0
    whole = np.where((a >= left) & (a <= right), h, np.nan)
    measured = np.where(fit.supported(t0, a), whole, np.nan) if fit.n_points or fit.kind == "mesh" else np.full(len(a), np.nan)
    if rails:
        for side, face, sign in (("left", left, -1.0), ("right", right, 1.0)):
            r = fit.rails.get(side, {})
            if "top_h" in r and "face_a" in r:
                on = (sign * (a - face) > 0) & (sign * (a - face) <= frame.rail_width)
                whole = np.where(on, r["top_h"], whole)
                measured = np.where(on, r["top_h"], measured)
                # WHY join the belt to the rail in the measured line too: a touched side face IS that vertical step
                near = (sign * (face - a) >= 0) & (sign * (face - a) < 0.004)
                measured = np.where(near & np.isnan(measured), whole, measured)
    return measured, whole


def along_profile(fit: bm.BeltFit, a0: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    whole = fit.height(t, a0)
    measured = np.where(fit.supported(t, a0), whole, np.nan) if fit.n_points or fit.kind == "mesh" else np.full(len(t), np.nan)
    return measured, whole


def _series(stream, path: str, x_mm: np.ndarray, y_mm: np.ndarray, name: str, colour, width: float | None = 2.0,
            marker: float | None = None) -> bool:
    """One line (or scatter) of a slice chart: y in mm against x in mm on the position timeline. NaNs are left out."""
    x_mm, y_mm = np.asarray(x_mm, float), np.asarray(y_mm, float)
    ok = np.isfinite(x_mm) & np.isfinite(y_mm)
    if not ok.any():
        return False
    order = np.argsort(x_mm[ok], kind="stable")
    xs, ys = np.rint(x_mm[ok][order]).astype(np.int64), y_mm[ok][order]
    if marker is None:
        stream.log(path, rr.SeriesLines(colors=[colour], names=[name], widths=[width]), static=True)
    else:
        stream.log(path, rr.SeriesPoints(colors=[colour], names=[name], marker_sizes=[marker], markers=["circle"]), static=True)
    stream.send_columns(path, indexes=[rr.TimeColumn(TIMELINE, sequence=xs)], columns=rr.Scalars.columns(scalars=ys))
    return True


def _log_slices(stream, ev, frame, fits, points, truth, t0, a0, vals) -> None:
    a_mm = np.arange(-int(frame.half_width * 1e3) - 45, int(frame.half_width * 1e3) + 46, 1.0)
    t_mm = np.arange(-int(frame.length * 500), int(frame.length * 500) + 1, 5.0)
    cad = bm.fit_from_quantities("cad", frame, {"rail_left_m": 0.0, "rail_right_m": 0.0}, "the drawing")
    cad = bm.BeltFit(**{**cad.__dict__, "rails": {s: {"face_a": v["face_a"], "top_h": frame.rail_top} for s, v in cad.rails.items()}})
    if truth is not None and ev.truth:
        tops = {}
        for side in ("left", "right"):
            if f"truth.rail_top_{side}_m" in vals and side in truth.rails:
                tops[side] = {**truth.rails[side], "top_h": vals[f"truth.rail_top_{side}_m"] + truth.plane[0]}
        truth = bm.BeltFit(**{**truth.__dict__, "rails": {**truth.rails, **tops}})
    refs = [("cad", cad, "the drawing (CAD)", 2.0)] + ([("truth", truth, "truth (sim only)", 1.2)] if truth is not None else [])

    def lines(base: str, key: str, fit: bm.BeltFit, label: str, col, width: float, rails: bool, reference: bool) -> None:
        for axis, x, (measured, whole) in (("cross", a_mm, cross_profile(frame, fit, t0, a_mm / 1e3, rails)),
                                           ("along", t_mm, along_profile(fit, a0, t_mm / 1e3))):
            if reference:
                _series(stream, f"slice/{axis}/{base}/{key}", x, whole * 1e3, label, col, width)
                continue
            _series(stream, f"slice/{axis}/{base}/{key}", x, measured * 1e3, label, col, width)
            if np.isfinite(np.where(np.isnan(measured), whole, np.nan)).any():
                # WHY the whole line thin (not only the part beyond): a line chart joins its points, so a gap would be
                # bridged by a straight stroke through where the source measured nothing. The same name as the thick
                # line: one legend entry for both (the chart's legend merges equal names)
                _series(stream, f"slice/{axis}/{base}/{key}_beyond", x, whole * 1e3, label, _dim(col, 150), 1.0)

    for sid, fit, label, width in refs:
        lines("all", sid, fit, label, ce.colour(sid), width, False, True)
    for sid, fit in fits.items():
        lines("all", sid, fit, ev.label(sid), ce.colour(sid), 2.6, False, False)
        for ref_id, ref, label, width in refs:
            lines(sid, ref_id, ref, label, ce.colour(ref_id), width, True, True)
        lines(sid, "fit", fit, "fitted belt", ce.colour(sid), 2.6, True, False)
        if sid in points:
            pts, part, _ = points[sid]
            t, a, h = frame.ta(pts)
            lift_m = vals.get("charuco.board_thickness_m", 0.0) if sid == "charuco" else 0.0
            h = h - lift_m
            belt, rail = part == 0, np.isin(part, (1, 2, 4, 5))
            dense = belt.sum() > 400
            cross = (belt | rail) & ((np.abs(t - t0) < 0.02) if dense else True) & (np.abs(a) < frame.half_width + 0.045)
            along = belt & ((np.abs(a - a0) < 0.02) if dense else True)
            name = POINTS_NAME.get(sid, "points") + (" within 20 mm of the cut" if dense else " (all of them, carried to the cut along the fit)")
            # WHY carried along the fit: a few points far from the cut, plotted at their own height, sit off the line by
            # the fit's own tilt between them and the cut; moved along the fit they show only what the fit left over
            h_cross = np.where(belt & ~np.bool_(dense), h + fit.height(t0, a) - fit.height(t, a), h)
            h_along = np.where(~np.bool_(dense), h + fit.height(t, a0) - fit.height(t, a), h)
            _series(stream, f"slice/cross/{sid}/points", a[cross] * 1e3, h_cross[cross] * 1e3, name, _dim(ce.colour(sid), 200),
                    marker=1.6 if dense else 3.5)
            _series(stream, f"slice/along/{sid}/points", t[along] * 1e3, h_along[along] * 1e3, name, _dim(ce.colour(sid), 200),
                    marker=1.6 if dense else 3.5)
    # WHY one sample far to the right, on an entity no chart shows: the viewer parks its time cursor (a vertical line in
    # every chart) at the end of the timeline; this puts that end past the charts' right edge instead of on the belt
    stream.send_columns(f"{KEY}/axis_end", indexes=[rr.TimeColumn(TIMELINE, sequence=[AXIS_END_MM])],
                        columns=rr.Scalars.columns(scalars=[0.0]))
    # the top view: the travel direction as sideways drift along the belt (counter-clockwise up)
    _series(stream, "slice/plan/cad", t_mm, np.zeros(len(t_mm)), "the drawing (CAD)", ce.colour("cad"), 2.0)
    if truth is not None and truth.yaw is not None:
        _series(stream, "slice/plan/truth", t_mm, math.tan(truth.yaw) * t_mm, "truth (sim only)", ce.colour("truth"), 1.2)
    for sid, fit in fits.items():
        if fit.yaw is not None:
            _series(stream, f"slice/plan/{sid}", t_mm, math.tan(fit.yaw) * t_mm, ev.label(sid), ce.colour(sid), 2.6)


# ── the words ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _pm(q: ce.Quantity, e: ce.Estimate | None) -> str:
    return "not measured" if e is None else f"{e.value * q.scale:+.2f} ± {e.sigma * q.scale:.2f}"


def _measured_words(sid: str, fit: bm.BeltFit, points: dict[str, tuple]) -> str:
    if sid not in points:
        return "numbers only"
    part = points[sid][1]
    words = f"{fit.n_points} on the belt"
    for codes, name in (((1, 2), "rail tops"), ((4, 5), "rail side faces")):
        n = int(np.isin(part, codes).sum())
        if n:
            words += f", {n} on {name}"
    return words


def _fit_words(fit: bm.BeltFit) -> str:
    parts = ["a mesh (a height per grid node)" if fit.kind == "mesh" else "a plane"]
    for side, r in fit.rails.items():
        got = [w for k, w in (("face_a", "inner face"), ("top_h", "top")) if k in r]
        if got:
            parts.append(f"{side} rail's {' and '.join(got)}")
    if fit.yaw is not None:
        parts.append("direction")
    return ", ".join(parts)


def compare_markdown(ev: ce.Evidence, frame: bm.Frame, fits: dict[str, bm.BeltFit], points: dict[str, tuple],
                     truth: bm.BeltFit | None, t0: float, a0: float) -> str:
    qh, qy = ce.BY_KEY["height_m"], ce.BY_KEY["yaw_rad"]
    lines = ["### One line per source, three orthographic views", "",
             "| source | raw points | height (mm) | direction (°) |", "|---|---|---:|---:|",
             "| ⬜ the drawing (CAD) | – (the solid block) | 0 | 0 |"]
    for s in ev.sources:
        fit = fits.get(s.id)
        if fit is None:
            continue
        lines.append(f"| {ce.swatch(s.id)} {s.label} | {_measured_words(s.id, fit, points)} | "
                     f"{_pm(qh, s.estimates.get('height_m'))} | {_pm(qy, s.estimates.get('yaw_rad'))} |")
    if ev.truth:
        tv = lambda k: ev.truth_value(k)       # noqa: E731
        lines.append(f"| 🟫 truth (sim only) | – | {ce.BY_KEY['height_m'].scale * (tv('height_m') or 0):+.2f} | "
                     f"{ce.BY_KEY['yaw_rad'].scale * (tv('yaw_rad') or 0):+.2f} |")
    lines += ["", "Height at the belt's centre and direction, as differences from the drawing; ± is each source's expected "
              "accuracy (1 sigma), from the record."]
    for s in ev.sources:
        e = s.estimates.get("height_m")
        if e is not None and e.parts:
            lines.append(f"{ce.swatch(s.id)} {s.label}'s ± {e.sigma * 1e3:.2f} mm is " + " and ".join(
                f"{ce._plain(n) if n != 'detector' else 'the detector'} {v * 1e3:.2f} mm" for n, v in e.parts) + ".")
    by = sorted({f.by for f in fits.values()})
    lines += ["", f"**Thick line** = where that source has points. **Thin line** = its fit carried beyond them. "
              f"Fits: {'; '.join(by)}.",
              f"**Cuts:** cross-belt at {t0 * 1e3:+.0f} mm along the belt, along-belt down the centre line "
              f"({a0 * 1e3:+.0f} mm across); both drawn white in 3D. 3D heights above the drawing are × {LIFT:.0f}."]
    return "\n".join(lines)


def source_markdown(ev: ce.Evidence, s: ce.Source, fit: bm.BeltFit, points: dict[str, tuple], touches: PointCloud | None,
                    vals: dict[str, float]) -> str:
    lines = [f"### {ce.swatch(s.id)} {s.label}: {_measured_words(s.id, fit, points)}", "",
             f"**Fitted:** {_fit_words(fit)}. Fitted by {fit.by}."
             + (f" The belt points sit {fit.rms * 1e3:.2f} mm RMS from the fit." if np.isfinite(fit.rms) else ""), ""]
    if s.id == "charuco" and s.id in points:
        n_frames = len(points[s.id][2]) if points[s.id][2] is not None else 1
        lines += [f"The board at {n_frames} positions along the belt; every detected corner of every frame is a point. The "
                  "fit covers the rectangle the board swept: it says the belt's height and direction there, not where the "
                  "belt's centre line or its rails are.", ""]
    if s.id == "depth":
        lines += ["One depth frame through the hand-eye estimate. Dense enough for a height at every grid node, so a "
                  "crown or a sag shows as a curved line in the cuts.", ""]
    lines += ["| quantity | this source, from the drawing | truth (sim) |" if ev.truth else "| quantity | this source, from the drawing |",
              "|---|---:|---:|" if ev.truth else "|---|---:|"]
    for q in ce.QUANTITIES:
        e = s.estimates.get(q.key)
        if e is None:
            continue
        parts = f" ({' + '.join(f'{n.replace(chr(95), chr(32))} {v * q.scale:.2f}' for n, v in e.parts)})" if e.parts else ""
        row = f"| {q.label} ({q.unit}) | {_pm(q, e)}{parts} |"
        if ev.truth:
            tv = ev.truth_value(q.key)
            row += f" {tv * q.scale:+.2f} |" if tv is not None else " – |"
        lines.append(row)
    for side, r in fit.rails.items():
        if "top_h" in r:
            lines.append(f"| {side} rail top above the drawing's belt (mm) | {r['top_h'] * 1e3:.2f} (drawn: {vals.get('cad.rail_top_above_belt_m', 0.025) * 1e3:.1f}) |"
                         + (" – |" if ev.truth else ""))
    lines += ["", "± = expected accuracy (1 sigma) from the record."]
    return "\n".join(lines)


def touches_markdown(touches: PointCloud, vals: dict[str, float]) -> str:
    pts = np.asarray(touches.points, float)
    surf = np.asarray(touches.channels.get("surface", np.zeros(len(pts)))).astype(int)
    run = np.asarray(touches.channels.get("contact_run", np.ones(len(pts))))
    have_ap = "approach.x" in touches.channels
    shown = int(vals["arm_pose.touch"]) if "arm_pose.touch" in vals else None
    lines = ["| touch | surface | approach | contact x, y, z (mm) | from |", "|---|---|---|---|---|"]
    for i, p in enumerate(pts):
        ap = "–"
        if have_ap:
            v = np.array([touches.channels[f"approach.{k}"][i] for k in "xyz"])
            k = int(np.argmax(np.abs(v)))
            ap = f"{'+' if v[k] > 0 else '−'}{'xyz'[k]}" + (" (down)" if k == 2 and v[k] < 0 else " (sideways)" if k < 2 else "")
        lines.append(f"| {i + 1}{' ← the arm is drawn here' if shown == i else ''} | {bm.SURFACE_NAME.get(surf[i], 'other')} | {ap} | "
                     f"{p[0] * 1e3:.1f}, {p[1] * 1e3:.1f}, {p[2] * 1e3:.2f} | "
                     f"{'a contact run' if run[i] > 0 else 'placed geometrically (sim, no contact run)'} |")
    return "\n".join(lines)


# ── the pictures a source tab shows ──────────────────────────────────────────────────────────────────────────────


def _log_pictures(stream, frame, depth, board, camera, camera_pose, board_frames, board_outlines) -> None:
    if depth is not None:
        mm = np.asarray(depth.data)
        stream.log("picture/depth", rr.DepthImage(mm, meter=1000.0, colormap="viridis",
                                                  depth_range=[float(np.percentile(mm[mm > 0], 2)) if (mm > 0).any() else 0.0,
                                                               float(np.percentile(mm[mm > 0], 98)) if (mm > 0).any() else 1.0]),
                   static=True)
    if board is not None:
        stream.log("picture/board/image", rr.Image(np.asarray(board.data)), static=True)
        if camera is not None and camera_pose is not None:
            from robot_dashboards.dashboards.belt_calibration import _K, _project

            K, T = _K(camera), camera_pose.transform.to_matrix()
            col = ce.colour("charuco")
            if board_outlines is not None:
                rings = np.asarray(board_outlines.points, float).reshape(-1, 4, 3)
                stream.log("picture/board/outlines", rr.LineStrips2D(
                    [_project(K, T, np.vstack([r, r[:1]])) for r in rings], colors=[col], radii=1.5,
                    labels=[f"frame {k + 1}" for k in range(len(rings))]), static=True)
            if board_frames is not None:
                stream.log("picture/board/corners", rr.Points2D(_project(K, T, np.asarray(board_frames.points, float)),
                                                                colors=[col], radii=2.2), static=True)


# ── the log ──────────────────────────────────────────────────────────────────────────────────────────────────────


def log(
    rec: Any,
    numbers: Metrics | None = None,
    seen: PointCloud | None = None,
    board_frames: PointCloud | None = None,
    board_outlines: PointCloud | None = None,
    touches: PointCloud | None = None,
    belt_cad: CollisionScene | None = None,
    belt_truth: CollisionScene | None = None,
    truth_surface: PointCloud | None = None,
    fits: list[PointCloud] | None = None,
    arm_links: list[MeshResource] | None = None,
    arm_pose: list[TransformStamped] | None = None,
    depth: Image | None = None,
    board: Image | None = None,
    camera: CameraInfo | None = None,
    camera_pose: TransformStamped | None = None,
    **_other: Any,       # the rest of to_messages() (belt_calibration's layers): accepted, not drawn here
) -> None:
    if numbers is None:
        return
    stream = inner(rec)
    vals = dict(zip(numbers.names, (float(v) for v in numbers.values)))
    ev = ce.from_messages(numbers)
    frame = bm.Frame.from_cad(ev.cad)
    if board_frames is None and _other.get("board_corners") is not None:     # a record without `frames`: its one frame
        board_frames = _other["board_corners"]
    fitted, points, truth = build_fits(ev, frame, vals, seen, board_frames, board_outlines, touches, fits, truth_surface)
    t0, a0 = slice_positions(fitted)
    _log_world(stream, ev, frame, fitted, points, truth, t0, a0, belt_cad, belt_truth, board_outlines, touches, arm_links,
               arm_pose, vals)
    _log_slices(stream, ev, frame, fitted, points, truth, t0, a0, vals)
    _log_pictures(stream, frame, depth, board, camera, camera_pose, board_frames, board_outlines)
    stream.log(f"{KEY}/compare", rr.TextDocument(compare_markdown(ev, frame, fitted, points, truth, t0, a0),
                                                 media_type="text/markdown"), static=True)
    for s in ev.sources:
        if s.id in fitted:
            stream.log(f"{KEY}/{s.id}/card", rr.TextDocument(source_markdown(ev, s, fitted[s.id], points, touches, vals),
                                                             media_type="text/markdown"), static=True)
    if touches is not None:
        stream.log(f"{KEY}/touch/touches", rr.TextDocument(touches_markdown(touches, vals), media_type="text/markdown"),
                   static=True)


# ── the layout: a tab that compares, a tab per source ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Framing:
    """What the views frame for one record: the 3D eyes (position, look target; cell frame) and each chart's y range (mm
    above the drawing). ``framing(**inputs)`` makes one; ``None`` keeps the sample's tuned view."""

    far: tuple[tuple[float, float, float], tuple[float, float, float]]
    close: tuple[tuple[float, float, float], tuple[float, float, float]]
    cross: tuple[float, float] = CROSS_RANGE
    along: tuple[float, float] = ALONG_RANGE
    profile: tuple[float, float] = PROFILE_RANGE


# The sample's tuned eyes as (t, a, h) offsets from the belt's reference in belt coordinates, with the arm on the -a side
# (measured on the sample's record: the eyes below land within 0.5 mm of the tuned ones).
_EYE_TAH = {"far": ((-0.64, 0.75, 0.438), (0.02, -0.04, 0.018)), "close": ((-0.59, 0.60, 0.418), (-0.02, -0.15, 0.048))}


def framing(numbers: Metrics | None = None, seen=None, board_frames=None, board_outlines=None, touches=None, fits=None,
            truth_surface=None, arm_pose: list[TransformStamped] | None = None, **_other: Any) -> Framing | None:
    """The views framed on this record (Zach 2026-12-02, the first real belt record: the 3D opened zoomed out on an empty
    corner and the touch line ran under every chart, because both were tuned on the sim's world frame).

    WHY the eye on the far side from the arm, in belt coordinates: the sample's view looks across the belt from beyond the
    far rail with the arm standing behind; a record in another frame (the real cell's base_link) keeps that view by
    mirroring across the belt when its arm stands on the other side. WHY ranges that only ever widen the tuned ones: the
    sample keeps its tuned charts, and a record whose belt sits off the drawing still shows every measured line and point."""
    if numbers is None:
        return None
    vals = dict(zip(numbers.names, (float(v) for v in numbers.values)))
    ev = ce.from_messages(numbers)
    frame = bm.Frame.from_cad(ev.cad)
    if board_frames is None and _other.get("board_corners") is not None:
        board_frames = _other["board_corners"]
    fitted, points, truth = build_fits(ev, frame, vals, seen, board_frames, board_outlines, touches, fits, truth_surface)
    t0, a0 = slice_positions(fitted)
    a_m = np.arange(-int(frame.half_width * 1e3) - 45, int(frame.half_width * 1e3) + 46, 1.0) / 1e3
    t_m = np.arange(-int(frame.length * 500), int(frame.length * 500) + 1, 5.0) / 1e3
    belt, rails = [], []
    for fit in fitted.values():
        belt += [cross_profile(frame, fit, t0, a_m, False)[0], along_profile(fit, a0, t_m)[0]]
        rails.append(cross_profile(frame, fit, t0, a_m, True)[0])
    if truth is not None:
        belt += [cross_profile(frame, truth, t0, a_m, False)[1], along_profile(truth, a0, t_m)[1]]
    for sid, (pts, part, _) in points.items():
        h = frame.ta(pts)[2] - (vals.get("charuco.board_thickness_m", 0.0) if sid == "charuco" else 0.0)
        if (part == 0).any():
            # WHY percentiles for points: a dense depth cloud's few stray pixels would otherwise set the range
            belt.append(np.nanpercentile(h[part == 0], [1, 99]) if (part == 0).sum() > 50 else h[part == 0])

    def widen(tuned: tuple[float, float], lines: list[np.ndarray]) -> tuple[float, float]:
        mm = np.concatenate([np.ravel(x) for x in lines]) * 1e3 if lines else np.array([])
        mm = mm[np.isfinite(mm)]
        if not len(mm):
            return tuned
        return (min(tuned[0], math.floor(float(mm.min())) - 1.0), max(tuned[1], math.ceil(float(mm.max())) + 1.0))

    base = np.asarray([arm_pose[0].transform.translation.x, arm_pose[0].transform.translation.y,
                       arm_pose[0].transform.translation.z]) if arm_pose else np.zeros(3)
    side = -1.0 if float(frame.ta(base)[1]) > 0.0 else 1.0

    def eye(key: str, centre: tuple[float, float] | None = None):
        (pt, pa, ph), (tt, ta, th) = _EYE_TAH[key]
        ct, ca = centre if centre is not None else (tt, side * ta)
        return (tuple(float(v) for v in frame.xyz(ct + pt - tt, ca + side * (pa - ta), ph)),
                tuple(float(v) for v in frame.xyz(ct, ca, th)))

    # WHY the close eye on the touches: the touch tab is about them, and they sit wherever the arm could reach on that
    # belt (the sample's moves 1.8 cm; the real record's 10 cm, from beside the near rail to the belt's middle)
    touched = points.get("touch")
    centre = None
    if touched is not None and (touched[1] == 0).any():
        tt_, aa_, _ = frame.ta(touched[0][touched[1] == 0])
        centre = (float(np.mean(tt_)), float(np.mean(aa_)))
    return Framing(far=eye("far"), close=eye("close", centre), cross=widen(CROSS_RANGE, belt), along=widen(ALONG_RANGE, belt),
                   profile=widen(PROFILE_RANGE, belt + rails))


def _eye(close: bool = False, view: Framing | None = None) -> rrb.EyeControls3D:
    # WHY from the far rail, a little above: the belt lies across the view, the sheets stack up, the arm stands behind
    if view is not None:
        position, target = view.close if close else view.far
        return rrb.EyeControls3D(position=position, look_target=target, eye_up=(0.0, 0.0, 1.0))
    if close:
        return rrb.EyeControls3D(position=(0.95, -0.55, 0.50), look_target=(0.20, 0.02, 0.13), eye_up=(0.0, 0.0, 1.0))
    return rrb.EyeControls3D(position=(1.10, -0.60, 0.52), look_target=(0.31, 0.06, 0.10), eye_up=(0.0, 0.0, 1.0))


def _x(lo: float, hi: float) -> rrb.TimeAxis:
    return rrb.TimeAxis(view_range=rr.TimeRange(start=rrb.TimeRangeBoundary.absolute(seq=int(lo)),
                                                end=rrb.TimeRangeBoundary.absolute(seq=int(hi))))


def _chart(origin: str, name: str, x: tuple[float, float], y: tuple[float, float], legend=rrb.Corner2D.RightTop,
           legend_column: float = 0.42):
    # WHY the x range runs past the belt on the right: the legend gets a blank column instead of covering the lines
    hi = x[1] + legend_column * (x[1] - x[0])
    return rrb.TimeSeriesView(origin=origin, name=name, axis_x=_x(x[0], hi), axis_y=rrb.ScalarAxis(range=y, zoom_lock=False),
                              plot_legend=rrb.PlotLegend(legend))


def _compare_tab(view: Framing | None = None) -> rrb.Container:
    view_ranges = view or Framing(far=((0, 0, 0), (0, 0, 0)), close=((0, 0, 0), (0, 0, 0)))
    return rrb.Horizontal(
        rrb.Vertical(
            rrb.Spatial3DView(origin="/world", name=f"3D, to scale · heights above the drawing × {LIFT:.0f} · solid = the drawing "
                              "· wire sheet = a source's fit, where it has points",
                              contents=["+ /world/cad/**", "+ /world/slices", "+ /world/truth/**", "+ /world/arm/**",
                                        *[f"+ /world/{s}/surface" for s in SOURCES], *[f"+ /world/{s}/rails" for s in SOURCES]],
                              eye_controls=_eye(view=view), line_grid=False),
            rrb.TextDocumentView(origin=f"/{KEY}/compare", name="What each line is"),
            row_shares=[5, 4]),
        rrb.Vertical(
            _chart("/slice/cross/all", "Cross-belt slice (looking along travel) · height above the drawing (mm) vs across the "
                   "belt (mm, left rail to right rail)", (-275, 275), view_ranges.cross),
            _chart("/slice/along/all", "Along-belt slice (from the side) · height above the drawing (mm) vs along travel (mm)",
                   (-460, 460), view_ranges.along),
            _chart("/slice/plan", "Top view · sideways drift (mm, counter-clockwise up) vs along travel (mm) · slope = direction",
                   (-460, 460), (-8.0, 8.0), rrb.Corner2D.LeftTop, 0.0),
            row_shares=[4, 3, 3]),
        column_shares=[1, 1], name="Compare")


def _source_tab(sid: str, label: str, extra: rrb.View | None, view: Framing | None = None) -> rrb.Container:
    view_ranges = view or Framing(far=((0, 0, 0), (0, 0, 0)), close=((0, 0, 0), (0, 0, 0)))
    what = {"depth": "dots = depth points", "charuco": "dots = board corners · rectangles = the board, frame by frame",
            "touch": "dots = touches · arrows = approach · the arm at one touch (real CAD)"}.get(sid, "dots = points")
    contents = ["+ /world/cad/**", "+ /world/slices", f"+ /world/{sid}/**"] + (["+ /world/arm/**", "+ /world/truth/conveyor"]
                                                                              if sid == "touch" else [])
    left = [rrb.Spatial3DView(origin="/world", name=f"3D · {what} · wire = the fitted belt · heights above the drawing × {LIFT:.0f}",
                              contents=contents, eye_controls=_eye(close=sid == "touch", view=view), line_grid=False),
            rrb.TextDocumentView(origin=f"/{KEY}/{sid}/card", name=f"{label}: its points, its fit, its numbers")]
    right = [_chart(f"/slice/cross/{sid}", "Cross-belt slice · the belt and its rails · height above the drawing (mm) vs across (mm)",
                    (-275, 275), view_ranges.profile),
             _chart(f"/slice/along/{sid}", "Along-belt slice · height above the drawing (mm) vs along travel (mm)", (-460, 460),
                    view_ranges.along)]
    shares = [1, 1]
    if extra is not None:
        right.append(extra)
        shares = [3, 3, 4]
    return rrb.Horizontal(rrb.Vertical(*left, row_shares=[5, 4]), rrb.Vertical(*right, row_shares=shares),
                          column_shares=[1, 1], name=label)


def blueprint(active_tab: int = 0, view: Framing | None = None) -> rrb.Blueprint:
    """The layout; ``view`` (``framing(**inputs)``) frames it on a record, ``None`` keeps the sample's tuned view."""
    tabs = [_compare_tab(view),
            _source_tab("depth", "Depth camera", rrb.Spatial2DView(origin="/picture/depth", name="The depth frame (colour = range)"),
                        view),
            _source_tab("charuco", "ChArUco board", rrb.Spatial2DView(
                origin="/picture/board", name="The camera's picture, frame 1 · every frame's board outline and corners"), view),
            _source_tab("touch", "Touch-off", rrb.TextDocumentView(origin=f"/{KEY}/touch/touches", name="Every touch"), view)]
    return rrb.Blueprint(rrb.Tabs(*tabs, active_tab=active_tab), rrb.BlueprintPanel(state="collapsed"),
                         rrb.SelectionPanel(state="collapsed"),
                         # WHY following: nothing here plays; a playing cursor would sweep a vertical line across the charts,
                         # following parks it at the timeline's end (AXIS_END_MM, off every chart)
                         rrb.TimePanel(state="collapsed", timeline=TIMELINE, play_state="following"))


# ── the sample: bam_fb_v2 over a conveyor with rails, in sim (bed_level_calibration_agent tools/belt_fit_evidence.py) ──
# WHY no arm in this sample: the record's arm_links/*.glb (bam_fb_v2's CAD) are not shipped in this public repo; open the
# record in bed_level_calibration_agent (--evidence .../fivebar-cell-rails/evidence.json) and the arm is drawn.


@functools.cache
def _inputs() -> dict[str, Any]:
    return ce.load(ASSET).to_fit_messages()


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    keep = set(DASHBOARD.inputs)
    return [(None, {k: v for k, v in _inputs().items() if k in keep})]


DASHBOARD = register(Dashboard(
    key=KEY,
    title="Belt fit",
    category="perception",
    summary="What did each source (depth camera, ChArUco board, touch-off) measure on the conveyor belt, what belt was "
    "fitted to those points, and where do the fits differ? A tab per source (its points and its fit) and a tab that "
    "compares the fits as three orthographic line charts.",
    consumes=(Metrics, Image, CameraInfo, TransformStamped, PointCloud, CollisionScene, MeshResource),
    inputs={
        "numbers": "every source's estimate and expected accuracy, the CAD frame, the truth in sim (calibration_evidence)",
        "seen": "the depth points in the arm's frame",
        "board_frames": "every ChArUco corner of every jogged frame, in the arm's frame (channel frame)",
        "board_outlines": "the board's four outline corners per frame (channel frame)",
        "touches": "the touch points; channels surface (belt, rail top, rail side face) and approach.x/y/z",
        "belt_cad": "the conveyor as drawn (its URDF: belt slab and rails)",
        "belt_truth": "sim only: the true conveyor (its URDF)",
        "truth_surface": "sim only: the true belt surface on a grid (channels row, col)",
        "fits": "a source's own fitted surface on a grid (channels row, col, source), when the record carries one",
        "arm_links": "the arm's CAD, one mesh file per link",
        "arm_pose": "every link's pose at the touch the arm is shown at",
        "depth": "the depth frame (16-bit mm)",
        "board": "the camera's picture with the ChArUco board on the belt",
        "camera": "the colour camera's intrinsics",
        "camera_pose": "the hand-eye estimate the cameras' pixels went through",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n"
        "from robot_dashboards import calibration_evidence as ce\n\n"
        'dash.show("belt_fit", **ce.load("evidence.json").to_fit_messages())'
    ),
))  # fmt: skip


def save(path: str | Path, inputs: dict[str, Any], active_tab: int = 0) -> Path:
    path = Path(path)
    rec = rr.RecordingStream(f"robot_dashboards_{KEY}")
    rec.save(str(path))
    rec.send_blueprint(blueprint(active_tab, framing(**inputs)), make_active=True, make_default=True)
    log(rec, **inputs)
    rec.flush()
    rec.disconnect()
    return path


def main(argv: list[str] | None = None) -> int:
    """``python -m robot_dashboards.dashboards.belt_fit [--evidence evidence.json] [--tab 0..3] [--without touch]
    [--save out.rrd] [--web]``. Without ``--evidence``, the bam_fb_v2 cell with rails in sim."""
    import argparse

    ap = argparse.ArgumentParser(prog="belt_fit")
    ap.add_argument("--evidence", type=Path, default=ASSET, help="a bam-calibration-evidence/1 record")
    ap.add_argument("--tab", type=int, default=0, help="the tab opened first: 0 compare, 1 depth, 2 ChArUco, 3 touch")
    ap.add_argument("--without", nargs="*", default=(), help="leave sources out (depth, charuco, touch): as if not submitted")
    ap.add_argument("--save", type=Path, help="write an .rrd instead of opening the viewer")
    ap.add_argument("--web", action="store_true", help="serve the web viewer instead of the desktop one")
    a = ap.parse_args(argv)
    inputs = ce.without(ce.load(a.evidence), *a.without).to_fit_messages()
    if a.save:
        print(save(a.save, inputs, a.tab))
        return 0
    rec = rr.RecordingStream(f"robot_dashboards_{KEY}")
    layout = blueprint(a.tab, framing(**inputs))
    if a.web:
        rr.serve_web_viewer(connect_to=rec.serve_grpc(default_blueprint=layout))
    else:
        rec.spawn(default_blueprint=layout)
    log(rec, **inputs)
    if a.web:
        import time

        print("serving; Ctrl+C to stop")
        while True:
            time.sleep(3600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

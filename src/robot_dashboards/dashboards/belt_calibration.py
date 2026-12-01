"""Belt calibration: where does every source put the conveyor belt, and do they agree within their accuracy?

The use case: a conveyor belt under a robot is located several ways at once (the CAD drawing, a depth camera, a
ChArUco board laid on the belt and jogged, the arm touching the belt and its rails). Each source is a number per
quantity (belt height, two tilts, direction, each rail) with an expected accuracy. This dashboard shows them together
so they check each other, says in one sentence whether they agree, and which one to use.

Zach 2026-12-01: "one viewer that just kind of allows you to see all of this data if it is submitted ... in a way, like
they kind of all help each other check each other a bit out ... we should have the nominal CAD value in here as well
... ultimately, finally, we're going to want to kind of pick one of them to use".

Inputs (robot_msgs; every one optional except ``numbers``; a layer appears only when its input was submitted):
``calibration_evidence.to_messages(load("evidence.json"))`` builds them from a bam-calibration-evidence/1 record
(docs/calibration-evidence.md).

Variants (the 2026-12-01 babble round, docs/proposals/belt-calibration-viewers-2026-12-01/): one recording, five
layouts. ``blueprint(variant)``; the registered dashboard is V1.
- V1 "Layer stack": one 3D scene, differences from CAD exaggerated (x15 up, x10 sideways), a toggleable layer per
  source; the answer and the agreement table beside it.
- V2 "Consensus": the fused estimate first; each source as a dot-and-whisker deviation from the most precise one.
- V3 "Camera picture": the camera's own background picture with every source's rails and direction drawn in, the
  ChArUco frame, and the depth frame coloured by height above the touch plane.
- V5 "Storyboard": a step timeline (CAD, depth, ChArUco, touch, decision); the belief and its error bar tighten per step.
(V4, "Small multiples", is a static page: robot_dashboards.calibration_card.)

WHY exaggerate (V1, V5): the sources differ by millimetres and tenths of a degree on a 0.45 m belt; drawn to scale
every plane is the same line (the confusion in felt_vs_seen_plane's 3D view). The factor is on screen in every title.
Angles in degrees on screen; data stays SI.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.geometry import TransformStamped
from robot_msgs.sensor import CameraInfo, Image, PointCloud
from robot_msgs.std import Metrics

from robot_dashboards import calibration_evidence as ce
from robot_dashboards.core import Dashboard, RerunView, register
from robot_dashboards.dashboards._perception_helpers import inner

KEY = "belt_calibration"
UP, SIDE = 15.0, 10.0           # exaggeration of differences from CAD: heights, sideways (rails, direction)
ASSET = Path(__file__).resolve().parents[1] / "assets" / "calibration_evidence" / "fivebar_cell_sim" / "evidence.json"
SOURCES3D = ("cad", "truth", "depth", "charuco", "touch", "fused")


def inferno(values: np.ndarray, low: float, high: float) -> np.ndarray:
    stops = np.array([[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51],
                      [249, 140, 10], [249, 201, 50], [252, 255, 164]], float)  # fmt: skip
    s = np.clip((np.asarray(values, float) - low) / max(high - low, 1e-12), 0.0, 1.0) * (len(stops) - 1)
    i = np.minimum(s.astype(int), len(stops) - 2)
    f = (s - i)[..., None]
    return np.round(stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def fmt(q: ce.Quantity, v: float | None, sign: bool = True) -> str:
    if v is None:
        return "–"
    return f"{v * q.scale:{'+' if sign else ''}.2f}"


# ── geometry, exaggerated about CAD ─────────────────────────────────────────────────────────────────────────────


class Exaggerate:
    """Differences from CAD scaled up so they can be seen: z about the CAD belt plane, across offsets of rails and the
    direction about CAD's. Points far from the belt (the camera) are left alone."""

    def __init__(self, cad: dict[str, Any], up: float = UP, side: float = SIDE):
        self.cad = ce.belt_shape(cad, {})
        self.up, self.side = up, side

    def z(self, pts: np.ndarray) -> np.ndarray:
        p = np.array(pts, float, copy=True)
        p[..., 2] = self.cad.ref[2] + (p[..., 2] - self.cad.ref[2]) * self.up
        return p

    def shape(self, q: dict[str, float]) -> ce.BeltShape:
        """The belt with its yaw and rail offsets exaggerated sideways (heights are exaggerated by z())."""
        big = dict(q)
        for k in ("yaw_rad", "rail_left_m", "rail_right_m"):
            if k in big:
                big[k] = big[k] * self.side
        return ce.belt_shape({"ref_xyz_m": self.cad.ref, "travel_yaw_rad": math.atan2(self.cad.t_dir[1], self.cad.t_dir[0]),
                              "half_width_m": -self.cad.rail_left_a}, big)


def belt_lines(shape: ce.BeltShape, half_len: float, grid: int = 4) -> list[np.ndarray]:
    a0, a1 = shape.rail_left_a, shape.rail_right_a
    out = [shape.point(np.array([-half_len, half_len, half_len, -half_len, -half_len]), np.array([a0, a0, a1, a1, a0]))]
    for a in np.linspace(a0, a1, grid + 2)[1:-1]:
        out.append(shape.point(np.linspace(-half_len, half_len, 2), np.full(2, a)))
    return out


def rail_line(shape: ce.BeltShape, side: str, half_len: float, lift: float) -> np.ndarray:
    a = shape.rail_left_a if side == "left" else shape.rail_right_a
    return shape.point(np.linspace(-half_len, half_len, 2), np.full(2, a), lift)


def frustum(T: np.ndarray, scale: float = 0.08) -> list[np.ndarray]:
    o = T[:3, 3]
    corners = [T[:3, 3] + T[:3, :3] @ np.array([x, y, 1.0]) * scale for x, y in ((-.7, -.4), (.7, -.4), (.7, .4), (-.7, .4))]
    return [np.array([o, c]) for c in corners] + [np.array(corners + [corners[0]])]


# ── the log: every layer, each only if its input was submitted ─────────────────────────────────────────────────


def log(
    rec: Any,
    numbers: Metrics | None = None,
    background: Image | None = None,
    board: Image | None = None,
    depth: Image | None = None,
    camera: CameraInfo | None = None,
    depth_camera: CameraInfo | None = None,
    camera_pose: TransformStamped | None = None,
    camera_pose_cad: TransformStamped | None = None,
    camera_pose_truth: TransformStamped | None = None,
    seen: PointCloud | None = None,
    seen_edges: PointCloud | None = None,
    board_corners: PointCloud | None = None,
    board_jog: PointCloud | None = None,
    touches: PointCloud | None = None,
    arm_chart_truth: PointCloud | None = None,
) -> None:
    if numbers is None:
        return
    stream = inner(rec)
    ev = ce.from_messages(numbers)
    _log_world(stream, ev, camera_pose, camera_pose_cad, camera_pose_truth, seen, board_corners, board_jog, touches,
               arm_chart_truth)
    _log_text(stream, ev)
    _log_deviation(stream, ev)
    _log_picture(stream, ev, background, board, depth, camera, depth_camera, camera_pose, touches, board_corners,
                 board_jog)
    _log_story(stream, ev, background, board, seen, touches, board_corners)


def _shapes(ev: ce.Evidence) -> dict[str, dict[str, float]]:
    out = {"cad": {}}
    if ev.truth:
        out["truth"] = dict(ev.truth.get("quantities", {}))
    for s in ev.sources:
        out[s.id] = ce.values(s.estimates)
    if len(ev.sources) > 1:
        out["fused"] = ce.values(ev.fused())
    return out


def _log_world(stream, ev, camera_pose, camera_pose_cad, camera_pose_truth, seen, board_corners, board_jog, touches,
               chart):
    ex = Exaggerate(ev.cad)
    half = float(ev.cad.get("belt_length_m", 0.9)) / 2
    rail_up = float(ev.cad.get("rail_top_above_belt_m", 0.025))
    for sid, q in _shapes(ev).items():
        col = ce.colour(sid)
        shape = ex.shape(q)
        width = 0.0025 if sid in ("fused",) else (0.0012 if sid == "cad" else 0.0018)
        stream.log(f"world/{sid}/belt", rr.LineStrips3D([ex.z(l) for l in belt_lines(shape, half, 3 if sid == "cad" else 0)],
                                                        colors=[col],
                                                        radii=width), static=True)
        hq = ce.BY_KEY["height_m"]
        # WHY spread along the belt: at one corner the six labels piled up (round 1 still)
        k = SOURCES3D.index(sid) if sid in SOURCES3D else 0
        corner = ex.z(shape.point(-half + (k + 0.5) * (2 * half / len(SOURCES3D)), shape.rail_right_a + 0.04))
        tag = ev.label(sid) + (f" · {q['height_m'] * 1e3:+.1f} mm" if "height_m" in q else "")
        stream.log(f"world/{sid}/label", rr.Points3D([corner], colors=[col], radii=0.004, labels=[tag], show_labels=True),
                   static=True)
        for side in ("left", "right"):
            if sid in ("cad", "truth", "fused") or f"rail_{side}_m" in q:
                if sid == "fused" and f"rail_{side}_m" not in q:
                    continue
                stream.log(f"world/{sid}/rail_{side}", rr.LineStrips3D([ex.z(rail_line(shape, side, half, rail_up / UP))],
                                                                       colors=[col], radii=width * 1.6), static=True)
        if sid in ("cad", "truth", "fused") or "yaw_rad" in q:
            if sid == "fused" and "yaw_rad" not in q:
                continue
            start = ex.z(shape.point(-0.15, 0.0, 0.002))
            stream.log(f"world/{sid}/direction", rr.Arrows3D(origins=[start], vectors=[shape.t_dir * 0.30], colors=[col],
                                                             radii=width * 1.5), static=True)
    for name, msg, sid in (("cad", camera_pose_cad, "cad"), ("estimate", camera_pose, "depth"),
                           ("truth", camera_pose_truth, "truth")):
        if msg is not None:
            T = msg.transform.to_matrix() if hasattr(msg.transform, "to_matrix") else np.asarray(msg.transform.matrix())
            label = {"cad": "camera · CAD", "estimate": "camera · hand-eye estimate", "truth": "camera · truth (sim)"}[name]
            stream.log(f"world/camera/{name}", rr.LineStrips3D(frustum(T), colors=[ce.colour(sid)], radii=0.0012,
                                                               labels=[label], show_labels=True), static=True)
    if seen is not None:
        pts = np.asarray(seen.points)
        pts = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 5000), replace=False)]
        stream.log("world/depth/raw_points", rr.Points3D(ex.z(pts), colors=[(*ce.colour("depth"), 90)], radii=0.0009),
                   static=True)
    if board_corners is not None:
        stream.log("world/charuco/corners", rr.Points3D(ex.z(np.asarray(board_corners.points)),
                                                        colors=[ce.colour("charuco")], radii=0.002), static=True)
    if board_jog is not None:
        p = ex.z(np.asarray(board_jog.points))
        stream.log("world/charuco/jog", rr.Arrows3D(origins=[p[0]], vectors=[p[1] - p[0]], colors=[ce.colour("charuco")],
                                                    radii=0.002, labels=["board jogged 0.20 m"], show_labels=True),
                   static=True)
    if touches is not None:
        pts = np.asarray(touches.points)
        surf = np.asarray(touches.channels.get("surface", np.zeros(len(pts))))
        stream.log("world/touch/points", rr.Points3D(ex.z(pts), colors=[ce.colour("touch")], radii=0.004,
                                                     labels=[f"t{i:02d}" for i in range(len(pts))], show_labels=False),
                   static=True)
        belt = pts[surf == 0]
        # repeated samples at one point: one vertex per point (their mean), or the triangulation degenerates
        keys = np.round(belt[:, :2], 3)
        belt = np.array([belt[(keys == k).all(1)].mean(0) for k in np.unique(keys, axis=0)]) if len(belt) else belt
        if len(belt) >= 3:   # the joint-space keep-out: the touched configurations through nominal FK, as a surface
            from matplotlib.tri import Triangulation  # noqa: PLC0415  (Delaunay; matplotlib is robot_msgs' plot extra)

            tri = Triangulation(belt[:, 0], belt[:, 1]).triangles
            stream.log("world/touch/keepout_mesh", rr.Mesh3D(vertex_positions=ex.z(belt), triangle_indices=tri,
                                                             vertex_colors=[(*ce.colour("touch"), 70)] * len(belt)),
                       static=True)
    if chart is not None:
        stream.log("world/truth/arm_chart", rr.Points3D(ex.z(np.asarray(chart.points)), colors=[ce.colour("truth")],
                                                        radii=0.0018), static=True)


def _sig(q: ce.Quantity, e: ce.Estimate) -> str:
    return f"{e.value * q.scale:+.2f} ± {e.sigma * q.scale:.2g}"


def answer_markdown(ev: ce.Evidence) -> str:
    picks = ev.recommend()
    lines = [f"### {ev.headline()}", ""]
    lines.append("**Use** " + "; ".join(f"{ce.swatch(p.source)} {ev.label(p.source)} for "
                                       f"{ce.BY_KEY[p.quantity].label}" for p in picks) + ".")
    lines += ["", "| quantity | use | value from CAD | why |", "|---|---|---:|---|"]
    for p in picks:
        q = ce.BY_KEY[p.quantity]
        lines.append(f"| {q.label} | {ce.swatch(p.source)} {ev.label(p.source)} | {fmt(q, p.value)} ± "
                     f"{p.sigma * q.scale:.2g} {q.unit} | {p.why} |")
    sus = ev.disagreements()
    if sus:
        lines += ["", "**What to check**"]
        for d in sus:
            q = ce.BY_KEY[d["quantity"]]
            lines.append(f"- {q.label}: {', '.join(ev.label(s) for s in d['camp'])} lean the same way "
                         f"(they share: {', '.join(ce._plain(x) for x in d['camp_shares']) or 'nothing'}); "
                         f"{ev.label(d['reference'])} leans on {', '.join(ce._plain(x) for x in d['reference_leans_on'])}.")
    return "\n".join(lines)


def agreement_markdown(ev: ce.Evidence) -> str:
    srcs = list(ev.sources)
    head = "| quantity | ⬜ CAD |" + "".join(f" {ce.swatch(s.id)} {s.label} |" for s in srcs)
    head += " ◆ fused |" + (" 🟫 truth (sim) |" if ev.truth else "")
    lines = ["Each cell: the source's value as a difference from CAD ± its expected accuracy (1 sigma). "
             "⚠ = more than 2 sigma from the most precise source.", "", head,
             "|---|---:|" + "---:|" * len(srcs) + "---:|" + ("---:|" if ev.truth else "")]
    fused = ev.fused()
    for q in ev.quantities():
        flags = {c.source: c for c in ev.against_best(q.key)}
        row = f"| {q.label} ({q.unit}) | 0 |"
        for s in srcs:
            e = s.estimates.get(q.key)
            if e is None:
                row += " not measured |"
                continue
            c = flags.get(s.id)
            mark = f" ⚠ {abs(c.z):.1f}σ" if c is not None and c.verdict in ("check", "outlier") else ""
            best = " (most precise)" if c is not None and c.verdict == "reference" else ""
            row += f" {_sig(q, e)}{mark}{best} |"
        f = fused.get(q.key)
        row += f" {_sig(q, f)} |" if f else " – |"
        if ev.truth:
            row += f" {fmt(q, ev.truth_value(q.key))} |"
        lines.append(row)
    lines += ["", "**Expected accuracy, where it comes from:** a cited budget per source (the record's `why_sigma`), "
              "not fitted to this belt.", "",
              "**Legend:** " + " · ".join(f"{ce.swatch(k)} {ce.COLOURS[k][2]}" for k in ("cad", "depth", "charuco", "touch",
                                                                                          "fused", "truth"))]
    return "\n".join(lines)


def _log_text(stream, ev):
    stream.log(f"{KEY}/answer", rr.TextDocument(answer_markdown(ev), media_type="text/markdown"), static=True)
    stream.log(f"{KEY}/agreement", rr.TextDocument(agreement_markdown(ev), media_type="text/markdown"), static=True)
    legend = [f"**What you are looking at** (3D, differences from CAD exaggerated: heights × {UP:.0f}, rails and "
              f"direction × {SIDE:.0f}; the belt itself is to scale)", ""]
    for k in ("cad", "depth", "charuco", "touch", "fused", "truth"):
        if k in ("cad", "fused") or ev.source(k) or (k == "truth" and ev.truth):
            lines = {"cad": "the drawing: belt outline, rails, travel arrow, camera",
                     "depth": "belt outline, rails and direction from the depth frame; faint dots = its points",
                     "charuco": "the board's plane, its corners, the jog arrow (belt direction)",
                     "touch": "the plane fitted to the touches; the green sheet = the touched joint configurations "
                              "through nominal FK (what the arm believes the belt is)",
                     "fused": "every source averaged by its accuracy",
                     "truth": "the hidden truth (sim only)"}[k]
            legend.append(f"- {ce.swatch(k)} **{ce.COLOURS[k][2]}**: {lines}")
    legend += ["", "Hide or show a source: the eye icons in the left panel (world/depth, world/charuco, …); the "
               "depth camera's own points start hidden (world/depth/raw_points)."]
    stream.log(f"{KEY}/legend", rr.TextDocument("\n".join(legend), media_type="text/markdown"), static=True)


# ── V2: dot-and-whisker deviations from the most precise source ─────────────────────────────────────────────────


def _log_deviation(stream, ev):
    """A chart drawn in a 2D view: one row per quantity, centred on the most precise source; each source a dot with its
    own 1-sigma whisker on its own line, its name and difference in a fixed column on the right (WHY a column: labels
    at the dots overlapped where sources agree, the case that matters most); the reference's ±2 sigma shaded; CAD and
    the truth as labelled ticks. Each row has its own scale and unit, written at its ends."""
    qs = ev.quantities()
    plot_l, plot_r, text_x, row_gap = 250.0, 900.0, 1110.0, 26.0
    strips, strip_cols, strip_r = [], [], []
    dots, dot_cols, dot_lab = [], [], []
    texts, text_cols, text_lab = [], [], []
    y = 30.0
    for q in qs:
        rows = ev.against_best(q.key)
        ref = rows[0].value
        others = [abs(c.value - ref) + c.sigma for c in rows]
        tv = ev.truth_value(q.key)
        span = max(others + [abs(ref), abs(tv - ref) if tv is not None else 0.0, 1e-9]) * 1.1
        h = 20.0 * (len(rows) + 1)

        def X(v, ref=ref, span=span):
            return plot_l + (plot_r - plot_l) * (0.5 + 0.5 * (v - ref) / span)

        texts.append([120, y + h / 2])
        text_lab.append(f"{q.label} ({q.unit})")
        text_cols.append((225, 225, 225))
        sig = rows[0].sigma
        strips.append([[X(ref - 2 * sig), y + h / 2], [X(ref + 2 * sig), y + h / 2]])
        strip_cols.append((*ce.colour(rows[0].source), 45))
        strip_r.append(h / 2)
        strips.append([[plot_l, y + h + 4], [plot_r, y + h + 4]])
        strip_cols.append((80, 80, 80))
        strip_r.append(0.8)
        for v, sid, name in ((0.0, "cad", "CAD"), (tv, "truth", "truth")):
            if v is not None:
                strips.append([[X(v), y - 2], [X(v), y + h]])
                strip_cols.append(ce.colour(sid))
                strip_r.append(1.2)
                dots.append([X(v), y - 2])
                dot_cols.append(ce.colour(sid))
                dot_lab.append(name)
        for k, c in enumerate(rows):
            yy = y + 20.0 * (k + 1)
            warn = c.verdict in ("check", "outlier")
            col = ce.AMBER if c.verdict == "check" else (ce.RED if c.verdict == "outlier" else ce.colour(c.source))
            strips.append([[X(c.value - c.sigma), yy], [X(c.value + c.sigma), yy]])
            strip_cols.append(ce.colour(c.source))
            strip_r.append(1.8)
            dots.append([X(c.value), yy])
            dot_cols.append(col)
            dot_lab.append("")
            diff = (c.value - ref) * q.scale
            texts.append([text_x, yy])
            text_cols.append(col)
            text_lab.append(f"{ce.swatch(c.source)} {ev.label(c.source)}  most precise, {c.value * q.scale:+.2f} from CAD"
                            if c.verdict == "reference" else
                            f"{ce.swatch(c.source)} {ev.label(c.source)}  {diff:+.2f} {q.unit}"
                            + (f"  ⚠ {abs(c.z):.1f} sigma" if warn else "  agrees"))
        texts.append([plot_l, y + h + 14])
        text_lab.append(f"{-span * q.scale:+.2g}")
        text_cols.append((140, 140, 140))
        texts.append([plot_r, y + h + 14])
        text_lab.append(f"{span * q.scale:+.2g} {q.unit}")
        text_cols.append((140, 140, 140))
        y += h + row_gap
    stream.log(f"{KEY}/deviation/lines", rr.LineStrips2D(strips, colors=strip_cols, radii=strip_r), static=True)
    stream.log(f"{KEY}/deviation/dots", rr.Points2D(dots, colors=dot_cols, radii=5.0, labels=dot_lab, show_labels=True),
               static=True)
    stream.log(f"{KEY}/deviation/text", rr.Points2D(texts, colors=text_cols, radii=0.5, labels=text_lab, show_labels=True),
               static=True)
    fused = ev.fused()
    lines_md = [f"### {ev.headline()}", "", "**The fused belt** (every source averaged by its expected accuracy), "
                "as a difference from CAD:", ""]
    for q in qs:
        f = fused.get(q.key)
        if f:
            lines_md.append(f"- **{q.label}**: {f.value * q.scale:+.2f} ± {f.sigma * q.scale:.2g} {q.unit}")
    lines_md += ["", "Below, each row centres on the most precise source; the shaded band is its ±2 sigma; whiskers "
                 "are each source's own ±1 sigma; amber / red = 2-3 / over 3 sigma away."]
    stream.log(f"{KEY}/consensus", rr.TextDocument("\n".join(lines_md), media_type="text/markdown"), static=True)


# ── V3: the camera's picture ───────────────────────────────────────────────────────────────────────────────────


def _project(K: np.ndarray, T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pc = (pts - T[:3, 3]) @ T[:3, :3]
    return (pc[:, :2] / pc[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def _K(info: CameraInfo) -> np.ndarray:
    return np.asarray(info.k, float).reshape(3, 3)


def _log_picture(stream, ev, background, board, depth, camera, depth_camera, camera_pose, touches, board_corners,
                 board_jog):
    if camera_pose is None:
        return
    T = camera_pose.transform.to_matrix()
    half = float(ev.cad.get("belt_length_m", 0.9)) / 2
    if background is not None and camera is not None:
        K = _K(camera)
        stream.log(f"{KEY}/picture/image", rr.Image(np.asarray(background.data)), static=True)
        for sid, q in _shapes(ev).items():
            shape = ce.belt_shape(ev.cad, q)
            col = ce.colour(sid)
            strips, tags = [], []
            for side in ("left", "right"):
                if sid in ("cad", "truth") or f"rail_{side}_m" in q:
                    strips.append(_project(K, T, rail_line(shape, side, half * 0.95, 0.0)))
            if sid in ("cad", "truth") or "yaw_rad" in q:
                strips.append(_project(K, T, shape.point(np.linspace(-0.3, 0.3, 2), np.zeros(2))))
            if strips:
                stream.log(f"{KEY}/picture/{sid}", rr.LineStrips2D(strips, colors=[col], radii=1.2), static=True)
                p = _project(K, T, shape.point(np.array([0.32]), np.array([shape.rail_right_a - 0.03 - 0.025 *
                                               (SOURCES3D.index(sid) if sid in SOURCES3D else 0)])))
                stream.log(f"{KEY}/picture/{sid}_label", rr.Points2D(p, colors=[col], radii=3, labels=[ev.label(sid)],
                                                                    show_labels=True), static=True)
        if touches is not None:
            stream.log(f"{KEY}/picture/touch_points", rr.Points2D(_project(K, T, np.asarray(touches.points)),
                                                                 colors=[ce.colour("touch")], radii=4), static=True)
    if board is not None and camera is not None:
        K = _K(camera)
        stream.log(f"{KEY}/board/image", rr.Image(np.asarray(board.data)), static=True)
        if board_corners is not None:
            stream.log(f"{KEY}/board/corners", rr.Points2D(_project(K, T, np.asarray(board_corners.points)),
                                                          colors=[ce.colour("charuco")], radii=3), static=True)
        if board_jog is not None:
            p = _project(K, T, np.asarray(board_jog.points))
            stream.log(f"{KEY}/board/jog", rr.Arrows2D(origins=[p[0]], vectors=[p[1] - p[0]], colors=[ce.colour("charuco")],
                                                      radii=2), static=True)
            stream.log(f"{KEY}/board/jog_label", rr.Points2D([p[1] + [0, -60]], colors=[ce.colour("charuco")], radii=0.5,
                                                            labels=["after the 0.20 m jog: the belt's direction"],
                                                            show_labels=True), static=True)
    if depth is not None and depth_camera is not None:
        # every depth pixel's height above the most precise belt plane (touch if submitted), inferno
        Kd = _K(depth_camera)
        mm = np.asarray(depth.data, float)
        h, w = mm.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = mm / 1000.0
        pc = np.stack([(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z], -1)
        pb = pc @ T[:3, :3].T + T[:3, 3]
        ref_src = ev.against_best("height_m")[0].source if ev.against_best("height_m") else "cad"
        shape = ce.belt_shape(ev.cad, ce.values(ev.source(ref_src).estimates) if ev.source(ref_src) else {})
        t, a = ((pb[..., :2] - shape.ref[:2]) @ shape.t_dir[:2]), ((pb[..., :2] - shape.ref[:2]) @ shape.a_dir[:2])
        above = (pb[..., 2] - shape.z(t, a)) * 1000.0
        on = (mm > 0) & (a > shape.rail_left_a + 0.01) & (a < shape.rail_right_a - 0.01)
        lo, hi = -6.0, 6.0
        # WHY smooth (9 x 9 mean over belt pixels): one pixel's stereo noise is ~2.8 mm at 0.62 m, as big as the
        # offset we look for; the mean shows the pattern (a rigid offset, a tilt) the noise hides.
        k = 9
        num = np.where(on, above, 0.0)
        cnt = on.astype(float)
        box = np.ones(k) / k
        for axis in (0, 1):
            num = np.apply_along_axis(lambda r: np.convolve(r, box, "same"), axis, num)
            cnt = np.apply_along_axis(lambda r: np.convolve(r, box, "same"), axis, cnt)
        smooth = np.where(cnt > 0.3, num / np.maximum(cnt, 1e-9), 0.0)
        img = inferno(smooth, lo, hi)
        img[~on] = (40, 40, 40)
        stream.log(f"{KEY}/depth_vs_plane", rr.Image(img), static=True)
        med = float(np.nanmedian(np.where(on, above, np.nan)))
        stream.log(f"{KEY}/picture_numbers", rr.TextDocument(
            f"### {ev.headline()}\n\n**Depth frame, coloured by height above the {ev.label(ref_src)} plane** "
            f"(inferno: dark {lo:+.0f} mm → bright {hi:+.0f} mm; grey = not belt). Median {med:+.1f} mm: "
            f"{'the depth camera sees the belt higher' if med > 0 else 'the depth camera sees the belt lower'} than "
            f"{ev.label(ref_src)} puts it.\n\n**On the picture:** each source's rails and travel line, drawn through "
            "the hand-eye estimate. A millimetre is about one pixel here, so the picture shows WHERE each source "
            "looked, the numbers show HOW FAR apart they are.\n\n" + agreement_markdown(ev),
            media_type="text/markdown"), static=True)


# ── V5: the storyboard ───────────────────────────────────────────────────────────────────────────────────────────


STEPS = (("cad", "1 · CAD", "What the drawing says: the belt top, the rails 0.45 m apart, travel along the arrow."),
         ("depth", "2 · Depth camera", "One depth frame of the empty belt, through the hand-eye estimate: a plane fit and "
                                       "the rails' step edges."),
         ("charuco", "3 · ChArUco board", "A 7 x 5 board laid on the belt, detected, solved by PnP; the belt jogged 0.20 m "
                                          "and the board found again: the direction."),
         ("touch", "4 · Touch-off", "The arm touches the belt and the near rail; joint readings at contact through the "
                                    "nominal model."),
         ("decision", "5 · Decision", "Which source to use for each quantity, and what to check."))


def _log_story(stream, ev, background, board, seen, touches, board_corners):
    ex = Exaggerate(ev.cad)
    half = float(ev.cad.get("belt_length_m", 0.9)) / 2
    have = ["cad"] + [s.id for s in ev.sources]
    steps = [s for s in STEPS if s[0] in have or s[0] == "decision"]
    for i, (sid, title, what) in enumerate(steps):
        stream.set_time("step", sequence=i)
        so_far = [x for x in have if x in [st[0] for st in steps[: i + 1]] and x != "cad"]
        sub = ce.without(ev, *[s.id for s in ev.sources if s.id not in so_far]) if so_far else None
        if sid in ("cad",) or sid == "decision":
            q = {} if sid == "cad" else ce.values(ev.fused())
        else:
            q = ce.values(ev.source(sid).estimates)
        col = ce.colour("fused" if sid == "decision" else sid)
        stream.log(f"story/world/{sid}", rr.LineStrips3D([ex.z(l) for l in belt_lines(ex.shape(q), half)], colors=[col],
                                                         radii=0.0022 if sid == "decision" else 0.0016))
        if sid == "depth" and seen is not None:
            pts = np.asarray(seen.points)[:: max(1, len(seen.points) // 4000)]
            stream.log("story/world/depth_points", rr.Points3D(ex.z(pts), colors=[(*ce.colour("depth"), 90)], radii=0.0009))
        if sid == "charuco" and board_corners is not None:
            stream.log("story/world/charuco_corners", rr.Points3D(ex.z(np.asarray(board_corners.points)),
                                                                  colors=[ce.colour("charuco")], radii=0.002))
        if sid == "touch" and touches is not None:
            stream.log("story/world/touches", rr.Points3D(ex.z(np.asarray(touches.points)), colors=[ce.colour("touch")],
                                                          radii=0.004))
        if sid == "depth" and background is not None:
            stream.log("story/picture", rr.Image(np.asarray(background.data)))
        if sid == "charuco" and board is not None:
            stream.log("story/picture", rr.Image(np.asarray(board.data)))
        # the belief so far and how this step moved it
        card = [f"## {title}", "", what, ""]
        if sid == "decision":
            card = [f"## {title}", "", answer_markdown(ev), "", "**The belief after every source:**", ""]
        if sub is not None and sub.sources:
            belief = sub.fused()
            prev = ce.without(sub, sid).fused() if sid not in ("cad", "decision") and len(sub.sources) > 1 else {}
            card += ["| quantity | this source | belief so far | moved by |", "|---|---:|---:|---:|"]
            for qq in ev.quantities():
                b = belief.get(qq.key)
                if b is None:
                    continue
                mine = ev.source(sid).estimates.get(qq.key) if ev.source(sid) else None
                p = prev.get(qq.key)
                moved = f"{(b.value - p.value) * qq.scale:+.2f} {qq.unit}" if p else "first"
                card.append(f"| {qq.label} | {_sig(qq, mine) if mine else '–'} | {_sig(qq, b)} {qq.unit} | {moved} |")
                stream.log(f"story/belief/{qq.short.replace(' ', '_')}/value", rr.Scalars([b.value * qq.scale]))
                stream.log(f"story/belief/{qq.short.replace(' ', '_')}/plus", rr.Scalars([(b.value + 2 * b.sigma) * qq.scale]))
                stream.log(f"story/belief/{qq.short.replace(' ', '_')}/minus", rr.Scalars([(b.value - 2 * b.sigma) * qq.scale]))
            if sid != "decision" and len(sub.sources) > 1:
                d = sub.disagreements()
                card += ["", f"**Check:** {sub.headline()}" if d else "**Check:** everything so far agrees."]
        else:
            for qq in ev.quantities():
                for part in ("value", "plus", "minus"):
                    stream.log(f"story/belief/{qq.short.replace(' ', '_')}/{part}", rr.Scalars([0.0]))
        if ev.truth:
            for qq in ev.quantities():
                tv = ev.truth_value(qq.key)
                if tv is not None:
                    stream.log(f"story/belief/{qq.short.replace(' ', '_')}/truth", rr.Scalars([tv * qq.scale]))
        stream.log("story/card", rr.TextDocument("\n".join(card), media_type="text/markdown"))
    stream.reset_time()
    for qq in ev.quantities():
        base = f"story/belief/{qq.short.replace(' ', '_')}"
        stream.log(f"{base}/value", rr.SeriesLines(colors=[ce.colour("fused")], names=["belief"], widths=[2.5]), static=True)
        for part in ("plus", "minus"):
            stream.log(f"{base}/{part}", rr.SeriesLines(colors=[(150, 150, 150)], names=[f"belief {'+' if part == 'plus' else '−'}2σ"],
                                                        widths=[1.0]), static=True)
        stream.log(f"{base}/truth", rr.SeriesLines(colors=[ce.colour("truth")], names=["truth (sim)"], widths=[1.0]),
                   static=True)


# ── the five layouts ──────────────────────────────────────────────────────────────────────────────────────────


def _eye():
    # WHY from the side, low: looking along the belt's travel, the sources' planes stack as lines you can count
    return rrb.EyeControls3D(position=(1.05, -0.62, 0.30), look_target=(0.35, 0.04, 0.085), eye_up=(0.0, 0.0, 1.0))


def blueprint(variant: str = "v1") -> rrb.Blueprint:
    if variant == "v1":
        layout = rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="/world", name=f"3D · every source's belt · differences from CAD × {UP:.0f} up, "
                                  f"× {SIDE:.0f} sideways", eye_controls=_eye(),
                                  overrides={"world/depth/raw_points": rrb.EntityBehavior(visible=False)}),
                rrb.Vertical(
                    rrb.TextDocumentView(origin=f"/{KEY}/answer", name="The answer: which source to use"),
                    rrb.TextDocumentView(origin=f"/{KEY}/legend", name="Legend: what each colour is"),
                    row_shares=[3, 2]),
                column_shares=[3, 2]),
            rrb.TextDocumentView(origin=f"/{KEY}/agreement", name="Every source, every quantity (difference from CAD "
                                 "± its expected accuracy, 1 sigma)"),
            row_shares=[5, 3])
        return rrb.Blueprint(layout, rrb.BlueprintPanel(state="expanded"), rrb.SelectionPanel(state="collapsed"),
                             rrb.TimePanel(state="collapsed"))
    if variant == "v2":
        layout = rrb.Vertical(
            rrb.Horizontal(
                rrb.TextDocumentView(origin=f"/{KEY}/consensus", name="The fused belt, and who disagrees"),
                rrb.Spatial3DView(origin="/world", name=f"3D · fused belt (white) · × {UP:.0f} up",
                                  contents=["/world/fused/**", "/world/cad/**", "/world/touch/points"], eye_controls=_eye()),
                column_shares=[3, 2]),
            rrb.Spatial2DView(origin=f"/{KEY}/deviation", name="Each source vs the most precise one · whisker = its "
                              "own ±1 sigma · band = the reference's ±2 sigma"),
            row_shares=[2, 3])
        return rrb.Blueprint(layout, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
                             rrb.TimePanel(state="collapsed"))
    if variant == "v3":
        layout = rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin=f"/{KEY}/picture", name="The camera's background picture · every source's rails "
                                  "and travel line drawn in"),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin=f"/{KEY}/board", name="ChArUco frame · corners found · the jog"),
                    rrb.Spatial2DView(origin=f"/{KEY}/depth_vs_plane", name="Depth frame · height above the best plane "
                                      "(inferno, ±6 mm, 9 px mean)")),
                row_shares=[3, 2]),
            rrb.TextDocumentView(origin=f"/{KEY}/picture_numbers", name="What the pictures say, in numbers"),
            column_shares=[3, 2])
        return rrb.Blueprint(layout, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
                             rrb.TimePanel(state="collapsed"))
    if variant == "v5":
        qs = ("height", "tilt_across", "tilt_along", "direction")
        layout = rrb.Horizontal(
            rrb.Vertical(
                rrb.TextDocumentView(origin="/story/card", name="This step"),
                rrb.Spatial3DView(origin="/story/world", name=f"3D · the belt as each step sees it · × {UP:.0f} up, "
                                  f"× {SIDE:.0f} sideways", eye_controls=_eye()),
                row_shares=[2, 3]),
            rrb.Vertical(
                rrb.Spatial2DView(origin="/story/picture", name="What this step looked at"),
                *[rrb.TimeSeriesView(origin=f"/story/belief/{q}", name=f"belief so far · {q.replace('_', ' ')} "
                                     f"({'mm' if q == 'height' else '°'}) ± 2 sigma, per step") for q in qs],
                row_shares=[3, 2, 2, 2, 2]),
            column_shares=[3, 2])
        return rrb.Blueprint(layout, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
                             rrb.TimePanel(state="collapsed"))
    raise ValueError(f"no variant {variant!r}: v1, v2, v3, v5 (v4 is robot_dashboards.calibration_card)")


def save_variant(path: str | Path, variant: str, inputs: dict[str, Any]) -> Path:
    """One variant's recording: every layer the inputs carry, under that variant's layout."""
    path = Path(path)
    rec = rr.RecordingStream(f"robot_dashboards_{KEY}_{variant}")
    rec.save(str(path), default_blueprint=blueprint(variant))
    log(rec, **inputs)
    rec.flush()
    rec.disconnect()
    return path


# ── the sample: bam_fb_v2 over the conveyor in sim (bed_level_calibration_agent tools/fivebar_cell_evidence.py) ──


@functools.cache
def _inputs() -> dict[str, Any]:
    return ce.load(ASSET).to_messages()


def sample() -> list[tuple[float | None, dict[str, Any]]]:
    return [(None, dict(_inputs()))]


register(Dashboard(
    key=KEY,
    title="Belt calibration",
    category="perception",
    summary="Where does every source (CAD, depth camera, ChArUco board, touch-off) put the conveyor belt's plane, "
    "direction and rails, do they agree within their expected accuracy, and which one should the robot use?",
    consumes=(Metrics, Image, CameraInfo, TransformStamped, PointCloud),
    inputs={
        "numbers": "every source's estimate and expected accuracy, the CAD frame, the truth in sim (calibration_evidence)",
        "background": "the camera's colour picture of the empty belt",
        "board": "the camera's picture with the ChArUco board on the belt",
        "depth": "the depth frame (16-bit mm)",
        "camera": "the colour camera's intrinsics",
        "depth_camera": "the depth camera's intrinsics",
        "camera_pose": "the hand-eye estimate the cameras' pixels went through",
        "camera_pose_cad": "the camera as drawn",
        "camera_pose_truth": "the camera's true pose (sim only)",
        "seen": "the depth points in the arm's frame",
        "seen_edges": "the rail edges found in the depth frame",
        "board_corners": "the ChArUco corners in the arm's frame",
        "board_jog": "the board's origin before and after the jog",
        "touches": "the touch points (nominal FK of the contact joints), channel surface",
        "arm_chart_truth": "sim only: where the arm must be sent to touch the true belt",
    },
    viewers={"rerun": RerunView(blueprint=blueprint, log=log)},
    sample=sample,
    code=(
        "import robot_dashboards as dash\n"
        "from robot_dashboards import calibration_evidence as ce\n\n"
        'dash.show("belt_calibration", **ce.load("evidence.json").to_messages())'
    ),
))  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Open one variant in the Rerun viewer: ``python -m robot_dashboards.dashboards.belt_calibration v2 [--evidence
    evidence.json] [--save out.rrd] [--web]``. Without ``--evidence``, the bam_fb_v2 cell in sim."""
    import argparse

    ap = argparse.ArgumentParser(prog="belt_calibration")
    ap.add_argument("variant", nargs="?", default="v1", choices=("v1", "v2", "v3", "v5"))
    ap.add_argument("--evidence", type=Path, default=ASSET, help="a bam-calibration-evidence/1 record")
    ap.add_argument("--without", nargs="*", default=(), help="leave sources out (depth, charuco, touch): as if not submitted")
    ap.add_argument("--save", type=Path, help="write an .rrd instead of opening the viewer")
    ap.add_argument("--web", action="store_true", help="serve the web viewer instead of the desktop one")
    a = ap.parse_args(argv)
    inputs = ce.without(ce.load(a.evidence), *a.without).to_messages()
    if a.save:
        print(save_variant(a.save, a.variant, inputs))
        return 0
    rec = rr.RecordingStream(f"robot_dashboards_{KEY}_{a.variant}")
    if a.web:
        rr.serve_web_viewer(connect_to=rec.serve_grpc(default_blueprint=blueprint(a.variant)))
    else:
        rec.spawn(default_blueprint=blueprint(a.variant))
    log(rec, **inputs)
    if a.web:
        import time

        print("serving; Ctrl+C to stop")
        while True:
            time.sleep(3600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

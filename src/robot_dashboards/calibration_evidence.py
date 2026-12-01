"""Calibration evidence: every source's estimate of a conveyor belt (plane, direction, rails), with its expected
accuracy, plus the raw data behind it. The one input every belt-calibration viewer reads (docs/calibration-evidence.md).

    ev = calibration_evidence.load("evidence.json")      # bam-calibration-evidence/1
    ev.fused()                                           # inverse-variance consensus per quantity
    ev.checks()                                          # each source against the others: agrees / check / outlier
    ev.recommend()                                       # which source to use per quantity, and why
    ev.to_messages()                                     # the same evidence as robot_msgs messages (dashboard inputs)

Producers write the JSON (no import of this module: a calibration agent never imports a viewer); this module reads it
and does the cross-checking maths, so every viewer shows the same numbers. Values are SI (m, rad) and DELTAS from the
CAD nominal: a source that agrees with CAD reports zeros. Viewers convert to mm and degrees.

Zach 2026-12-01: "one viewer that just kind of allows you to see all of this data if it is submitted ... they kind of
all help each other check each other". WHY a sigma per estimate: "to say something accurate here, we also need to know
like how accurate we can expect each of these measurements to be".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "bam-calibration-evidence/1"


@dataclass(frozen=True)
class Quantity:
    key: str            # the JSON key (SI)
    label: str          # plain words
    unit: str           # display unit
    scale: float        # SI -> display
    short: str


QUANTITIES = (
    Quantity("height_m", "belt height", "mm", 1e3, "height"),
    Quantity("tilt_across_rad", "tilt across the belt", "°", 180 / math.pi, "tilt across"),
    Quantity("tilt_along_rad", "tilt along travel", "°", 180 / math.pi, "tilt along"),
    Quantity("yaw_rad", "belt direction (yaw)", "°", 180 / math.pi, "direction"),
    Quantity("rail_left_m", "left rail", "mm", 1e3, "left rail"),
    Quantity("rail_right_m", "right rail", "mm", 1e3, "right rail"),
)
BY_KEY = {q.key: q for q in QUANTITIES}

# One colour per source, matched to an emoji square so a text table carries the same legend as the 3D view.
# WHY no orange / yellow / red for a source: amber and red mean "a problem" here (calm UI rule), never "a source".
COLOURS = {
    "cad": ((150, 150, 150), "⬜", "CAD nominal"),
    "truth": ((175, 120, 80), "🟫", "truth (sim only)"),
    "depth": ((85, 145, 235), "🟦", "Depth camera"),
    "charuco": ((170, 110, 215), "🟪", "ChArUco board"),
    "touch": ((80, 190, 110), "🟩", "Touch-off"),
    "fused": ((235, 235, 235), "◆", "fused (all sources)"),
}
AMBER, RED = (240, 170, 30), (230, 70, 60)
CHECK_Z, OUTLIER_Z = 2.0, 3.0   # |difference| / combined sigma: <= 2 agrees, 2-3 check it, > 3 outlier


def _plain(dep: str) -> str:
    return {"hand_eye": "hand-eye calibration", "arm_kinematics": "arm's kinematics", "board_print": "board's print", "board_view": "board's single-view pose fit",
            "depth_intrinsics": "depth intrinsics"}.get(dep, dep.replace("_", " "))


def colour(source_id: str) -> tuple[int, int, int]:
    return COLOURS.get(source_id, ((120, 200, 200), "▪", source_id))[0]


def swatch(source_id: str) -> str:
    return COLOURS.get(source_id, ((0, 0, 0), "▪", source_id))[1]


@dataclass(frozen=True)
class Estimate:
    value: float
    sigma: float
    parts: tuple[tuple[str, float], ...] = ()   # what the sigma is made of, when the record says (sigma_parts)


@dataclass(frozen=True)
class Source:
    id: str
    label: str
    through: tuple[str, ...]                 # the calibrations this estimate leans on (hand_eye, arm_kinematics, ...)
    estimates: dict[str, Estimate]
    why_sigma: str = ""
    camera_pose: np.ndarray | None = None    # 4x4, the camera pose this source's pixels went through
    camera_pose_label: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    fit: dict[str, Any] | None = None        # the source's own fitted belt, when the record carries one


@dataclass(frozen=True)
class Check:
    source: str
    quantity: str
    value: float
    sigma: float
    others: Estimate | None                  # the other sources fused
    z: float | None                          # difference / combined sigma
    verdict: str                             # "agrees" | "check" | "outlier" | "alone"


@dataclass(frozen=True)
class Pick:
    quantity: str
    source: str | None
    value: float | None
    sigma: float | None
    why: str


@dataclass(frozen=True)
class Evidence:
    cell: str
    stamp_utc: str
    frame: str
    sim: bool
    cad: dict[str, Any]
    sources: tuple[Source, ...]
    truth: dict[str, Any] | None = None
    root: Path | None = None

    # ---- lookups ----
    def source(self, source_id: str) -> Source | None:
        return next((s for s in self.sources if s.id == source_id), None)

    def quantities(self) -> list[Quantity]:
        """The quantities at least one source reports, in the fixed order."""
        have = {k for s in self.sources for k in s.estimates}
        return [q for q in QUANTITIES if q.key in have]

    def truth_value(self, key: str) -> float | None:
        if not self.truth:
            return None
        v = self.truth.get("quantities", {}).get(key)
        return None if v is None else float(v)

    def path(self, relative: str | None) -> Path | None:
        if relative is None or self.root is None:
            return None
        p = self.root / relative
        return p if p.exists() else None

    # ---- cross-checks ----
    def fused(self, exclude: str | None = None) -> dict[str, Estimate]:
        """Inverse-variance mean per quantity over every source that reports it (optionally leaving one out)."""
        out = {}
        for q in QUANTITIES:
            rows = [s.estimates[q.key] for s in self.sources if q.key in s.estimates and s.id != exclude]
            if not rows:
                continue
            w = np.array([1 / r.sigma ** 2 for r in rows])
            v = np.array([r.value for r in rows])
            out[q.key] = Estimate(float((w * v).sum() / w.sum()), float(1 / math.sqrt(w.sum())))
        return out

    def checks(self) -> list[Check]:
        """Each source against the others fused (leave one out): how many combined sigmas apart."""
        rows = []
        for s in self.sources:
            others = self.fused(exclude=s.id)
            for key, e in s.estimates.items():
                o = others.get(key)
                if o is None:
                    rows.append(Check(s.id, key, e.value, e.sigma, None, None, "alone"))
                    continue
                z = (e.value - o.value) / math.hypot(e.sigma, o.sigma)
                verdict = "agrees" if abs(z) <= CHECK_Z else ("check" if abs(z) <= OUTLIER_Z else "outlier")
                rows.append(Check(s.id, key, e.value, e.sigma, o, float(z), verdict))
        return rows

    def pairwise(self, key: str) -> list[tuple[str, str, float, float]]:
        """(a, b, a - b, combined sigma) for every pair of sources reporting ``key``."""
        have = [s for s in self.sources if key in s.estimates]
        out = []
        for i, a in enumerate(have):
            for b in have[i + 1:]:
                ea, eb = a.estimates[key], b.estimates[key]
                out.append((a.id, b.id, ea.value - eb.value, math.hypot(ea.sigma, eb.sigma)))
        return out

    def against_best(self, key: str) -> list[Check]:
        """Each source against the MOST PRECISE source of ``key`` (the reference): how many combined sigmas apart.
        WHY a reference and not leave-one-out: with three sources a wide one (depth) dilutes the others' consensus
        and hides a 4 mm disagreement between the two precise ones; against the best, a split shows as two camps."""
        have = sorted((s for s in self.sources if key in s.estimates), key=lambda s: s.estimates[key].sigma)
        if not have:
            return []
        ref = have[0].estimates[key]
        rows = [Check(have[0].id, key, ref.value, ref.sigma, None, 0.0, "reference")]
        for s in have[1:]:
            e = s.estimates[key]
            z = (e.value - ref.value) / math.hypot(e.sigma, ref.sigma)
            verdict = "agrees" if abs(z) <= CHECK_Z else ("check" if abs(z) <= OUTLIER_Z else "outlier")
            rows.append(Check(s.id, key, e.value, e.sigma, ref, float(z), verdict))
        return rows

    def disagreements(self) -> list[dict[str, Any]]:
        """Per quantity where some source is > 2 sigma from the reference: who, how far, and what the two camps lean
        on. WHY name both camps' calibrations: two cameras that agree with each other but not with touch point at
        what links them to the arm (the hand-eye) OR at what touch leans on (the arm's kinematics); one flat belt
        cannot split them (felt_vs_seen's finding, hand_eye_calibration_agent bed_compare)."""
        out = []
        for q in QUANTITIES:
            rows = self.against_best(q.key)
            if len(rows) < 2:
                continue
            far = [c for c in rows[1:] if c.verdict != "agrees"]
            if not far:
                continue
            worst = max(far, key=lambda c: abs(c.z))
            sign = math.copysign(1.0, worst.z)
            camp = [c for c in rows[1:] if c.z * sign > 1.0]      # flagged, plus those leaning the same way
            ref_src = self.source(rows[0].source)
            shared = set.intersection(*(set(self.source(c.source).through) for c in camp)) - set(ref_src.through)
            out.append({"quantity": q.key, "reference": rows[0].source, "worst": worst, "camp": [c.source for c in camp],
                        "camp_shares": sorted(shared), "reference_leans_on": sorted(ref_src.through)})
        return out

    def suspects(self) -> list[tuple[str, list[str]]]:
        """(calibration, the sources that lean on it) for every camp that disagrees with its reference."""
        out: dict[str, set[str]] = {}
        for d in self.disagreements():
            for dep in d["camp_shares"]:
                out.setdefault(dep, set()).update(d["camp"])
        return [(dep, sorted(srcs)) for dep, srcs in sorted(out.items())]

    def recommend(self) -> list[Pick]:
        """Per quantity: the most precise source, with whether the others back it up."""
        picks = []
        for q in self.quantities():
            rows = self.against_best(q.key)
            best = self.source(rows[0].source)
            e = best.estimates[q.key]
            sig = f"±{e.sigma * q.scale:.2g} {q.unit}"
            others = rows[1:]
            agree = [c for c in others if c.verdict == "agrees"]
            if not others:
                why = f"most precise ({sig}); nothing else measures it"
            elif len(agree) == len(others):
                why = f"most precise ({sig}); {', '.join(self.label(c.source) for c in agree)} agree"
            else:
                off = [c for c in others if c.verdict != "agrees"]
                why = (f"most precise ({sig}); {', '.join(f'{self.label(c.source)} is {abs(c.z):.1f} sigma off' for c in off)}"
                       " — see the suspect")
            picks.append(Pick(q.key, best.id, e.value, e.sigma, why))
        return picks

    def headline(self) -> str:
        """One calm sentence: do the sources agree, and if not who is out and what to check."""
        ds = self.disagreements()
        if not ds:
            n = sum(1 for s in self.sources if s.estimates)
            return f"All {n} sources agree within their expected accuracy."
        d = max(ds, key=lambda d: abs(d["worst"].z))
        q, w = BY_KEY[d["quantity"]], d["worst"]
        camp = " and ".join(self.label(s) for s in d["camp"])
        verb = "sit" if len(d["camp"]) > 1 else "sits"
        text = (f"{camp} {verb} {(w.value - w.others.value) * q.scale:+.1f} {q.unit} from {self.label(d['reference'])} on "
                f"{q.label} ({abs(w.z):.1f} sigma).")
        if d["camp_shares"]:
            text += (f" Suspect what they share, the {_plain(d['camp_shares'][0])}, or what "
                     f"{self.label(d['reference'])} leans on, the {_plain(d['reference_leans_on'][0])}.")
        return text

    def label(self, source_id: str) -> str:
        s = self.source(source_id)
        return s.label if s else COLOURS.get(source_id, (None, None, source_id))[2]

    # ---- robot_msgs messages (dashboard inputs) ----
    def to_messages(self) -> dict[str, Any]:
        return to_messages(self)

    def to_fit_messages(self) -> dict[str, Any]:
        return to_fit_messages(self)


# ---- geometry from the six numbers (the same function draws CAD, truth, every source and the fused estimate) ----


@dataclass(frozen=True)
class BeltShape:
    ref: np.ndarray
    t_dir: np.ndarray
    a_dir: np.ndarray
    height: float
    tan_across: float
    tan_along: float
    rail_left_a: float
    rail_right_a: float

    def z(self, t, a):
        return self.ref[2] + self.height + self.tan_across * np.asarray(a) + self.tan_along * np.asarray(t)

    def point(self, t, a, lift=0.0):
        t, a = np.asarray(t, float), np.asarray(a, float)
        xy = self.ref[:2] + np.multiply.outer(t, self.t_dir[:2]) + np.multiply.outer(a, self.a_dir[:2])
        return np.concatenate([xy, (self.z(t, a) + lift)[..., None]], -1)


def belt_shape(cad: dict[str, Any], q: dict[str, float]) -> BeltShape:
    ref = np.asarray(cad["ref_xyz_m"], float)
    yaw = float(cad.get("travel_yaw_rad", 0.0)) + q.get("yaw_rad", 0.0)
    t_dir = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    a_dir = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    hw = float(cad["half_width_m"])
    return BeltShape(ref, t_dir, a_dir, q.get("height_m", 0.0), math.tan(q.get("tilt_across_rad", 0.0)),
                     math.tan(q.get("tilt_along_rad", 0.0)), -hw + q.get("rail_left_m", 0.0),
                     hw + q.get("rail_right_m", 0.0))


def values(estimates: dict[str, Estimate]) -> dict[str, float]:
    return {k: e.value for k, e in estimates.items()}


def _tf(d: dict[str, Any] | None) -> np.ndarray | None:
    if not d:
        return None
    T = np.eye(4)
    T[:3, :3] = np.asarray(d["rotation"], float)
    T[:3, 3] = np.asarray(d["translation_m"], float)
    return T


def _png(path: Path) -> np.ndarray:
    from PIL import Image as PILImage   # matplotlib's dependency, so present wherever robot-msgs[rerun] is

    return np.asarray(PILImage.open(path))


def from_dict(d: dict[str, Any], root: Path | None = None) -> Evidence:
    if d.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} record: schema {d.get('schema')!r}")
    sources = tuple(
        Source(id=s["id"], label=s.get("label", s["id"]), through=tuple(s.get("through", ())),
               estimates={k: Estimate(float(v["value"]), float(v["sigma"]),
                                      tuple((n, float(x)) for n, x in (v.get("sigma_parts") or {}).items()))
                          for k, v in s.get("estimates", {}).items() if k in BY_KEY},
               why_sigma=s.get("why_sigma", ""), camera_pose=_tf(s.get("camera_pose")),
               camera_pose_label=s.get("camera_pose_label", ""), raw=s.get("raw", {}), fit=s.get("fit"))
        for s in d.get("sources", []))
    cad = dict(d["cad"])
    truth = d.get("truth")
    return Evidence(cell=d.get("cell", ""), stamp_utc=d.get("stamp_utc", ""), frame=d.get("frame", "base_link"),
                    sim=bool(d.get("sim", False)), cad=cad, sources=sources, truth=truth, root=root)


def load(path: str | Path) -> Evidence:
    path = Path(path)
    return from_dict(json.loads(path.read_text()), root=path.parent)


def without(ev: Evidence, *source_ids: str) -> Evidence:
    """The same evidence with some sources not submitted (what a viewer shows when they are missing)."""
    return Evidence(ev.cell, ev.stamp_utc, ev.frame, ev.sim, ev.cad,
                    tuple(s for s in ev.sources if s.id not in source_ids), ev.truth, ev.root)


# ---- to and from robot_msgs ----

_META = ("ref_x", "ref_y", "ref_z", "travel_yaw_rad", "half_width_m", "rail_top_above_belt_m", "rail_top_width_m",
         "belt_length_m")


def tip_xyz(touch: dict[str, Any]) -> list[float]:
    """A touch's nominal tip (m): bam-touch-record/1's serialised Point, or a plain [x, y, z]."""
    t = touch.get("tip_nominal_xyz_m", touch.get("tip_nominal_m"))
    return [t["x"], t["y"], t["z"]] if isinstance(t, dict) else list(t)


def _dq(touch: dict[str, Any], key: str) -> list[float] | None:
    """A per-joint residual (rad) on the touch, or (older records) under sim_truth."""
    return touch.get(key, (touch.get("sim_truth") or {}).get(key))


def to_messages(ev: Evidence) -> dict[str, Any]:
    """The evidence as robot_msgs messages: ``numbers`` (std.Metrics: every estimate and sigma, the CAD frame, the truth),
    the pictures (sensor.Image), the cameras (sensor.CameraInfo, geometry.TransformStamped) and the point sets
    (sensor.PointCloud). A dashboard reads only these, so the record and a live feed draw the same way."""
    from robot_msgs.geometry import Transform, TransformStamped
    from robot_msgs.sensor import CameraInfo, Image, PointCloud
    from robot_msgs.std import Header, Metrics

    head = Header(stamp=0.0, frame_id=ev.frame)
    cad = ev.cad
    nums: dict[str, float] = {"cad.ref_x": cad["ref_xyz_m"][0], "cad.ref_y": cad["ref_xyz_m"][1],
                              "cad.ref_z": cad["ref_xyz_m"][2]}
    for k in _META[3:]:
        if k in cad:
            nums[f"cad.{k}"] = float(cad[k])
    nums["sim"] = 1.0 if ev.sim else 0.0
    for i, s in enumerate(ev.sources):
        nums[f"source.{s.id}"] = float(i)
        for dep in s.through:
            nums[f"through.{s.id}.{dep}"] = 1.0
        for k, e in s.estimates.items():
            nums[f"{s.id}.{k}"] = e.value
            nums[f"{s.id}.{k}.sigma"] = e.sigma
            for part, value in e.parts:
                nums[f"{s.id}.{k}.sigma.{part}"] = value
    for k in BY_KEY:
        tv = ev.truth_value(k)
        if tv is not None:
            nums[f"truth.{k}"] = tv
    out: dict[str, Any] = {"numbers": Metrics.from_mapping(nums, header=head, path=f"calibration_evidence/{ev.cell}")}

    def tf(T, child):
        return TransformStamped(head, child, Transform.from_matrix(T))

    out["camera_pose_cad"] = tf(_tf(cad.get("camera_pose")), "camera_cad") if cad.get("camera_pose") else None
    if ev.truth and ev.truth.get("camera_pose"):
        out["camera_pose_truth"] = tf(_tf(ev.truth["camera_pose"]), "camera_truth")
    est = next((s for s in ev.sources if s.camera_pose is not None), None)
    if est is not None:
        out["camera_pose"] = tf(est.camera_pose, "camera_estimate")
    depth = ev.source("depth")
    if depth is not None:
        raw = depth.raw
        p = ev.path(raw.get("depth_mm"))
        if p is not None:
            out["depth"] = Image.from_array(_png(p).astype(np.uint16), header=Header(stamp=0.0, frame_id="camera_depth"))
            K = np.asarray(raw["camera_info"]["K"], float)
            w, h = raw["camera_info"]["size"]
            out["depth_camera"] = CameraInfo.from_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h, d=np.zeros(5),
                                                             header=Header(stamp=0.0, frame_id="camera_depth"))
        p = ev.path(raw.get("background"))
        if p is not None:
            out["background"] = Image.from_array(_png(p), header=Header(stamp=0.0, frame_id="camera"))
        p = ev.path(raw.get("points_base"))
        if p is not None:
            out["seen"] = PointCloud(points=np.load(p).astype(float), header=head)
        if raw.get("edges_m"):
            e = raw["edges_m"]
            out["seen_edges"] = PointCloud(points=np.array([r[:3] for r in e], float), header=head,
                                           channels={"right": np.array([1.0 if r[3] == "right" else 0.0 for r in e])})
    ch = ev.source("charuco")
    if ch is not None:
        raw = ch.raw
        p = ev.path(raw.get("board"))
        if p is not None:
            out["board"] = Image.from_array(_png(p), header=Header(stamp=0.0, frame_id="camera"))
            K = np.asarray(raw["camera_info"]["K"], float)
            w, h = raw["camera_info"]["size"]
            out["camera"] = CameraInfo.from_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h, d=np.zeros(5),
                                                       header=Header(stamp=0.0, frame_id="camera"))
        if raw.get("corners_base_m"):
            out["board_corners"] = PointCloud(points=np.asarray(raw["corners_base_m"], float), header=head)
        if raw.get("board_origin_base_m") and raw.get("board_jogged_origin_base_m"):
            out["board_jog"] = PointCloud(points=np.array([raw["board_origin_base_m"], raw["board_jogged_origin_base_m"]]),
                                          header=head)
    tch = ev.source("touch")
    if tch is not None and tch.raw.get("touches"):
        rows = tch.raw["touches"]
        from robot_dashboards.belt_model import SURFACE_CODE   # noqa: PLC0415  (tops 1 / 2, side faces 4 / 5)

        chans = {"surface": np.array([SURFACE_CODE.get(r["surface"], 3.0) for r in rows])}
        if any(r.get("approach_dir") for r in rows):
            ap = np.array([r.get("approach_dir") or [0.0, 0.0, -1.0] for r in rows], float)
            chans.update({"approach.x": ap[:, 0], "approach.y": ap[:, 1], "approach.z": ap[:, 2]})
        if any(r.get("sim_kind") for r in rows):     # 1 = a contact simulation (or real); 0 = placed geometrically
            chans["contact_run"] = np.array([0.0 if str(r.get("sim_kind", "")).startswith("geometric") else 1.0 for r in rows])
        nj = len(rows[0].get("joint_names") or _dq(rows[0], "dq_vs_plane_rad") or [])
        for key in ("dq_vs_plane_rad", "dq_vs_truth_rad"):
            if nj and any(_dq(r, key) is not None for r in rows):
                for j in range(nj):
                    chans[f"{key}.{j}"] = np.array([(_dq(r, key) or [np.nan] * nj)[j] for r in rows])
        out["touches"] = PointCloud(points=np.array([tip_xyz(r) for r in rows], float), channels=chans, header=head)
    if ev.truth and ev.truth.get("arm_chart_grid_m"):
        out["arm_chart_truth"] = PointCloud(points=np.asarray(ev.truth["arm_chart_grid_m"], float), header=head)
    return {k: v for k, v in out.items() if v is not None}


def to_fit_messages(ev: Evidence) -> dict[str, Any]:
    """`to_messages`, plus what the Belt Fit dashboard and the touch-off dashboard draw (docs/calibration-evidence.md,
    "Points and fits"): every ChArUco frame's corners and outline, the conveyor as drawn and as it truly is (its URDF,
    as a robot_msgs CollisionScene), the true surface, a source's own fitted surface, and the arm's CAD with its pose at
    one touch. WHY a second function: `to_messages` is `belt_calibration`'s exact keyword set."""
    from robot_msgs.geometry import Transform, TransformStamped
    from robot_msgs.sensor import PointCloud
    from robot_msgs.shape import MeshResource
    from robot_msgs.std import Header

    from robot_dashboards import belt_model

    out = to_messages(ev)
    head = Header(stamp=0.0, frame_id=ev.frame)
    extra: dict[str, float] = {}

    def grid(xyz, extra=None) -> PointCloud:
        g = np.asarray(xyz, float)
        rows, cols = np.meshgrid(np.arange(g.shape[0]), np.arange(g.shape[1]), indexing="ij")
        return PointCloud(points=np.nan_to_num(g.reshape(-1, 3)), header=head,
                          channels={"row": rows.ravel().astype(float), "col": cols.ravel().astype(float),
                                    "measured": np.isfinite(g.reshape(-1, 3)).all(1).astype(float), **(extra or {})})

    for key, block in (("belt_cad", ev.cad), ("belt_truth", ev.truth or {})):
        p = ev.path(block.get("belt_urdf"))
        if p is not None:
            out[key] = belt_model.scene_from_urdf(p, name=key.split("_", 1)[1])
    if ev.truth and ev.truth.get("surface"):
        out["truth_surface"] = grid(ev.truth["surface"]["xyz_m"])
    for side, top in ((ev.truth or {}).get("rail_top_above_belt_m") or {}).items():
        extra[f"truth.rail_top_{side}_m"] = float(top)
    fits = []
    for i, s in enumerate(ev.sources):
        if not (s.fit and s.fit.get("surface")):
            continue
        g = np.asarray(s.fit["surface"]["xyz_m"], float)
        fits.append(grid(g, {"source": np.full(g.shape[0] * g.shape[1], float(i))}))
        # the fit's own numbers, where it says them (bam-conveyor-fit/1: `evidence_quantities`, the same six keys as
        # an estimate; `free` names what the fit actually observed, `derived` each rail's top above its belt)
        free = set(s.fit.get("free") or ())
        seen_by = {"yaw_rad": "yaw_rad", "rail_left_m": "left_face_v_m", "rail_right_m": "right_face_v_m"}
        for k, v in (s.fit.get("evidence_quantities") or {}).items():
            if k in BY_KEY and (not free or seen_by.get(k, k) in free or k not in seen_by):
                extra[f"fit.{s.id}.{k}"] = float(v)
        for side in ("left", "right"):
            top = (s.fit.get("derived") or {}).get(f"{side}_top_above_belt_m")
            if top is not None and (not free or f"{side}_top_w_m" in free):
                extra[f"fit.{s.id}.rail_top_{side}_m"] = float(top)
    if fits:
        out["fits"] = fits
    ch = ev.source("charuco")
    if ch is not None and ch.raw.get("frames"):
        frames = ch.raw["frames"]
        corners = np.vstack([np.asarray(f["corners_base_m"], float) for f in frames])
        which = np.concatenate([np.full(len(f["corners_base_m"]), float(k)) for k, f in enumerate(frames)])
        out["board_frames"] = PointCloud(points=corners, channels={"frame": which}, header=head)
        extra["charuco.board_thickness_m"] = float(ch.raw.get("board_thickness_m", 0.0))
        if all(f.get("outline_base_m") for f in frames):
            out["board_outlines"] = PointCloud(points=np.vstack([np.asarray(f["outline_base_m"], float) for f in frames]),
                                               channels={"frame": np.repeat(np.arange(len(frames), dtype=float), 4)}, header=head)
    tch = ev.source("touch")
    arm = ev.path(tch.raw.get("arm")) if tch is not None else None
    if arm is not None:
        doc = json.loads(arm.read_text())
        links = [n for n in doc["links"] if (arm.parent / doc["meshes"][n]).exists()]
        rows = tch.raw.get("touches", [])
        # the pose shown: a side-face touch when there is one (the least familiar touch), else the first touch
        shown = next((r for r in rows if "side" in r.get("surface", "") and r.get("id") in doc["touches"]),
                     next((r for r in rows if r.get("id") in doc["touches"]), None))
        if links and shown is not None:
            out["arm_links"] = [MeshResource(filename=str(arm.parent / doc["meshes"][n])) for n in links]
            poses = dict(zip(doc["links"], doc["touches"][shown["id"]]))
            out["arm_pose"] = [TransformStamped(head, n, Transform.from_array(np.asarray(poses[n], float))) for n in links]
            extra["arm_pose.touch"] = float(rows.index(shown))
    if extra:
        out["numbers"] = out["numbers"].replace(names=(*out["numbers"].names, *extra),
                                                values=np.append(np.asarray(out["numbers"].values, float), list(extra.values())))
    return out


def from_messages(numbers: Any) -> Evidence:
    """The numbers back (no pictures): what a dashboard reconstructs from its ``numbers`` input."""
    vals = dict(zip(numbers.names, (float(v) for v in numbers.values)))
    cad = {"ref_xyz_m": [vals.get("cad.ref_x", 0.0), vals.get("cad.ref_y", 0.0), vals.get("cad.ref_z", 0.0)]}
    for k in _META[3:]:
        if f"cad.{k}" in vals:
            cad[k] = vals[f"cad.{k}"]
    ids = sorted((v, k.split(".", 1)[1]) for k, v in vals.items() if k.startswith("source."))
    sources = []
    for _, sid in ids:
        est = {k: Estimate(vals[f"{sid}.{k}"], vals[f"{sid}.{k}.sigma"],
                           tuple((n.rsplit(".", 1)[1], v) for n, v in vals.items() if n.startswith(f"{sid}.{k}.sigma.")))
               for k in BY_KEY if f"{sid}.{k}" in vals}
        through = tuple(k.split(".", 2)[2] for k in vals if k.startswith(f"through.{sid}."))
        sources.append(Source(sid, COLOURS.get(sid, (None, None, sid))[2], through, est))
    truth_q = {k: vals[f"truth.{k}"] for k in BY_KEY if f"truth.{k}" in vals}
    return Evidence(cell=numbers.path.split("/", 1)[-1], stamp_utc="", frame=numbers.header.frame_id,
                    sim=bool(vals.get("sim", 0.0)), cad=cad, sources=tuple(sources),
                    truth={"quantities": truth_q} if truth_q else None)

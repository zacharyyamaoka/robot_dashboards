"""Recompute every grasp candidate the BAM five-bar's repick planner tried on one saved look, with the planner's OWN functions.

RUN IT WITH THE PLANNER'S PYTHON, never import it from robot_dashboards: it imports bam_rack_twin (the arm's dev package), which
robot_dashboards never depends on (the layer rule). ``python -m robot_dashboards.repick_candidates`` runs it as a subprocess:

    <bam_rack_twin venv python> bam_repick_extract.py <run folder> <out dir>

What it does (and does not):

* replays the run's own ``pick_loop_v1 --plan-only`` argv (pick_loop.json ``argv``) with ``--out`` moved to ``<out dir>/replay``: files and
  step 1's frame only - no camera, no bus, arm-hold untouched (repick.run_real's --plan-only contract);
* wraps ``preflight_static.run_preflight`` (the session's static preflight: plan_repick -> first_grasp.plan_with_fallback, both jaw sides)
  and, inside it, ``repick._plan_in_family`` and the planner's ``pose`` - so every candidate (opening x wrist family x yaw) is recorded with
  the planner's own verdict, its target grasp centre and the solved pose; where ``pose`` refused, the same ``full_arm_pan.solve`` call
  without the limits gives the arm to draw (None: the five-bar does not reach). Nothing is reimplemented: no IK, no limit, no rule;
* stops the replay right after the preflight (nothing after it runs) and writes ``candidates.json`` + ``candidates.npz``.

WHY a replay of the run's argv and not a planner built here (2026-12-01, Zach: "a small viewer to inspect such grasps ... all of the
solutions"): the planner is configured by ~60 flags and a dozen calibration files; only run_real builds it the way the session did.
"""

from __future__ import annotations

import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "bam-repick-candidates/1"


class _Captured(Exception):
    """Raised after the preflight to stop the replay there."""


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def replay_argv(run: Path, out: Path) -> list[str]:
    """The run's pick_loop_v1 argv with ``--out`` moved to ``out`` and --plan-only kept (refused when the run was not one)."""

    report = json.loads((run / "pick_loop.json").read_text())
    argv = list(report["argv"][1:])
    if "--plan-only" not in argv:
        raise SystemExit(f"{run}: not a --plan-only run (argv has no --plan-only); only those replay without the arm")
    keep, skip = [], False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg == "--out":
            skip = True
            continue
        if arg.startswith("--out="):
            continue
        keep.append(arg)
    return keep + ["--out", str(out)]


def extract(run: Path, out_dir: Path) -> dict:
    """``capture`` then ``write``: candidates.json + candidates.npz in ``out_dir``."""

    started = time.monotonic()
    captured = capture(run, out_dir)
    return write(run, out_dir, captured, seconds=time.monotonic() - started)


def capture(run: Path, out_dir: Path, *, preflight: bool = True) -> dict:
    """Replay the run up to its static preflight and return what the planner had there: ``planner``, ``looker``, ``background``,
    ``camera``, ``area``, ``look``, and (``preflight``) the preflight's ``record`` and every judged ``targets``. ``preflight=False`` stops
    BEFORE the preflight plans (seconds instead of ~90 s): the planner and the look, for a caller that solves targets itself (the Viser
    pick IK debugger, bam_ws bam_rack_twin.pick_ik)."""

    from bam_rack_twin.hardware import full_arm_pan as fp
    from bam_rack_twin.hardware import pick_loop_v1, preflight_static, repick

    if not hasattr(fp, "solve_all"):
        raise SystemExit(f"{fp.__file__} has no full_arm_pan.solve_all (bam_ws origin/main 1419ec865): give --planner-src a bam_rack_twin "
                         "tree that has it, or switch the arm's pin past it")
    report = json.loads((run / "pick_loop.json").read_text())
    recorded_ready_j1 = report.get("ready_j1_deg_from_arm_hold")
    out_dir.mkdir(parents=True, exist_ok=True)
    replay = out_dir / "replay"
    if replay.exists():
        import shutil

        shutil.rmtree(replay)
    captured: dict = {}
    original_preflight = preflight_static.run_preflight
    original_in_family = repick._plan_in_family

    def run_preflight(planner, setup, looker, background, pose, area, **kwargs):
        if recorded_ready_j1 is not None:
            # WHY the run's own: the park is planned from the J1 arm-hold held at the run (ready_j1); today's would move the park
            planner.ready_j1 = math.radians(float(recorded_ready_j1))
        calls: list[dict] = []
        targets: list[dict] = []
        passes = {"n": 0}

        def pose_wrapper(tcp, psi, theta, *, family=1, _pose=planner.pose):
            entry = {"tcp": np.asarray(tcp, float).copy(), "psi": float(psi), "theta": float(theta), "family": int(family)}
            calls.append(entry)
            try:
                result = _pose(tcp, psi, theta, family=family)
                entry["admitted"] = True
                return result
            except repick.PlanRefused as error:
                entry.update(admitted=False, why=str(error))
                raise

        def in_family(planner_, look, park, area_, *, family, tried, max_tries=8):
            start, first_call = len(tried), len(calls)
            fg = repick.first_grasp_setup(planner_)
            linkage = getattr(fg, "linkage", None) if fg is not None else None
            # WHY from the planner's claw, not setup.opening: the first grasp's opening walk narrows planner.theta_open (apply_opening)
            # while the setup's opening still names the first one
            theta_open = float(planner_.theta_open)
            context = {"theta_open": theta_open, "prefer_psi": getattr(planner_, "prefer_psi", None), "pass": passes["n"],
                       "opening": None if linkage is None else {"gap_mm": round(float(linkage.gap_for_theta(math.degrees(theta_open))), 1),
                                                               "theta_rad": theta_open, "source": "the measured claw linkage"}}
            plan = original_in_family(planner_, look, park, area_, family=family, tried=tried, max_tries=max_tries)
            mine = calls[first_call:]
            for entry in tried[start:]:
                psi = math.radians(float(entry["psi_deg"]))
                grasp = next((c for c in mine if c["family"] == int(entry.get("family", family))
                              and abs(math.remainder(c["psi"] - psi, 2 * math.pi)) < math.radians(0.06)), None)
                chosen = bool(plan is not None and entry.get("ok") is True and abs(math.remainder(plan.psi - psi, 2 * math.pi)) < math.radians(0.06)
                              and int(entry.get("family", family)) == int(getattr(plan.grasp, "family", family)))
                # every IK solution of this target, judged now - the planner still carries this opening's claw (keep-out's jaws)
                solutions = [] if grasp is None else solutions_of(planner_, look, area_, grasp)
                targets.append({"entry": dict(entry), "context": dict(context), "grasp_call": grasp, "chosen": chosen,
                                "solutions": solutions, "setup": fg})
            return plan

        planner.pose = pose_wrapper
        repick._plan_in_family = in_family
        original_plan_repick = repick.plan_repick

        def plan_repick(*args, **kw):
            passes["n"] += 1
            return original_plan_repick(*args, **kw)

        repick.plan_repick = plan_repick
        try:
            with fp.belt_frame(area.belt):
                look = looker(background["colour"], background["depth_m"], background, background["intrinsics"], pose, area)
            if not preflight:
                captured.update(planner=planner, looker=looker, background=background, camera=pose, area=area, look=look, record=None,
                                targets=[])
                raise _Captured
            record = original_preflight(planner, setup, looker, background, pose, area, **{**kwargs, "write": None})
        finally:
            repick._plan_in_family = original_in_family
            repick.plan_repick = original_plan_repick
            del planner.pose
        captured.update(planner=planner, looker=looker, background=background, camera=pose, area=area, look=look, record=record,
                        targets=targets)
        raise _Captured

    preflight_static.run_preflight = run_preflight
    try:
        pick_loop_v1.main(replay_argv(run, replay))
    except _Captured:
        pass
    finally:
        preflight_static.run_preflight = original_preflight
    if not captured:
        raise SystemExit(f"{run}: the replay never reached the static preflight (see {replay}/pick_loop.json)")
    return captured


def solutions_of(planner_, look, area_, call) -> list[dict]:
    """full_arm_pan.solve_all at the planner's own call (its target, yaw, claw, J1 rule), judged by the planner's limits, plus the
    planner's scene rules that judge a pose alone: the floor clearance and the neighbour keep-out (repick.judge_keep_out)."""

    from bam_rack_twin.hardware import full_arm_pan as fp
    from bam_rack_twin.hardware import repick

    belt = area_.belt
    neighbours, surface = repick._keep_out_context(planner_, look)
    out = []
    # WHY: bam_rack_twin's full_arm_ik (2026-12-01) snaps the claw by default and keys its kinematic checks by IKCheck records; this
    # stays raw unless the call asks (call["snap"]), and every check is a plain {"ok", "why", ...} dict keyed by its name, as before
    kw = {"snap": bool(call.get("snap", False))} if "snap" in inspect.signature(fp.solve_all).parameters else {}
    for solution in fp.solve_all(planner_.bench, call["tcp"], call["psi"], call["theta"], claw_yaw_deg=planner_.claw_yaw_deg,
                                 j1=planner_.j1_hold if planner_.hold else None, tilt=1.0, limits=planner_.limits, **kw):
        checks = {getattr(name, "value", name): (check.as_dict() if hasattr(check, "as_dict") else check)
                  for name, check in solution.checks.items()}
        psi = getattr(solution, "psi", call["psi"])  # a snapped solution's own yaw (target + 180 deg)
        pose_ = solution.pose
        if pose_ is None:
            checks["floor"] = {"ok": None, "why": "no pose"}
            if neighbours:
                checks["neighbour_keep_out"] = {"ok": None, "why": "no pose"}
        else:
            above = belt.above(pose_.tcp)
            checks["floor"] = {"ok": bool(above >= fp.FLOOR_CLEAR_M - 5e-4),
                               "why": f"grasp centre {1e3 * above:.1f} mm over the belt (floor {1e3 * fp.FLOOR_CLEAR_M:.0f} mm)"}
            if neighbours:
                try:
                    keep, _ = repick.judge_keep_out(planner_, look, pose_, psi, solution.family,
                                                    repick.opening_frame(psi)[0], surface, belt, neighbours)
                    checks["neighbour_keep_out"] = {"ok": bool(keep["min_mm"] >= 0.0),
                                                    "why": f"{keep['min_mm']:.1f} mm from {keep.get('item')}'s keep-out"}
                except repick.PlanRefused as error:
                    checks["neighbour_keep_out"] = {"ok": None, "why": str(error)[:160]}
        out.append({"solution": solution, "checks": checks})
    return out


def _bodies(silhouette) -> list[int]:
    """The arm's bodies that carry a mesh geom (the look's ArmSilhouette's geoms: every mesh geom but the world body's), in model order."""

    model = silhouette.cad.model
    return sorted({int(model.geom_bodyid[geom]) for geom, _ in silhouette.geoms})


def _frame(data, body: int) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(data.xmat[body]).reshape(3, 3)
    m[:3, 3] = data.xpos[body]
    return m


def _posed(silhouette, pose) -> list[np.ndarray]:
    """Every arm body's 4x4 in the mujoco world at ``pose``, posed by the look's own ArmSilhouette (its q, its mj_kinematics)."""

    silhouette.points(pose.j1, pose.tree, pose.w, pose.theta)
    return [_frame(silhouette.data, body) for body in _bodies(silhouette)]


def _decimate(vertices: np.ndarray, faces: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering on a ``cell_m`` grid (each cell's vertices -> their mean; collapsed and repeated triangles dropped): the arm's
    ~1.1 M CAD triangles down to what a browser draws 400 times. WHY not a library: numpy only, in the planner's venv."""

    keys = np.floor(vertices / cell_m).astype(np.int64)
    _, cluster, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    cluster = cluster.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, cluster, vertices)
    merged = sums / counts[:, None]
    tri = cluster[faces]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = np.unique(np.sort(tri[keep], axis=1), axis=0) if keep.any() else np.zeros((0, 3), np.int64)
    # np.unique on sorted rows loses the winding; the viewer draws both sides
    used, remap = np.unique(tri.reshape(-1), return_inverse=True)
    return merged[used].astype(np.float32), remap.reshape(-1, 3).astype(np.int32)


def _body_meshes(silhouette, cell_m: float = 0.002) -> tuple[list[dict], dict]:
    """Each arm body's mesh geoms merged in the body's own frame and decimated: (meshes, arrays)."""

    model, data = silhouette.cad.model, silhouette.data
    by_body: dict[int, list] = {}
    for geom, _ in silhouette.geoms:
        by_body.setdefault(int(model.geom_bodyid[geom]), []).append(geom)
    meshes, arrays = [], {}
    for k, body in enumerate(_bodies(silhouette)):
        inverse = np.linalg.inv(_frame(data, body))
        verts, faces, offset, raw = [], [], 0, 0
        for geom in by_body[body]:
            mesh = int(model.geom_dataid[geom])
            va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            local = np.asarray(model.mesh_vert[va:va + vn], float)
            world = data.geom_xpos[geom] + local @ np.asarray(data.geom_xmat[geom]).reshape(3, 3).T
            verts.append(world @ inverse[:3, :3].T + inverse[:3, 3])
            faces.append(np.asarray(model.mesh_face[fa:fa + fn], np.int64) + offset)
            offset += vn
            raw += fn
        v, f = _decimate(np.vstack(verts), np.vstack(faces), cell_m)
        arrays[f"mesh{k}_v"], arrays[f"mesh{k}_f"] = v, f
        meshes.append({"index": k, "body": model.body(body).name, "geoms": len(by_body[body]), "cad_triangles": raw, "triangles": len(f)})
    return meshes, arrays


def write(run: Path, out_dir: Path, captured: dict, *, seconds: float) -> dict:
    from bam_rack_twin.hardware import full_arm_pan as fp
    from bam_rack_twin.hardware.claw_outlines import FIXED_YZ_M, HINGE_YZ_M, MOVING_YZ_M

    planner, look, area, camera, background = (captured[k] for k in ("planner", "look", "area", "camera", "background"))
    silhouette = captured["looker"].silhouette
    world_to_base = world_to_base_of(silhouette)

    def base(point) -> list[float]:
        return [float(v) for v in fp.plane_to_base(np.asarray(point, float))]

    # the cloud: step 1's depth back-projected through the camera's hand-eye pose (plane = position + rotation @ camera), then base_link
    depth = np.asarray(background["depth_m"], float)
    colour = np.asarray(background["colour"])
    intr = background["intrinsics"]
    fx, fy, cx, cy = (float(getattr(intr, k, None) if not isinstance(intr, dict) else intr[k]) for k in ("fx", "fy", "ppx", "ppy"))
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05))
    z = depth[v, u]
    cam = np.column_stack(((u - cx) / fx * z, (v - cy) / fy * z, z))
    plane_pts = cam @ np.asarray(camera.rotation, float).T + np.asarray(camera.position, float)
    # crop: the item and its neighbours, +- 60 mm in the belt plane, 120 mm above it
    centres = [np.asarray(look.centre, float)] + [np.asarray(f.centre, float) for f in (look.neighbours or [])]
    belt = area.belt
    up = belt.n
    height = (plane_pts - np.asarray(belt.point, float)) @ up
    keep = (height > -0.02) & (height < 0.15)
    near = np.zeros(len(plane_pts), bool)
    for c in centres:
        d = plane_pts - c
        d = d - np.outer(d @ up, up)
        near |= np.linalg.norm(d, axis=1) < 0.09
    keep &= near
    cloud_base = plane_pts[keep] @ fp.B2P + fp.PLANE_ORIGIN_IN_BASE_M  # B2P.T @ p per row
    cloud_rgb = colour[v[keep], u[keep]]
    if len(cloud_base) > 60000:
        step = int(math.ceil(len(cloud_base) / 60000))
        cloud_base, cloud_rgb = cloud_base[::step], cloud_rgb[::step]

    arrays: dict[str, np.ndarray] = {"cloud_xyz": cloud_base.astype(np.float32), "cloud_rgb": np.asarray(cloud_rgb, np.uint8)}
    # the arm's meshes, one per body in its own frame (posed once at the park so mj_kinematics has run)
    silhouette.points(*(lambda p: (p.j1, p.tree, p.w, p.theta))(planner.park_pose()))
    meshes, mesh_arrays = _body_meshes(silhouette)
    arrays.update(mesh_arrays)

    narrow = fp.psi_of_direction(look.minor_xz)
    # the first grasp's opening walk: each opening's own verdict (first_grasp.plan_with_fallback's setup.tried), and the plan it ended on.
    # WHY: a yaw the family planner admits at an opening can still be refused there by the opening's close swing / raise / pads - the
    # walk then narrows - so "admitted" on a candidate is the yaw's verdict, and the opening's own refusal is added to it
    opening_verdicts: dict = {}
    for target in captured["targets"]:
        for walked in list(getattr(target.get("setup"), "tried", None) or []):
            if isinstance(walked, dict) and walked.get("gap_mm") is not None:
                opening_verdicts[round(float(walked["gap_mm"]), 1)] = walked
    final = (captured["record"] or {}).get("plan") if (captured["record"] or {}).get("met") else None
    final_gap = (((captured["record"] or {}).get("opening") or {}).get("gap_mm"))
    rows = []
    seen: dict = {}
    for target_index, c in enumerate(captured["targets"]):
        entry, context, call = c["entry"], c["context"], c["grasp_call"]
        # WHY once: the preflight judges both jaw sides again (--prefer-yaw passes) and every opening re-plans the same yaws - a target
        # the planner judged the same way twice is drawn once, with how many times it was judged
        key = ((context["opening"] or {}).get("gap_mm"), round(float(entry["psi_deg"]), 1))
        if key in seen:
            # the same target again: the planner's verdict in ANOTHER wrist family lands on that family's solution; a repeat is counted
            family = int(entry.get("family", 1))
            for row in rows[seen[key][0]:seen[key][1]]:
                if row["family"] != family or row["elbow"] != -1:
                    continue
                if not row["planned"]:
                    row["planned"] = True
                    row["planned_family"] = family
                    row["planner"] = {"ok": entry.get("ok"), "why": entry.get("why") or ("admitted" if entry.get("ok") else ""),
                                      "fit_margin_mm": entry.get("fit_margin_mm"),
                                      "neighbour_clearance_mm": entry.get("neighbour_clearance_mm")}
                    row["checks"]["plan"] = {"ok": entry.get("ok"), "why": row["planner"]["why"]}
                    row["failed"] = [name for name, check in row["checks"].items() if check["ok"] is False]
                    row["chosen"] = bool(final and entry.get("ok") is True and family == int(final.get("wrist_family") or 0)
                                         and abs(float(entry["psi_deg"]) - float(final.get("psi_deg") or 1e9)) < 0.06
                                         and (final_gap is None or key[0] is None or abs(float(key[0]) - float(final_gap)) < 0.06))
                    if row["chosen"]:
                        row["checks"]["plan"] = {"ok": True, "why": "CHOSEN: the plan the preflight passed"}
                    elif entry.get("ok") is True:
                        walked = opening_verdicts.get(None if key[0] is None else round(float(key[0]), 1))
                        if walked is not None and walked.get("ok") is False:
                            row["checks"]["plan"] = {"ok": False, "why": "the yaw was admitted; the opening then refused it (the walk "
                                                                        "narrowed): " + str(walked.get("why") or "")[:200]}
                    row["failed"] = [name for name, check in row["checks"].items() if check["ok"] is False]
                else:
                    row["judged"] += 1
            continue
        first_row = len(rows)
        psi = math.radians(float(entry["psi_deg"]))
        planned_family = int(entry.get("family", 1))
        side = "narrow" if abs(math.remainder(psi - narrow, 2 * math.pi)) <= math.pi / 2 else "narrow + 180"
        target = {"target": target_index, "pass": context["pass"], "prefer_yaw_deg": None if context["prefer_psi"] is None else
                  math.degrees(context["prefer_psi"]), "opening": context["opening"], "theta_open_deg": math.degrees(context["theta_open"]),
                  "psi_deg": float(entry["psi_deg"]), "side": side, "planned_family": planned_family,
                  "planner": {"ok": entry.get("ok"), "why": entry.get("why") or ("admitted" if entry.get("ok") else ""),
                              "fit_margin_mm": entry.get("fit_margin_mm"), "neighbour_clearance_mm": entry.get("neighbour_clearance_mm")},
                  "chosen_target": c["chosen"], "judged": 1}
        if call is None:
            rows.append({**target, "family": planned_family, "elbow": -1, "planned": True, "chosen": False, "reach": None,
                         "checks": {"plan": {"ok": entry.get("ok"), "why": target["planner"]["why"]}}, "failed": ["plan"]})
            seen[key] = (first_row, len(rows))
            continue
        theta = call["theta"]
        target["target_tcp_base"] = base(call["tcp"])
        target["theta_deg"] = math.degrees(theta)
        with fp.belt_frame(area.belt):
            r_plane = np.asarray(fp.claw_goal_rotation(call["psi"], theta, tilt=1.0), float)
        # the commanded claw (hard_stop_3's axes) placed so its grasp centre is the target: the thin gripper, the same for every solution
        hs3 = np.eye(4)
        hs3[:3, :3] = fp.B2P.T @ r_plane
        hs3[:3, 3] = fp.plane_to_base(np.asarray(call["tcp"], float) - r_plane @ fp.tcp_in_hs3(theta))
        target["gripper_hs3_base"] = hs3.tolist()
        for item in c["solutions"]:
            solution, checks = item["solution"], dict(item["checks"])
            planned = solution.family == planned_family and solution.elbow == -1
            # the planner's own verdict on the one solution it judged (its family, the working RR branch); the rest it never plans
            checks["plan"] = ({"ok": entry.get("ok"), "why": target["planner"]["why"]} if planned else
                              {"ok": None, "why": "not planned: " + ("the planner never uses the other RR branch" if solution.elbow != -1 else
                                                                    "the planner judged this target in the other wrist family only")})
            gap = (context["opening"] or {}).get("gap_mm")
            walked = opening_verdicts.get(None if gap is None else round(float(gap), 1))
            if planned and entry.get("ok") is True and walked is not None and walked.get("ok") is False:
                checks["plan"] = {"ok": False, "why": "the yaw was admitted; the opening then refused it (the walk narrowed): "
                                                      + str(walked.get("why") or "")[:200]}
            is_final = bool(final and planned and entry.get("ok") is True and solution.family == int(final.get("wrist_family") or 0)
                            and abs(float(entry["psi_deg"]) - float(final.get("psi_deg") or 1e9)) < 0.06
                            and (final_gap is None or gap is None or abs(float(gap) - float(final_gap)) < 0.06))
            if is_final:
                checks["plan"] = {"ok": True, "why": "CHOSEN: the plan the preflight passed"}
            row = {**target, "family": solution.family, "elbow": solution.elbow, "planned": planned,
                   "chosen": is_final, "reach": solution.pose is not None, "miss_mm": 1e3 * solution.miss_m,
                   "checks": checks, "failed": [name for name, check in checks.items() if check["ok"] is False],
                   "ik_ok": bool(solution.ok)}
            pose = solution.pose
            if pose is not None:
                tcp_fk, _, _ = fp.fk(pose.j1, pose.j4, pose.tree[0], pose.tree[1], pose.w, pose.theta, planner.claw_yaw_deg)
                row["joints_deg"] = {"J1": math.degrees(pose.j1), "J2": math.degrees(pose.motors[0]), "C1": math.degrees(pose.motors[1]),
                                     "W1": math.degrees(pose.w[0]), "W2": math.degrees(pose.w[1]), "W3": math.degrees(pose.w[2]),
                                     "claw": math.degrees(pose.theta)}
                row["pose_tcp_base"] = base(pose.tcp)
                row["fk_tcp_base"] = base(tcp_fk)
                links = [world_to_base @ m for m in _posed(silhouette, pose)]
                row["links_key"] = f"sol{len(rows)}_links"
                arrays[row["links_key"]] = np.asarray(links, np.float32)
                # the CAD's hard_stop_3 at this pose (the test's gripper-vs-arm check)
                row["cad_hs3_base"] = (world_to_base @ _body_frame(silhouette, "hard_stop_3")).tolist()
            rows.append(row)
        seen[key] = (first_row, len(rows))

    limits = planner.limits
    out = {"schema": SCHEMA, "run": str(run), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "seconds": round(seconds, 1), "frame": "base_link (bam_fb_v2), metres",
           "background": str(report_background(run)), "refusal": _jsonable(captured["record"]),
           "look": {**_jsonable(look.as_dict()), "centre_base": base(look.centre), "narrow_psi_deg": math.degrees(narrow),
                    "minor_base": base(np.asarray(look.centre) + 0.02 * np.array((look.minor_xz[0], 0.0, look.minor_xz[1]))),
                    "neighbours_base": [{"item": f.item, "centre": base(f.centre), "half_length_m": f.half_length_m,
                                         "half_width_m": f.half_width_m,
                                         "major": [float(x) for x in fp.B2P.T @ np.asarray(f.major, float)], "round": f.round,
                                         "top_m": f.top_m} for f in (look.neighbours or [])]},
           "belt": {"point_base": base(belt.point), "normal_base": [float(x) for x in fp.B2P.T @ np.asarray(belt.normal, float)],
                    "source": belt.source},
           "area": {"x_m": list(area.x_m), "z_m": list(area.z_m),
                    "corners_base": [base(belt.at_height(x, z, 0.0)) for x, z in ((area.x_m[0], area.z_m[0]), (area.x_m[1], area.z_m[0]),
                                                                                  (area.x_m[1], area.z_m[1]), (area.x_m[0], area.z_m[1]))]},
           "camera": {"position_base": base(camera.position), "rotation_base": (fp.B2P.T @ np.asarray(camera.rotation, float)).tolist(),
                      "intrinsics": {"fx": fx, "fy": fy, "ppx": cx, "ppy": cy}},
           "claw": {"hinge_yz_m": list(HINGE_YZ_M), "fixed_yz_m": [list(p) for p in FIXED_YZ_M], "moving_yz_m": [list(p) for p in MOVING_YZ_M],
                    "pad_x_m": float(fp.PAD_X_M), "frame": "hard_stop_3: x the hinge axis (revolute_5), the moving finger turns +theta about it"},
           "limits_deg": {"W1": math.degrees(limits.w1_limit), "W2": math.degrees(limits.w_limit), "W3": math.degrees(limits.w_limit)},
           "meshes": meshes, "solutions": rows}
    (out_dir / "candidates.json").write_text(json.dumps(_jsonable(out), indent=1) + "\n")
    np.savez_compressed(out_dir / "candidates.npz", **arrays)
    return out


def world_to_base_of(silhouette) -> np.ndarray:
    """The 4x4 from the look's MuJoCo world to base_link: mujoco world -> plane frame (ArmSilhouette.points' projection) -> base_link
    (full_arm_pan.plane_to_base)."""

    from bam_rack_twin.hardware import full_arm_pan as fp

    plane = silhouette.cad.plane
    world_to_plane = np.eye(4)
    axes = np.vstack([np.asarray(plane.xhat, float), np.asarray(plane.yhat, float), np.asarray(plane.zhat, float)])
    world_to_plane[:3, :3] = axes
    world_to_plane[:3, 3] = -axes @ np.asarray(plane.origin, float)
    plane_to_base = np.eye(4)
    plane_to_base[:3, :3] = fp.B2P.T
    plane_to_base[:3, 3] = fp.PLANE_ORIGIN_IN_BASE_M
    return plane_to_base @ world_to_plane


def _body_frame(silhouette, name: str) -> np.ndarray:
    data, model = silhouette.data, silhouette.cad.model
    body = model.body(name).id
    m = np.eye(4)
    m[:3, :3] = np.asarray(data.xmat[body]).reshape(3, 3)
    m[:3, 3] = data.xpos[body]
    return m


def report_background(run: Path) -> str | None:
    argv = json.loads((run / "pick_loop.json").read_text())["argv"]
    return argv[argv.index("--background") + 1] if "--background" in argv else None


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(__doc__.splitlines()[0] + "\nusage: bam_repick_extract.py <run folder> <out dir>", file=sys.stderr)
        return 2
    out = extract(Path(args[0]), Path(args[1]))
    print(json.dumps({"solutions": len(out["solutions"]), "out": args[1], "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""repick_candidates: the drawn arm, the drawn claw and the look agree in space (fixture: the real 2026-12-01 15:02 refusal, run 220121).

The fixture (``assets/data/repick_candidates_220121.json``) is a trim of ``bam_repick_extract.py``'s output on
/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_plan_220121, which the planner's own functions wrote:

- the DRAWN arm's hard_stop_3 (the CAD posed by the look's ArmSilhouette at the solution) carries the claw's grasp centre onto the
  planned target within 3 mm, and its axes onto the drawn thin gripper's within 1 deg: the arm and the target claw are one claw;
- the planner's analytic FK (full_arm_pan.fk) of the solution lands on the target within 3 mm;
- the target sits on the item in the cloud: raised points within 15 mm across, their top above the grasp centre.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robot_dashboards.repick_candidates import jaws_at, ticks

FIXTURE = Path(__file__).resolve().parents[1] / "src" / "robot_dashboards" / "assets" / "data" / "repick_candidates_220121"


@pytest.fixture(scope="module")
def data():
    return json.loads((FIXTURE / "candidates.json").read_text())


def tcp_in_hs3(claw: dict, theta: float) -> np.ndarray:
    """The midpoint of the two jaw tips in hard_stop_3 (the outlines' tip points: the fixed jaw's furthest point, the moving one's turned)."""
    fixed, moving = jaws_at(claw, theta)
    tip = lambda mesh: np.asarray(mesh.vertices)[np.argmax(np.asarray(mesh.vertices)[:, 1])]  # noqa: E731
    return 0.5 * (tip(fixed) + tip(moving))


def test_every_solution_is_there(data):
    rows = data["solutions"]
    assert {(r["family"], r["elbow"]) for r in rows} == {(1, -1), (1, 1), (-1, -1), (-1, 1)}
    # every check a solution fails is named, not just the first: the 15:02 refusal's W3 solution also self-collides
    assert any(len(r["failed"]) >= 2 for r in rows)
    assert any(r["reach"] is False and r["miss_mm"] > 0 for r in rows)


def test_drawn_arm_holds_the_drawn_claw_on_the_target(data):
    claw = data["claw"]
    posed = [r for r in data["solutions"] if r.get("cad_hs3_base")]
    assert len(posed) >= 4
    for row in posed:
        theta = math.radians(row["theta_deg"])
        cad = np.asarray(row["cad_hs3_base"])
        drawn = np.asarray(row["gripper_hs3_base"])
        centre = cad[:3, :3] @ tcp_in_hs3(claw, theta) + cad[:3, 3]
        # the arm's own claw vs where the planner put the target (the hold mode re-takes z: this run is pan, the target is the pose's)
        assert np.linalg.norm(centre - np.asarray(row["pose_tcp_base"])) < 3e-3, row["index"] if "index" in row else row["psi_deg"]
        assert np.linalg.norm(np.asarray(row["fk_tcp_base"]) - np.asarray(row["target_tcp_base"])) < 3e-3
        turn = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(cad[:3, :3].T @ drawn[:3, :3]) - 1.0) / 2.0))))
        assert turn < 1.0, (row["psi_deg"], row["family"], turn)


def test_target_sits_on_the_item_in_the_cloud(data):
    """Under every target the CLOUD (not the look) has the item: points more than 5 mm over the belt within 15 mm across, topping out
    above the grasp centre, which is itself over the belt."""
    cloud = np.load(FIXTURE / "candidates.npz")["cloud_xyz"].astype(float)
    point = np.asarray(data["belt"]["point_base"])
    normal = np.asarray(data["belt"]["normal_base"])
    normal = normal / np.linalg.norm(normal)
    height = (cloud - point) @ normal
    raised = cloud[height > 0.005]
    assert len(raised) > 20
    for row in data["solutions"]:
        if row.get("target_tcp_base") is None:
            continue
        target = np.asarray(row["target_tcp_base"])
        d = raised - target
        across = np.linalg.norm(d - np.outer(d @ normal, normal), axis=1)
        under = raised[across < 0.015]
        assert len(under) > 10, row["psi_deg"]
        top = float(np.max((under - point) @ normal))
        grasp = float((target - point) @ normal)
        assert 0.0 < grasp < top, (grasp, top)


def test_ticks_carry_one_solution_each(data):
    out = ticks(FIXTURE)
    assert out[0][0] is None and len(out[0][1]["candidates"]) == len(data["solutions"])
    assert len(out) == len(data["solutions"]) + 1
    chosen = [inputs for t, inputs in out[1:] if inputs["verdict"].code == "Chosen"]
    assert len(chosen) <= 1

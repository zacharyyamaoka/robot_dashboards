"""The SPPM layouts speak the soft model's three tiers (sppm-run/1.1 §6), never pass/fail alone.

Zach, 2026-12-01 (/rate bad): "please make sure all rung matrices for the SPPM gates then show as not just pass fail but
the 3 tier system which better kinda captures the complexity of grasping." and "nudget neighbour gives you a warning
... to pass we just want no red."

Hidden ground truth: a 1.1 run written here with known tiers (a green success, a yellow success that knocked a
neighbour, a yellow named-miss decline, a red fail) and an old sppm-run/1 run with no tiers, whose tiers only the
contract (bam_pick_ladder.soft) may derive. The viewer must colour, list and count exactly these; it never classifies a
pick itself (no table of codes here)."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from data_recorder import runs as recorder  # noqa: E402
from data_recorder.runs import record  # noqa: E402
from robot_msg_viz.ruler import covers, read  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402

from robot_dashboards.layouts import sppm  # noqa: E402

UR5E = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
CONTRACT_TOOLS = Path("/home/bam/sppm_agent/tools/sppm_run_contract.py")
needs_contract = pytest.mark.skipif(not CONTRACT_TOOLS.is_file(), reason="the SPPM box is not on this machine")

TIERED = (  # (case, start, end, fields): sppm-run/1.1 spans carrying their own tier
    (0, 0.0, 2.0, dict(outcome="success", planned=True, passed=True, tier="green", warnings="")),
    (1, 2.0, 4.0, dict(outcome="success", planned=True, passed=True, tier="yellow", warnings="neighbour_knocked",
                       codes="disturbed_neighbour")),
    (2, 4.0, 5.0, dict(outcome="declined", planned=False, passed=False, tier="yellow", warnings="predicted_miss",
                       decline_reason="cannot_catch")),
    (3, 5.0, 8.0, dict(outcome="fail", planned=True, passed=False, tier="red", warnings="",
                       failure_code="bin_collision", stage_failed="carry", failure_mode="unclassified")),
)
OLD = (  # sppm-run/1: no tier on the span
    (0, 0.0, 2.0, dict(outcome="success", planned=True, passed=True)),
    (1, 2.0, 3.0, dict(outcome="declined", planned=False, passed=False, decline_reason="cannot_catch")),
    (2, 3.0, 6.0, dict(outcome="fail", planned=True, passed=False, failure_code="conveyor_collision",
                       stage_failed="grasp", failure_mode="unclassified")),
)


def _seed(root: Path, contract: str, picks) -> Path:
    tags = {"contract": contract, "robot_rung": "R1", "robot": "Robot1.UR5e_2F85", "grasp_type": "TD4",
            "wrist_rung": "W0", "belt_mode": "static", "belt_rung": "B0", "object_set": "O0", "seed": "0",
            "world": "kinematic", "cell": "Robot1.UR5e_2F85 + Wrist0.TD4 · Obj0.Rectangles + Belt0.Static"}  # fmt: skip
    with record(f"SPPM tiers · {contract}", kind="sim", backend="kin", robot="Robot1.UR5e_2F85", tags=tags,
                root=root) as run:  # fmt: skip
        for k, t in enumerate(np.arange(0.0, 8.0 + 1e-9, 0.1)):
            q = np.full(len(UR5E), 0.1 * t)
            run.log("/servo/state", ServoState(name=UR5E, position=q), t=float(t))
            run.log("/servo/command", ServoCommand(name=UR5E, position=q), t=float(t))
        for case, start, end, fields in picks:
            run.event("stage", t=start, end=end, case=case, stage="approach")
            run.event("pick", t=start, end=end, case=case, object="blue_brick", grasp_type="TD4", **fields)
    return run.path


@pytest.fixture(scope="module")
def tiered(tmp_path_factory):
    return _seed(tmp_path_factory.mktemp("tiered"), "sppm-run/1.1", TIERED)


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    return _seed(tmp_path_factory.mktemp("old"), "sppm-run/1", OLD)


def _run(path: Path) -> sppm.Run:
    return sppm.read(recorder.Entry.load(path))


def test_a_tiered_pick_keeps_its_own_tier_and_warnings(tiered):
    run = _run(tiered)
    got = [sppm.tier_of(run, e["fields"]) for e in sppm.events_named(run, "pick")]
    assert got == [("green", ""), ("yellow", "neighbour_knocked"), ("yellow", "predicted_miss"), ("red", "")]


def test_the_counts_and_gate_line_say_green_yellow_red_and_no_red(tiered):
    run = _run(tiered)
    counts = sppm.tier_counts(run)
    assert (counts["green"], counts["yellow"], counts["red"], counts["unscored"]) == (1, 2, 1, 0)
    line = sppm.tier_line(run)
    assert "G 1" in line and "Y 2" in line and "R 1" in line and "no red ✗" in line, line
    assert line.splitlines()[0] in sppm.summary_markdown(run), "the header line heads the Run page"


def test_recent_failures_lists_reds_and_warnings_lists_yellows_never_mixed(tiered):
    run = _run(tiered)
    reds = [text for _, _, text in sppm.failure_lines(run)]
    yellows = [(level, text) for _, level, text in sppm.warning_lines(run)]
    assert len(reds) == 1 and "case 3" in reds[0] and "bin_collision" in reds[0]
    assert [t for _, t in yellows if "case 1" in t] and "neighbour_knocked" in next(t for _, t in yellows if "case 1" in t)
    assert "predicted_miss" in next(t for _, t in yellows if "case 2" in t)
    assert len(yellows) == 2 and all(level == "WARN" for level, _ in yellows)
    assert not any("case 1" in t or "case 2" in t for t in reds), "a yellow is a warning, never a failure"


def test_the_pick_lane_is_coloured_by_tier(tiered):
    run = _run(tiered)
    lane = sppm.pick_lane_colours(run)
    by_case = {state.split(" · ")[0]: colour for state, colour in lane.items()}
    assert by_case["case 0"] == sppm.TIER_COLOURS["green"]
    assert by_case["case 1"] == sppm.TIER_COLOURS["yellow"]  # a success with a knocked neighbour: yellow, not green
    assert by_case["case 2"] == sppm.TIER_COLOURS["yellow"]
    assert by_case["case 3"] == sppm.TIER_COLOURS["red"]
    assert all(("yellow" in s) == (c == sppm.TIER_COLOURS["yellow"]) for s, c in lane.items() if s.startswith("case"))


@needs_contract
def test_an_old_run_gets_its_tiers_from_the_contract_not_from_the_viewer(old):
    run = _run(old)
    tiers = [sppm.tier_of(run, e["fields"])[0] for e in sppm.events_named(run, "pick")]
    assert tiers == ["green", "yellow", "red"]
    assert [t for _, _, t in sppm.warning_lines(run)][0].count("predicted_miss") == 1
    gate = sppm.run_gate(run)
    assert gate["red"] == 1 and gate["passes"] is False


def test_without_the_contract_an_untiered_pick_is_unscored_never_a_default_colour(old, monkeypatch):
    monkeypatch.setenv(sppm.CONTRACT_ENV, "/nonexistent/sppm_run_contract.py")
    sppm._contract.cache_clear()
    try:
        run = _run(old)
        assert {sppm.tier_of(run, e["fields"])[0] for e in sppm.events_named(run, "pick")} == {"unscored"}
        # a failed outcome still reaches Recent failures, marked unscored; it is never painted green or red here
        assert any("UNSCORED" in t for _, _, t in sppm.failure_lines(run))
    finally:
        sppm._contract.cache_clear()


def test_the_layout_draws_a_warnings_view_with_data(tiered, tmp_path):
    out = tmp_path / "k.rrd"
    _, blueprint = sppm.write(out, [recorder.Entry.load(tiered)], "sppm_kinematics")
    contents = read(out)
    assert covers(contents, f"{sppm.ROOT}/warnings")
    from robot_msg_viz.ruler import views_in

    names = [str(v.name) for v in views_in(blueprint)]
    assert any(n.startswith("Warnings") for n in names), names
    assert any("G 1 · Y 2 · R 1" in n for n in names), "the lanes row names the run's tiers"


def test_recent_failures_across_runs_puts_reds_first_then_yellow_warnings(tiered):
    found = sppm.recent_failures(runs=[tiered])
    tiers = [f.tier for f in found]
    assert tiers == ["red", "yellow", "yellow"], [(f.tier, f.title()) for f in found]
    assert "neighbour_knocked" in found[2].title() or "neighbour_knocked" in found[1].title()


def test_the_viewer_holds_no_classifier_of_its_own():
    source = Path(sppm.__file__).read_text()
    literals = {n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for code in ("disturbed_neighbour", "neighbour_knocked", "predicted_miss", "cannot_catch", "bin_collision", "slip"):
        assert code not in literals, f"{code!r}: tiers come from the span or bam_pick_ladder.soft, never a table here"

"""The SPPM viewer layouts (layouts.sppm) over run folders written per the frozen SPPM run contract `sppm-run/1`.

Hidden ground truth: each run is written here with record() from known joint motions (measured = command + a known
offset, plan = command), known picks (a success, a fail at a known time with a rejected collision inside it, a
decline_error), a lone rejected collision outside any failed pick, and an accepted contact. The layouts must find
exactly these, on the run's clock, in degrees, and every view of each layout must point at data in the file."""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from data_recorder import runs as recorder  # noqa: E402
from data_recorder.runs import record  # noqa: E402
from robot_msg_viz.ruler import covers, read, rerun_cli, views_in  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402
from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: E402

from robot_dashboards import layouts  # noqa: E402
from robot_dashboards.assets import UR5E_URDF  # noqa: E402
from robot_dashboards.layouts import sppm  # noqa: E402

UR5E = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
OFFSET_RAD = 0.01  # measured = command - this: the tracking error is +0.573 deg on every joint
DT = 0.05
PICKS = (  # (case, start, end, outcome)
    (0, 0.0, 3.0, "success"),
    (1, 4.0, 7.0, "fail"),
    (2, 8.0, 9.0, "decline_error"),
)
FAILED_AT = 5.5  # the rejected collision inside case 1
LONE_HIT_AT = 2.0  # a rejected collision during the successful case 0 (not inside a failed pick)
CONTRACT_TOOLS = Path("/home/bam/sppm_agent/tools/sppm_run_contract.py")


def _command(t: np.ndarray) -> np.ndarray:
    return np.stack([0.4 * np.sin(0.7 * t + j) for j in range(len(UR5E))], axis=1)


def _tags(backend: str, robot: str = "R1") -> dict[str, str]:
    world = {"kin": "kinematic", "mujoco": "mujoco", "real": "real"}[backend]
    return {"contract": "sppm-run/1", "robot_rung": robot, "robot": "Robot1.UR5e_2F85", "grasp_type": "TD4",
            "wrist_rung": "W0", "belt_mode": "static", "belt_rung": "B0", "object_set": "O0",
            "objects": "Obj0.Rectangles", "seed": "0", "planner": "btg", "grasp_source": "oracle", "world": world,
            "cell": "Robot1.UR5e_2F85 + Wrist0.TD4 · Obj0.Rectangles + Belt0.Static"}  # fmt: skip


def _seed(root: Path, backend: str) -> Path:
    name = f"SPPM · Robot1.UR5e_2F85 + Wrist0.TD4 · Obj0.Rectangles + Belt0.Static · {backend} · seed 0"
    kind = "evidence" if backend == "real" else "sim"
    with record(name, kind=kind, backend=backend, robot="Robot1.UR5e_2F85", tags=_tags(backend), root=root) as run:
        run.attach(UR5E_URDF)
        for case, start, end, _ in PICKS:
            tape_t = np.arange(0.0, end - start + 1e-9, DT)
            run.log("/plan/servo_command_trajectory", ServoCommandTrajectory(
                t=tape_t, joint_names=list(UR5E), positions=_command(start + tape_t)), t=start)  # fmt: skip
        t = np.round(np.arange(0.0, 9.0 + 1e-9, DT), 6)
        q = _command(t)
        for k, tk in enumerate(t):
            effort = temperature = None
            if backend == "real":
                effort, temperature = 0.5 * q[k], np.full(len(UR5E), 40.0)
            run.log("/servo/state", ServoState(name=UR5E, position=q[k] - OFFSET_RAD, effort=effort,
                                               temperature=temperature), t=float(tk))  # fmt: skip
            run.log("/servo/command", ServoCommand(name=UR5E, position=q[k]), t=float(tk))
        stages = ("approach", "grasp", "lift", "carry", "place", "return")
        for case, start, end, outcome in PICKS:
            step = (end - start) / len(stages)
            for i, stage in enumerate(stages):
                run.event("stage", t=start + i * step, end=start + (i + 1) * step, case=case, stage=stage)
            fields = dict(case=case, outcome=outcome, object="blue_brick", grasp_type="TD4", planned=True,
                          passed=outcome == "success")  # fmt: skip
            if outcome == "fail":
                fields.update(stage_failed="grasp", failure_mode="unclassified", failure_code="conveyor_collision")
            if outcome == "decline_error":
                fields.update(decline_reason="no_reachable_grasp", prediction="decline_error")
                run.event("decline", t=start, case=case, reason="no_reachable_grasp")
            run.event("pick", t=start, end=end, **fields)
        run.event("collision", t=FAILED_AT, end=FAILED_AT + 0.1, case=1, link_a="grip_right_pad", link_b="conveyor",
                  accepted=False, stage="grasp", code="conveyor_collision")  # fmt: skip
        run.event("collision", t=LONE_HIT_AT, end=LONE_HIT_AT, case=0, link_a="wrist_3_link", link_b="bin_wall",
                  accepted=False, stage="carry", code="bin_collision")  # fmt: skip
        run.event("collision", t=1.0, end=1.4, case=0, link_a="grip_left_pad", link_b="blue_brick", accepted=True,
                  stage="grasp")  # fmt: skip
    return run.path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("sppm_runs")
    return {backend: _seed(root, backend) for backend in sppm.BACKENDS}


def _entry(path: Path):
    return recorder.Entry.load(path)


def test_there_is_one_registered_layout_per_back_end_ready_only_for_its_own_runs(runs):
    keys = {layout.key: layout for layout in layouts.available()}
    assert {"sppm_kinematics", "sppm_physics", "sppm_reality"} <= set(keys)
    for backend, path in runs.items():
        info = layouts.inputs_of([_entry(path)])
        for other, key in sppm.KEYS.items():
            assert (keys[key].ready(info) is None) == (other == backend), (backend, key, keys[key].ready(info))
        assert keys[sppm.KEYS[backend]].label == sppm.LABELS[sppm.KEYS[backend]]


def test_events_and_joints_are_read_on_the_runs_own_clock(runs):
    run = sppm.read(_entry(runs["mujoco"]))
    picks = sppm.events_named(run, "pick")
    assert [(e["fields"]["case"], e["fields"]["outcome"]) for e in picks] == [(c, o) for c, _, _, o in PICKS]
    for e, (_, start, end, _) in zip(picks, PICKS):
        assert e["start"] == pytest.approx(start, abs=1e-3) and e["end"] == pytest.approx(end, abs=1e-3)
    assert run.state.t[0] == pytest.approx(0.0, abs=1e-6) and run.state.t[-1] == pytest.approx(9.0, abs=1e-6)
    assert run.state.names == UR5E and run.urdf is not None
    # the plan is the three tapes at their log times, each cut where the next begins (no overlap, monotonic)
    assert np.all(np.diff(run.plan.t) > 0)
    np.testing.assert_allclose(run.plan.position, _command(run.plan.t), atol=1e-9)


def test_recent_failures_lists_each_failure_once_with_its_cause_folded_in(runs):
    run = sppm.read(_entry(runs["kin"]))
    lines = sppm.failure_lines(run)
    texts = [text for _, _, text in lines]
    assert len(lines) == 3, texts  # the fail (its collision folded in), the decline error, the lone collision
    fail = next(line for line in lines if "· fail ·" in line[2])
    assert fail[0] == pytest.approx(4.0 - sppm.PAD_S, abs=1e-3) and fail[1] == "ERROR"
    assert "hit grip_right_pad ↔ conveyor" in fail[2] and "conveyor_collision" in fail[2]
    lone = next(line for line in lines if "bin_wall" in line[2])
    assert lone[0] == pytest.approx(LONE_HIT_AT - sppm.PAD_S, abs=1e-3)
    assert not any("blue_brick ↔" in t or "grip_left_pad" in t for t in texts), "an accepted contact is no failure"


def test_recent_failures_across_runs_comes_from_query_with_two_second_pads(runs):
    found = sppm.recent_failures(runs=list(runs.values()))
    assert len(found) == 3 * len(runs)
    picks = [f for f in found if f.kind == "pick"]
    assert {f.fields["outcome"] for f in picks} == {"fail", "decline_error"}
    for f in picks:
        span = {1: 3.0, 2: 1.0}[f.fields["case"]]
        assert f.end - f.start == pytest.approx(span + 2 * sppm.PAD_S, abs=1e-3)
    folded = next(f for f in picks if f.fields["outcome"] == "fail")
    assert folded.collisions == ("grip_right_pad ↔ conveyor",)
    starts = [f.event_start for f in found]
    assert starts == sorted(starts, reverse=True), "newest first"


def test_tracking_error_and_plan_are_drawn_in_degrees():
    class Capture:
        def __init__(self):
            self.columns = {}

        def log(self, *args, **kwargs):
            pass

        def send_columns(self, entity, indexes, columns):
            arrow = list(columns)[0].as_arrow_array()
            self.columns[entity] = np.asarray(arrow.flatten().to_numpy(zero_copy_only=False), dtype=float)

    t = np.arange(0.0, 1.0, 0.1)
    q = _command(t)
    state = sppm.Joints(t, UR5E, q - OFFSET_RAD)
    command = sppm.Joints(t, UR5E, q)
    run = sppm.Run("r", "r", "mujoco", Path("."), {}, None, state, command, command)
    rec = Capture()
    sppm.log_joints(rec, run, set())
    error = rec.columns["/sppm/tracking_error/elbow_joint"]
    np.testing.assert_allclose(error.ravel(), math.degrees(OFFSET_RAD), atol=1e-9)
    np.testing.assert_allclose(rec.columns["/sppm/joints/elbow_joint/0_plan"].ravel(), np.degrees(q[:, 2]), atol=1e-9)


@pytest.mark.parametrize("backend", sppm.BACKENDS)
def test_each_layout_loads_and_every_view_points_at_data_in_the_file(runs, backend, tmp_path):
    key = sppm.KEYS[backend]
    out = tmp_path / f"{key}.rrd"
    notes, blueprint = sppm.write(out, [_entry(runs[backend])], key)
    assert not [n for n in notes if "target vs run" in n], notes
    subprocess.run([*rerun_cli(), "rrd", "verify", str(out)], check=True, capture_output=True, timeout=120)
    contents = read(out)
    assert contents.has_viewport and contents.default_blueprint
    views = views_in(blueprint)
    assert len(views) >= 6
    for view in views:
        assert covers(contents, str(view.origin)), f"{type(view).__name__} '{view.name}' at {view.origin} is empty"
    names = {str(v.name) for v in views}
    assert any("Recent failures" in n for n in names)
    if key == "sppm_physics":
        assert any(str(v.origin).startswith(f"/{sppm.TV_ROOT}") for v in views), "traj_compare's Target vs run tab"
    if key == "sppm_reality":
        assert any("temperature" in n for n in names) and any("effort" in n for n in names)


def test_the_recent_failures_preset_lands_one_line_per_clip(runs, tmp_path):
    out = tmp_path / "failures.rrd"
    clips = sppm.save_failures(out, runs=list(runs.values()))
    assert len(clips) == 3 * len(runs)
    subprocess.run([*rerun_cli(), "rrd", "verify", str(out)], check=True, capture_output=True, timeout=120)
    contents = read(out)
    assert covers(contents, "/sppm/failures") and covers(contents, "/sppm/joints/elbow_joint")


def test_the_app_draws_an_sppm_layout(runs, tmp_path):
    from robot_dashboards.dashboard.render import rerun_page

    out, facts = rerun_page(layouts.get("sppm_kinematics"), [_entry(runs["kin"])], tmp_path)
    assert out.is_file() and facts["layout"] == "sppm_kinematics"


@pytest.mark.skipif(not CONTRACT_TOOLS.is_file(), reason="the SPPM box is not on this machine")
def test_the_names_match_the_frozen_run_contract():
    spec = importlib.util.spec_from_file_location("sppm_run_contract", CONTRACT_TOOLS)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    assert sppm.CONTRACT == contract.CONTRACT
    assert sppm.BACKENDS == contract.BACKENDS
    assert {b: sppm.LABELS[k] for b, k in sppm.KEYS.items()} == contract.LAYOUTS
    assert set(sppm.EVENT_NAMES) == set(contract.EVENTS)
    assert set(sppm.FAILED_OUTCOMES) <= set(contract.OUTCOMES)
    assert {name: topic for name, (topic, _) in contract.TOPICS.items()} == sppm.TOPICS
    for name, fields in {"pick": ("case", "outcome", "stage_failed", "failure_mode", "failure_code", "decline_reason"),
                         "collision": ("case", "link_a", "link_b", "accepted", "stage", "code"),
                         "decline": ("case", "reason", "detail"), "stage": ("case", "stage")}.items():  # fmt: skip
        known = {**contract.EVENTS[name]["required"], **contract.EVENTS[name]["optional"]}
        assert set(fields) <= set(known), (name, set(fields) - set(known))


def test_the_cli_writes_every_run_in_its_layout_and_the_failures_preset(runs, tmp_path, capsys):
    from robot_dashboards.dashboard.cli import main

    root = next(iter(runs.values())).parent.parent
    assert main(["sppm", str(root), "--out", str(tmp_path), "--dry-run"]) == 0
    written = sorted(p.name for p in tmp_path.glob("*.rrd"))
    assert len(written) == len(runs) + 1
    assert {name.split(".")[-2] for name in written if not name.startswith("recent-failures")} == set(sppm.KEYS.values())
    assert "rerun" in capsys.readouterr().out


@pytest.mark.parametrize("backend", sppm.BACKENDS)
def test_each_layout_has_a_valid_foxglove_twin_over_the_runs_topics(runs, backend):
    from robot_dashboards.layouts import foxglove

    entry = _entry(runs[backend])
    info = layouts.inputs_of([entry])
    doc = foxglove.layout_json(layouts.get(sppm.KEYS[backend]).spec(info))
    assert foxglove.validate(doc, {t.topic for t in info.topics}) == []

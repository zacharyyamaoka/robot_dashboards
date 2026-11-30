"""The composed robot viewer (robot_dashboards.robot_viewer): its tabs follow the description, its plots overlay the
backends, and every view it lays out points at data in the file."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from robot_msg_viz.ruler import covers, read, rerun_cli, views_in
from robot_msgs.trajectory import ImageTrajectory, JointTrajectory, ServoCommandTrajectory, ServoStateTrajectory

from robot_dashboards import robot_viewer as rv
from robot_dashboards.robot_viewer.tree import Part

T = np.linspace(0.0, 1.0, 51)


def _arm(prefix: str, parent: str, n: int = 2, fingers: bool = False) -> str:
    links = [f'<link name="{prefix}base"/>']
    joints = [f'<joint name="{prefix}mount" type="fixed"><parent link="{parent}"/><child link="{prefix}base"/></joint>']
    last = f"{prefix}base"
    for k in range(n):
        links.append(f'<link name="{prefix}l{k}"/>')
        joints.append(f'<joint name="{prefix}j{k}" type="revolute"><parent link="{last}"/><child link="{prefix}l{k}"/>'
                      f'<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>')
        last = f"{prefix}l{k}"
    if fingers:
        for side in ("a", "b"):
            links.append(f'<link name="{prefix}finger_{side}"/>')
            joints.append(f'<joint name="{prefix}finger_{side}_joint" type="revolute"><parent link="{last}"/>'
                          f'<child link="{prefix}finger_{side}"/><limit lower="0" upper="1" effort="1" velocity="1"/>'
                          "</joint>")
    return "".join(links + joints)


def _urdf(tmp_path: Path, arms: tuple[str, ...], belt: bool = False) -> Path:
    body = '<link name="world"/>' + "".join(_arm(f"{a}_", "world", fingers=a == "hand") for a in arms)
    if belt:
        body += ('<link name="belt"/><joint name="conveyor_belt_joint" type="prismatic"><parent link="world"/>'
                 '<child link="belt"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>')
    path = tmp_path / f"cell_{len(arms)}.urdf"
    path.write_text(f'<robot name="cell">{body}</robot>')
    return path


def _run(joints: list[str], sources=("real", "mujoco", "analytical"), same_command=True, camera: str | None = None):
    recordings = {}
    for i, source in enumerate(sources):
        q = np.stack([np.sin(T + 0.1 * i + j) for j in range(len(joints))], axis=1)
        cmd = np.stack([np.sin(T + (0 if same_command else 0.2 * i) + j) for j in range(len(joints))], axis=1)
        streams = {"servo_state": ServoStateTrajectory(t=T, joint_names=tuple(joints), positions=q, effort=0.1 * q),
                   "servo_command": ServoCommandTrajectory(t=T, joint_names=tuple(joints), positions=cmd)}
        if camera:
            streams[camera] = ImageTrajectory(t=T[::10], encoding="rgb8",
                                              frames=np.full((len(T[::10]), 8, 8, 3), 40 * i, dtype=np.uint8))
        recordings[source] = streams
    return rv.run_of(recordings, titles={s: f"backend {s}" for s in sources})


# ── the tree follows the description ─────────────────────────────────────────────────────────────────────────────


def test_composed_arms_become_groups_and_finger_joints_a_gripper(tmp_path):
    tree = rv.parts_of(_urdf(tmp_path, ("left", "right", "hand")))
    assert [c.name for c in tree.children] == ["left", "right", "hand"]
    assert [c.kind for c in tree.children] == ["group", "group", "group"]
    hand = tree.children[2]
    assert [(c.name, c.kind) for c in hand.children] == [("hand_j0", "servo"), ("hand_j1", "servo"), ("gripper", "gripper")]
    assert hand.children[2].joints == ("hand_finger_a_joint", "hand_finger_b_joint")


def test_adding_a_part_to_the_description_adds_its_tab_with_no_layout_written(tmp_path):
    two, three = _urdf(tmp_path, ("left", "right")), _urdf(tmp_path, ("left", "right", "middle"), belt=True)
    joints3 = list(rv.parts_of(three).joint_parts())
    assert rv.tab_names(two, _run(joints3)) == ["left", "right", "Config"]
    assert rv.tab_names(three, _run(joints3)) == ["left", "right", "middle", "conveyor_belt", "Config"]


def test_a_component_tree_maps_sim2real_types_and_folds_internals_into_config():
    @dataclass(frozen=True)
    class Component:
        id: str
        title: str
        type: str
        parent: str | None
        parameters: dict = field(default_factory=dict)
        binds: dict = field(default_factory=dict)
        part: str | None = None

    @dataclass(frozen=True)
    class Station:  # E003's tree: rack -> pendulum arm -> can11 servo (+ motor, encoder), and a link camera
        name: str
        components: tuple

    station = Station("one-dof-test-rack/can11", (
        Component("rack", "One Dof Test Rack", "deployment", None),
        Component("pendulum", "pendulum arm", "arm", "rack"),
        Component("can11", "CAN 11 servo", "integrated_servo", "pendulum", binds={"joint": "can11_hinge"}),
        Component("can11_motor", "", "bldc_motor", "can11", part="mjbots-mj5208"),
        Component("can11_encoder", "", "encoder", "can11"),
        Component("link_camera", "link camera", "depth_camera", "rack"),
    ))  # fmt: skip
    tree = rv.parts_of(station)
    assert [(p, c.kind) for p, c in tree.walk()] == [("pendulum", "group"), ("pendulum/can11", "servo"),
                                                     ("link_camera", "camera")]  # fmt: skip
    servo = tree.children[0].children[0]
    assert servo.joints == ("can11_hinge",)
    assert ("can11_motor", "bldc_motor · mjbots-mj5208") in servo.config


def test_two_parts_with_one_name_are_refused():
    with pytest.raises(ValueError, match="two children named"):
        Part.group("cell", Part.servo("j1"), Part.servo("j1"))


# ── the page overlays the backends, and every view has data ──────────────────────────────────────────────────────


def _views_have_data(path: Path, page) -> list:
    subprocess.run([*rerun_cli(), "rrd", "verify", str(path)], check=True, capture_output=True, timeout=120)
    contents = read(path)
    assert contents.default_blueprint
    views = views_in(page)
    for view in views:
        assert covers(contents, str(view.origin)), f"{type(view).__name__} at {view.origin} shows nothing"
    return sorted(contents.data_paths)


def test_every_source_of_a_joint_is_on_its_plots_and_a_shared_command_is_logged_once(tmp_path):
    urdf = _urdf(tmp_path, ("left", "right"))
    run = _run(list(rv.parts_of(urdf).joint_parts()))
    out = rv.save(tmp_path / "page.rrd", urdf, run)
    paths = _views_have_data(out, rv.blueprint(urdf, run))
    for source in ("real", "mujoco", "analytical"):
        assert f"/robot/left/left_j0/position/{source}" in paths
        assert f"/robot/right/right_j1/effort/{source}" in paths
    assert "/robot/left/left_j0/position/command" in paths
    assert not any("command_" in p for p in paths)
    # the error plot: every source but the reference ("real")
    assert {p.rsplit("/", 1)[1] for p in paths if p.startswith("/robot/left/left_j0/error/")} == {"mujoco", "analytical"}
    # one arm per source in 3D
    assert {p.split("/")[2] for p in paths if p.startswith("/world/") and p.count("/") > 2} >= {"real", "mujoco",
                                                                                               "analytical"}  # fmt: skip


def test_different_commands_are_kept_per_source(tmp_path):
    urdf = _urdf(tmp_path, ("left",))
    run = _run(list(rv.parts_of(urdf).joint_parts()), same_command=False)
    paths = _views_have_data(rv.save(tmp_path / "page.rrd", urdf, run), rv.blueprint(urdf, run))
    assert "/robot/left_j0/position/command_mujoco" in paths


def test_a_tier_is_a_choice_of_sources(tmp_path):
    urdf = _urdf(tmp_path, ("left",))
    run = _run(list(rv.parts_of(urdf).joint_parts()))
    paths = _views_have_data(rv.save(tmp_path / "tier.rrd", urdf, run, sources=("real", "mujoco")),
                             rv.blueprint(urdf, run, sources=("real", "mujoco")))  # fmt: skip
    assert not any(p.endswith("/analytical") for p in paths if p.startswith("/robot/"))
    with pytest.raises(KeyError, match="no source"):
        rv.sources_of(run, sources=("real", "isaac"))


def test_a_camera_part_shows_each_source_frames_side_by_side(tmp_path):
    urdf = _urdf(tmp_path, ("left",))
    tree = Part.group("cell", rv.parts_of(urdf), Part.camera("overhead"))
    run = _run(list(tree.joint_parts()), camera="overhead")
    page = rv.blueprint(tree, run)
    paths = _views_have_data(rv.save(tmp_path / "cam.rrd", tree, run), page)
    assert {f"/robot/overhead/image/{s}" for s in ("real", "mujoco", "analytical")} <= set(paths)


def test_a_camera_nobody_recorded_says_so_instead_of_an_empty_view(tmp_path):
    tree = Part.group("cell", Part.servo("j0"), Part.camera("wrist"))
    run = rv.run_of({"sim": {"s": JointTrajectory(t=T, joint_names=("j0",), positions=T[:, None])}})
    _views_have_data(rv.save(tmp_path / "nocam.rrd", tree, run), rv.blueprint(tree, run))


# ── E001: every backend of the pendulum (hardware_interface_agent), when the box is on this machine ──────────────

BOX = Path.home() / "hardware_interface_agent"


@pytest.mark.skipif(not (BOX / "runs" / "E001-pendulum-step" / "traces.json").exists(), reason="no E001 here")
def test_e001_all_six_backends_overlay_on_the_pendulum_joint(tmp_path):
    spec = importlib.util.spec_from_file_location("e001", Path(__file__).parents[1] / "examples" / "robot_viewer" / "e001.py")
    e001 = importlib.util.module_from_spec(spec)
    sys.modules["e001"] = e001
    spec.loader.exec_module(e001)  # type: ignore[union-attr]
    run, order = e001.e001_run()
    urdf = BOX / "assets" / "pendulum_can11.urdf"
    assert rv.tab_names(urdf, run) == ["pendulum_can11", "Config"]
    assert rv.joints_without_view(urdf, run) == []
    paths = _views_have_data(rv.save(tmp_path / "e001.rrd", urdf, run), rv.blueprint(urdf, run))
    assert {p.rsplit("/", 1)[1] for p in paths if p.startswith("/robot/can11_hinge/position/")} == {*order, "command"}

"""The robot viewer, one recording per level (round 2026-11-29's V4 + V2 splice): every level of the hardware tree is
its own recording, its application id is its part type (so a type has ONE page layout), a Contents recording links
every level both by part type → part and by the description tree, and a group's recording carries V2's tree tabs.

These are the acceptance assertions, written before the code and committed failing (the implementer does not edit
them). (a) test_contents_groups_parts_by_type_then_part, (b) test_adding_a_part_adds_its_page_and_contents_entries,
(c) test_two_parts_of_one_type_share_one_page_layout, (d) test_every_page_carries_the_full_visibility_panels.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rerun.blueprint as rrb
from robot_msg_viz.ruler import covers, read, rerun_cli, views_in
from robot_msgs.std import DiagnosticRecord, Header, LogRecord
from robot_msgs.trajectory import ImageTrajectory, ServoCommandTrajectory, ServoStateTrajectory

from robot_dashboards import robot_viewer as rv
from robot_dashboards.robot_viewer.tree import Part

T = np.linspace(0.0, 1.0, 26)
CONTRACT_KEYS = ("servo", "camera/rgb", "camera/rgbd", "camera/hyperspectral", "gripper", "conveyor", "encoder")
GROUP_TYPES = ("cell", "arm", "station", "group")


# ── a cell with every part type ──────────────────────────────────────────────────────────────────────────────────────


def _arm(name: str) -> Part:
    return Part.group(name, Part.servo(f"{name}_shoulder_joint"), Part.servo(f"{name}_elbow_joint"),
                      Part(f"{name}_gripper", "gripper", joints=(f"{name}_finger_a_joint", f"{name}_finger_b_joint"),
                           joint_types={f"{name}_finger_a_joint": "prismatic", f"{name}_finger_b_joint": "prismatic"}),
                      Part.camera(f"{name}_wrist_camera"), type="arm")  # fmt: skip


def _cell(*, extra: tuple[Part, ...] = (), arms: tuple[str, ...] = ("left", "right")) -> Part:
    return Part.group("cell", *(_arm(a) for a in arms),
                      Part("belt", "conveyor", joints=("belt_joint",), joint_types={"belt_joint": "prismatic"}),
                      Part("belt_encoder", "encoder", joints=("belt_drum",)),
                      Part.camera("overhead", type="camera/rgbd"),
                      Part.camera("sorter", type="camera/hyperspectral"), *extra, type="cell")  # fmt: skip


def _run(tree: Part, sources=("real", "mujoco")):
    joints = list(tree.joint_parts())
    cameras = [part.name for _, part in tree.leaves() if part.kind == "camera"]
    recordings = {}
    for i, source in enumerate(sources):
        q = np.stack([np.sin(T + 0.1 * i + j) for j in range(len(joints))], axis=1)
        streams = {"servo_state": ServoStateTrajectory(t=T, joint_names=tuple(joints), positions=q, effort=0.1 * q),
                   "servo_command": ServoCommandTrajectory(t=T, joint_names=tuple(joints), positions=np.sin(T)[:, None]
                                                           + np.arange(len(joints))[None, :])}  # fmt: skip
        for camera in cameras:
            if camera == "sorter":  # a cube is no ImageTrajectory: its band image here, the cube in `_spectra`
                streams[camera] = ImageTrajectory(t=T[::5], encoding="32FC1",
                                                  frames=np.full((len(T[::5]), 6, 8), 0.1 * (i + 1), dtype=np.float32))
                continue
            streams[camera] = ImageTrajectory(t=T[::5], encoding="rgb8",
                                              frames=np.full((len(T[::5]), 6, 8, 3), 30 * (i + 1), dtype=np.uint8))
        recordings[source] = streams
    return rv.run_of(recordings, titles={s: f"backend {s}" for s in sources})


def _channels() -> dict:
    """The elbow faults and is reset; the overhead camera is configured and read back."""
    def diag(t, level, code="", mode="operational"):
        return t, "real", DiagnosticRecord(header=Header(stamp=t), path="cell.right.elbow", level=level, code=code,
                                           message=f"{level} at {t}", mode=mode)  # fmt: skip

    return {
        "right/right_elbow_joint": rv.Channels(
            diagnostics=[diag(0.0, "ok"), diag(0.5, "error", "MoteusFault.33"), diag(0.8, "ok", mode="initialization")],
            logs=[(0.5, "real", LogRecord(header=Header(stamp=0.5), path="cell.right.elbow", tick=12, level=40,
                                          message="fault 33 on read"))],  # fmt: skip
            events=[(0.7, "INFO", "utility request: reset"), (0.8, "INFO", "utility answer: reset done")],
            settings=[(0.0, {"max_current_a": 20.0}), (0.8, {"max_current_a": 20.0})],
        ),
        "overhead": rv.Channels(settings=[(0.0, {"exposure_time": 0.008}), (0.4, {"exposure_time": 0.004})],
                                events=[(0.39, "INFO", "configure: exposure_time 8 ms → 4 ms")]),
    }


class _Cube:  # robot_models' SpectralFrame, duck-typed: (lines, pixels, bands) and the band centres in metres
    def __init__(self, k: int) -> None:
        self.data = np.random.default_rng(k).random((6, 8, 12)).astype(np.float32)
        self.wavelengths = np.linspace(900e-9, 1700e-9, 12)


SPECTRA = {"sorter": [(0.0, "real", _Cube(0)), (0.5, "real", _Cube(1))]}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    tree = _cell()
    return rv.save_levels(tmp_path_factory.mktemp("levels"), tree, _run(tree), channels=_channels(), spectra=SPECTRA)


def _store_id(path: Path) -> tuple[str, str]:
    """(application id, recording id) of an .rrd, read back by the Rerun CLI itself."""
    out = subprocess.run([*rerun_cli(), "rrd", "print", str(path)], capture_output=True, text=True, timeout=120,
                         check=True)  # fmt: skip
    assert "requires migration" not in out.stderr, out.stderr  # an application id Rerun would rename
    match = re.search(r'StoreId\(\s*Recording,\s*"([^"]+)",\s*"([^"]+)"', out.stdout)
    assert match, out.stdout[:400]
    return match.group(1), match.group(2)


def _links(markdown: str, section: str) -> list[tuple[str, int, str, str]]:
    """(heading, indent, label, url) for every link in one `## section` of the Contents markdown."""
    body = markdown.split(f"## {section}", 1)[1].split("\n## ", 1)[0]
    out, heading = [], ""
    for line in body.splitlines():
        if line.startswith("### "):
            heading = line[4:].strip().split(" (")[0]  # "Servos (4)" -> "Servos"
        for label, url in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", line):
            out.append((heading, len(line) - len(line.lstrip(" ")), label, url))
    return out


# ── (a) Contents: by part type → part, and the tree, every link a level's recording ──────────────────────────────


def test_contents_groups_parts_by_type_then_part(site):
    levels = {level.path: level for level in site.levels}
    assert set(levels) == {"", *(path for path, _ in _cell().walk())}  # every level, the root ("") included
    by_type = _links(site.contents, "By part type → part")
    tree = _links(site.contents, "The tree")
    for level in site.levels:
        url = site.url(level)
        # under its type, exactly once
        homes = [heading for heading, _, _, link in by_type if link == url]
        assert homes == [rv.family_title(level.type)], (level.path, homes)
        # in the tree, exactly once, indented by its depth
        rows = [indent for _, indent, _, link in tree if link == url]
        assert rows == [2 * level.depth], (level.path, rows)
        # the link resolves to that level's own recording: its file, its type's application, its path
        file = site.file_for(url)
        assert file.exists() and file.parent == site.out_dir
        assert _store_id(file) == (level.application_id, level.recording_id)
    # the type headings come in the documented order, each with its count
    headings = [line[4:] for line in site.contents.split("## The tree")[0].splitlines() if line.startswith("### ")]
    assert [h.split(" (")[0] for h in headings] == ["Cell", "Arms", "Servos", "Cameras", "Grippers", "Conveyors",
                                                    "Encoders"]  # fmt: skip
    assert "Servos (4)" in headings and "Cameras (4)" in headings
    # the Contents recording itself is the first file and is its own application
    assert site.files[0].name == "contents.rrd"
    assert _store_id(site.files[0])[0] == "contents_page"


# ── (b) a new part in the description: a new page and new Contents entries, no layout written ──────────────────────


def test_adding_a_part_adds_its_page_and_contents_entries(tmp_path):
    before = _cell()
    after = _cell(extra=(Part.camera("label_reader"),))
    pages = dict(rv.PAGES)
    small = rv.save_levels(tmp_path / "before", before, _run(before))
    big = rv.save_levels(tmp_path / "after", after, _run(after))
    assert rv.PAGES == pages  # no layout was registered or edited
    new = {level.path for level in big.levels} - {level.path for level in small.levels}
    assert new == {"label_reader"}
    level = next(level for level in big.levels if level.path == "label_reader")
    assert level.type == "camera/rgb"
    assert level.application_id == next(lv for lv in big.levels if lv.path == "overhead").application_id.replace(
        "camera_rgbd", "camera_rgb")  # fmt: skip
    assert big.file_for(big.url(level)).exists()
    assert any(link == big.url(level) for *_, link in _links(big.contents, "By part type → part"))
    assert any(link == big.url(level) for *_, link in _links(big.contents, "The tree"))
    assert sum(1 for line in big.contents.splitlines() if "label_reader" in line) == 2
    # the cell's own recording gained the new part's tab
    cell = next(lv for lv in big.levels if lv.path == "")
    assert "label_reader" in rv.tab_titles(cell)


# ── (c) two parts of one type: one application id, one page layout ─────────────────────────────────────────────────


def _layout(level) -> list[tuple[str, str, str]]:
    """Every container and view of a level's page: kind, name (tab titles included), origin. WHY containers too:
    Rerun keeps ONE blueprint per application id, so two recordings that share one must agree on every title."""
    out: list[tuple[str, str, str]] = []

    def walk(node) -> None:
        out.append((type(node).__name__, str(getattr(node, "name", "")), str(getattr(node, "origin", ""))))
        for child in getattr(node, "contents", None) or []:
            if isinstance(child, (rrb.Container, rrb.View)):
                walk(child)

    walk(level.blueprint().root_container)
    return out


def test_two_parts_of_one_type_share_one_page_layout(site):
    levels = {level.path: level for level in site.levels}
    shoulder, elbow = levels["left/left_shoulder_joint"], levels["right/right_elbow_joint"]
    assert shoulder.type == elbow.type == "servo"
    assert shoulder.application_id == elbow.application_id == "servo_page"
    assert _layout(shoulder) == _layout(elbow)
    left_cam, right_cam = levels["left/left_wrist_camera"], levels["right/right_wrist_camera"]
    assert left_cam.application_id == right_cam.application_id == "camera_rgb_page"
    assert _layout(left_cam) == _layout(right_cam)
    # every application id is the type's: distinct types never share one
    by_app: dict[str, set[str]] = {}
    for level in site.levels:
        by_app.setdefault(level.application_id, set()).add(level.type)
    assert all(len(types) == 1 for types in by_app.values()), by_app
    # two arms of the same shape share their arm page too (their parts named by the arm's prefix)
    assert levels["left"].application_id == levels["right"].application_id
    assert _layout(levels["left"]) == _layout(levels["right"])


def test_a_level_launched_alone_is_the_same_page_as_inside_the_cell(site, tmp_path):
    tree = _cell()
    alone = rv.save_levels(tmp_path / "alone", tree, _run(tree), channels=_channels(), spectra=SPECTRA, at="right")
    assert [level.path for level in alone.levels][0] == "right"
    inside = {level.path: level for level in site.levels}
    for level in alone.levels:
        twin = inside[level.path]
        assert level.application_id == twin.application_id
        assert _layout(level) == _layout(twin)
        assert read(alone.file_for(alone.url(level))).data_paths == read(site.file_for(site.url(twin))).data_paths


# ── (d) every page: streams, status/health timeline, events, diagnostics + logs, settings, contract + utilities ──────


PANELS = {
    "status · health": rrb.StateTimelineView if hasattr(rrb, "StateTimelineView") else None,
    "event stream": rrb.TextLogView,
    "diagnostics · logs": rrb.TextLogView,
    "settings (read back)": rrb.TextDocumentView,
    "contract · utilities": rrb.TextDocumentView,
}


def _own_page_views(page) -> list:
    """The views of a level's own page: for a group, its first tab (V2: the group's own page comes first)."""
    root = page.root_container if isinstance(page, rrb.Blueprint) else page
    if isinstance(root, rrb.Tabs):
        root = root.contents[0]
    return views_in(root)


def test_every_page_carries_the_full_visibility_panels(site):
    assert set(CONTRACT_KEYS) | set(GROUP_TYPES) <= set(rv.PAGES)
    seen = set()
    for level in site.levels:
        views = _own_page_views(level.blueprint())
        named = {str(v.name): v for v in views}
        for name, kind in PANELS.items():
            assert name in named, (level.path, sorted(named))
            assert isinstance(named[name], kind), (level.path, name, type(named[name]).__name__)
        streams = [v for v in views if str(v.name) not in PANELS]
        assert streams, f"{level.path}: no data-stream view"
        contents = read(site.file_for(site.url(level)))
        for view in views:
            assert covers(contents, str(view.origin)), f"{level.path}: {view.name} at {view.origin} shows nothing"
        seen.add(level.type)
    assert seen >= set(CONTRACT_KEYS) | {"cell", "arm"}


def test_channels_reach_the_part_page(site):
    elbow = next(level for level in site.levels if level.path == "right/right_elbow_joint")
    paths = read(site.file_for(site.url(elbow))).data_paths
    assert {"/part/health/real", "/part/status/real", "/part/diagnostics", "/part/logs", "/part/events",
            "/part/settings", "/part/about"} <= paths  # fmt: skip
    # a part with no channel data still says so on its own page (health unknown, a 'not read back' settings doc)
    shoulder = next(level for level in site.levels if level.path == "left/left_shoulder_joint")
    assert {"/part/health/unrecorded", "/part/settings", "/part/events"} <= read(
        site.file_for(site.url(shoulder))).data_paths  # fmt: skip


def test_a_group_recording_has_its_own_page_first_then_its_children(site):
    levels = {level.path: level for level in site.levels}
    assert rv.tab_titles(levels["right"]) == ["▣ arm", "shoulder", "elbow", "gripper", "wrist_camera"]
    assert rv.tab_titles(levels[""])[:3] == ["▣ cell", "left", "right"]
    # inside the group's recording, a child's tab is the child's own page, rooted under the group
    paths = read(site.file_for(site.url(levels["right"]))).data_paths
    assert "/part/elbow/read/position/real" in paths and "/part/elbow/events" in paths


def test_every_robot_models_contract_key_has_exactly_one_page():
    src = Path("/home/bam/robot_models/src")
    if not (src / "robot_models").exists():
        pytest.skip("robot_models is not on this machine")
    sys.path.insert(0, str(src))
    try:
        from robot_models.interfaces import CONTRACTS
    finally:
        sys.path.remove(str(src))
    assert set(CONTRACTS) <= set(rv.PAGES)
    assert len({rv.application_id_of(key) for key in CONTRACTS}) == len(CONTRACTS)


# ── E001: the per-level viewer on the pendulum's six backends and E002's channel records ─────────────────────────────

BOX = Path.home() / "hardware_interface_agent"


@pytest.mark.skipif(not (BOX / "runs" / "E002-channels" / "evidence.json").exists(), reason="no E001/E002 here")
def test_e001_levels_overlay_every_backend_and_carry_e002_channels(tmp_path):
    spec = importlib.util.spec_from_file_location("e001", Path(__file__).parents[1] / "examples" / "robot_viewer" / "e001.py")
    e001 = importlib.util.module_from_spec(spec)
    sys.modules["e001"] = e001
    spec.loader.exec_module(e001)  # type: ignore[union-attr]
    run, order = e001.e001_run()
    urdf = BOX / "assets" / "pendulum_can11.urdf"
    built = rv.save_levels(tmp_path, urdf, run, channels=e001.e002_channels(), sources=("real", "mujoco_twin"))
    servo = next(level for level in built.levels if level.type == "servo")
    paths = read(built.file_for(built.url(servo))).data_paths
    assert {"/part/read/position/real", "/part/read/position/mujoco_twin", "/part/health/real",
            "/part/diagnostics", "/part/logs"} <= paths  # fmt: skip
    assert not any(p.endswith("/analytical") for p in paths)  # the tier held

"""The shipped Foxglove extension, executed for real in Node with a fake extension context (Foxglove itself needs a
sign-in): robot_msgs Pose / PoseStamped JSON -> foxglove.PoseInFrame; the .foxe package; the 3D tab that uses it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from robot_dashboards import foxglove_ext  # noqa: E402

EXT = Path(foxglove_ext.__file__).parent / "dist" / "extension.js"
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="no node")
def test_the_converters_turn_robot_msgs_poses_into_pose_in_frame():
    script = f"""
const ext = require({json.dumps(str(EXT))});
const got = [];
ext.activate({{ registerMessageConverter: (c) => got.push(c) }});
const event = {{ receiveTime: {{ sec: 1796102898, nsec: 338340000 }} }};
const pose = {{ _type: "geometry/Pose", position: {{ x: 0.1, y: -0.2, z: 0.3 }}, orientation: {{ x: 0, y: 0, z: 0.7071, w: 0.7071 }} }};
const stamped = {{ _type: "geometry/PoseStamped", header: {{ stamp: 12.5, frame_id: "base_link" }}, pose }};
console.log(JSON.stringify({{
  registered: got.map((c) => [c.fromSchemaName, c.toSchemaName]),
  pose: got[0].converter(pose, event),
  stamped: got[1].converter(stamped, event),
  empty: got[0].converter({{}}, undefined),
}}));"""
    out = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert out["registered"] == [["geometry/Pose", "foxglove.PoseInFrame"], ["geometry/PoseStamped", "foxglove.PoseInFrame"]]
    assert out["pose"] == {"timestamp": {"sec": 1796102898, "nsec": 338340000}, "frame_id": "world",
                           "pose": {"position": {"x": 0.1, "y": -0.2, "z": 0.3},
                                    "orientation": {"x": 0, "y": 0, "z": 0.7071, "w": 0.7071}}}  # fmt: skip
    assert out["stamped"]["frame_id"] == "base_link" and out["stamped"]["timestamp"] == {"sec": 12, "nsec": 500000000}
    assert out["empty"]["pose"]["orientation"]["w"] == 1 and out["empty"]["timestamp"] == {"sec": 0, "nsec": 0}


def test_the_foxe_is_the_manifest_and_the_script(tmp_path):
    foxe = foxglove_ext.package(tmp_path / "x.foxe")
    with zipfile.ZipFile(foxe) as zf:
        assert sorted(zf.namelist()) == ["dist/extension.js", "package.json"]
        assert json.loads(zf.read("package.json"))["main"] == "./dist/extension.js"


def test_a_run_with_a_pose_topic_gets_a_3d_tab_in_both_renderers(tmp_path):
    from data_recorder.runs import record
    from robot_msg_viz.ruler import read
    from robot_msgs.control import ServoState
    from robot_msgs.geometry import Pose

    from robot_dashboards import layouts
    from robot_dashboards.dashboard import catalog, render
    from robot_dashboards.layouts import foxglove
    from robot_dashboards.layouts import spec as L

    root = tmp_path / "runs"
    with record("tcp", kind="dev", deployment="cell", robot="arm", backend="real", root=root) as run:
        for k, t in enumerate(np.linspace(0, 1, 6)):
            run.log("/servo/state", ServoState(name=("j1",), position=[0.1 * k]), t=float(t))
            run.log("/tcp", Pose(), t=float(t))
    entry = catalog.entries([root])[0]
    info = layouts.inputs_of([entry])
    assert layouts.pose_topics(info) == ("/tcp",)
    node = layouts.composed_robot(info)
    assert [n.topics for n in L.walk(node) if isinstance(n, L.Scene3D)] == [("/tcp",)]
    doc = foxglove.layout_json(node)
    three_d = [c for k, c in doc["configById"].items() if k.startswith("3D!")]
    assert three_d == [{"topics": {"/tcp": {"visible": True}}, "foxglovePanelTitle": "3D · /tcp"}]
    assert foxglove.validate(doc, {t.topic for t in info.topics}) == []
    export = render.foxglove_export(layouts.get("composed_robot"), entry, tmp_path / "fox")
    assert Path(export["extension"]).name == "robot-dashboard-converters.foxe" and export["problems"] == []
    from robot_dashboards.layouts import rerun as layout_rerun

    layout_rerun.save(tmp_path / "c.rrd", layouts.Layout("c", "c", "standard", "", spec=layouts.composed_robot),
                      [entry], info)  # fmt: skip
    assert "/world/tcp/real" in read(tmp_path / "c.rrd").data_paths

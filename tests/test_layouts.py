"""Layouts: one spec, three renderers (Rerun, Foxglove, the app), over run folders written by data_recorder's record().

The runs carry a hidden ground truth (a sine per joint) and events; every renderer must point at data the run holds."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from data_recorder.runs import record  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402

import robot_dashboards as dash  # noqa: E402
from robot_dashboards import layouts  # noqa: E402
from robot_dashboards.assets import UR5E_URDF  # noqa: E402
from robot_dashboards.dashboard import catalog  # noqa: E402
from robot_dashboards.dashboard.server import start  # noqa: E402
from robot_dashboards.layouts import foxglove  # noqa: E402
from robot_dashboards.layouts import rerun as layout_rerun  # noqa: E402
from robot_dashboards.layouts import spec as L  # noqa: E402

UR5E = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
T = np.linspace(0.0, 1.0, 26)


def _q(phase: float, n: int) -> np.ndarray:
    return np.stack([0.3 * np.sin(2 * np.pi * T + phase + j) for j in range(n)], axis=1)


def _seed(root: Path, name: str, backend: str, joints=UR5E, phase=0.0, events=True):
    with record(name, kind="dev", deployment=f"test_{len(joints)}dof", robot="arm", backend=backend, root=root) as run:
        run.attach(UR5E_URDF)
        q = _q(phase, len(joints))
        for k, t in enumerate(T):
            run.log("/servo/state", ServoState(name=joints, position=q[k], velocity=q[k], effort=0.1 * q[k]), t=float(t))
            run.log("/servo/command", ServoCommand(name=joints, position=_q(0.0, len(joints))[k]), t=float(t))
        if events:
            run.event("segment", t=0.0, end=0.5, index=0)
            run.event("fault", t=0.7, code=33)
    return run.run_id


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    ids = {"real": _seed(root, "arm real", "real", phase=0.1), "sim": _seed(root, "arm sim", "mujoco"),
           "pendulum": _seed(root, "pendulum", "real", joints=("hinge",), events=False)}
    return root, ids


def _entries(root, *ids):
    return catalog.selection_of(list(ids), [root])


def test_the_topics_are_read_with_their_joints_and_array_accessors(runs):
    root, ids = runs
    info = layouts.inputs_of(_entries(root, ids["real"]))
    state = info.topic("/servo/state")
    assert state.joints == UR5E
    assert set(state.array_fields) >= {"position.data", "velocity.data", "effort.data"}
    assert info.has_events and info.has_urdf and info.runs == 1


def test_joint_tracking_is_a_plot_per_joint_and_signal_command_over_measured(runs):
    root, ids = runs
    node = layouts.joint_tracking(layouts.inputs_of(_entries(root, ids["real"])))
    plots = [n for n in L.walk(node) if isinstance(n, L.Plot)]
    assert len(plots) == 6 * 3  # position + velocity from state and command, effort from state
    elbow = next(p for p in plots if p.title.startswith("elbow_joint · position"))
    assert [(s.topic, s.field, s.index, s.degrees) for s in elbow.series] == [
        ("/servo/state", "position.data", 2, True), ("/servo/command", "position.data", 2, True)]
    assert foxglove.message_path(elbow.series[0]) == "/servo/state.position.data[2].@degrees"


def test_every_ready_spec_layout_is_a_valid_foxglove_layout_over_the_run_topics(runs):
    root, ids = runs
    for run_id in ids.values():
        entries = _entries(root, run_id)
        info = layouts.inputs_of(entries)
        topics = {t.topic for t in info.topics}
        drawn = 0
        for layout in layouts.available():
            if layout.spec is None or layout.ready(info):
                continue
            doc = foxglove.layout_json(layout.spec(info))
            assert set(doc) == {"configById", "layout", "globalVariables", "userNodes", "playbackConfig"}
            assert foxglove.validate(doc, topics) == [], (layout.key, run_id)
            drawn += 1
        assert drawn >= 2


def test_the_validator_fails_on_each_broken_rule(runs):
    root, ids = runs
    doc = foxglove.layout_json(layouts.joint_tracking(layouts.inputs_of(_entries(root, ids["real"]))))
    assert foxglove.validate(doc) == []
    orphan = json.loads(json.dumps(doc))
    orphan["configById"]["Plot!deadbeef"] = {"paths": []}
    assert any("not in the layout" in p for p in foxglove.validate(orphan))
    missing = json.loads(json.dumps(doc))
    first_tab = next(k for k in missing["configById"] if k.startswith("Tab!"))
    leaf = missing["configById"][first_tab]["tabs"][0]["layout"]
    while isinstance(leaf, dict):
        leaf = leaf["first"]
    del missing["configById"][leaf]
    assert any("has no config" in p for p in foxglove.validate(missing))
    assert any("not in the data" in p for p in foxglove.validate(doc, {"/other"}))
    bad = json.loads(json.dumps(doc))
    bad["configById"][leaf]["paths"][0]["value"] = "servo state position"
    assert any("does not parse" in p for p in foxglove.validate(bad))


def test_the_rerun_rendering_holds_every_series_of_the_spec_in_degrees(runs, tmp_path):
    root, ids = runs
    entries = _entries(root, ids["real"], ids["sim"])
    info = layouts.inputs_of(entries)
    out = tmp_path / "jt.rrd"
    assert layout_rerun.save(out, layouts.get("joint_tracking"), entries, info) == []
    from robot_msg_viz.ruler import read

    found = read(out)
    assert found.default_blueprint
    for joint_index in range(6):
        for source in ("real", "mujoco"):
            assert f"/servo/state/position/data/{joint_index}/{source}" in found.data_paths
    # the value path: the accessor reads exactly the logged number (the renderer scales positions to degrees)
    sample = catalog.topic_samples(entries[0])["/servo/state"][1]
    assert layout_rerun._get(sample, "position.data", 2) == pytest.approx(_q(0.1, 6)[0, 2])


def test_every_dashboard_is_a_layout_and_none_is_hidden(runs):
    keys = {lay.key for lay in layouts.available()}
    assert {board.key for board in dash.all_dashboards()} <= keys
    assert {"composed_robot", "joint_tracking", "events_timeline", "raw_topics"} <= keys
    assert {"trajectory_coverage", "dataset_report", "robot_tree", "runs_workbench"} <= keys  # other packages' views
    for lay in layouts.available():
        if lay.adapter:
            assert lay.adapter.startswith(("needs adapter", "not run data")), lay.key


def test_use_case_adapters_draw_with_the_dashboards_own_renderer(runs, tmp_path):
    from robot_dashboards.dashboard import render

    root, ids = runs
    one, two = _entries(root, ids["real"]), _entries(root, ids["real"], ids["sim"])
    for key, entries in (("trajectory_comparison", one), ("robot_state", one), ("sim2real_arm", two)):
        assert layouts.get(key).ready(layouts.inputs_of(entries)) is None, key
        rrd, facts = render.rerun_page(layouts.get(key), entries, tmp_path)
        assert rrd.stat().st_size > 50_000 and facts["layout"] == key
    pendulum = layouts.inputs_of(_entries(root, ids["pendulum"]))
    assert "UR5e" in layouts.get("trajectory_comparison").ready(pendulum)
    assert "/events" in layouts.get("events_timeline").ready(pendulum)


def _call(app, path, body=None, method="GET"):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(app.url.rstrip("/") + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})  # fmt: skip
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return json.loads(error.read())


def test_the_server_lists_draws_exports_and_opens_sources(runs, tmp_path):
    root, ids = runs
    app = start([root], port=0, cache=tmp_path / "cache" / "viewer")
    try:
        listed = _call(app, f"/api/layouts?runs={ids['real']}")
        by_key = {lay["key"]: lay for lay in listed["layouts"]}
        assert listed["default"] == "composed_robot" and by_key["joint_tracking"]["ready"]
        assert not by_key["grasping"]["ready"] and by_key["grasping"]["reason"].startswith("needs adapter")
        drawn = _call(app, f"/api/viewer?runs={ids['real']}&layout=events_timeline")
        assert drawn["ok"] and drawn["layout"] == "events_timeline"
        refused = _call(app, f"/api/viewer?runs={ids['pendulum']}&layout=events_timeline")
        assert not refused["ok"] and "/events" in refused["error"]
        fox = _call(app, f"/api/open-in-foxglove?runs={ids['real']}&layout=joint_tracking&dry=1", method="POST")
        assert fox["ok"] and fox["problems"] == [] and fox["dry"]
        assert Path(fox["layout"]).name == "test_6dof.joint_tracking.json"
        assert Path(fox["layout"]).parent == tmp_path / "cache" / "foxglove" / "layouts"
        assert fox["argv"][1:] == fox["mcaps"] and all(m.endswith(".mcap") for m in fox["mcaps"])
        assert root not in Path(fox["layout"]).parents  # never written into the run folder (run/1: closed runs)
        two = _call(app, f"/api/foxglove?runs={ids['real']},{ids['sim']}&layout=joint_tracking")
        assert not two["ok"] and "one run" in two["error"]
        # sources: a bare .mcap opens as a run, a WebSocket is listed as a Foxglove connection
        mcap = fox["mcaps"][0]
        opened = _call(app, "/api/sources", {"paths": [mcap]}, "POST")
        assert opened["ok"] and opened["source"]["kind"] == "file"
        rows = _call(app, "/api/runs.json")["rows"]
        wrapped = next(r for r in rows if r["kind"] == "file")
        assert wrapped["size_mb"] > 0
        assert _call(app, f"/api/viewer?runs={wrapped['id']}&layout=joint_tracking")["ok"]
        ws = _call(app, "/api/sources", {"url": "ws://127.0.0.1:8765"}, "POST")
        assert ws["source"]["kind"] == "foxglove"
        assert not _call(app, "/api/sources", {"url": "http://nope"}, "POST")["ok"]
        kinds = [s["kind"] for s in _call(app, "/api/sources")["sources"]]
        assert kinds == ["root", "file", "foxglove"]
    finally:
        app.stop()


def test_a_run_folder_alone_is_that_run_only(runs):
    root, ids = runs
    folder = next(root.glob(f"*/{ids['sim']}"))
    assert [e.run_id for e in catalog.entries([folder])] == [ids["sim"]]


def test_the_catalog_json_lists_every_run_with_chunks_links_and_events_on_its_clock(runs, tmp_path):
    root, ids = runs
    app = start([root], port=0, cache=tmp_path / "cache" / "viewer")
    try:
        doc = _call(app, "/api/catalog.json?layout=joint_tracking")
        assert doc["schema"] == "robot-dashboard-catalog/1" and doc["layout"] == "joint_tracking"
        by_id = {r["id"]: r for r in doc["runs"]}
        assert set(by_id) == set(ids.values())
        real = by_id[ids["real"]]
        assert real["chunk_urls"] and all(u.startswith(app.url.rstrip("/") + "/runs/") for u in real["chunk_urls"])
        assert real["foxglove_link"].startswith("foxglove://open?ds=remote-file&ds.url=")
        assert real["foxglove_web_link"].startswith("https://app.foxglove.dev/?ds=remote-file&ds.url=")
        assert [(e["name"], e["t_run_start"]) for e in real["events"]] == [("segment", 0.0), ("fault", 0.7)]
        assert real["t0_epoch"] and real["events"][1]["start"] == pytest.approx(real["t0_epoch"] + 0.7, abs=1e-3)
    finally:
        app.stop()

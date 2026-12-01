"""The Robot Dashboard (robot-dashboard serve): run/1 folders in, the composed robot viewer out, over real HTTP.

Runs are written by data_recorder's own record() into tmp_path (never the real root), with a hidden ground truth the
dashboard must give back unchanged."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"  # no live viewer for test runs (data_recorder.live)

from data_recorder.runs import record  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402
from robot_msgs.sensor import JointState  # noqa: E402

from robot_dashboards.assets import UR5E_URDF  # noqa: E402
from robot_dashboards.dashboard import catalog  # noqa: E402
from robot_dashboards.dashboard.server import start  # noqa: E402

JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
T = np.linspace(0.0, 1.0, 41)


def _truth(phase: float) -> np.ndarray:
    return np.stack([0.3 * np.sin(2 * np.pi * T + phase + j) for j in range(len(JOINTS))], axis=1)


def _seed(root: Path, name: str, backend: str, phase: float, *, kind: str = "dev", urdf: bool = True,
          close: bool = True, epoch: float = 0.0):  # fmt: skip
    run = record(name, kind=kind, deployment="ur5e_test", robot="ur5e", backend=backend, root=root)
    if urdf:
        run.attach(UR5E_URDF)
    q = _truth(phase)
    for k, t in enumerate(T):
        run.log("/servo/state", ServoState(name=JOINTS, position=q[k], effort=0.1 * q[k]), t=epoch + float(t))
        run.log("/servo/command", ServoCommand(name=JOINTS, position=_truth(0.0)[k]), t=epoch + float(t))
    if close:
        run.close()
    return run


@pytest.fixture()
def app(tmp_path):
    root = tmp_path / "runs"
    _seed(root, "sine real", "real", 0.1, epoch=1.7e9)  # an epoch clock: the viewer must still start it at 0
    _seed(root, "sine sim", "mujoco", 0.0)
    _seed(root, "joint-state only", "real", 0.2, urdf=False)
    import data_recorder.runs as recorder_runs

    flush = recorder_runs.FLUSH_EVERY_S
    recorder_runs.FLUSH_EVERY_S = 0.0  # flush on every log: the open run below is all on disk, as after >1 s live
    try:
        still_open = _seed(root, "still open", "real", 0.3, close=False)
        # WHY wait: data_recorder may flush from a writer thread (its in-flight run/1.2 work), so an open run's
        # messages reach the disk shortly after log() returns, not inside it; the contract is "all but the last second"
        import time

        deadline = time.time() + 5.0
        while time.time() < deadline:
            entry = catalog.selection_of([still_open.run_id], [root])[0]
            try:
                if sum(len(t) for t, _ in catalog.read(entry).topics.values()) >= 2 * len(T):
                    break
            except Exception:  # not one whole chunk on disk yet
                pass
            time.sleep(0.05)
    finally:
        recorder_runs.FLUSH_EVERY_S = flush
    served = start([root], port=0, cache=tmp_path / "cache", lichtblick_home=False)
    yield served, root
    served.stop()


def _get(app, path: str) -> dict:
    with urllib.request.urlopen(app.url.rstrip("/") + path, timeout=60) as reply:
        return json.loads(reply.read())


def _post(app, path: str) -> dict:
    request = urllib.request.Request(app.url.rstrip("/") + path, method="POST")
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.loads(reply.read())


def _ids(app) -> dict[str, str]:
    return {r["name"]: r["id"] for r in _get(app, "/api/runs.json")["rows"]}


def test_every_run_folder_is_a_row_with_its_tags_and_status(app):
    served, root = app
    data = _get(served, "/api/runs.json")
    assert data["titleProperty"] == "name"
    rows = {r["name"]: r for r in data["rows"]}
    assert set(rows) == {"sine real", "sine sim", "joint-state only", "still open"}
    assert rows["sine sim"]["backend"] == "mujoco" and rows["sine sim"]["status"] == "done"
    assert rows["still open"]["status"] == "recording"
    assert all(r["size_mb"] > 0 for r in rows.values())


def test_the_streams_come_back_as_the_ground_truth_on_a_zero_based_timeline(app):
    served, root = app
    entry = catalog.selection_of([_ids(served)["sine real"]], [root])[0]
    streams = catalog.read(entry)
    made = catalog.trajectories(streams, min(float(t[0]) for t, _ in streams.topics.values()))
    state, command = made["servo_state"], made["servo_command"]
    np.testing.assert_allclose(state.t, T, atol=1e-6)
    np.testing.assert_allclose(state.positions, _truth(0.1), atol=1e-12)
    np.testing.assert_allclose(state.effort, 0.1 * _truth(0.1), atol=1e-12)
    np.testing.assert_allclose(command.positions, _truth(0.0), atol=1e-12)
    assert state.joint_names == JOINTS


def test_the_default_view_is_the_composed_robot_viewer_over_the_selection(app):
    served, root = app
    ids = _ids(served)
    reply = _get(served, f"/api/viewer?runs={ids['sine real']},{ids['sine sim']}")
    assert reply["ok"], reply
    assert [s["source"] for s in reply["sources"]] == ["real", "mujoco"]
    assert reply["sources"][0]["colour"] == [235, 235, 240]  # robot_viewer's own colour for real
    assert "url=" in reply["viewer_url"]
    with urllib.request.urlopen(reply["rrd"], timeout=30) as rrd:
        body = rrd.read()
        assert rrd.headers["Access-Control-Allow-Origin"] == "*"  # the web viewer fetches it from its own origin
    assert body[:4] == b"RRF2" and len(body) > 10_000
    from robot_msg_viz.ruler import read

    found = read(served.cache / Path(reply["rrd"]).name)
    assert found.default_blueprint  # the composed layout rides inside the file
    for joint in JOINTS:  # robot_viewer's entity layout: every joint, every source
        assert f"/robot/{joint}/position/real" in found.data_paths or any(
            p.endswith(f"{joint}/position/real") for p in found.data_paths), sorted(found.data_paths)[:20]
        assert any(p.endswith(f"{joint}/position/mujoco") for p in found.data_paths)
    assert any(p.startswith("/world/real") for p in found.data_paths)  # the URDF arm per source


def test_two_runs_of_one_backend_get_distinct_entity_safe_source_names(app):
    served, root = app
    ids = _ids(served)
    reply = _get(served, f"/api/viewer?runs={ids['sine real']},{ids['joint-state only']}")
    names = [s["source"] for s in reply["sources"]]
    assert len(set(names)) == 2
    assert all(n.replace("_", "").isalnum() for n in names), names


def test_a_run_without_a_urdf_still_draws_its_plots_and_says_so(app):
    served, _ = app
    reply = _get(served, f"/api/viewer?runs={_ids(served)['joint-state only']}")
    assert reply["ok"]
    assert any("no URDF" in n for n in reply["notes"])


def test_an_open_run_is_drawn_up_to_its_last_flush_and_says_so(app):
    served, root = app
    ids = _ids(served)
    reply = _get(served, f"/api/viewer?runs={ids['still open']},{ids['sine sim']}")
    assert reply["ok"]
    assert [s["run"] for s in reply["sources"]] == [ids["still open"], ids["sine sim"]]
    assert any("still open is recording: drawn up to its last flushed second" in n for n in reply["notes"])
    entry = catalog.selection_of([ids["still open"]], [root])[0]
    streams = catalog.read(entry)
    t, values = streams.topics["/servo/state"]
    assert np.all(np.diff(t) > 0)  # log-time order, whatever the write order
    np.testing.assert_allclose(np.stack([v.position for v in values]), _truth(0.3), atol=1e-12)


def test_keep_pins_the_run_in_its_run_json(app):
    served, root = app
    run_id = _ids(served)["sine sim"]
    assert _post(served, f"/api/keep?run={run_id}&keep=1")["keep"] is True
    manifest = json.loads(next(root.glob(f"*/{run_id}/run.json")).read_text())
    assert manifest["keep"] is True
    _post(served, f"/api/keep?run={run_id}&keep=0")
    assert json.loads(next(root.glob(f"*/{run_id}/run.json")).read_text())["keep"] is False


def test_open_in_rerun_builds_the_same_page_for_the_native_viewer(app):
    served, _ = app
    reply = _post(served, f"/api/open-in-rerun?runs={_ids(served)['sine sim']}&dry=1")
    assert reply["ok"] and reply["dry"]
    assert reply["argv"][1] == "--new" and Path(reply["argv"][2]).is_file()


def test_the_rail_is_generated_from_the_views_list(app):
    served, _ = app
    info = _get(served, "/api/views.json")
    assert [v["key"] for v in info["views"]][:2] == ["home", "runs"]
    assert info["default_run_view"] == "robot_viewer"


def test_the_shell_and_its_vendored_kit_are_served(app):
    served, _ = app
    with urllib.request.urlopen(served.url, timeout=10) as page:
        html = page.read().decode()
    for needle in ("<data-rail", "<data-views", 'data-resizable="right"', "/static/app.js"):
        assert needle in html
    with urllib.request.urlopen(served.url + "static/data-ui/data-ui.js", timeout=10) as kit:
        assert kit.status == 200

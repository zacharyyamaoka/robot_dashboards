"""The Rerun catalog as the run dashboard: run folders -> one .rrd per run, one dataset per robot, layouts registered.

Runs are written by data_recorder's record() (a hidden sine, events) into tmp_path. The last test starts the real
pinned Rerun 0.44 catalog server and registers the layouts (skipped where that env is absent)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from data_recorder.runs import record  # noqa: E402
from robot_msg_viz.ruler import read  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402

from robot_dashboards import rerun_catalog  # noqa: E402
from robot_dashboards.assets import UR5E_URDF  # noqa: E402

UR5E = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
T = np.linspace(0.0, 1.0, 21)


def _seed(root: Path, name: str, deployment: str, joints=UR5E, events=("segment", "fault")):
    with record(name, kind="dev", deployment=deployment, robot="arm", backend="real", root=root,
                tags={"suite": "s1"}) as run:  # fmt: skip
        if joints == UR5E:
            run.attach(UR5E_URDF)
        q = np.stack([0.3 * np.sin(2 * np.pi * T + j) for j in range(len(joints))], axis=1)
        for k, t in enumerate(T):
            run.log("/servo/state", ServoState(name=joints, position=q[k], effort=0.1 * q[k]), t=float(t))
            run.log("/servo/command", ServoCommand(name=joints, position=q[k]), t=float(t))
        for k, event in enumerate(events):
            run.event(event, t=0.2 * (k + 1), code=33 if event == "fault" else 0)
    return run.run_id


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    ids = {"a": _seed(root, "arm a", "cell_ur5e"), "b": _seed(root, "arm b", "cell_ur5e"),
           "p": _seed(root, "pendulum", "pendulum_can11", joints=("hinge",), events=("step",))}
    return root, ids


def test_sync_writes_one_rrd_per_run_in_one_dataset_per_robot(corpus, tmp_path):
    root, ids = corpus
    plan = rerun_catalog.sync([root], tmp_path / "cat")
    assert set(plan.datasets) == {"cell_ur5e", "pendulum_can11"}
    assert sorted(plan.written) == sorted(ids.values()) and not plan.skipped
    assert (tmp_path / "cat" / "cell_ur5e" / f"{ids['a']}.rrd").is_file()
    assert [lay["name"] for lay in plan.layouts["cell_ur5e"]] == ["composed_robot", "joint_tracking", "events_timeline"]
    assert plan.layouts["cell_ur5e"][0]["default"]
    again = rerun_catalog.sync([root], tmp_path / "cat")
    assert sorted(again.kept) == sorted(ids.values()) and not again.written  # unchanged runs are not converted again


def test_a_catalog_rrd_is_the_run_its_properties_and_its_events(corpus, tmp_path):
    root, ids = corpus
    rerun_catalog.sync([root], tmp_path / "cat")
    found = read(tmp_path / "cat" / "cell_ur5e" / f"{ids['a']}.rrd")
    for joint in UR5E:  # robot_viewer's entities, ONE source named "run" so one blueprint fits every run of the robot
        assert f"/robot/{joint}/position/run" in found.data_paths
        assert f"/robot/{joint}/position/command" in found.data_paths
    assert {"/events/segment", "/events/fault"} <= found.data_paths
    assert any(p.startswith("/world/run/") for p in found.data_paths)  # the URDF arm
    assert not found.default_blueprint  # WHY: an embedded blueprint overrides the dataset's registered default
    from robot_dashboards.dashboard import catalog

    entry = catalog.selection_of([ids["a"]], [root])[0]
    props = rerun_catalog._properties(entry, rerun_catalog._events(entry))
    assert props["n_events"] == 2 and props["n_fault"] == 1 and props["n_segment"] == 1
    assert props["kind"] == "dev" and props["tag_suite"] == "s1" and props["duration_s"] == pytest.approx(1.0)
    assert "fault" not in props  # a missing value is left out, never an empty string


def test_layouts_point_at_entities_the_rrd_holds(corpus, tmp_path):
    root, ids = corpus
    plan = rerun_catalog.sync([root], tmp_path / "cat")
    found = read(tmp_path / "cat" / "cell_ur5e" / f"{ids['a']}.rrd")
    jt = next(lay for lay in plan.layouts["cell_ur5e"] if lay["name"] == "joint_tracking")
    blueprint = read(Path(jt["path"]))
    assert any(p.startswith("/view/") for p in blueprint.blueprint_paths)  # a real blueprint file, views inside
    # every robot_viewer entity the layout names is in the run (checked from the layout spec side)
    from robot_dashboards import layouts
    from robot_dashboards.dashboard import catalog
    from robot_dashboards.layouts import spec as L
    from robot_dashboards.robot_viewer.tree import parts_of

    entry = catalog.selection_of([ids["a"]], [root])[0]
    info = layouts.inputs_of([entry])
    resolve = rerun_catalog._catalog_resolver(parts_of(UR5E_URDF))
    joints = {t.topic: t.joints for t in info.topics}
    for plot in [n for n in L.walk(layouts.joint_tracking(info)) if isinstance(n, L.Plot)]:
        for series in plot.series:
            assert resolve(series, joints[series.topic]) in found.data_paths, series


def test_a_vanished_run_leaves_the_catalog(corpus, tmp_path):
    root, ids = corpus
    out = tmp_path / "cat"
    rerun_catalog.sync([root], out)
    stray = out / "cell_ur5e" / "20200101T000000Z-gone-0000.rrd"
    stray.write_bytes(b"x")
    plan = rerun_catalog.sync([root], out)
    assert plan.removed == [stray.stem] and not stray.exists()


@pytest.mark.skipif(not (rerun_catalog.ENV / "bin" / "rerun").exists(), reason="no pinned Rerun 0.44 env here")
def test_the_real_catalog_server_registers_every_layout_by_name(corpus, tmp_path):
    import subprocess

    root, ids = corpus
    plan = rerun_catalog.sync([root], tmp_path / "cat")
    served = rerun_catalog.serve(plan)
    try:
        assert served.url.startswith("rerun+http://127.0.0.1:")
        assert set(served.registered) == {"cell_ur5e", "pendulum_can11"}
        assert served.registered["cell_ur5e"]["layouts"] == ["composed_robot", "joint_tracking", "events_timeline"]
        assert "composed_robot" in served.registered["cell_ur5e"]["default"]
        probe = subprocess.run([str(rerun_catalog.ENV / "bin" / "python"), "-c", (
            "from rerun.catalog import CatalogClient; import json, sys\n"
            f"d = CatalogClient({served.url!r}).get_dataset('cell_ur5e')\n"
            "cols = [f.name for f in d.segment_table().schema()]\n"
            "print(json.dumps({'segments': sorted(d.segment_ids()), 'cols': cols}))")],
            capture_output=True, text=True, timeout=60, check=True)  # fmt: skip
        seen = json.loads(probe.stdout.strip().splitlines()[-1])
        assert seen["segments"] == sorted([ids["a"], ids["b"]])  # segment id = run id
        assert {"property:run:n_fault", "property:run:kind", "property:run:tag_suite"} <= set(seen["cols"])
    finally:
        served.stop()

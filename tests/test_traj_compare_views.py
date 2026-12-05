"""traj_compare's dataset views from run folders, and the multi-run coverage / sim-to-real pages in the Rerun catalog."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from data_recorder.runs import record  # noqa: E402
from robot_msg_viz.ruler import read  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402

from robot_dashboards import rerun_catalog, traj_compare_views  # noqa: E402
from robot_dashboards.assets import UR5E_URDF  # noqa: E402
from robot_dashboards.dashboard import catalog  # noqa: E402

UR5E = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
T = np.linspace(0.0, 1.0, 26)


def _seed(root: Path, name: str, backend: str, lag: float):
    with record(name, kind="dev" if backend == "real" else "sim", deployment="cell", robot="ur5e", backend=backend,
                root=root, tags={"target": "plan-a"}) as run:  # fmt: skip
        run.attach(UR5E_URDF)
        plan = np.stack([0.4 * np.sin(2 * np.pi * T + j) for j in range(6)], axis=1)
        follow = np.stack([0.4 * np.sin(2 * np.pi * (T - lag) + j) for j in range(6)], axis=1)
        for k, t in enumerate(T):
            run.log("/servo/state", ServoState(name=UR5E, position=follow[k], velocity=follow[k] * 0.0,
                                               effort=0.1 * follow[k]), t=float(t))  # fmt: skip
            run.log("/servo/command", ServoCommand(name=UR5E, position=plan[k]), t=float(t))
    return run.run_id


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    return root, {"real": _seed(root, "plan a real", "real", 0.02), "sim": _seed(root, "plan a sim", "mujoco", 0.005)}


def test_each_run_folder_becomes_a_traj_compare_run(runs):
    root, ids = runs
    made = traj_compare_views.dataset_runs(catalog.entries([root]))
    by_name = {r.name: r for r in made}
    assert set(by_name) == set(ids.values())
    real = by_name[ids["real"]]
    assert list(real.measured) == ["real"] and real.tags["target"] == "plan-a" and real.tags["kind"] == "dev"
    assert real.reference.joint_names == UR5E


# WHY skipif: traj_compare's workbench vendors its kit from a local data-ui checkout, which the public site CI has not
@pytest.mark.skipif(not Path("/home/bam/data-ui").is_dir(), reason="needs the /home/bam/data-ui checkout (traj_compare's workbench kit)")
def test_the_dataset_report_and_workbench_are_written_from_run_folders(runs, tmp_path):
    root, _ = runs
    entries = catalog.entries([root])
    index = traj_compare_views.write_dataset_site(entries, tmp_path / "site")
    assert index.name == "index.html" and (tmp_path / "site" / "runs").is_dir()
    bench = traj_compare_views.write_workbench(entries, tmp_path / "wb")
    assert bench.is_file() and bench.name == "index.html"


def test_the_app_serves_the_dataset_report_as_a_layout(runs, tmp_path):
    from robot_dashboards.dashboard.server import start

    root, ids = runs
    app = start([root], port=0, cache=tmp_path / "cache" / "viewer", lichtblick_home=False)
    try:
        reply = json.loads(urllib.request.urlopen(
            f"{app.url}api/viewer?runs={ids['real']},{ids['sim']}&layout=dataset_report", timeout=120).read())
        assert reply["ok"] and reply["html"] and reply["viewer_url"].startswith("/sites/")
        page = urllib.request.urlopen(app.url.rstrip("/") + reply["viewer_url"]).read()
        assert b"<html" in page.lower()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{app.url}sites/..%2F..%2Fetc%2Fpasswd")
    finally:
        app.stop()


def test_the_multi_run_recording_holds_coverage_and_sim_to_real(runs, tmp_path):
    root, _ = runs
    plan = rerun_catalog.sync([root], tmp_path / "cat")
    name = "cell_multi_run_plan_a"
    assert [lay["key"] for lay in plan.layouts[name]] == ["multi_run_overlay", "trajectory_coverage", "sim2real_arm"]
    assert plan.layouts[name][0]["default"] and "real vs mujoco" in plan.layouts[name][2]["name"]
    found = read(next((tmp_path / "cat" / name).glob("*.rrd")))
    assert "/coverage/summary" in found.data_paths
    assert {f"/coverage/q/{j}/samples_per_bin" for j in UR5E} <= found.data_paths
    assert {f"/coverage/q_qd/{j}" for j in UR5E} <= found.data_paths and "/coverage/growth/visited_pct_of_q_qd_cells" in found.data_paths
    assert any(p.startswith("/sim2real_arm/") for p in found.data_paths)  # its own root in the combined recording
    assert all(Path(lay["path"]).is_file() for lay in plan.layouts[name])


def test_views_that_draw_nothing_written_are_pruned():
    """sim2real_arm's fixed blueprint has a tab per SAMPLE run (pick_0.5x …); over real runs they would be empty."""
    import robot_dashboards as dash

    written = {"/sim2real_arm/sim2real_arm/answer", "/sim2real_arm/notes/sim2real_arm", "/world/real_arm/robot"}
    with rerun_catalog.restored(dash.get("sim2real_arm").renderer("rerun").blueprint()) as page:
        rerun_catalog.prefix_blueprint(page, "sim2real_arm")
        rerun_catalog.prune_blueprint(page, written)
        names = [getattr(c, "name", None) for c in page.root_container.contents]
    assert not any(str(n).startswith("pick_") for n in names) and names  # the sample's run tabs are gone, the rest stays
    assert "Across runs · every stream" in names


def test_a_cached_blueprint_is_put_back_after_editing_and_never_copied():
    import robot_dashboards as dash

    cached = dash.get("sim2real_arm").renderer("rerun").blueprint()
    before = [v.origin for v in rerun_catalog._views(cached.root_container)]
    with rerun_catalog.restored(cached) as page:
        rerun_catalog.prefix_blueprint(page, "sim2real_arm")
        assert page is cached  # in place: a deepcopy loses the arrow non-null flags 0.44's validation requires
        assert all(o.startswith("/sim2real_arm") or "3D" in str(v.class_identifier)
                   for v, o in zip(rerun_catalog._views(page.root_container), [v.origin for v in rerun_catalog._views(page.root_container)]))
    assert [v.origin for v in rerun_catalog._views(dash.get("sim2real_arm").renderer("rerun").blueprint().root_container)] == before


def test_sim_to_real_registers_the_layout_built_from_its_inputs_with_a_tab_per_real_run(runs):
    """sim2real_arm builds its layout from its inputs and sends it; the catalog keeps that one (a tab named after the
    real run), not the dashboard's fixed sample (pick_0.5x, pick_0.75x, pick_1x)."""
    import rerun as rr

    import robot_dashboards as dash
    from robot_dashboards.layouts.usecases import sim2real_arm_ticks
    from robot_dashboards.viewers.rerun import _write

    root, ids = runs
    pair = rerun_catalog._real_and_sim(catalog.entries([root]))
    assert pair is not None
    writer = rerun_catalog._Writer(rr.RecordingStream("t"), "sim2real_arm")
    _write(writer, dash.get("sim2real_arm").renderer("rerun"), sim2real_arm_ticks(list(pair)))
    assert writer.sent is not None
    page = rerun_catalog.prune_blueprint(rerun_catalog.prefix_blueprint(writer.sent, "sim2real_arm"), writer.written)
    names = [getattr(c, "name", None) for c in page.root_container.contents]
    assert "plan a real" in names and not any(str(n).startswith("pick_") for n in names)


def test_the_robot_tree_is_a_per_run_layout_with_each_servos_data(runs, tmp_path):
    pytest.importorskip("robot_model_viz", reason="the optional robot-tree extra (private repo; not in the site CI)")
    root, ids = runs
    plan = rerun_catalog.sync([root], tmp_path / "cat")
    assert "robot_tree" in [lay["key"] for lay in plan.layouts["cell"]]
    found = read(tmp_path / "cat" / "cell" / f"{ids['real']}.rrd")
    tree = [p for p in found.data_paths if p.startswith("/robot_tree/")]  # under its own root
    assert any(p.endswith("/status") for p in tree)
    # robot_model_viz 08059a6: node_of reads /servo/state + /servo/command by name[] onto each servo level
    for joint in UR5E:
        assert any(p.endswith(f"/{joint}/positions/measured") for p in tree), joint
        assert any(p.endswith(f"/{joint}/positions/command") for p in tree), joint

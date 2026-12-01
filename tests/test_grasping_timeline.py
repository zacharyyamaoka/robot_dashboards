"""The grasping dashboard is a stream: every frame of grasps lands on the timeline, not one static snapshot.

WHY (Zach, 2026-12-01): "in rerun it's more for the entire streaming thing: we want to see how it's changing with time as it
continues to predict new grasps as the images are moving." Read back with Rerun's own chunk reader, independent of the logging code.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
import rerun.chunk as rrc

import robot_dashboards as dash
from robot_dashboards.dashboards import grasping

# the board's tiles, the 3D grippers and the series that only make sense over time
ON_THE_TIMELINE = (
    "/image/camera",
    "/image/depth",
    "/image/camera/heatmap",
    "/image/camera/masks",
    "/image/camera/grasps/all",
    "/image/camera/grasps/per_cell",
    "/image/camera/grasps/top1_per_object",
    "/image/camera/grasps/reference",
    "/image/camera/grasps/chosen",
    "/world/cloud",
    "/world/grasps/all",
    "/world/grasps/per_cell",
    "/world/grasps/top1_per_object",
    "/world/grasps/chosen",
    "/grasping/items/count",
    "/grasping/grasps/valid",
    "/grasping/score/best",
    "/grasping/score/chosen",
    "/grasping/target/moved_mm",
    "/grasping/latency/propose",
)


def _frames_per_entity(path) -> dict[str, set[int]]:
    """entity path -> the distinct ``frame`` sequence values it was logged at (static chunks excluded)."""
    seen: dict[str, set[int]] = defaultdict(set)
    for chunk in rrc.RrdReader(path).stream():
        if chunk.is_static or "frame" not in chunk.timeline_names:
            continue
        seen[chunk.entity_path] |= set(chunk.to_record_batch().column("frame").to_pylist())
    return seen


@pytest.mark.parametrize("how", ["save", "stream"])
def test_a_multi_frame_sequence_lands_every_entity_at_two_or_more_times(how, tmp_path):
    ticks = grasping.sample()
    assert len(ticks) >= 2 and all(t is not None for t, _ in ticks)
    path = tmp_path / f"{how}.rrd"
    if how == "save":
        dash.save(path, "grasping")
    else:  # the live path the real-data tool (bam_grasp_viewer/tools/grasp_rerun.py) uses
        with dash.stream("grasping", spawn=False, save=path) as live:
            for t, inputs in ticks:
                live.log(t=t, **inputs)
    seen = _frames_per_entity(path)
    for entity in ON_THE_TIMELINE:
        assert len(seen.get(entity, ())) >= 2, f"{entity} is on the timeline at {sorted(seen.get(entity, ()))}"
    assert max(seen["/image/camera"]) == len(ticks) - 1, "one frame index per look"


def test_the_pick_target_changes_in_the_sample_and_the_cup_gets_no_grasp():
    chosen = [inputs["chosen"].object_id for _, inputs in grasping.sample()]
    assert len(set(chosen)) >= 2, chosen
    first = grasping.sample()[0][1]
    assert not any(g.object_id == "4" for g in first["grasps"]), "the cup is too wide for the claw"
    assert {d.id for d in first["items"].detections} >= {"1", "2", "3", "4"}


def test_per_cell_and_per_object_keep_the_best_of_each():
    centres = np.array([[0.001, 0.001, 0], [0.005, 0.002, 0], [0.031, 0.0, 0], [0.032, 0.001, 0]], dtype=float)
    score = np.array([0.2, 0.9, 0.5, 0.4])
    items = np.array(["1", "1", "2", "2"], dtype=object)
    order = grasping.best_first(score)
    assert sorted(grasping.per_cell(order, centres, 0.02).tolist()) == [1, 2]
    assert sorted(grasping.per_object(order, items).tolist()) == [1, 2]
    assert grasping.per_cell(np.array([], dtype=int), centres).size == 0



def test_score_ramp_is_inferno_and_rises_in_brightness():
    """Zach, 2026-12-01: the heatmap goes cool to hot (inferno), not jet. Oracle: matplotlib's own inferno table."""
    import numpy as np
    from matplotlib import colormaps

    from robot_dashboards.dashboards.grasping import inferno

    x = np.linspace(0.0, 1.0, 101)
    ours = inferno(x).astype(float)
    theirs = colormaps["inferno"](x)[:, :3] * 255.0
    assert np.abs(ours - theirs).max() < 5.0  # 33 stops interpolated: within 2 % of full scale (measured 3.7 / 255)
    luminance = ours @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(luminance) > -1.0)  # brightness never falls as the score rises (jet's does)


def test_blueprint_has_overview_3d_and_over_time_tabs():
    """Zach, 2026-12-01: two more tabs, the next one 3D with the 3D view bigger."""
    from robot_dashboards.dashboards.grasping import blueprint

    root = blueprint().root_container
    names = [str(child.name) for child in root.contents]
    assert names == ["overview", "3D", "over time"], names


def test_overview_stays_the_first_open_tab_with_board_3d_and_history():
    """Zach, 2026-12-01: "I like your page as an overview page" -- it opens first and keeps the 2x2 grasp board, the 3D
    scene and the five time-series plots on one screen."""
    import rerun.blueprint as rrb

    from robot_dashboards.dashboards.grasping import blueprint

    root = blueprint().root_container
    assert isinstance(root, rrb.Tabs) and root.active_tab in (0, None)
    overview = root.contents[0]
    assert str(overview.name) == "overview"

    def views(node):
        if not isinstance(node, rrb.Container):  # a view (its own .contents are entity paths)
            return [node]
        return [view for child in node.contents for view in views(child)]

    found = views(overview)
    assert sum(isinstance(v, rrb.Spatial2DView) for v in found) >= 4  # the board's four tiles (+ depth)
    assert sum(isinstance(v, rrb.Spatial3DView) for v in found) == 1
    assert sum(isinstance(v, rrb.TimeSeriesView) for v in found) == 5

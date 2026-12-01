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


"""Pick Pipeline has one functional tab per stage of the pick pipeline (Zach, 2026-12-04, feedback fb-c7a1bc51: "I also
do really like the functional tabs if each one kinda like address one area of the pipeline"; his list: Overview, RGBD
Camera, Grasp Detection, Path Planning, Trajectory Generation, Trajectory Tracking, Grasp Hold, Behavior Tree, System
Comms).

The tabs are numbered by their place in the pick (Zach, 2026-12-05: "name the pipelines with like 1 RGBD Camera 2 Grasp
Detection 3 Path Planning just so it makes it very clear that they are stages in the pipeline").

Each tab must answer its own stage: it carries that stage's evidence (the entity paths below), in pipeline order.
"""

from __future__ import annotations

import pytest
import rerun.blueprint as rrb

from robot_dashboards.dashboards import pick_pipeline

PIPELINE = ("Overview", "RGBD Camera", "Grasp Detection", "Path Planning", "Trajectory Generation", "Trajectory Tracking",
            "Grasp Hold", "Behavior Tree", "System Comms")  # fmt: skip
# the stage's own evidence each tab must show (an origin or content rule of one of its views)
EVIDENCE = {
    "RGBD Camera": ("/devices/overhead_d435/image", "/devices/overhead_d435/depth"),
    "Grasp Detection": ("/grasp/scores", "/grasp/chosen_score"),
    "Path Planning": ("/lanes/planner", "/plan/time_s"),
    "Trajectory Generation": ("/traj/speed_deg_s",),
    "Trajectory Tracking": ("/tracking/err_deg",),
    "Grasp Hold": ("/devices/can_17/gap_mm", "/stage"),
    "Behavior Tree": ("/bt/tree", "/bt/status"),
    "System Comms": ("/system/graph", "/system/rate_hz", "/health"),
}


def _views(part):
    if isinstance(part, rrb.View):
        return [part]
    return [v for child in (getattr(part, "contents", None) or []) for v in _views(child)]


def _says(view) -> str:
    return " ".join([str(view.origin), repr(view.contents)])


NUMBERED = tuple(f"{i} {stage}" for i, stage in enumerate(PIPELINE))


def test_tabs_are_the_pipeline_in_order_and_numbered():
    tabs = pick_pipeline.blueprint(0).root_container
    assert tuple(str(page.name) for page in tabs.contents) == NUMBERED
    assert pick_pipeline.TABS == NUMBERED


@pytest.mark.parametrize("stage", list(EVIDENCE))
def test_each_tab_shows_its_own_stage(stage):
    page = pick_pipeline.blueprint(0).root_container.contents[PIPELINE.index(stage)]
    views = _views(page)
    assert len(views) >= 2, f"{stage}: one view is not a stage page"
    shown = " ".join(_says(v) for v in views)
    missing = [path for path in EVIDENCE[stage] if path not in shown]
    assert not missing, f"{stage} tab no longer shows {missing}"

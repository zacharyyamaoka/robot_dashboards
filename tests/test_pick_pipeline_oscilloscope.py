"""Pick Pipeline opens on the oscilloscope (Zach, 2026-12-04, feedback fb-9f9eb444: "OK I like the oscicope view"; then
"0. Overview (this can be the oscilscope view)").

The oscilloscope is: the first tab, every stage of the pick stacked as rows on ONE time window, intent (the behaviour
tree) at the top and plumbing (comms health) at the bottom, so a failure lines up with its cause on one screen.
"""

from __future__ import annotations

import rerun.blueprint as rrb

from robot_dashboards.dashboards import pick_pipeline

# top to bottom: what the tree is trying to do, then what the arm, claw, planner, tracking and comms actually did
ROWS = ("/bt/status", "/stage", "/lanes", "/lanes", "/tracking", "/devices", "/health")


def _scope():
    tabs = pick_pipeline.blueprint(0).root_container
    assert isinstance(tabs, rrb.Tabs)
    overview = tabs.contents[0]
    assert pick_pipeline.TABS[0] == "0 Overview" and str(overview.name) == "0 Overview"
    return overview.contents[0]  # the stack; the 3D arm, camera and card sit beside it


def test_the_dashboard_opens_on_the_overview():
    assert pick_pipeline.blueprint().root_container.active_tab == 0, "Pick Pipeline must open on the oscilloscope"


def test_overview_stacks_every_stage_intent_on_top_plumbing_at_the_bottom():
    rows = _scope().contents
    origins = tuple(str(view.origin).rstrip("/") for view in rows)
    assert origins == ROWS, f"the oscilloscope rows changed: {origins}"
    assert isinstance(rows[0], rrb.StateTimelineView), "the behaviour tree's lanes lead the scope"
    assert isinstance(rows[-1], rrb.StateTimelineView), "comms health closes the scope"


def test_every_row_shares_one_time_window():
    windows = []
    for view in _scope().contents:
        ranges = view.properties.get("VisibleTimeRanges")
        assert ranges is not None, f"{view.origin}: no time window, so it would not line up with the other rows"
        windows.append(repr(ranges))
    assert len(set(windows)) == 1, "every row of the scope must show the same span around the playhead"
    assert "'timeline': 't'" in windows[0] and "start': -" in windows[0], "a window around the playhead on the t timeline"

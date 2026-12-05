"""The arm-stage lane stays in the Pick and Place dashboard (Zach, 2026-12-04, feedback fb-bcc3dc01: "I do like the state
thing as it shows me like what the arm is doing at any given moment which is helpful for me to see what is really going
on").

It pins three things:
- the stock stage vocabulary (robot_msgs.viz.pick_dashboard.STAGES) still names the moments he reads off it, and the
  "arm waits on the claw" moments stay warm so they read at a glance;
- the shared pick-and-place recording draws the lane at /stage/arm;
- the two leading layouts of the 2026-12-04 round (V3 Zoom Levels, V4 Oscilloscope) show it on their FIRST tab, so
  "what is the arm doing right now" never needs a click.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROUND = Path(__file__).resolve().parents[1] / "proposals" / "pick-place-observability-2026-12-04"


def _views(blueprint):
    import rerun.blueprint as rrb

    found = []

    def walk(part):
        if isinstance(part, rrb.View):
            found.append(part)
            return
        for child in getattr(part, "contents", None) or []:
            walk(child)

    walk(blueprint)
    return found


def _origin(view) -> str:
    return str(view.origin).rstrip("/")


@pytest.fixture(scope="module")
def variants():
    sys.path.insert(0, str(ROUND))
    try:
        import variants as module
    finally:
        sys.path.remove(str(ROUND))
    return module


def test_stage_vocabulary_keeps_the_claw_waits_warm():
    from robot_msgs.viz.pick_dashboard import STAGES

    colours = {state: colour for state, _, colour in STAGES}
    for state in ("moving", "claw_closing", "claw_wait", "claw_opening", "planner_wait"):
        assert state in colours, f"the stage lane lost '{state}'"
    for warm in ("claw_closing", "claw_wait"):  # red channel dominates: warm
        r, g, b = colours[warm]
        assert r > g and r > b, f"'{warm}' must stay warm so a wait on the claw reads at a glance"
    r, g, b = colours["moving"]
    assert b > r, "'moving' stays cool so the warm waits stand out against it"


@pytest.mark.parametrize("key", ["v3", "v4"])
def test_leading_layouts_show_the_stage_on_their_first_tab(variants, key):
    import rerun.blueprint as rrb

    make, _ = variants.VARIANTS[key]
    tabs = make(0).root_container
    first = tabs.contents[0]
    lanes = [v for v in _views(first) if isinstance(v, rrb.StateTimelineView) and _origin(v) == "/stage"]
    assert lanes, f"{key}'s first tab has no arm-stage lane (StateTimelineView on /stage)"


def test_the_shared_recording_draws_the_stage_lane(variants, tmp_path):
    sys.path.insert(0, str(ROUND))
    try:
        import _fixture
    finally:
        sys.path.remove(str(ROUND))
    from robot_msg_viz.ruler import read

    rrd = _fixture.write(str(tmp_path / "v4.rrd"), variants.V4(0))
    paths = {str(p).rstrip("/") for p in read(rrd).data_paths}
    assert "/stage/arm" in paths, f"no /stage/arm in the recording: {sorted(paths)[:12]}"


def test_pick_pipeline_overview_and_grasp_hold_show_the_stage():
    """The Pick Pipeline dashboard (Zach's pick, 2026-12-04) keeps the lane on its Overview and its Grasp Hold tab."""
    import rerun.blueprint as rrb

    from robot_dashboards.dashboards import pick_pipeline

    tabs = pick_pipeline.blueprint(0).root_container
    for index in (0, pick_pipeline.STAGE_NAMES.index("Grasp Hold")):
        page = tabs.contents[index]
        lanes = [v for v in _views(page) if isinstance(v, rrb.StateTimelineView) and _origin(v) == "/stage"]
        assert lanes, f"Pick Pipeline's {pick_pipeline.TABS[index]} tab lost the arm-stage lane"

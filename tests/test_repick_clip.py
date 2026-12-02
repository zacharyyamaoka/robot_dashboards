"""repick_runs.attempt_window: one attempt's recording span and its claw close, from the legs attempts.jsonl records."""

from types import SimpleNamespace

import pytest

from robot_dashboards.repick_runs import attempt_window


def cycle(start=49.07, legs=None):
    legs = legs or [{"name": "park->hover", "t0": 52.55, "t1": 53.94}, {"name": "hover->grasp (slow)", "t0": 56.34, "t1": 59.36},
                    {"name": "grasp stop.hold", "t0": 59.40, "t1": 59.76}, {"name": "grasp->lift (slow)", "t0": 60.40, "t1": 60.99},
                    {"name": "hold empty->park", "t0": 66.76, "t1": 68.18}]
    return SimpleNamespace(number=2, start=start, end=68.21, row={"legs": legs})


def test_the_window_runs_from_5_s_before_the_descent_to_3_s_after_the_lift():
    start, end, close = attempt_window(cycle())
    assert start == pytest.approx(56.34 - 5.0)  # a cycle that waited minutes before its descent stays a short recording
    assert end == pytest.approx(60.99 + 3.0)
    assert close == pytest.approx(59.76)  # without the claw's gap trace: the end of the grasp hold


def test_an_attempt_without_a_descent_has_no_window():
    with pytest.raises(ValueError):
        attempt_window(cycle(legs=[{"name": "park->hover", "t0": 1.0, "t1": 2.0}]))

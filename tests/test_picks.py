"""The Picks view (GET /api/picks.json, dashboard/picks.py): pick events written by data_recorder's own record() into a
temporary ROBOT_RUNS_ROOT (never /archive/datasets/runs), with a hidden ground truth the endpoint must give back.

The truth: a real arm that picks 6 times back to back (4 success, 1 fail not_held at lift, 1 declined refused_plan),
then idles 10 min, then picks twice more; a mujoco twin of it that picks 3 times, all success. Real and sim are never
one number."""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"  # no live viewer for test runs (data_recorder.live)

from data_recorder import runs as recorder  # noqa: E402
from data_recorder.runs import record  # noqa: E402

from robot_dashboards.dashboard import picks  # noqa: E402
from robot_dashboards.dashboard.server import start  # noqa: E402

T0 = 1_795_000_000.0  # an epoch clock (run/1.2): Nov 2026
STAGES = (("approach", 6.0), ("grasp", 2.0), ("lift", 3.0), ("carry", 5.0), ("place", 1.5), ("return", 2.5))  # 20 s


def _pick(run, t: float, case: int, outcome: str, **fields) -> float:
    """One pick at t: its stage spans (cut short where it failed) and its pick span; returns its end."""
    clock = t
    for stage, took in STAGES:
        if outcome == "declined":
            break
        run.event("stage", t=clock, end=clock + took, case=case, stage=stage)
        clock += took
        if fields.get("stage_failed") == stage:
            break
    end = clock if clock > t else t + 0.5
    run.event("pick", t=t, end=end, case=case, object="clear_vial", grasp_type="TD4", outcome=outcome,
              passed=outcome == "success", cycle_s=end - t, plan_wall_s=1.25, **fields)  # fmt: skip
    return end


@pytest.fixture()
def root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    monkeypatch.setenv("ROBOT_RUNS_ROOT", str(root))  # nothing may land in the real archive
    picks._cache.clear()
    real = record("real picks", kind="evidence", deployment="bam_fb_v2", robot="Robot3.FiveBar_CrabClaw",
                  backend="real", root=root)  # fmt: skip
    t = T0
    plan = ["success", "success", "fail", "success", "declined", "success"]
    for case, outcome in enumerate(plan):
        extra = {"failure_code": "not_held", "stage_failed": "lift", "tier": "red"} if outcome == "fail" else {}
        if outcome == "declined":
            extra = {"failure_code": "refused_plan", "decline_reason": "refused_plan"}
        if outcome == "success":
            extra = {"tier": "green"}
        t = _pick(real, t, case, outcome, **extra) + 1.0  # 1 s between picks: one active stretch
    t += 600.0  # idle 10 min: not active time
    for case in (6, 7):
        t = _pick(real, t, case, "success", tier="yellow", warnings="slow_lift") + 1.0
    real.close()
    sim = record("twin picks", kind="sim", robot="Robot3.FiveBar_CrabClaw", backend="mujoco", root=root)
    for case in range(3):
        _pick(sim, T0 + 30.0 * case, case, "success")
    sim.close()
    bare = record("no picks", kind="dev", robot="Robot3.FiveBar_CrabClaw", backend="real", root=root)
    bare.log("/x", {"v": 1.0}, t=T0)
    bare.close()
    return root


def _report(root: Path, **kw) -> dict:
    return picks.report([root], now=T0 + 3 * 3600.0, **kw)


def test_the_top_line_gives_back_the_ground_truth_per_robot_and_backend(root):
    reply = _report(root, since=T0 - 60, until=T0 + 7200)
    groups = {g["group"]: g for g in reply["groups"]}
    assert [g["backend"] for g in reply["groups"]] == ["real", "mujoco"]  # real first, never merged
    real = groups["Robot3.FiveBar_CrabClaw · real"]
    assert (real["picks"], real["success"], real["fail"], real["declined"]) == (8, 6, 1, 1)
    assert real["success_rate"] == pytest.approx(6 / 7, abs=1e-4)  # of the picks tried; declined apart
    # active time: stretch 1 (5 picks x 20 s, the fail 11 s, the decline 0.5 s, 1 s gaps) + stretch 2 (2 x 20 s + 1 s)
    first = 4 * 20.0 + 11.0 + 0.5 + 5 * 1.0
    second = 2 * 20.0 + 1.0
    assert real["active_min"] == pytest.approx((first + second) / 60.0, abs=0.01)
    assert real["per_min"] == pytest.approx(8 / ((first + second) / 60.0), rel=1e-3)
    assert real["median_cycle_s"] == pytest.approx(statistics.median([20.0] * 6 + [11.0]), abs=0.01)
    assert real["tiers"] == {"green": 4, "red": 1, "yellow": 2}
    sim = groups["Robot3.FiveBar_CrabClaw · mujoco"]
    assert (sim["picks"], sim["success"], sim["success_rate"]) == (3, 3, 1.0)


def test_last_hour_and_today_count_from_now(root):
    end = _report(root)["groups"][0]["last_pick"]
    reply = picks.report([root], now=end + 30.0)
    real = reply["groups"][0]
    assert real["last_hour"] == 8  # every real pick ended within the hour before `now`


def test_failures_are_code_by_stage_with_their_share(root):
    reply = _report(root, since=T0 - 60, until=T0 + 7200, backend="real")
    assert reply["failures"] == [
        {"outcome": "declined", "failure_code": "refused_plan", "stage_failed": None, "count": 1, "share": 0.5},
        {"outcome": "fail", "failure_code": "not_held", "stage_failed": "lift", "count": 1, "share": 0.5},
    ]


def test_each_row_carries_its_stage_durations_and_the_viewer_window(root):
    reply = _report(root, since=T0 - 60, until=T0 + 7200, backend="real")
    rows = sorted(reply["rows"], key=lambda r: r["start"])
    assert len(rows) == 8 and all(r["backend"] == "real" for r in rows)
    ok, failed, declined = rows[0], rows[2], rows[4]
    assert [ok[f"{s}_s"] for s, _ in STAGES] == pytest.approx([took for _, took in STAGES])
    assert failed["lift_s"] == pytest.approx(3.0) and failed["carry_s"] is None  # never reached: null, not 0
    assert (failed["failure_code"], failed["stage_failed"], failed["tier"]) == ("not_held", "lift", "red")
    assert declined["approach_s"] is None and declined["outcome"] == "declined"
    assert ok["cycle_s"] == pytest.approx(20.0)
    # the robot viewer's timeline starts at the run's first chunk; the first pick is at its t0
    manifest = json.loads((Path(rows[0]["run_id"] and next(root.glob(f"*/{rows[0]['run_id']}"))) / "run.json").read_text())
    zero = picks._view_zero(manifest)
    assert ok["view_start"] == pytest.approx(T0 - zero, abs=1e-3)
    assert ok["view_end"] - ok["view_start"] == pytest.approx(20.0, abs=1e-3)


def test_the_default_window_is_the_24_h_up_to_the_last_real_pick(root):
    reply = picks.report([root], now=T0 + 5 * DAY)
    last = reply["groups"][0]["last_pick"]
    assert reply["window"]["default"] and reply["window"]["until"] == pytest.approx(last + 1.0)
    assert reply["window"]["until"] - reply["window"]["since"] == pytest.approx(picks.DAY_S)
    assert reply["filter"] == {"backend": "real", "robot": "Robot3.FiveBar_CrabClaw"}
    assert len(reply["rows"]) == 8


def test_a_refresh_rereads_only_the_run_that_grew_and_never_an_mcap(root, monkeypatch):
    first = _report(root)["read"]
    assert first == {"runs": 2, "read": 2, "cached": 0}  # the run without events.jsonl is not a pick run

    def no_mcap(*args, **kwargs):
        raise AssertionError("picks read an MCAP")

    monkeypatch.setattr(recorder, "read_messages", no_mcap)
    monkeypatch.setattr(recorder, "_open_chunk", no_mcap)
    assert _report(root)["read"] == {"runs": 2, "read": 0, "cached": 2}
    sidecar = next(root.glob("*/*twin-picks*/events.jsonl"))
    line = {"name": "pick", "start": T0 + 500, "end": T0 + 520, "fields": {"case": 9, "outcome": "fail"}, "chunk": None}
    with sidecar.open("a") as handle:
        handle.write(json.dumps(line) + "\n")
    again = _report(root, since=T0 - 60, until=T0 + 7200, backend="mujoco")
    assert again["read"] == {"runs": 2, "read": 1, "cached": 1}
    assert again["selected"]["picks"] == 4 and again["selected"]["fail"] == 1


def test_the_endpoint_serves_it_timed_and_the_bases_point_at_it(root, tmp_path):
    served = start([root], port=0, cache=tmp_path / "cache", lichtblick_home=False)
    try:
        url = served.url.rstrip("/")
        with urllib.request.urlopen(f"{url}/api/picks.json?since={T0 - 60}&until={T0 + 7200}&backend=mujoco", timeout=30) as r:
            reply = json.loads(r.read())
        assert reply["schema"] == picks.SCHEMA and isinstance(reply["build_s"], float)
        assert [r["backend"] for r in reply["rows"]] == ["mujoco"] * 3
        assert reply["titleProperty"] and reply["id"] == "robot-picks"  # data-ui's runtime shape
        with urllib.request.urlopen(f"{url}/api/picks.base?view=chart&backend=mujoco&since=1", timeout=30) as r:
            chart = r.read().decode()
        assert "data: picks.json?backend=mujoco&since=1" in chart and "type: chart" in chart and "By tier" in chart
        with urllib.request.urlopen(f"{url}/api/picks.base?view=table", timeout=30) as r:
            assert "type: table" in r.read().decode()
        with urllib.request.urlopen(f"{url}/api/views.json", timeout=30) as r:
            keys = [v["key"] for v in json.loads(r.read())["views"]]
        assert keys.index("runs") < keys.index("picks") < keys.index("robot_viewer")
    finally:
        served.stop()


def test_active_time_bridges_short_gaps_only():
    assert picks.active_seconds([(0, 10), (11, 20), (200, 210)]) == pytest.approx(30.0)
    assert picks.active_seconds([]) == 0.0


DAY = picks.DAY_S
_ = time  # noqa: F841

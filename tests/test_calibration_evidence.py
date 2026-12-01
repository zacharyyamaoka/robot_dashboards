"""bam-calibration-evidence/1: the reader, the cross-checks and the purely functional viewers (a layer per submitted
source, nothing drawn for a missing one)."""

from __future__ import annotations

import math

import pytest

from robot_dashboards import calibration_card
from robot_dashboards import calibration_evidence as ce
from robot_dashboards.dashboards import belt_calibration as bc

MM, DEG = 1e-3, math.pi / 180


def _record(**over):
    cad = {"ref_xyz_m": [0.35, 0.04, 0.082], "travel_yaw_rad": math.pi / 2, "half_width_m": 0.225,
           "rail_top_above_belt_m": 0.025, "rail_top_width_m": 0.03, "belt_length_m": 0.9}
    sources = [
        {"id": "depth", "label": "Depth camera", "through": ["hand_eye"],
         "estimates": {"height_m": {"value": 5.4 * MM, "sigma": 2 * MM}, "yaw_rad": {"value": 0.7 * DEG, "sigma": 0.8 * DEG}}},
        {"id": "charuco", "label": "ChArUco board", "through": ["hand_eye", "board_print"],
         "estimates": {"height_m": {"value": 5.5 * MM, "sigma": 1 * MM}}},
        {"id": "touch", "label": "Touch-off", "through": ["arm_kinematics"],
         "estimates": {"height_m": {"value": 2.2 * MM, "sigma": 0.5 * MM}, "yaw_rad": {"value": 0.64 * DEG, "sigma": 0.05 * DEG}}},
    ]
    d = {"schema": ce.SCHEMA, "cell": "test", "stamp_utc": "", "frame": "world", "sim": True, "cad": cad,
         "truth": {"quantities": {"height_m": 1.6 * MM}}, "sources": sources}
    d.update(over)
    return ce.from_dict(d)


def test_refuses_another_schema():
    with pytest.raises(ValueError):
        ce.from_dict({"schema": "something-else/1"})


def test_fused_is_the_inverse_variance_mean():
    f = _record().fused()["height_m"]
    w = [1 / 2 ** 2, 1 / 1 ** 2, 1 / 0.5 ** 2]
    expect = (5.4 * w[0] + 5.5 * w[1] + 2.2 * w[2]) / sum(w) * MM
    assert f.value == pytest.approx(expect)
    assert f.sigma == pytest.approx(MM / math.sqrt(sum(w)))


def test_the_two_cameras_split_from_touch_and_the_hand_eye_is_named():
    ev = _record()
    rows = {c.source: c for c in ev.against_best("height_m")}
    assert rows["touch"].verdict == "reference"
    assert rows["charuco"].verdict == "check"             # (5.5 - 2.2) / hypot(1, 0.5) = 2.95 sigma
    assert rows["depth"].verdict == "agrees"              # 3.2 / hypot(2, 0.5) = 1.55 sigma: wide, but leaning the same way
    d = next(x for x in ev.disagreements() if x["quantity"] == "height_m")
    assert set(d["camp"]) == {"charuco", "depth"}
    assert d["camp_shares"] == ["hand_eye"]               # board_print is ChArUco's alone
    assert "hand-eye" in ev.headline() and "arm's kinematics" in ev.headline()


def test_all_agree_says_so():
    ev = _record()
    clean = ce.without(ev, "charuco")
    clean = ce.Evidence(clean.cell, clean.stamp_utc, clean.frame, clean.sim, clean.cad,
                        tuple(s for s in clean.sources), clean.truth)
    assert clean.headline().startswith("All 2 sources agree")


def test_recommend_takes_the_most_precise_and_says_who_backs_it():
    picks = {p.quantity: p for p in _record().recommend()}
    assert picks["height_m"].source == "touch" and "sigma off" in picks["height_m"].why
    assert picks["yaw_rad"].source == "touch" and "agree" in picks["yaw_rad"].why


def test_messages_round_trip_the_numbers():
    ev = _record()
    back = ce.from_messages(ev.to_messages()["numbers"])
    assert [s.id for s in back.sources] == [s.id for s in ev.sources]
    assert back.source("touch").through == ("arm_kinematics",)
    assert back.fused()["height_m"].value == pytest.approx(ev.fused()["height_m"].value)
    assert back.truth_value("height_m") == pytest.approx(1.6 * MM)


def test_the_sample_record_loads_and_every_layer_has_its_input():
    ev = ce.load(bc.ASSET)
    msgs = ev.to_messages()
    for key in ("numbers", "background", "board", "depth", "camera", "camera_pose", "seen", "touches", "board_corners"):
        assert key in msgs, key
    assert {s.id for s in ev.sources} == {"depth", "charuco", "touch"}


@pytest.mark.parametrize("variant", ["v1", "v2", "v3", "v5"])
def test_every_variant_writes_with_a_source_missing(variant, tmp_path):
    """Purely functional: leaving a source out draws the rest (no exception, no empty recording)."""
    inputs = ce.without(ce.load(bc.ASSET), "touch").to_messages()
    path = bc.save_variant(tmp_path / f"{variant}.rrd", variant, inputs)
    assert path.stat().st_size > 10_000


def test_the_card_renders_and_names_the_split(tmp_path):
    html = calibration_card.render(ce.load(bc.ASSET))
    assert "hand-eye" in html and "<svg" in html and "Touch-off" in html
    no_touch = calibration_card.render(ce.without(ce.load(bc.ASSET), "touch"))
    assert "joint space" not in no_touch            # the joint-residual layer appears only when touches were submitted


def test_touch_off_reads_the_driver_lanes_runs_as_recorded():
    """The touch-off dashboard reads data_recorder run/1 folders (the driver lane's /touch/... paths and touch_trip
    events) directly: every trigger lands on a tick, the arm is drawn from the skeleton, touches are back to back."""
    from robot_dashboards.dashboards import touch_off_homing as toh

    folders, skeleton = toh.load_runs(toh.ASSET)
    ticks = toh.ticks_from_runs(folders, skeleton)
    vals = [dict(zip(i["signals"].names, i["signals"].values)) for _, i in ticks]
    trips = sum(1 for v in vals if v.get("tripped"))
    events = sum(1 for f in folders for line in (f / "events.jsonl").read_text().splitlines() if '"touch_trip"' in line)
    assert trips == events > 0
    assert [t for t, _ in ticks] == sorted(t for t, _ in ticks)
    armed = [i["arm"] for _, i in ticks if "arm" in i]
    assert len(armed[0].points) == len(skeleton["runs"][folders[0].name]["bodies"]) + 1   # bodies + the tool point
    assert {int(v["touch"]) for v in vals} == set(range(len(folders)))

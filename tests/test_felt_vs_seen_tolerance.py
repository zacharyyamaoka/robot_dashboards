"""felt_vs_seen_plane's tolerance page: the dental deviation scale, robot_skills' compare_felt_seen result as inputs, the
cross-section path through every touch, and both outputs (an .rrd with the layout, the two report PNGs).

The comparison dict is written out here by hand in compare_felt_seen's frozen shape (robot_skills
skills/calibrate/felt_vs_seen.py), so this package never imports robot_skills.
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_dashboards.dashboards import felt_vs_seen_plane as fvs


def comparison(gaps_mm=(-2.08, -7.76, -1.42), map_mm=-0.4) -> dict:
    """Three touches on a belt tilted 1.3 deg, the seen surface map_mm below the felt plane everywhere on a 5 mm grid."""
    slope = np.tan(np.radians(1.3))
    touches = [("t35", -0.2424, -0.0125), ("t40", -0.4240, -0.0460), ("t43", -0.2432, -0.0467)]
    z = lambda x: -0.68 + slope * (x + 0.3)  # noqa: E731
    n = np.array([-slope, 0.0, 1.0]) / np.hypot(slope, 1.0)
    points = []
    for (name, x, y), g in zip(touches, gaps_mm):
        felt = np.array([x, y, z(x)])
        points.append({"name": name, "xyz_base_m": felt.tolist(), "seen_xyz_base_m": (felt - 1e-3 * g * n).tolist(),
                       "felt_minus_seen_mm": g, "within": abs(g) <= 1.0, "n_seen": 800})
    gx, gy = np.meshgrid(np.arange(-0.4775, -0.16, 0.005), np.arange(-0.0875, 0.09, 0.005))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    return {"points": points,
            "felt_plane": {"point": [-0.3, -0.03, -0.68], "normal": n.tolist(), "n": 3, "rms_mm": 0.0},
            "map": {"xy_m": xy.tolist(), "deviation_mm": [map_mm] * len(xy)},
            "summary": {"n_points": 3, "within": sum(abs(g) <= 1.0 for g in gaps_mm), "median_mm": float(np.median(gaps_mm)),
                        "worst_mm": max(gaps_mm, key=abs), "tolerance_mm": 1.0, "map_within_frac": 1.0}}


def test_dental_scale_is_green_inside_the_band_warm_above_cool_below():
    colours = fvs.dental(np.array([0.0, 0.99, -0.99, 1.2, 2.9, 7.0, -1.2, -2.9, -7.0, np.nan]), 1.0)
    green = colours[0]
    assert (colours[1] == green).all() and (colours[2] == green).all()
    assert green[1] > green[0] and green[1] > green[2]  # green
    for warm in colours[3:6]:
        assert warm[0] > warm[2]  # red over blue: the arm felt it ABOVE
    for cool in colours[6:9]:
        assert cool[2] > cool[0]  # blue over red: BELOW
    assert len({tuple(c) for c in colours[3:6]}) == 3 and len({tuple(c) for c in colours[6:9]}) == 3  # stepped
    assert (colours[9] == 150).all()  # no data is grey
    assert fvs.dental_edges(1.0).tolist() == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_inputs_from_comparison_put_the_map_on_the_seen_surface():
    result = comparison()
    inputs = fvs.inputs_from_comparison(result, stamp=1.0)
    assert {"felt", "seen_at_felt", "felt_plane", "residual", "summary"} <= set(inputs)
    assert list(inputs["felt"].channels["name"]) == ["t35", "t40", "t43"]
    assert np.asarray(inputs["felt"].channels["residual_m"]) == pytest.approx([-2.08e-3, -7.76e-3, -1.42e-3])
    assert fvs._tolerance(inputs["summary"]) == pytest.approx(1e-3)
    # felt plane minus seen = -0.4 mm: the cells sit 0.4 mm ABOVE the felt plane (float32 points: 1e-5 m)
    p, n = np.array(result["felt_plane"]["point"]), np.array(result["felt_plane"]["normal"])
    above = (np.asarray(inputs["residual"].points, float) - p) @ n
    assert above == pytest.approx(np.full(len(above), 0.4e-3 * n[2]), abs=1e-5)


def test_section_path_passes_through_every_touch_in_order():
    xy = np.array([[-0.2424, -0.0125], [-0.4240, -0.0460], [-0.2432, -0.0467]])
    samples, s, at_touch = fvs.section_path(xy, step=0.001)
    for point, distance in zip(xy, at_touch):
        nearest = samples[np.argmin(np.abs(s - distance))]
        assert np.linalg.norm(nearest - point) < 0.001
    assert s[0] == 0.0 and np.all(np.diff(s) > 0)
    profile = fvs.section_profile(fvs.inputs_from_comparison(comparison(map_mm=-0.4))["residual"], samples)
    assert np.nanmedian(profile) == pytest.approx(0.4e-3)  # the seen belt 0.4 mm above the felt plane along the path


def test_the_page_saves_and_the_report_figures_render(tmp_path):
    inputs = fvs.inputs_from_comparison(comparison(), stamp=1.0)
    rrd = fvs.save(tmp_path / "page.rrd", inputs)
    assert rrd.stat().st_size > 10_000
    pytest.importorskip("matplotlib")
    written = fvs.figures(inputs, str(tmp_path / "points.png"), str(tmp_path / "map.png"), title="test")
    assert [p.split("/")[-1] for p in written] == ["points.png", "map.png"]
    table = fvs._point_table(inputs["felt"], inputs["seen_at_felt"], inputs["summary"], 1.0)
    assert table.startswith("**0 of 3 touches are within ±1.0 mm") and "| 2 | t40 | -7.76 mm | **no** | 800 |" in table


def test_without_a_tolerance_the_page_is_the_old_inferno_page(tmp_path):
    """The sample is a tolerance page; drop tolerance_m from its summary and the inferno page draws, as before."""
    import robot_dashboards as dash
    from robot_msgs.std import Metrics

    inputs = dict(fvs.sample()[0][1])
    assert fvs._tolerance(inputs["summary"]) == pytest.approx(1e-3)
    values = dict(zip(inputs["summary"].names, inputs["summary"].values))
    values.pop("tolerance_m")
    inputs["summary"] = Metrics.from_mapping(values, header=inputs["summary"].header, path="sample.bed")
    assert fvs._tolerance(inputs["summary"]) is None
    assert dash.save(tmp_path / "inferno.rrd", "felt_vs_seen_plane", [(None, inputs)]).stat().st_size > 10_000
    assert "Colour: inferno" in fvs._numbers(inputs["summary"], 0.0, 1.0)

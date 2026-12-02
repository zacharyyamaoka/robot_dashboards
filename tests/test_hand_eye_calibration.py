"""hand_eye_calibration's own pieces: the error map's cells and voxel bars, its colours, the committed toy arm, and a
stop the camera did not see. (The four contract checks run in test_contract.py.)"""

from __future__ import annotations

import numpy as np
import rerun as rr
from robot_msg_viz.ruler import read

import robot_dashboards as dash
from robot_dashboards.dashboards import hand_eye_calibration as he


def test_a_cell_shows_its_worst_seen_stop_and_a_cell_with_none_seen_says_so():
    points = np.array([[0.30, 0.0, 0.2], [0.30, 0.0, 0.3], [0.40, 0.0, 0.2], [0.50, 0.0, 0.2]])
    errors = np.array([0.2, 0.7, np.nan, 0.4])
    cells = he.xy_cells(points, errors, cell=0.1)
    assert [c["worst"] for c in cells][:1] == [0.7]  # two stops over one xy cell: the worse one
    assert np.isnan(cells[1]["worst"]) and cells[1]["seen"] == 0
    assert cells[2]["worst"] == 0.4


def test_a_bar_has_one_voxel_per_tenth_of_a_millimetre_and_ends_on_its_error():
    cells = [{"centre": np.array([0.3, 0.0]), "side": 0.1, "worst": 0.35, "seen": 1, "members": [0]},
             {"centre": np.array([0.4, 0.0]), "side": 0.1, "worst": float("nan"), "seen": 0, "members": [1]}]
    centres, halves, colours = he.bar_voxels(cells, floor_z=0.1)
    assert len(centres) == 4 + 1  # 0.1, 0.2, 0.3 and a half voxel; then one flat tile for the cell never seen
    top = centres[3, 2] + halves[3, 2]
    assert abs((top - 0.1) - he.VOXEL_M * 0.35 / he.VOXEL_MM) < 1.5e-3
    assert tuple(colours[-1]) == he.NOT_SEEN


def test_one_colour_scale_saturates_above_a_millimetre_and_greys_out_unseen():
    low, one, two, unseen = he.error_colours([0.0, 1.0, 2.0, np.nan])
    assert tuple(one) == tuple(two)
    assert int(low.astype(int).sum()) < int(one.astype(int).sum())
    assert tuple(unseen) == he.NOT_SEEN


def test_the_committed_toy_arm_is_the_generators_output():
    for name, mesh in he.toy_arm_meshes().items():
        assert (he.TOY_ARM / f"{name}.glb").read_bytes() == he.glb_bytes(*mesh), name


class Capture:
    """A recording that keeps what was logged: (path, archetypes) in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def log(self, path, *archetypes, static=False, **options):
        self.calls.append((str(path), archetypes))


def test_a_stop_the_camera_did_not_see_clears_the_last_stops_marks_and_shows_where_the_fit_expects_it():
    ticks = he.sample()
    unseen = next(i for i, (_, inputs) in enumerate(ticks) if "detected" in inputs and not len(inputs["detected"]))
    rec = Capture()
    for _, inputs in [ticks[0], ticks[unseen - 1]]:
        he.log(rec, **inputs)
    start = len(rec.calls)
    he.log(rec, **ticks[unseen][1])
    logged = {path: archetypes for path, archetypes in rec.calls[start:]}
    for role in ("detected", "left_out"):  # the previous stop's green and orange marks must not linger
        assert any(isinstance(a, rr.Clear) for a in logged[f"world/camera/image/marker/{role}"]), role
    assert "world/camera/image/marker/reprojected/outline" in logged
    assert "image/closeup/marks/expected/outline" in logged  # where the fit expects it, up close
    lines = [t for a in logged[f"{he.KEY}/log"] if isinstance(a, rr.TextLog) for t in a.text.as_arrow_array().to_pylist()]
    assert lines and "NOT seen" in lines[0]


def test_the_gallery_recording_stays_small(tmp_path):
    path = dash.save(tmp_path / "he.rrd", he.KEY)
    assert path.stat().st_size < 2_000_000
    assert "/world/stops/bars" in read(path).data_paths

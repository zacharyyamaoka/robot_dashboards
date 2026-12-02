"""Belt Fit (2026-12-01): every source is raw points + a fitted belt; the fit recovers a HIDDEN belt it was not told;
the record's additive fields (rail side touches, the conveyor URDFs, sigma parts, a record's own fit) reach the
dashboards; the touch-off dashboard draws the arm's CAD, a sideways approach and the conveyor."""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import struct

import numpy as np
import pytest
import rerun as rr
from robot_msgs.geometry import Transform, TransformStamped, Vector3
from robot_msgs.sensor import PointCloud
from robot_msgs.std import Header, Metrics

from robot_dashboards import belt_model as bm
from robot_dashboards import calibration_evidence as ce
from robot_dashboards.dashboards import belt_fit as bf
from robot_dashboards.dashboards import touch_off_homing as toh

CAD = {"ref_xyz_m": [0.35, 0.04, 0.082], "travel_yaw_rad": math.pi / 2, "half_width_m": 0.225,
       "rail_top_above_belt_m": 0.025, "rail_top_width_m": 0.03, "belt_length_m": 0.9}
FRAME = bm.Frame.from_cad(CAD)


def hidden_height(t, a, crown=0.0):
    return 0.0031 + 0.004 * t - 0.006 * a + crown * (1 - (a / 0.225) ** 2)


def test_a_few_touches_recover_the_hidden_plane_rail_face_and_direction():
    rng = np.random.default_rng(3)
    t, a = rng.uniform(-0.1, 0.1, 9), rng.uniform(-0.18, -0.10, 9)
    belt = FRAME.xyz(t, a, hidden_height(t, a))
    yaw, face = math.radians(0.8), -0.2231
    ts = np.array([-0.25, -0.1, 0.05, 0.2])
    side = FRAME.xyz(ts, face - math.tan(yaw) * ts, 0.012)             # the inner face, touched sideways
    top = FRAME.xyz(ts, np.full(4, face - 0.015), 0.0262)
    part = np.r_[np.zeros(9), np.full(4, 4.0), np.full(4, 1.0)]
    fit = bm.fit_points("touch", FRAME, np.vstack([belt, side, top]), part)
    assert fit.kind == "plane" and fit.by == bm.VIEWER_FIT and fit.n_points == 9
    assert fit.plane == pytest.approx((0.0031, 0.004, -0.006), abs=1e-9)
    assert math.degrees(fit.yaw) == pytest.approx(0.8, abs=1e-6)
    assert fit.rails["left"]["face_a"] == pytest.approx(face, abs=1e-9)
    assert fit.rails["left"]["top_h"] == pytest.approx(0.0262, abs=1e-9)
    assert "right" not in fit.rails                                       # a rail nobody touched is not invented
    # where it has points, and where it does not
    assert fit.supported(0.0, -0.14) and not fit.supported(0.0, 0.1)


def test_a_dense_cloud_gets_a_mesh_that_sees_a_crown_a_plane_cannot():
    rng = np.random.default_rng(4)
    t, a = rng.uniform(-0.44, 0.44, 20000), rng.uniform(-0.2, 0.2, 20000)
    pts = FRAME.xyz(t, a, hidden_height(t, a, crown=0.002) + rng.normal(0, 0.0005, 20000))
    fit = bm.fit_points("depth", FRAME, pts)
    assert fit.kind == "mesh" and fit.measured.all()
    centre, edge = fit.height(0.0, 0.0), fit.height(0.0, 0.2)
    plane_gap = (fit.plane[0]) - (fit.plane[0] + fit.plane[2] * 0.2)       # what the plane alone says between them
    true_gap = hidden_height(0.0, 0.0, 0.002) - hidden_height(0.0, 0.2, 0.002)
    assert float(centre - edge) == pytest.approx(true_gap, abs=0.0004)
    assert abs(plane_gap - true_gap) > 0.001                               # the mutation: a plane misses the crown


def test_a_fit_round_trips_through_the_conveyor_urdf():
    fit = bm.fit_from_quantities("x", FRAME, {"height_m": 0.004, "rail_left_m": 0.002}, "numbers")
    scene = bm.scene_from_urdf(bm.fit_urdf(FRAME, fit))
    boxes = {b[0]: b for b in bm.scene_boxes(scene)}
    assert set(boxes) == {"belt", "rail_left"}                             # the right rail was not measured: left out
    name, centre, quat, size = boxes["belt"]
    assert centre[2] + size[2] / 2 == pytest.approx(CAD["ref_xyz_m"][2] + 0.004, abs=1e-6)
    assert size[1] == pytest.approx(0.45 - 0.002, abs=1e-6)                # between the moved left face and the drawn right


def write_glb(path, verts, faces, colours):
    """A minimal binary glTF (POSITION, COLOR_0 as bytes, uint32 indices): what a calibration tool writes per arm link."""
    chunks = [np.asarray(verts, "<f4").tobytes(), np.asarray(colours, "u1").tobytes(), np.asarray(faces, "<u4").tobytes()]
    views, blob = [], b""
    for c in chunks:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(c)})
        blob += c + b"\x00" * (-len(c) % 4)
    doc = {"asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(verts), "type": "VEC4"},
                         {"bufferView": 2, "componentType": 5125, "count": int(np.asarray(faces).size), "type": "SCALAR"}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js
                     + struct.pack("<I4s", len(blob), b"BIN\x00") + blob)


@pytest.fixture(scope="module")
def cell(tmp_path_factory):
    """The sample record with a CAD mesh per arm link beside it. The shipped sample carries the link poses only (the
    arm's CAD is not public), so the meshes here are stand-ins: one small tetrahedron per link."""
    root = tmp_path_factory.mktemp("cell") / "record"
    shutil.copytree(bf.ASSET.parent, root)
    poses = json.loads((root / "arm_poses.json").read_text())
    verts = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    for name in poses["links"]:
        mesh = root / poses["meshes"][name]
        mesh.parent.mkdir(exist_ok=True)
        write_glb(mesh, verts, faces, np.tile([160, 160, 160, 255], (4, 1)))
    return root


@pytest.fixture(scope="module")
def sample(cell):
    ev = ce.load(cell / "evidence.json")
    return ev, ev.to_fit_messages()


def test_a_link_mesh_reads_back(cell):
    verts, tris, cols = bm.read_glb(cell / "arm_links" / "base_link.glb")
    assert verts.shape == (4, 3) and tris.shape == (4, 3) and cols.shape == (4, 4)
    assert verts[1] == pytest.approx([0.03, 0, 0]) and tuple(cols[0]) == (160, 160, 160, 255)
    n = bm.vertex_normals(verts, tris)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0) and n[0] @ np.ones(3) < 0      # outward at the origin corner


def test_the_shipped_sample_has_no_arm_meshes_and_still_draws():
    """This repo is public and the arm's CAD is not: the sample ships link poses, no meshes; the dashboards fall back."""
    assert not list(bf.ASSET.parent.glob("arm_links/*.glb"))
    m = ce.load(bf.ASSET).to_fit_messages()
    assert "arm_links" not in m and "arm_pose" not in m and "touches" in m
    ticks = toh.sample()
    assert all("arm_links" not in i and "arm_poses" not in i for _, i in ticks)
    assert any("arm" in i for _, i in ticks)                                         # the line through the body origins


def test_the_sample_record_carries_rail_side_touches_urdfs_and_honest_sigmas(sample):
    ev, m = sample
    surf = np.asarray(m["touches"].channels["surface"])
    side = surf == bm.SURFACE_CODE["rail_left_side"]
    assert side.sum() >= 3 and (surf == bm.SURFACE_CODE["rail_left_top"]).sum() >= 3 and (surf == 0).sum() >= 3
    # a side touch approaches across the belt, not down
    assert np.allclose(np.asarray(m["touches"].channels["approach.z"])[side], 0.0)
    assert np.all(np.asarray(m["touches"].channels["approach.x"])[side] < -0.99)
    assert {b[0] for b in bm.scene_boxes(m["belt_truth"])} == {"belt", "rail_left", "rail_right"}
    assert {b[0] for b in bm.scene_boxes(m["belt_cad"])} == {"belt", "rail_left", "rail_right"}
    # touch's sigma includes the arm's kinematic error, and says what it is made of
    e = ev.source("touch").estimates["height_m"]
    parts = dict(e.parts)
    assert parts["arm_kinematics"] > 10 * parts["detector"] and e.sigma == pytest.approx(math.hypot(*parts.values()))
    assert ce.from_messages(m["numbers"]).source("touch").estimates["height_m"].parts == e.parts
    # ChArUco's tilt sigma is what a single view reads, not the first record's 0.15 deg
    assert math.degrees(ev.source("charuco").estimates["tilt_across_rad"].sigma) >= 0.3
    assert len(np.unique(m["board_frames"].channels["frame"])) == 5
    assert len(m["arm_links"]) == len(m["arm_pose"]) >= 8
    # `to_messages` stays belt_calibration's keyword set
    assert set(ev.to_messages()) < set(m) and "belt_cad" not in ev.to_messages()


def test_each_source_is_points_and_a_fit_and_the_touch_fit_finds_the_hidden_rail(sample):
    ev, m = sample
    frame = bm.Frame.from_cad(ev.cad)
    vals = dict(zip(m["numbers"].names, m["numbers"].values))
    fits, points, truth = bf.build_fits(ce.from_messages(m["numbers"]), frame, vals, m["seen"], m["board_frames"],
                                        m["board_outlines"], m["touches"], None, m["truth_surface"])
    assert set(fits) == set(points) == {"depth", "charuco", "touch"}
    assert fits["depth"].kind == "mesh" and fits["charuco"].kind == fits["touch"].kind == "plane"
    assert all(f.by == bm.VIEWER_FIT for f in fits.values())               # this record carries no fit of its own
    q = ev.truth["quantities"]
    assert fits["touch"].rails["left"]["face_a"] + frame.half_width == pytest.approx(q["rail_left_m"], abs=0.0003)
    assert fits["touch"].yaw == pytest.approx(q["yaw_rad"], abs=math.radians(0.1))
    assert fits["charuco"].yaw is not None and not fits["charuco"].rails    # a board sees no rail
    # the board's fit covers the rectangle it swept, not the belt
    t0, t1, a0, a1 = fits["charuco"].extent
    assert t1 - t0 > 0.5 and a1 - a0 < 0.25
    # the true belt is not a plane, and the truth's surface says so
    assert truth.kind == "mesh" and np.ptp(truth.h - (truth.plane[0] + truth.plane[1] * bm.GRID_T[:, None]
                                                       + truth.plane[2] * bm.GRID_A[None, :])) > 0.0005


def test_a_records_own_fit_replaces_the_viewers(sample):
    """A record that carries a fit (the shape bed_level_calibration_agent's shared fitter writes, bam-conveyor-fit/1:
    a surface grid over the whole belt, the six quantities it observed, each rail's top): its surface, direction and
    rails are drawn; where the source HAS points still comes from the points."""
    ev, m = sample
    frame = bm.Frame.from_cad(ev.cad)
    doc = json.loads(bf.ASSET.read_text())
    tg, ag = np.meshgrid(np.linspace(-0.45, 0.45, 21), np.linspace(-0.22, 0.22, 11), indexing="ij")
    grid = frame.xyz(tg, ag, 0.0042 + 0.001 * (1 - (ag / 0.225) ** 2))                # a crowned model, belt-wide
    next(s for s in doc["sources"] if s["id"] == "touch")["fit"] = {
        "schema": "bam-conveyor-fit/1", "surface": {"xyz_m": grid.tolist()},
        "free": ["height_m", "roll_rad", "pitch_rad", "yaw_rad", "left_face_v_m", "left_top_w_m"],
        "evidence_quantities": {"height_m": 0.0052, "yaw_rad": 0.0123, "rail_left_m": 0.0017, "rail_right_m": 0.0},
        "derived": {"left_top_above_belt_m": 0.0244, "right_top_above_belt_m": 0.025}}
    carried = ce.from_dict(doc, root=bf.ASSET.parent).to_fit_messages()
    assert len(carried["fits"]) == 1
    vals = dict(zip(carried["numbers"].names, (float(v) for v in carried["numbers"].values)))
    assert "fit.touch.rail_right_m" not in vals                                       # not free: the fit did not observe it
    fits, _, _ = bf.build_fits(ce.from_messages(carried["numbers"]), frame, vals, carried["seen"], carried["board_frames"],
                               carried["board_outlines"], carried["touches"], carried["fits"], None)
    touch, depth = fits["touch"], fits["depth"]
    assert touch.by == bf.RECORD_FIT and depth.by == bm.VIEWER_FIT                    # each source says who fitted it
    assert touch.kind == "mesh" and float(touch.height(0.0, 0.0)) == pytest.approx(0.0052, abs=2e-5)
    assert touch.yaw == pytest.approx(0.0123) and set(touch.rails) == {"left"}
    assert touch.rails["left"]["face_a"] == pytest.approx(-0.225 + 0.0017)
    assert touch.rails["left"]["top_h"] == pytest.approx(0.0244 + float(touch.height(0.0, touch.rails["left"]["face_a"])))
    # the fitted model spans the belt; the touches do not
    assert touch.n_points == 7 and touch.measured.sum() < 10 and not touch.supported(0.0, 0.1)


def test_the_layout_is_a_compare_tab_and_a_tab_per_source():
    tabs = bf.blueprint().root_container
    assert type(tabs).__name__ == "Tabs"
    assert [c.name for c in tabs.contents] == ["Compare", "Depth camera", "ChArUco board", "Touch-off"]


def test_a_missing_source_leaves_its_layers_out(tmp_path):
    inputs = ce.without(ce.load(bf.ASSET), "touch", "charuco").to_fit_messages()
    path = bf.save(tmp_path / "depth_only.rrd", inputs)
    from robot_msg_viz.ruler import read

    paths = read(path).data_paths
    assert any(p.startswith("/world/depth/") for p in paths)
    assert not any(p.startswith("/world/touch/") or p.startswith("/slice/cross/all/touch") for p in paths)


def test_touch_off_draws_the_cad_arm_the_conveyor_and_rail_proposals(cell):
    c = toh.load_cell(cell / "evidence.json")
    ticks = toh.ticks_from_runs(*toh.load_runs(cell / "touch_runs", c.get("run_order")), cell=c)
    first = ticks[0][1]
    assert len(first["arm_links"]) >= 8 and {b[0] for b in bm.scene_boxes(first["conveyor"])} >= {"belt", "rail_left"}
    assert all(len(i["arm_poses"]) == len(first["arm_links"]) for _, i in ticks if "arm_poses" in i)
    plan = first["plan"]
    proposed = np.asarray(plan.channels["run"]) == 0
    assert proposed.sum() >= 6 and (~proposed).sum() >= 3
    sideways = np.asarray(plan.channels["approach.x"]) < -0.99
    assert sideways.sum() >= 3 and np.all(np.asarray(plan.channels["surface"])[sideways] == bm.SURFACE_CODE["rail_left_side"])


def test_touch_off_draws_a_sideways_touch(tmp_path):
    """A touch on a rail's side face: the tool path follows the approach, the force points back out of the face."""
    head = Header(stamp=0.0, frame_id="world")
    rec = rr.RecordingStream("sideways")
    rec.save(str(tmp_path / "sideways.rrd"))
    plan = PointCloud(points=np.array([[0.15, 0.0, 0.094]]), header=head, channels={
        "approach.x": np.array([-1.0]), "approach.y": np.array([0.0]), "approach.z": np.array([0.0]),
        "surface": np.array([4.0]), "run": np.array([1.0])})
    for k in range(3):
        rec.set_time("t", duration=0.1 * k)
        vals = {"touch": 0.0, "touches": 1.0, "approach_x": -1.0, "approach_y": 0.0, "approach_z": 0.0, "surface": 4.0,
                "force_normal_n": 1.5, "travel_mm": 5.0 * k, "tripped": float(k == 2), "delta.j": 0.1, "threshold.j": 0.35}
        toh.log(rec, signals=Metrics.from_mapping(vals, header=head, path="touch_off/test"), plan=plan,
                arm=PointCloud(points=np.array([[0.15 - 0.005 * k, 0.0, 0.094]]), header=head))
    card = toh._card(vals, {"done": {}}, 0)
    assert "left rail, side face" in card and "sideways along −x" in card
    rec.flush()
    rec.disconnect()
    assert (tmp_path / "sideways.rrd").stat().st_size > 1000


# ── framing a record that is not the sample (the first real record, 2026-12-02) ────────────────────────────────────


def _at(xyz) -> TransformStamped:
    return TransformStamped(transform=Transform(translation=Vector3(*map(float, xyz))))


def test_the_sample_keeps_its_tuned_view(sample):
    _, m = sample
    view = bf.framing(**m)
    assert view.far[0] == pytest.approx((1.10, -0.60, 0.52), abs=1e-3)
    assert view.far[1] == pytest.approx((0.31, 0.06, 0.10), abs=1e-3)
    assert view.cross[0] == bf.CROSS_RANGE[0] and view.cross[1] >= bf.CROSS_RANGE[1]
    assert view.profile == bf.PROFILE_RANGE
    assert bf.blueprint(0) is not None and bf.blueprint(0, view) is not None


def test_a_belt_under_the_drawing_stays_in_every_chart_and_the_eye_looks_from_the_side_away_from_the_arm(sample):
    """The real record: the measured belt sits mm under the planner's drawing and the arm stands on the other side of
    the belt from the sample's. The tuned ranges cut the touch line off and the tuned eye looked at an empty corner."""
    ev, _ = sample
    x, y, z = ev.cad["ref_xyz_m"]
    raised = dataclasses.replace(ev, cad={**ev.cad, "ref_xyz_m": [x, y, z + 0.012]})     # the drawing 12 mm too high
    m = raised.to_fit_messages()
    frame = bm.Frame.from_cad(raised.cad)
    m["arm_pose"] = [_at(frame.xyz(0.0, 0.35, 0.6))]                                  # the arm on the +a side
    view = bf.framing(**m)
    touch_h_mm = frame.ta(np.asarray(m["touches"].points)[np.asarray(m["touches"].channels["surface"]) == 0])[2] * 1e3
    assert view.cross[0] <= touch_h_mm.min() - 1.0 and view.along[0] <= touch_h_mm.min() - 1.0
    assert frame.ta(np.asarray(view.far[0]))[1] < -0.5                                # beyond the far rail from the arm
    _, a_target, _ = frame.ta(np.asarray(view.close[1]))
    touch_a = frame.ta(np.asarray(m["touches"].points)[np.asarray(m["touches"].channels["surface"]) == 0])[1]
    assert a_target == pytest.approx(float(np.mean(touch_a)), abs=1e-6)              # the close eye on the touches


def test_a_prefixed_conveyor_urdf_still_paints_its_belt_as_the_belt(monkeypatch):
    """A fitter's URDF names its links conveyor_cad_belt / conveyor_cad_rail_left: the first-word match sent the belt
    to the rail's colour (and so past the see-through drawing)."""
    urdf = bm.fit_urdf(FRAME, bm.fit_from_quantities("cad", FRAME, {"rail_left_m": 0.0, "rail_right_m": 0.0}, "the drawing"),
                       "conveyor_cad")
    for link in ("belt", "rail_left", "rail_right"):          # the link names sim2real's fitter writes (bam-conveyor-fit/1)
        urdf = urdf.replace(f'name="{link}"', f'name="conveyor_cad_{link}"').replace(f'link="{link}"', f'link="conveyor_cad_{link}"')
    scene = bm.scene_from_urdf(urdf)
    assert any(n.startswith("conveyor_cad_") for n in (r[0] for r in bm.scene_boxes(scene)))
    seen = {}
    monkeypatch.setattr(bf.rr, "Boxes3D", lambda **kw: seen.update(kw) or object())

    class Stream:
        def log(self, *args, **kwargs):
            pass

    bf._boxes(Stream(), "world/cad/conveyor", scene, True, {"belt": (1, 1, 1, 70), "rail": (2, 2, 2), "*": (9, 9, 9)})
    names = [r[0] for r in bm.scene_boxes(scene)]
    colours = dict(zip(names, seen["colors"]))
    assert any("belt" in n for n in names) and all(c != (9, 9, 9) for c in colours.values())
    assert [c for n, c in colours.items() if "belt" in n.split("_")] == [(1, 1, 1, 70)]

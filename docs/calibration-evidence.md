# bam-calibration-evidence/1: every source's estimate of a conveyor belt, with its accuracy

One JSON file per calibration of one belt. Every belt-calibration viewer reads only this (the `belt_calibration`
dashboard's four layouts, the static `calibration_card`), so a layer appears exactly when its source was submitted.
Agreed 2026-12-01 (belt-calibration viewers round, Zach: "one viewer that just kind of allows you to see all of this
data if it is submitted").

- Reader, cross-checks, robot_msgs conversion: [`src/robot_dashboards/calibration_evidence.py`](../src/robot_dashboards/calibration_evidence.py)
  (`load`, `Evidence.fused / checks / against_best / disagreements / recommend / headline / to_messages`).
- Producers write the JSON and never import this package (a calibration agent never imports a viewer).
- Example: [`assets/calibration_evidence/fivebar_cell_sim/evidence.json`](../src/robot_dashboards/assets/calibration_evidence/fivebar_cell_sim/evidence.json),
  bam_fb_v2 over the conveyor in sim, written by bed_level_calibration_agent `tools/fivebar_cell_evidence.py`.
- Tests: [`tests/test_calibration_evidence.py`](../tests/test_calibration_evidence.py).

## Shape

```
{"schema": "bam-calibration-evidence/1", "cell", "stamp_utc", "frame", "sim",
 "cad":   {"ref_xyz_m", "travel_yaw_rad", "half_width_m", "rail_top_above_belt_m", "rail_top_width_m", "belt_length_m",
           "camera_pose"?},
 "truth"?: {"quantities": {<quantity>: value}, "camera_pose"?, "arm_chart_grid_m"?},          (sim only)
 "sources": [{"id", "label", "through": [calibration, ...],
              "estimates": {<quantity>: {"value", "sigma"}},
              "why_sigma", "camera_pose"?, "camera_pose_label"?, "raw": {...}}]}
```

## The six quantities: SI, and DELTAS from CAD

A source that agrees with the drawing reports zeros. Belt coordinates: `t` along travel (CAD's `travel_yaw_rad` in the
arm frame), `a` across, positive toward the right rail (right of travel), at CAD's reference point `ref_xyz_m` (the
belt top's centre).

| key | meaning |
|---|---|
| `height_m` | the belt surface's height at the reference point, minus CAD's |
| `tilt_across_rad` | atan of the surface's slope along `a` (a roll about the travel axis) |
| `tilt_along_rad` | atan of the slope along `t` |
| `yaw_rad` | the travel direction's angle from CAD's, about +z (counter-clockwise positive) |
| `rail_left_m` | the left rail's inner face, along `a`, minus CAD's (`-half_width_m`) |
| `rail_right_m` | the right rail's inner face, along `a`, minus CAD's (`+half_width_m`) |

A source reports only what it measures (a depth frame sees both rails; a ChArUco board sees no rail; an arm that cannot
reach the far rail reports only the near one).

## Uncertainty: `sigma`

The 1-sigma expected accuracy of that source for that quantity, **including** the calibrations it leans on (a camera's
estimate reaches the arm through the hand-eye, so the hand-eye's expected error is in its sigma). It is a budget cited
in `why_sigma`, not a fit residual of this run. WHY (Zach 2026-12-01): "to say something accurate here, we also need to
know like how accurate we can expect each of these measurements to be".

## `through`: what each source leans on

Free-text calibration names (`hand_eye`, `arm_kinematics`, `board_print`, `depth_intrinsics`, ...). When sources
disagree, `disagreements()` names what the disagreeing camp shares and what the reference leans on: two cameras that
agree with each other but not with touch point at the hand-eye or at the arm's kinematics, and one flat belt cannot
split them (hand_eye_calibration_agent's bed_compare finding).

## Cross-checks (computed by the reader, shown by every viewer)

- `fused()`: the inverse-variance mean per quantity.
- `against_best(q)`: each source against the most precise one, in combined sigmas: `<= 2` agrees, `2-3` check
  (amber), `> 3` outlier (red). WHY a reference and not leave-one-out: with three sources, a wide one dilutes the
  consensus and hides a 4 mm split between the two precise ones.
- `recommend()`: per quantity, the most precise source, with whether the others back it up.
- `headline()`: one sentence, the first thing every viewer shows.

## `raw`, per source (paths relative to the JSON)

| source | keys |
|---|---|
| depth | `depth_mm` (16-bit PNG, mm), `background` (the colour picture of the empty belt), `points_base` (.npy, the depth points in the arm frame through the hand-eye), `camera_info` (`size`, `K`), `edges_m` ([x, y, z, side] rail edge points) |
| charuco | `board`, `board_jogged` (pictures), `camera_info`, `corners_seen`, `reprojection_rms_px`, `jog_m`, `corners_base_m`, `corners_px`, `board_origin_base_m`, `board_jogged_origin_base_m` |
| touch | `touches` (bam-touch-record/1 entries: `id`, `surface`, `approach_dir`, `tip_nominal_m`, `q_contact`, `contact_sigma_m`, `sim_truth`; plus `run_id`, `joint_names`, `dq_vs_plane_rad`, `dq_vs_truth_rad` in sim), `runs` (the data_recorder run/1 folders the touches came from: the touch-off dashboard's input), `skeleton` (bam-arm-skeleton/0: the arm's body origins per tick of each run) |

`touches` carries the bam-touch-record/1 fields (bed_level_calibration_agent docs/touch-record.md) a viewer needs;
a producer holding a touch record copies them across.

## As robot_msgs (dashboard inputs)

`Evidence.to_messages()` returns `numbers` (std.Metrics: `<source>.<quantity>`, `<source>.<quantity>.sigma`,
`through.<source>.<calibration>`, `cad.*`, `truth.<quantity>`), `background` / `board` / `depth` (sensor.Image),
`camera` / `depth_camera` (sensor.CameraInfo), `camera_pose` / `camera_pose_cad` / `camera_pose_truth`
(geometry.TransformStamped), `seen` / `seen_edges` / `board_corners` / `board_jog` / `touches` / `arm_chart_truth`
(sensor.PointCloud). `from_messages(numbers)` rebuilds the estimates, so a live feed and a file draw the same way.

## `fit`, per source: the shared fitter's points + fitted belt (additive, 2026-12-01)

Optional. A source that carries raw points may carry the belt model fitted to them by the one shared fitter,
sim2real `fit/conveyor_model` (docs/conveyor-model-fit.md there; written into a record by bed_level_calibration_agent
`tools/belt_model_fits.py <evidence.json>`, idempotent). A viewer that finds `source.fit` draws it instead of fitting
its own; absent, nothing changes. Schema `bam-conveyor-fit/1`:

```
"fit": {"schema": "bam-conveyor-fit/1", "source", "frame", "frame_note",
        "model": "conveyor" | "plane",           conveyor: belt (plane + crown + sag) + both rails; plane: ChArUco
        "nominal": {...},  "params": {...},  "free": [param, ...],   the parameters this source moved; the rest stayed at CAD
        "sigma": {param: 1-sigma},                the fit's own covariance (a fit residual, NOT the source's budget `sigma`)
        "evidence_quantities": {<quantity>: value},   the six quantities above, ONLY those in `free` (an untouched rail is absent)
        "derived": {height_at_ref_m, tilt_left_rad, tilt_along_rad, yaw_rad, crown_m, sag_amplitude_m, rail_width_m, ...},
        "rails_at_ref": {"left"|"right": {"inner_y_m", "top_z_m"}, "width_m", "direction"},
        "plane_coef": [a, b, c, d],               robot_msgs Plane (the belt's tangent plane at CAD's reference)
        "surface": {"xyz_m": [[[x, y, z], ...], ...], "axes"},   (n_u, n_v, 3) the fitted belt top; a plane's = the board's footprint
        "urdf": "fit_<source>.urdf",              the fitted belt + rails as boxes, beside the JSON
        "points_file"?: path,  "points_sample": {"xyz_m", "label", "residual_m", "weight"},   label: belt | rail_<side>_top |
                                                  rail_<side>_side | board_corner | outside; weight 0 = not used
        "per_label": {label: {"n", "rms_m", "p95_abs_m"}},
        "footprint_m"?, "direction"?, "jog_m"?, "n_corners"?, "n_frames"?,   (plane only)
        "sim_errors"?: {<quantity>: fit - truth}}  (sim only)
```

`frame` names where the points were, and two fits compare only within one frame: `<frame>_commanded` is the arm's
commanded chart (nominal FK of the joints at contact: touches), `<frame>_via_hand_eye` is the physical belt through the
hand-eye estimate (cameras). A touch-vs-camera difference crosses them and so includes the arm's kinematic error and the
hand-eye's (see "`through`" above). ChArUco `raw.frames` (each frame's `corners_base_m`, optional `ids`) is what the
fitter uses when present: every corner of every jogged frame into one plane, the jog direction from the corners seen in
both frames.

## Points and fits (additive, 2026-12-01; every field optional)

Zach 2026-12-01: every source is "raw measurement points + the fitted thing", the belt "need not be a plane", "support
touches on the SIDE of the rails", "loading the ground-truth conveyor belt URDF". The `belt_fit` dashboard and
`touch_off_homing` read these through `Evidence.to_fit_messages()`; `to_messages()` is unchanged, so `belt_calibration`
and the card read a record with or without them. Example:
[`assets/calibration_evidence/fivebar_cell_rails/evidence.json`](../src/robot_dashboards/assets/calibration_evidence/fivebar_cell_rails/evidence.json)
(bed_level_calibration_agent `tools/belt_fit_evidence.py`). Reader and the viewer's own simple fit:
[`src/robot_dashboards/belt_model.py`](../src/robot_dashboards/belt_model.py). Tests: [`tests/test_belt_fit.py`](../tests/test_belt_fit.py).

| where | key | meaning |
|---|---|---|
| `cad`, `truth` | `belt_urdf` | the conveyor as a URDF of boxes (links `belt`, `rail_left`, `rail_right`, fixed to the root link, in the record's frame): as drawn, and the ground truth in sim. Read into a robot_msgs `CollisionScene` (`belt_model.scene_from_urdf`) |
| `truth` | `surface.xyz_m` | the true belt top on a grid of points (rows along travel, columns across): a belt that is not a plane |
| `truth` | `rail_top_above_belt_m` | `{left, right}`: each rail's true top above the belt plane |
| a source | `fit` | that source's own fitted belt: `{"surface": {"xyz_m": grid of points; null = not measured}}`, optionally its numbers (`evidence_quantities`: the six keys; `free`: the parameters the fit observed; `derived.left_top_above_belt_m` / `right_...`). bed_level_calibration_agent's shared fitter's `bam-conveyor-fit/1` is read as it is. A fitted model covers the whole belt, so the viewer still draws it thick only where the source's points are. When absent, the viewer fits the source's points itself (`belt_model.fit_points`: a mean per grid node for a dense cloud, a plane for a sparse one, a line through rail-face points) and labels the result as its own |
| an estimate | `sigma_parts` | `{name: sigma}`: what `sigma` is made of (their root sum of squares), e.g. `detector` and `arm_kinematics`; shown beside the sigma |
| charuco `raw` | `frames` | one entry per jog position: `jog_m`, `picture`, `corners_base_m` (every detected corner, record frame), `origin_base_m`, `outline_base_m` (the board's four corners); plus `board_size_m`, `board_thickness_m` |
| touch `raw.touches[]` | `surface` | `belt`, `rail_left_top` / `rail_right_top` (also the older `rail_left` / `rail_right`), `rail_left_side` / `rail_right_side` (a rail's inner face, touched sideways) |
| touch `raw.touches[]` | `approach_dir`, `start_xyz_m`, `sim_kind` | the guarded move's unit direction and start; in sim, how the touch was made (`contact twin ...` or `geometric ...`: placed on the true surface, no contact run) |
| touch `raw` | `arm` | `arm_poses.json` (bam-arm-poses/1): `links`, `meshes` (one GLB per link: positions, vertex colours, triangles), and every link's pose `[x, y, z, qx, qy, qz, qw]` at each touch (`touches[id]`) and at each tick of each run (`runs[run_id]`: `t`, `poses`) |

As robot_msgs, `to_fit_messages()` adds: `belt_cad` / `belt_truth` (manipulation.CollisionScene), `truth_surface` and
`fits` (sensor.PointCloud grids, channels `row`, `col`, `measured`, `source`), `board_frames` / `board_outlines`
(sensor.PointCloud, channel `frame`), `arm_links` (shape.MeshResource per link) and `arm_pose`
(geometry.TransformStamped per link, at the touch named by `numbers`' `arm_pose.touch`); a fit's own numbers arrive
in `numbers` as `fit.<source>.<quantity>` and `fit.<source>.rail_top_<side>_m`. `touches` gains the channels
`approach.x/y/z` and `contact_run`; `surface` codes: 0 belt, 1 / 2 a rail's top, 4 / 5 a rail's side face.

The example record here ships WITHOUT `arm_links/*.glb`: this repo is public and the arm's CAD is not. The arm then
does not appear in `belt_fit` and is the line through its body origins in `touch_off_homing`; open the same record in
bed_level_calibration_agent (`--evidence` / `--runs`) to see the real arm.

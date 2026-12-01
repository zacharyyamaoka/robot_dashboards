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

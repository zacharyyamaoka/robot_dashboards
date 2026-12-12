# robot_dashboards

**[▶ Live landing page](https://zacharyyamaoka.github.io/robot_dashboards/)** · deployed from `main` by `.github/workflows/site.yml`

**Stock dashboards for common robotics use cases, fed [robot_msgs](https://github.com/zacharyyamaoka/robot_msgs)
messages.** Rerun today; other viewers are on the [roadmap](docs/ROADMAP.md).

```
your data ──adapter──▶ robot_msgs ──dashboard──▶ viewer
             robot_msgs ✓             12 use cases     Rerun ✓
             ROS 2 / MCAP ✓                            Foxglove, Viser, static HTML (roadmap)
             yours: register()
```

```python
import robot_dashboards as dash

dash.show("grasping", cloud=cloud, grasps=candidates)        # one moment, desktop viewer
dash.save("grasping.rrd", "grasping")                        # its sample data, layout inside
with dash.stream("object_detection") as live:                # live
    for t, frame, dets in camera:
        live.log(t=t, image=frame, detections=dets)

from robot_dashboards.adapters import ros2                   # already have ROS 2 bags?
run = ros2.bag_ticks("run_0412/", joint_state="/joint_states", wrench="/ft_sensor/wrench")
dash.show("robot_state", ticks=run)
```

| Use case | The question it answers | Draws |
|---|---|---|
| `object_detection` | What did the detector see in each frame, and how sure was it over time? | camera with class-coloured boxes and track trails, score per track, count per class, this frame's table |
| `detection_3d` | Where are the objects in 3D, and what are they? | cloud + 3D boxes + camera frustum, the boxes projected onto the picture, a detections table |
| `rgbd_camera` | What does the RGB-D camera see, in 2D and in 3D? | back-projected coloured cloud in the frustum, RGB, depth in metres, depth statistics |
| `grasping` | What does the grasp model propose on each frame, which grasp does the pick take, and how does that change over time? | a timeline of looks: the grasp board (colour + item masks, score heatmap, best grasp per 20 mm cell, top-1 per object; every candidate one toggle away), the cloud in base_link with grippers coloured by score and the pick gold, depth; items, valid grasps, best / chosen score, target jumps and model latency per frame. Real data: `bam_grasp_viewer/tools/grasp_rerun.py` |
| `grasp_candidates` | For one look, which grasps (and which IK solutions of each) did the planner try, which pass every check, and why does each fail? | one tick per IK solution on a `candidate` timeline (`look` between looks): the look's cloud, the belt and the neighbours' keep-outs, the target as the claw's two thin jaws (fixed jaw slate), the arm's CAD at that solution coloured green / red / gold (chosen), every check with its reason, W1 / W3 against their limits, the overview of every solution. Real data (BAM's five-bar, recomputed with the planner's own functions and `full_arm_pan.solve_all`): `python -m robot_dashboards.repick_candidates [run folder ...]` |
| `pick_and_lift` | Where is the arm in each pick, what did it see and plan, did each joint follow its command, and why did each cycle end the way it did? | data_recorder's schema (`data-recorder/1`): the arm in 3D with the hover's cloud, the frustum and the grasp; the look and the depth; one state lane per component (arm · claw · camera · planner · loop, pick_loop_agent's); the cycle's card and every outcome; plan · command · measured per joint in degrees; the claw's gap; drive torque and temperature. Real five-bar runs: `python -m robot_dashboards.repick_runs <run folder>` ([docs/pick_and_lift.md](docs/pick_and_lift.md)) |
| `pick_and_place` | Where is the arm in the cycle, and did each phase go as planned? | the UR5e on robot_msgs' stock URDF viewer, numbered waypoints, phase / gripper / on-plan lanes, phase-vs-plan table |
| `trajectory_generation` | Did the generator turn these waypoints into a smooth trajectory inside the limits? | the stock URDF trajectory viewer, numbered waypoints, a verdict per limit, peak % of each limit |
| `trajectory_comparison` | Did the run follow its target, where and by how much did it deviate? | traj_compare's Target vs run viewer: the run on the stock URDF arm with its target pale under every plot, the deviation ×N as a magenta skeleton and an arrow labelled in mm, the target's tool path dashed; an Error tab with tool error (mm), per-joint error (°), target vs run at the playhead |
| `robot_state` | What is the robot doing right now, and is anything unhealthy? | URDF arm driven by JointState, joint angles in degrees, efforts, wrist F/T, IMU, drive temperatures, a WARN/ERROR log |
| `homing_repeatability` | Does each homing land where the earlier ones did, and how has that changed over the robot's life? | one plot per joint of its homing reading's distance from its baseline (median of the last 5) inside its warn / fail band, coloured by verdict; every joint as a % of its own limit on one axis; the homing at the playhead as a table (reading, shift, spread, what a move can blame: an encoder slip or a moved stop); warnings and failures as a log. Numbers: robot_diagnostics `stock.homing`. Real data: `examples/homing/bam_fb_homing.py` (the FB arm's homed maps since 2026-11-13) |
| `belt_calibration` | Where does every source (CAD, depth camera, ChArUco board, touch-off) put the conveyor belt, do they agree within their expected accuracy, and which one should the robot use? | one 3D cell with a toggleable layer per source (belt plane, rails, direction; differences from CAD exaggerated, the factor in the title), the cameras, the touches, the touched configurations through nominal FK as a mesh, the truth in sim; the one-sentence answer and which source to use per quantity; every source × quantity with its 1-sigma accuracy and a flag when it splits from the most precise. Input: a `bam-calibration-evidence/1` record ([docs/calibration-evidence.md](docs/calibration-evidence.md)); three more layouts (`v2` consensus, `v3` camera picture, `v5` storyboard): `python -m robot_dashboards.dashboards.belt_calibration v2`; a static card: `python -m robot_dashboards.calibration_card evidence.json card.html` |
| `belt_fit` | What did each source (depth camera, ChArUco board, touch-off) measure on the conveyor belt, what belt was fitted to those points, and where do the fits differ? | a tab per source: its raw points and its fitted belt (a wire surface on one shared grid, rails, direction) over the solid drawing, with a cross-belt and an along-belt slice as line charts (points and fit); a Compare tab: every source's fit as one line in three orthographic charts (cross-belt, along-belt, top view = direction), thick where the source has points, thin where its fit is carried beyond them; the arm's real CAD at a touch when the record carries its meshes; in sim the ground-truth conveyor |
| `touch_off_homing` | Where is the arm told to touch, and when does it feel the surface? | the arm (its real CAD, one mesh per link, when the record carries the meshes; else the line through its body origins) descending over the conveyor (its URDF) and its numbered proposed touches, each with its approach (down onto the belt and rail tops, sideways onto a rail's side face), the force at the tool, each watched drive's tared torque residual against its trip level, the force normal to the surface from the residuals through the Jacobian (and the physics' own in sim), the measured torque per joint, the trigger card and log, touch after touch. Sample: bam_fb_v2 on the full-arm MuJoCo twin |
| `hand_eye_calibration` | Where did the hand stop for hand-eye calibration, did the camera see the hand's marker there, and how far off is the fitted camera at each stop and across the workspace? | one tick per calibration stop: the arm (one mesh per link) at the stop, the fitted camera's frustum (the true one faint, in sim), every stop coloured by its error (inferno, 0 to 1 mm, grey = not seen) and a bar of voxels per xy cell of stops (one voxel per 0.1 mm of the cell's worst error), the belt's touches and the camera's belt points with felt minus seen as a heat map; the picture with the marker as found (green), where the fit puts it (cyan) and where the fit without that stop puts it (orange), and the marker up close with each corner's offset ×20; the error per stop (the fit on all stops, left out one stop at a time, the truth in sim), how far the marker faced away, the verdict card and a line per stop. Sample: a synthetic toy arm and camera |
| `sim2real_pendulum` | Which model of the 1-DOF pendulum (sim with backlash, rigid sim, the analytical ODE) tracks the real one best, and for how long? | the models ranked by a short-horizon score, the error at 0.25 / 0.5 / 1 / 2 s, time inside a tolerance that grows with time (`tol(t) = 0.5° + 1°/s · t`, on screen), the link angle of every source overlaid; then robot_msg_viz's across-runs table and, per run (open-loop releases, a torque pulse, a closed-loop step), every stream compared and overlaid |
| `sim2real_arm` | Does the sim predict the real 6-DOF arm better than the plan does, and on which streams is it wrong? | the same answer on the servo encoders (worst joint, °), the real UR5e on its URDF, each model's worst run per stream; servo state, servo command, wrist IMU and wrist F/T compared across a speed sweep |
| `sim2real_five_bar` | Does the sim put the five-bar's tool where the real one goes, and does it stop the same way? | the answer on the tool position from a camera (mm), the real linkage moving from its encoders, both motors and the tool compared per run (a parallel arm: BAM's pilot cell) |
| `sim2real_diff_drive` | Driven open loop, how far does each model's mobile base drift from the real one, and how soon? | the answer on the base position from motion capture (mm), each source's path from above, wheels, base IMU and pose compared per run of a speed sweep |

Each dashboard draws its types through [robot_msg_viz](https://github.com/zacharyyamaoka/robot_msg_viz)'s stock views,
so a type looks the same in a dashboard and in `viz.show(msg)`. The use cases appear on robot_msg_viz's landing page,
with a screenshot and Open in browser / Open on desktop buttons.

## The robot viewer: tabs from the description, every backend overlaid

`robot_dashboards.robot_viewer` builds one read-only Rerun page per robot. The URDF is on the left, with one arm per
source. The tabs on the right are composed from the robot description: each part that nests other parts gets a tab
built from its children's views. Each part kind has one stock view. A servo shows position, velocity, effort and
error, command vs measured. A camera shows one image per source, a gripper shows its fingers overlaid, and a conveyor
shows belt speed and travel. Each joint has a single plot that overlays every backend of a run (real, MuJoCo,
analytical, twin, ...).

```python
from robot_dashboards import robot_viewer as rv
rv.show(description, run)                                   # RobotDescription | URDF path | component tree | rv.Part
rv.save("page.rrd", description, run, sources=("real", "mujoco_twin"))   # a comparison tier
```

`run` is a robot_msgs `compare.Run` with one `Recording` per source. Examples: `examples/robot_viewer/e001.py` covers
every backend of the CAN 11 pendulum, and `examples/robot_viewer/demo_cells.py` covers the multi-part
bam_robot_descriptions cells. Report: `reports/composed-robot-viewer-2026-11-29.html`.

## The Robot Dashboard: one door to every run

```bash
robot-dashboard serve                    # every root data_recorder.runs.roots() lists (default /archive/datasets/runs)
robot-dashboard serve --root /tmp/runs   # another root; --port, --no-browser
```

A side-rail shell over data_recorder's run/1 folders (one folder per run: `run.json` + MCAP, written by
`data_recorder.runs.record()`; contract `/home/bam/data_recorder/docs/RUN_FOLDER.md`). **Home** says what the robots did
today (runs, faults, storage by kind). **Runs** is data-ui's table with tag facets. **Picks** reads every run's `pick` events (events.jsonl and run.json only, cached per run; `GET /api/picks.json?since=&until=&backend=&robot=`, `dashboard/picks.py`): a card per robot · backend, real first and never mixed with sim (today, last hour, picks per minute of active time, success of picks tried, median cycle), picks per hour by outcome or tier (data-ui's chart), failure_code × stage_failed with share, and every pick in data-ui's table; a click opens the run in the viewer with the pick's window on its timeline. The **robot viewer**, the default
per-run view, embeds the composed robot viewer below over the selected runs, one source per run, coloured by backend.
**Ctrl+K** reaches any run, view or action. **Open in Rerun** opens the same page in the native viewer. The selection
is in the URL (`#robot_viewer?runs=<id>,<id>`). Add a view with one `View(...)` in `dashboard/views.py` plus its page in
`dashboard/static/app.js`. **Rerun's catalog as the dashboard:** `robot-dashboard catalog [--root DIR] [--web]` converts every run to one .rrd
(run.json fields + event counts as properties, one dataset per robot), starts a pinned Rerun 0.44 catalog server on
127.0.0.1 and registers the layouts below as named blueprints (composed_robot the default). The runs table, filters,
opening a run and switching layouts are Rerun's own (`src/robot_dashboards/rerun_catalog.py`).

**Open in Foxglove** opens the run's chunks in real Foxglove: `https://app.foxglove.dev/?ds=remote-file&ds.url=…` (one
`ds.url` per chunk) in a new tab; the desktop app takes the same source as `foxglove://open?ds=remote-file&ds.url=…`
(`foxglove-studio`). The layout cannot ride along (Foxglove takes only `layoutId`): import its JSON once per robot.

**Layouts** (`src/robot_dashboards/layouts/`): one backend-free spec per layout (composed robot, joint tracking,
events / timeline, raw messages; every robot_dashboards use case through an adapter, or listed with what it lacks; custom
Foxglove layouts from `~/.config/robot-dashboard/layouts/`) renders to a Rerun blueprint (the app's view, Open in Rerun)
and to a Foxglove layout JSON (Open in Foxglove: the run's MCAP chunks + the layout to import once per robot).
`robot-dashboard open-rerun <run> --layout <key>` and `open-foxglove` do the same from the shell. "+ Open" adds run
folders, roots, bare .mcap files and live Rerun / Foxglove connections. Seed test runs with `examples/dashboard/seed_runs.py --root <tmp>` (a demo root: `~/.cache/robot-dashboard/demo`). Report:
`reports/robot-dashboard-2026-11-30.html`.

## The SPPM viewer: a layout per back end

Runs written per the SPPM run contract `sppm-run/1.1` (or `/1`; `/home/bam/sppm_agent/specs/sppm-run-contract.md`) draw
in three registered layouts, `sppm_kinematics`, `sppm_physics` and `sppm_reality` (`layouts/sppm.py`). Every pick is
green / yellow / red (the soft model, §6): the pick lane is coloured by tier, the lanes row and Run page head with the
run's `G · Y · R · no red` gate line, and the tier is the span's own or, on an old run, bam_pick_ladder.soft's via the
contract (`unscored`, grey, when neither can say). Each layout's Recent failures tab lists the reds (and unscored
misses) and rejected collisions, and beside it Warnings lists the yellows with their warning ids; a click moves the
cursor to the ±2 s clip. `sppm.save_failures` is that loop across many runs, reds first, then yellows.

```bash
cd ~/bam_ws/src/core/robot_dashboards && env -u VIRTUAL_ENV uv run robot-dashboard sppm <run folder or runs root>
```

`examples/sppm_runs_from_pick_worlds.py` rewrites an old bam_pick_worlds run as contract run folders (test data until
the SPPM producer's runs land); `docs/shoot_sppm_layouts.py` shoots every layout in the real web viewer.

## Bring your own data

- **Convert to robot_msgs** and pass the messages; the `robot_msgs` adapter is the identity.
- **Register an adapter** for a format you have many of:
  `adapters.register(Adapter("my_format", "…", convert=to_robot_msgs, accepts=is_mine))`. After that, `show`, `save`
  and `stream` take your objects directly.
- **ROS 2:** messages and MCAP / rosbag2 recordings work out of the box (`pip install "robot-msgs[ros]"`). Decoding
  is robot_msgs' own `robot_msgs.ros`.

## Add a dashboard

One module in `src/robot_dashboards/dashboards/<key>.py`; see [docs/CONTRACT.md](docs/CONTRACT.md). It declares:
- the question it answers;
- its typed robot_msgs inputs;
- deterministic sample data;
- one renderer per viewer: `viewers={"rerun": RerunView(blueprint=..., log=...)}`.

`tests/test_contract.py` checks three things:
- every view in the layout has data in the saved file (read back by `rerun rrd print`);
- the sample uses only the declared types;
- a stream lands every tick on the timeline.

## The landing page

The twelve dashboards with a still, a hero clip, the question each answers, its code, and Open in browser (Rerun's web
viewer, served from the page itself, so recordings open without a third-party host). Built with
robot_msg_viz's site builder in its plugin mode; the stills and the clip are committed in `website/media`.

```bash
env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python -m robot_msg_viz.site build /home/bam/robot_dashboards/website/dist --use-cases-only --title robot_dashboards --tagline "stock dashboards for common robotics use cases" --intro /home/bam/robot_dashboards/website/intro.html --github https://github.com/zacharyyamaoka/robot_dashboards --shots /home/bam/robot_dashboards/website/media/shots --hero /home/bam/robot_dashboards/website/media/hero.mp4 --viewer
python3 -m http.server 4494 --bind 127.0.0.1 --directory /home/bam/robot_dashboards/website/dist
```

**Where it is hosted:** GitHub Pages (the repo is public). CI tests, builds and deploys from `main`; the README's
live-page line is the switch the workflow reads.

## Develop

```bash
env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards --extra test python -m pytest -q
```

MIT licensed. The UR5e model in `assets/ur5e/` is from `ur_description` (BSD-3-Clause, license beside it).

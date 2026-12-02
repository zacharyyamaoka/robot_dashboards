# pick_and_lift: real repick runs, the saved run and the live robot on one layout

```bash
/home/bam/robot_dashboards/.venv/bin/python -m robot_dashboards.repick_runs /archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_real_222549
```

Writes `<run>/run.rrd` (once; again only when the run's files are newer or with `--rebuild`), `<run>/profile.json` and
`<run>/layouts/{pick_and_lift,review,cell}.rbl`, then serves one Rerun web viewer on 127.0.0.1 (a free port, never the live
recorder's 9090 / 9877) and prints its URL and pid. Several run folders open as several recordings in the same viewer.

## Who writes what

- **The recording is data_recorder's** (`data-recorder import repick`, `data_recorder/adapters/repick.py`): schema
  `data-recorder/1`, domain `real`. Its docstring maps every file in the run folder to its entity path.
- **The layout is this package's** (`dashboards/pick_and_lift.py` `layout`): a blueprint over those paths, passed to the
  Recorder as `blueprint=`. The dashboard's own `log` (its sample, `dash.show`, `dash.stream`) also writes through a
  `data_recorder.Recorder` (`StreamSink`), so there is one schema whatever the source.
- **The profile** (`profile.json`, `sppm-time-profile/1`) is pick_loop_agent's `outputs.profile` over the same lanes, so
  pipeline_profiler_agent's Recorded Runs opens it.

## Other layouts on the same recording

Drag `layouts/review.rbl` (data_recorder's A->B review: q vs q_ref per joint, tracking error, i_q, temperature, the arm) or
`layouts/cell.rbl` (its live cell view) onto the viewer; `layouts/pick_and_lift.rbl` brings this one back. They share the
application id `data_recorder`, so any data_recorder recording - a live dump, a kinematic or MuJoCo run - takes them too.

## Live (not wired yet)

The same paths take a live stream: the data-recorder service (`data-recorder run --config rigs/bam_arm.toml`) logs whatever
producers send through `data_recorder.tap.Publisher` (UDP, never blocks, never raises), and its web viewer
(`http://127.0.0.1:9090/...`) takes `layouts/pick_and_lift.rbl`. Or from Python: `dash.stream("pick_and_lift")` and
`live.log(t=..., joint_state=..., command=..., events=LogRecord(path="arm", message="descend", ...))`.

What the repick loop would send, per stream (nothing of it exists in the loop today):

| data | Publisher call | from what the loop already has |
|---|---|---|
| joints measured / commanded | `joints({...}, kind="measured" / "command")` in URDF angles | the tick's J1 / J2 / C1 / W1-W3 / claw rows (board_trace, wrist_trace, claw_trace) through the maps it already applies (`maps.wrist`, the homed claw, Craig - 90° / - 137.459°) |
| boards | `device("can_1x", torque=, temp_c=, i_q=, gap=)`, `kind="command"` for the claw's commanded gap | the same rows |
| the arm's move | `stage(move.name)` at each move's start | RepickMover's timeline entries |
| lanes | `lane("arm" / "claw" / "camera" / "planner" / "loop", state)` | look start / end, plan start / end, each move, the claw's close / open, the cycle and its outcome |
| a cycle's card and outcome | `note("cycle", markdown)`, `event(text, level)` | the attempts.jsonl row at the cycle's end |
| the grasp | `grasp("grasp", T_base_grasp, width)` | the plan's grasp (tcp_base_m, approach, opening direction) |
| the look | a `jpeg-file` tap on a latest-frame file the loop writes atomically | looks/look_NNNN.jpg (depth and cloud have no tap yet: too big for a datagram) |

Where: not in the tick thread. A publisher thread (or the existing `record_writer` child) drains the trace rows the tick
already appends, at 20-50 Hz, and sends them with their own `wall` stamps; `Publisher` is stdlib only, one non-blocking
`sendto`, and drops when nobody listens. The plant clock needs a wall stamp per row (the loop keeps `wall_start` per cycle;
a per-tick wall column would make `t` and `wall` exact).

"""The Pick Pipeline as an assembly of stage dashboards: one proposal per stage, each a multi-tab dashboard that also works
alone (Zach, 2026-12-05: "For each of these areas please make a proposal for possibly a multi tab dashboard that can
basically also work alone. So really all this pipeline is doing is just assembling the individual dashboards.").

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python docs/build_stage_dashboards_proposal.py

Writes reports/media/pick-pipeline-stage-dashboards-2026-12-05.html (inlined stills; a media page, gitignored). The
stills are the real pieces each proposal starts from: the stock robot_dashboards shots, the bam_traj_gen Viser viewers'
own screenshots, and Pick Pipeline's current tabs rendered here in the real Rerun 0.40 web viewer, plus one proof that
a pipeline tab can hold a stage dashboard's own tabs (Rerun Tabs inside Tabs).
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
from PIL import Image

import robot_dashboards as dash
from robot_dashboards.dashboards import pick_pipeline as pp
from robot_dashboards.viewers.rerun import _write, application_id

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports" / "media" / "pick-pipeline-stage-dashboards-2026-12-05.html"
SHOOT = Path("/home/bam/robot_msg_viz/tools/shoot.cjs")
SHOTS = REPO / "website" / "media" / "shots"
BAM = Path("/home/bam/bam_ws/reports/media")
AT = 32.2


def _recording(path: Path, blueprint: rrb.Blueprint) -> Path:
    rec = rr.RecordingStream(application_id(pp.KEY))
    rec.save(str(path))
    rec.send_blueprint(blueprint, make_active=True, make_default=True)
    _write(rec, dash.get(pp.KEY).viewers["rerun"], dash.get(pp.KEY).sample())
    rec.flush()
    rec.disconnect()
    return path


def _nested() -> rrb.Blueprint:
    """Pick Pipeline with tab 3 replaced by a stand-in stage dashboard of three tabs: the proof that assembly nests."""
    pages = list(pp.blueprint(3).root_container.contents)
    pages[3] = rrb.Tabs(rrb.Horizontal(*pages[3].contents, name="Path"), rrb.Vertical(*pages[2].contents, name="Waypoints"),
                        rrb.Vertical(*pages[1].contents, name="Over time"), name=pp.TABS[3], active_tab=0)  # fmt: skip
    return rrb.Blueprint(rrb.Tabs(*pages, active_tab=3), rrb.BlueprintPanel(state="collapsed"),
                         rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(state="collapsed", timeline="t"))


def shoot(work: Path) -> dict[str, Path]:
    plans = {"nested": _nested(), **{f"tab{i}": pp.blueprint(i) for i in (0, 6, 7, 8)}}
    jobs = [{"rrd": str(_recording(work / f"{k}.rrd", bp)), "out": str(work / f"{k}.png"), "time": AT, "wait_ms": 9000}
            for k, bp in plans.items()]
    (work / "jobs.json").write_text(json.dumps(jobs))
    env = dict(os.environ, SHOOT_WIDTH="1600", SHOOT_HEIGHT="1000", RERUN_BIN=str(Path(sys.executable).parent / "rerun"))
    run = subprocess.run(["node", str(SHOOT), str(work / "jobs.json")], capture_output=True, text=True, env=env)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    bad = [r for r in rows if not r.get("ok") or r.get("errors")]
    if len(rows) < len(jobs) or bad:  # WHY: the shooter can die mid-run and print nothing more
        raise SystemExit(f"{len(rows)} of {len(jobs)} shots, bad: {bad[:2]} {run.stderr[-400:]}")
    return {k: work / f"{k}.png" for k in plans}


def jpeg(path: Path, width: int = 1150) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ── the proposals ────────────────────────────────────────────────────────────
# status: "stock" = a robot_dashboards dashboard already answers most of it; "new" = built from Pick Pipeline's tab and
# the named donor. Each tab: (name, what it answers / shows).

STAGES = [
    dict(n=1, key="rgbd_camera", title="RGBD Camera", status="stock · extend",
         question="What did the camera see, when, and is it where we think it is?",
         tabs=[("Look", "rgb · depth (belt-band colour range) · the cloud in its frustum in 3D: what rgbd_camera draws today"),
               ("Over time", "look rate, depth fill % (holes), capture → grasp latency, the camera lane"),
               ("Calibration", "the frustum at the hand-eye pose vs the belt plane; links hand_eye_calibration / felt_vs_seen_plane")],
         inputs="sensor.Image (rgb, depth) · sensor.CameraInfo · geometry.TransformStamped (camera_pose)",
         donors=[("rgbd_camera (stock)", SHOTS / "rgbd_camera.webp")],
         deep=None),
    dict(n=2, key="grasp_detection", title="Grasp Detection", status="stock · merge two",
         question="Which grasps were offered, how good, which was taken, and why were the others refused?",
         tabs=[("This look", "the candidates on the image and in 3D, scores best first, gold = taken (grasping's board)"),
               ("Over time", "score of the grasp taken per look, candidates offered, model latency (grasping's timeline)"),
               ("Why not", "every IK solution of every candidate, marked self-collision / joint limit / unreachable (grasp_candidates)")],
         inputs="manipulation.GraspPose(s) · Metrics (scores) · sensor.Image / PointCloud · IK solutions",
         donors=[("grasping (stock)", SHOTS / "grasping.webp"), ("grasp_candidates (stock)", SHOTS / "grasp_candidates.webp")],
         deep="the Viser Grasp Viewer (one look, deep dive)"),
    dict(n=3, key="path_planning", title="Path Planning", status="new · from the waypoint viewer",
         question="What path was asked for, what did the pipeline turn it into, and did the planner find it in time?",
         tabs=[("Path", "each waypoint as a 6-DOF frame (gold origin ball, no spheres), factory vs pipeline as two layers "
                        "(generated points see-through), colour / opacity by order (white → gold), the path drawn from the chosen "
                        "robot frame (moving TCP for the crab claw), fishbone every Nth"),
               ("Waypoints", "the table: # · label · type · sleep · sync speed · max speed · n points · blend · gripper width, "
                             "joints far right; the row under the playhead highlights (a waypoint timeline drives it)"),
               ("Message", "the raw WaypointTrajectory through robot_msg_viz's stock per-type view, nested"),
               ("Over time", "planner lane, plan time, IK solutions, failures per pick (what Pick Pipeline's tab 3 shows now)")],
         inputs="trajectory.WaypointTrajectory (factory and pipeline output) · Metrics (time_s, ik_solutions) · LogRecord (planner lane)",
         donors=[("bam_traj_gen waypoint viewer (Viser) · round 3", BAM / "waypoint-viewer-r3-2026-12-05" / "07-runs-folder-pick.png"),
                 ("waypoint viewer · table + highlighted row", BAM / "waypoint-viewer-2026-12-05" / "01-table-highlighted-row-nested-tree.png")],
         deep="Open in Viser → visualize_waypoint_actions.py on this pick (bam_traj_gen pick_run/1)"),
    dict(n=4, key="trajectory_generation", title="Trajectory Generation", status="stock · add Sync",
         question="Did the generator turn the path into a smooth trajectory inside the limits, and did the sync converge?",
         tabs=[("Plan", "the arm on its plan with start/end ghosts, the TCP path, the PASS card (trajectory_generation today)"),
               ("Limits", "peak as % of each joint's own limit, when each check holds or fails, q / qd / qdd / jerk per joint"),
               ("Sync", "every planner call as one full path, colour + opacity by order (white → its colour), error arrows "
                        "aim → where the target really was (shrinking), the ghost arm on the existing trajectory, the "
                        "iteration table (error mm, tape s)")],
         inputs="trajectory.JointTrajectory · WaypointTrajectory · the sync history (one entry per planner call: start, aim, error, compute time)",
         donors=[("trajectory_generation (stock)", SHOTS / "trajectory_generation.webp"),
                 ("bam_traj_gen sync viewer (Viser)", BAM / "traj-viewer-2026-12-05" / "01-moving-target-all-iterations.png")],
         deep="Open in Viser → visualize_trajectory_sync.py on this plan"),
    dict(n=5, key="trajectory_tracking", title="Trajectory Tracking", status="stock · extend",
         question="Did the arm follow the plan, where did it deviate, and was the drive the reason?",
         tabs=[("Follow", "the run on the URDF arm with the target's ghost, TCP target vs run (trajectory_comparison = traj_compare's viewer)"),
               ("Error", "measured − plan per joint at the joint state's stamp, the worst joint, the TCP error in mm"),
               ("Drive", "plan · command · measured per joint, torque, current, temperature (pick_and_lift's joint views)")],
         inputs="trajectory.JointTrajectory (target) · sensor.JointState (measured, stamped) · Metrics (drives)",
         donors=[("trajectory_comparison (stock)", SHOTS / "trajectory_comparison.webp")],
         deep="traj_compare's report on this pick"),
    dict(n=6, key="grasp_hold", title="Grasp Hold", status="new · from Pick Pipeline tab 6",
         question="Did the claw close on something, at the width we meant, and keep it through the lift?",
         tabs=[("Claw", "opening measured vs command, against GraspParams' widths: object, grasp, min / max closed (bands)"),
               ("Hold", "the arm stage (warm = waiting on the claw), CheckHeld per cycle, slip events, claw effort"),
               ("Outcomes", "one card per cycle (trying to · did), outcomes by reason: held / air close / slipped")],
         inputs="Metrics (claw gap, command, effort) · GraspParams · LogRecord (stage, outcome)",
         donors=[("Pick Pipeline tab 6 today", "tab6")],
         deep=None),
    dict(n=7, key="behavior_tree", title="Behavior Tree", status="new · from Pick Pipeline tab 7 + robot_bt",
         question="Which node is running, which failed, how often, and what did it read off the blackboard?",
         tabs=[("Tree", "the tree as it ticks (built from BTState's node paths), running / ok / failed"),
               ("Timeline", "one lane per node over the last ~5 cycles, Groot-style: a node that fails every few picks repeats red"),
               ("Blackboard", "the values the tree read and wrote, over time"),
               ("Failures", "failures per node and per reason, across the run")],
         inputs="behavior.BTState (node statuses, tick) · the blackboard (a robot_msgs type for it is a gap)",
         donors=[("Pick Pipeline tab 7 today", "tab7"), ("robot_bt serve (live tree)", Path("/home/bam/robot_behaviour_tree/reports/media/02-warmup-running.png"))],
         deep="Groot2 (not installed: your call on the 38 MB AppImage) / robot_bt serve"),
    dict(n=8, key="system_comms", title="System Comms", status="new · from Pick Pipeline tab 8 + like_keras",
         question="Are the messages flowing on time between the components, and is every component healthy?",
         tabs=[("Graph", "components and ports laid out as the pipeline (fixed, no force layout); orange = flowing, red = late"),
               ("Rates", "each port's rate vs its expected rate"),
               ("Latency", "reply latency per port, its p95 per cycle"),
               ("Health", "a lane per component (ok / warn / error) and the warnings log (robot_state's health views)")],
         inputs="Metrics (<writer>/<port>/<reader>:hz, :latency_ms) · std.DiagnosticRecord · like_keras' system description",
         donors=[("Pick Pipeline tab 8 today", "tab8"), ("like_keras live Rerun graph", Path("/home/bam/like_keras/reports/media/live-rerun-graph-2026-12-04/shot-13s.png"))],
         deep=None),
]


def page(shots: dict[str, Path]) -> str:
    def img(src: str | Path, alt: str) -> str:
        path = shots[src] if isinstance(src, str) else src
        return f'<figure><img loading="lazy" src="{jpeg(path)}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'

    rows = "".join(f"<tr><td>{s['n']}</td><td><b>{s['title']}</b><br><code>{s['key']}</code></td><td>{html.escape(s['status'])}</td>"
                   f"<td>{len(s['tabs'])}: {' · '.join(t for t, _ in s['tabs'])}</td></tr>" for s in STAGES)  # fmt: skip
    cards = []
    for s in STAGES:
        tabs = "".join(f"<li><b>{html.escape(t)}</b> — {html.escape(d)}</li>" for t, d in s["tabs"])
        donors = "".join(img(src, label) for label, src in s["donors"])
        deep = f"<p><b>Deep dive:</b> {html.escape(s['deep'])}</p>" if s["deep"] else ""
        cards.append(f"""<section class="stage"><h2>{s['n']} {html.escape(s['title'])} <span class="tag">{html.escape(s['status'])}</span></h2>
<p class="q">{html.escape(s['question'])}</p>
<div class="two"><div><h4>Tabs (standalone: <code>dash.show("{s['key']}", …)</code>)</h4><ol>{tabs}</ol>
<p><b>Reads:</b> {html.escape(s['inputs'])}</p>{deep}</div>
<div class="donors">{donors}</div></div></section>""")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick Pipeline stage dashboards</title><style>
:root{{--bg:#fff;--fg:#1d1f23;--muted:#5b6170;--line:#e3e5ea;--chip:#eef0f4;--accent:#b7791f}}
@media (prefers-color-scheme: dark){{:root{{--bg:#121316;--fg:#e8e9ec;--muted:#9aa0ad;--line:#2a2d33;--chip:#1f2126;--accent:#e0a63a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0 auto;max-width:1500px;padding:24px 16px}}
h1{{margin:0 0 6px}} h2{{margin:0 0 4px}} h4{{margin:8px 0 4px}} .v{{font-weight:600;font-size:17px}}
p,li,figcaption{{color:var(--muted)}} b{{color:var(--fg)}} code{{font-size:13px;background:var(--chip);padding:1px 4px;border-radius:4px}}
img{{width:100%;border-radius:6px;border:1px solid var(--line)}} figure{{margin:0 0 10px}} figcaption{{font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
.stage{{border-top:1px solid var(--line);padding:22px 0}} .q{{font-size:16px;color:var(--fg)}}
.tag{{font-size:12px;font-weight:500;background:var(--chip);color:var(--accent);padding:2px 8px;border-radius:10px;vertical-align:middle}}
.two{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:22px}}
@media (max-width:900px){{.two{{grid-template-columns:minmax(0,1fr)}}}}
pre{{background:var(--chip);padding:10px 12px;border-radius:6px;overflow:auto;font-size:13px}}
</style></head><body>
<h1>Pick Pipeline = 8 stage dashboards, assembled</h1>
<p class="v">One proposal per stage: each is its own multi-tab Rerun dashboard you can open alone, and Pick Pipeline only
assembles them, each pipeline tab showing its stage's own tabs. Four stages already have a stock dashboard to grow from;
four are new. Nothing below is built yet except the numbered tab names and the proof that the nesting renders.</p>
<ul>
<li><b>Done and proved:</b> the tabs read <code>0 Overview · 1 RGBD Camera · 2 Grasp Detection · …</code>; a pipeline tab
holding a stage's own tabs renders in the real Rerun 0.40 web viewer (below, tab 3 with a stand-in Path · Waypoints · Over time).</li>
<li><b>The split:</b> Rerun is the over-time view of every pick (your 12-01 rule: "in rerun we add the time element"); each
stage's Viser viewer stays the one-plan deep dive, reached by an <i>Open in Viser</i> link from that stage.</li>
<li><b>Needs you:</b> which stage to build first, and whether the per-stage tab lists below are right. My pick: the
assembly contract first, then 3 Path Planning and 4 Trajectory Generation, since their viewers are the ones you are
iterating on today.</li></ul>
<section><h3>Proof: a pipeline tab holds a stage dashboard's tabs</h3>
<p>Tabs inside tabs: the top row is the pipeline, the second row is 3 Path Planning's own tabs. Opening
<code>dash.show("path_planning")</code> alone would show the same second row as its top row.</p>{img("nested", "Pick Pipeline, tab 3 holding a stand-in stage dashboard (real Rerun 0.40 render, t = 32.2 s)")}</section>
<section><h3>The eight stage dashboards</h3><table><tr><th>#</th><th>stage</th><th>starts from</th><th>tabs</th></tr>{rows}</table></section>
<section><h3>How the pipeline assembles them (the contract, proposed)</h3>
<pre>Stage(key, number, title,
      pages()  -> the stage's tabs        # its standalone blueprint is Tabs(*pages())
      lane()   -> one row for 0 Overview  # the oscilloscope is assembled too: one row per stage
      log(rec, **inputs)                  # writes only under the roots it owns
      roots    = ("/plan", ...))          # disjoint across stages; shared data_recorder paths (/robot, /devices, /lanes) are read-only

pick_pipeline = compose(rgbd_camera, grasp_detection, path_planning, trajectory_generation,
                        trajectory_tracking, grasp_hold, behavior_tree, system_comms)
# tab 0 = Overview from every stage's lane(); tab N = Tabs(*stage_N.pages(), name=f"{{N}} {{title}}")</pre>
<p>Its tests would pin the two things you asked for: every stage dashboard's views appear unchanged inside the pipeline,
and no two stages write the same root. Then a fix to one stage lands in both places, and you stop rebuilding these.</p></section>
{"".join(cards)}
<section class="stage"><h2>0 Overview</h2><p class="q">Stays the oscilloscope, but assembled: one row per stage, from that stage's <code>lane()</code>.</p>{img("tab0", "Pick Pipeline 0 Overview today (t = 32.2 s, cycle 4: the slip)")}</section>
<section class="stage"><h3>Gaps found while proposing</h3><ul>
<li><b>Sync history has no robot_msgs type.</b> 4's Sync tab needs one entry per planner call (start, aim, error, compute time); today it lives in bam_traj_gen's viewer only.</li>
<li><b>The blackboard has no robot_msgs type.</b> 7's Blackboard tab needs one; BTState carries statuses only.</li>
<li><b>GraspParams</b> (your 12-05 widths: object, grasp, min / max closed, max effort) must land in robot_msgs before 6's Claw tab can draw its bands.</li>
<li><b>Rerun has no clickable table row → 3D selection</b> the way the Viser viewer does; the Waypoints tab highlights the row from the playhead instead, and the Viser link keeps the click.</li></ul></section>
</body></html>"""


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="stage_dashboards_"))
    shots = shoot(work)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(page(shots))
    print(REPORT, REPORT.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())

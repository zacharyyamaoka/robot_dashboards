"""The 2026-11-30 report: the Robot Dashboard entry point (robot-dashboard serve), from the real running app.

    env -u VIRTUAL_ENV uv run --no-sync --directory /home/bam/robot_dashboards python docs/dashboard/build_report.py

Reads what docs/dashboard/hero.cjs and drive.cjs captured from the running server (stills, hero.mp4/.gif, checks.json in
reports/media/robot-dashboard-2026-11-30/) and writes reports/robot-dashboard-2026-11-30.html: stills inlined (JPEG),
the hero linked from reports/media/ (too big to inline), as the composed-robot-viewer report does.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

MAIN = Path("/home/bam/robot_dashboards")  # WHY absolute: reports live in the main checkout, even from a worktree
MEDIA = MAIN / "reports" / "media" / "robot-dashboard-2026-11-30"
REPORT = MAIN / "reports" / "robot-dashboard-2026-11-30.html"
REL = "media/robot-dashboard-2026-11-30"


def still(name: str, alt: str, width: int = 680) -> str:
    image = Image.open(MEDIA / f"{name}.jpg").convert("RGB")
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=55, optimize=True)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="{html.escape(alt)}" loading="lazy">'


def fig(name: str, caption: str, width: int = 680) -> str:
    return f"<figure>{still(name, caption, width)}<figcaption>{caption}</figcaption></figure>"


DEMO = Path("/home/bam/.cache/robot-dashboard/demo-runs-v2")


def mosaic_html(doc: dict, tree: object = None) -> str:
    """A Foxglove layout JSON's mosaic, drawn as boxes straight from the JSON (titles, series paths, tabs): what
    Foxglove will lay out, without Foxglove's pixels (it needs a sign-in we cannot do headless)."""
    tree = doc["layout"] if tree is None else tree
    if isinstance(tree, str):
        kind, config = tree.split("!", 1)[0], doc["configById"][tree]
        if kind == "Tab":
            tabs = config["tabs"]
            strip = "".join(f'<span class="ftab{" on" if i == 0 else ""}">{html.escape(t["title"])}</span>' for i, t in enumerate(tabs))
            return f'<div class="fbox ftabs"><div class="fstrip">{strip}</div>{mosaic_html(doc, tabs[0]["layout"])}</div>'
        title = config.get("foxglovePanelTitle") or config.get("topicPath") or kind
        paths = [p["value"] for p in config.get("paths", [])]
        lines = "".join(f"<code>{html.escape(p)}</code>" for p in paths[:2])
        return f'<div class="fbox fpanel"><b>{html.escape(kind)}</b><span>{html.escape(title)}</span>{lines}</div>'
    pct = float(tree.get("splitPercentage", 50))
    return (f'<div class="fbox fsplit {tree["direction"]}"><div style="flex:{pct}">{mosaic_html(doc, tree["first"])}</div>'
            f'<div style="flex:{100 - pct}">{mosaic_html(doc, tree["second"])}</div></div>')


def round6_section() -> str:
    """Round 6 (2026-11-30): the per-level robot tree in the drop-down; sim-to-real's own per-run tab; a validation bug."""
    checks = json.loads((MEDIA / "validation.json").read_text())
    rows = "".join(f"<tr><td>{html.escape(c['label'])}</td><td>{html.escape(c['where'])}</td>"
                   f"<td class='{'ready' if not c['warnings'] else 'needs'}'>"
                   f"{'loads, no validation warning' if not c['warnings'] else html.escape(c['warnings'][0][:120])}</td></tr>"
                   for c in checks)  # fmt: skip
    return f"""
<section class="update">
<h2>Update (round 6): the robot tree per level, sim-to-real's own run tab, and every layout validated in 0.44</h2>
<p class="verdict"><b>Built and landed.</b> Each run's drop-down now has <b>Robot tree (per level)</b>: robot_model_viz's
pages from its <code>node_of(run)</code> (robot_model_viz 80f5886), with the run's attached URDF as the description.
<b>Sim-to-real</b> now has a tab for the real run it compared, because the catalog keeps the layout the dashboard builds
from its inputs. A bug of mine is fixed: since <code>4dcc416</code> my copy of a dashboard's cached layout lost Rerun's
non-null flags, and 0.44 rejected those layouts silently, showing "Heuristic". Every registered layout is now picked
from the real drop-down while the viewer's validation messages are read.</p>
<div class="grid2">
{fig("90-robot-tree", "Robot tree (per level): Contents, then one tab per level by breadcrumb (robot › arm › each servo).")}
{fig("91-robot-tree-servo", "A servo level (arm › elbow_joint): command over measured position and velocity in degrees, effort, tracking error, the config from the URDF and its source topic. Status UNKNOWN only because the run has no health topic, and it says so.")}
{fig("92-sim2real-run-tab", "Sim-to-real arm: the tab for the real run it compared (envelope, every stream compared), built by the dashboard from its inputs.")}
</div>
<h3>Every registered layout, picked from the real drop-down (0.44 web viewer)</h3>
<table class="inv"><tr><th>Layout</th><th>Dataset</th><th>Viewer</th></tr>{rows}</table>
<h3>How (decided for you)</h3>
<ul>
  <li><b>The root cause of the empty sim-to-real tabs was in the catalog, not the dashboard.</b>
  <code>Sim2RealView.log</code> already builds its layout from its inputs and sends it whenever the data isn't its sample.
  The catalog's writer dropped every <code>send_blueprint</code> and registered the dashboard's fixed sample layout. It now
  keeps what was sent, prefixes and trims it, and registers that.</li>
  <li><b>No copies of a blueprint.</b> <code>copy.deepcopy</code> loses the arrow fields' non-null flag, and 0.44 rejects
  the layout ("unexpected encodings": EyeControls3D, ScalarAxis; read from the viewer's console). A cached layout is now
  edited in place inside <code>restored()</code> and put back afterwards. Layouts built fresh for their inputs are edited
  directly.</li>
  <li><b>Robot tree, catalog only:</b> the levels viewer's Contents links name <code>serve_levels</code>' page files.
  In the catalog its own tab strip is the navigation, so Contents is a plain list.</li>
</ul>
<h3>Follow-up</h3>
<ul><li>The tree's servo pages were empty at first: <code>node_of</code> read only <code>/joints/&lt;name&gt;</code>. I
reported it, and robot_model_viz <code>08059a6</code> now splits <code>/servo/state</code> and <code>/servo/command</code>
by <code>name[]</code> onto each servo (still above). The test asserts each servo's measured and commanded position.
Meanwhile, the round-5 to round-6 edit had dropped two of my own tests (sim-to-real's input layout, the robot tree). Both
are restored.</li></ul>
</section>
"""


def round5_section() -> str:
    """Round 5 (2026-11-30, no input from Zach needed): multi-run coverage and sim-to-real in the catalog, traj_compare's
    dataset views from run folders, the Foxglove/Lichtblick step prepared to one command."""
    return f"""
<section class="update">
<h2>Update (round 5): coverage and sim-to-real in the catalog; traj_compare's dataset views read run folders</h2>
<p class="verdict"><b>Built and landed</b> on robot_dashboards <code>main</code> @ <code>7170969</code>, then
<code>4dcc416</code> (no empty tabs, chart gaps, units), with robot_msg_viz <code>b014480</code>.</p>
<ul>
  <li><b>Multi-run layouts:</b> each multi-run dataset's drop-down now holds three layouts: <b>Every run overlaid</b> ★,
  <b>Trajectory coverage</b>, and <b>Sim-to-real arm (real vs mujoco)</b>, the last only where a target has a real run and
  a sim run.</li>
  <li><b>traj_compare's views:</b> its <b>dataset report</b> and <b>runs workbench</b> now build from run folders, not
  traj_compare's own npz folders, as app layouts and as <code>robot-dashboard traj-compare</code>.</li>
  <li><b>The Foxglove step is one command:</b> the Lichtblick fetch is pinned to the sha256 GitHub publishes, and the Run
  browser panel is built and tested against the real <code>/api/catalog.json</code>.</li>
</ul>
<p>Not run: the 40.8 MB download, so nothing has been loaded in Lichtblick yet.</p>
<video src="{REL}/hero-multirun.mp4" autoplay muted loop playsinline controls></video>
<p class="small">The real 0.44 viewer on the UR5e multi-run dataset: the drop-down, then each layout picked from it.
Headless, played at 7×.</p>
<div class="grid2">
{fig("70-dropdown-every-layout", "A multi-run dataset's drop-down: Every run overlaid ★, Trajectory coverage (multi-run), Sim-to-real arm (real vs mujoco, multi-run).")}
{fig("71-layout-coverage", "Trajectory coverage: traj_compare.coverage's numbers and how the visited share of the q-qd plane grew run by run; tabs with each joint's position and velocity histograms (degrees) and the position × velocity cells.")}
{fig("71-layout-sim-to-real", "Sim-to-real arm: robot_dashboards' use case on the real run closest in length to the sim run. The answer first (does the sim beat the plan?), then every stream; the sample's empty per-run tabs pruned.")}
{fig("60-app-dataset-report", "In the app: traj_compare's dataset report over 5 UR5e runs read from run folders (mujoco 0.70° worst-joint RMS vs real 1.87°).")}
{fig("61-app-runs-workbench", "In the app: traj_compare's runs workbench over the same runs (Overview, League, Config × dataset, Targets, Runs).")}
</div>
<h3>How</h3>
<ul>
  <li><b>Coverage in Rerun</b> (<code>rerun_coverage.py</code>): traj_compare computes coverage, and this only draws its
  payload: per-joint histograms as bar charts over bin centres in degrees, the q × qd cells as a heat map, and the
  numbers. Runs are named "name · backend · time", not traj_compare's default <code>traj_&lt;i&gt;</code>.</li>
  <li><b>Sim-to-real</b> is logged into the combined recording under its own root, like the per-run dashboards. It pairs
  the sim run with the finished real run closest to it in length, never a fault dump or a calibration. (The first try
  paired the 150 s soak with a 3 s sim run.) Its layout is fixed from its own sample, with one tab per sample run
  (<code>pick_0.5x…</code>) that real runs never fill. The catalog drops every view that draws nothing the page wrote
  (<code>prune_blueprint</code>), so it ships the Answer and Across-runs tabs only, never an empty tab. A per-run tab
  for real runs needs that dashboard to build its layout from its inputs, as trajectory_comparison does: not done.</li>
  <li><b>Charts:</b> coverage's bars have gaps, a named series in the legend, and units in every title
  ("Visited, % of q×qd cells (y) after each run added (x)", "samples per bin (x: position, deg)").</li>
  <li><b>The traj_compare adapter</b> (<code>traj_compare_views.py</code>): a run's command is the reference, and its
  measured joints are one series named by its backend. Its tags, kind and backend become traj_compare tags. All run
  pages are built up front, so the dashboard serves them statically. It reads through the dashboard's own reader rather
  than <code>load(Query)</code>, since each page only needs one run on its own clock.</li>
  <li><b>Lichtblick, one command:</b> <code>scripts/fetch_lichtblick.sh</code> (or <code>robot-dashboard lichtblick fetch</code>)
  is pinned to v1.31.0, 40,752,745 bytes, sha256 <code>53e82b04…10df</code>, the digest GitHub publishes. A size or digest
  mismatch installs nothing, and any archive member outside the build is refused. <code>robot-dashboard serve</code> then
  serves it, and Open in Foxglove opens a Lichtblick tab with the run and the layout.</li>
  <li><b>The Run browser panel</b> is in the same .foxe as the Pose converter. It lists every run from the dashboard's
  <code>/api/catalog.json</code> with a filter. A click opens the run (Lichtblick's link when served, else Foxglove's),
  and an event chip seeks to the event on the player's clock.</li>
  <li><b>Fixed along the way:</b>
    <ul>
      <li>A URL that only changed <code>layout=</code> didn't redraw the app.</li>
      <li>Under run/1.2's epoch clock, events in both renderers were placed ~56 years late (now on the run's clock).</li>
      <li><code>catalog.json</code> keeps epoch <code>start</code>/<code>end</code> and states the run clock as
      <code>t_run_start</code>.</li>
    </ul></li>
</ul>
<h3>Proved (round 5)</h3>
<ul>
  <li><b>The real 0.44 drop-down</b> on the UR5e multi-run dataset: each new layout picked from it (stills above).
  <b>The real app</b> drew the dataset report and the workbench from run folders.</li>
  <li><b>Tests:</b>
    <ul>
      <li><code>tests/test_traj_compare_views.py</code> (4): run → traj_compare Run, the report and workbench written, the
      app serving it (path traversal refused), and coverage plus sim-to-real in the multi-run recording.</li>
      <li><code>tests/test_foxglove_extension.py</code> (4): the converter, the .foxe, the 3D tab, and the Run browser in
      node against a real <code>/api/catalog.json</code> (lists, filters, opens, seeks on the epoch clock).</li>
      <li><code>tests/test_lichtblick.py</code> (5): the pinned-digest refusal and path safety, on a fixture archive.</li>
    </ul></li>
</ul>
<h3>Needs you</h3>
<ul><li>The Lichtblick download: run <code>scripts/fetch_lichtblick.sh</code>. Then a live check is one click: Open in
Foxglove on any run.</li></ul>
</section>
"""


def dropdown_section() -> str:
    """Round 4 (2026-11-30, Zach: "let's go with Rerun for now"): every per-run dashboard in the layout drop-down."""
    rows = [
        ("Composed robot ★ (default)", "drop-down, every run", "robot_dashboards.robot_viewer: the URDF arm, one tab per part, every joint"),
        ("Joint tracking", "drop-down, every run", "the layout spec: command over measured per joint, position / velocity / effort"),
        ("Events", "drop-down, every run", "run.event() as a log (faults WARN) over every joint's position"),
        ("Trajectory comparison (command vs measured)", "drop-down, UR5e runs",
         "robot_dashboards' use case = traj_compare's Target vs run viewer: TCP error mm, joint error °, ×N skeleton; it draws on the shipped UR5e"),
        ("Robot state (10 Hz)", "drop-down, every run", "robot_dashboards' use case: the now table, the arm, state and health lanes (10 Hz in the catalog)"),
        ("Every run overlaid (multi-run)", "dataset <robot>_multi_run_<target>",
         "every run on one target, one source per run, the composed viewer's overlay (E001's six backends; the UR5e plan's real/mujoco/fault runs)"),
        ("Robot tree (per level)", "pending", "robot_model_viz's per-level pages; waits on its node_of(run)"),
        ("Trajectory coverage", "multi-run, needs adapter", "traj_compare.coverage is a data-ui/Viser page over many trajectories, not a Rerun recording"),
        ("Sim-to-real arm (real + sim)", "multi-run, not yet in the catalog", "an adapter exists in the app (layouts); not yet a combined recording here"),
        ("Dataset / Runs workbench / A-B report", "needs adapter", "traj_compare's own npz + manifest folders, not run/1"),
        ("JTC / tracking diagnostics", "covered", "robot_controllers has no viewer of its own; tracking is Joint tracking + Trajectory comparison"),
        ("Perception (detection, RGB-D, grasping, pick-and-place)", "needs adapter", "need image / point-cloud / grasp topics a run does not record yet"),
    ]
    table = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>" for a, b, c in rows)
    return f"""
<section class="update">
<h2>Update (round 4): every per-run robot dashboard is in Rerun's layout drop-down</h2>
<p class="verdict"><b>Built and landed.</b> A run opens as <b>Composed robot</b>, and the top-bar drop-down switches the same
run to <b>Joint tracking</b>, <b>Events</b>, <b>Trajectory comparison (command vs measured)</b> or <b>Robot state (10 Hz)</b>.
Every one was picked from the real drop-down in the real 0.44 viewer, on the same run. Views that need several runs are
<b>multi-run</b> datasets: one combined recording per target, with the overlay as their default layout. Not in the drop-down
yet: the per-level robot tree (waits on robot_model_viz's <code>node_of(run)</code>) and the views that read traj_compare's
own folders (see the table).</p>
<video src="{REL}/hero-dropdown.mp4" autoplay muted loop playsinline controls></video>
<p class="small">The faulted UR5e run, opened at its fault → the drop-down → each layout picked in turn → the multi-run
datasets (E001's six backends overlaid, then the UR5e plan's runs). The real server and web viewer, headless, played at 12×.</p>
<div class="grid2">
{fig("50-dropdown-every-layout", "The drop-down on one run: Composed robot ★ (the dataset's default), Joint tracking, Events, Trajectory comparison (command vs measured), Robot state (10 Hz).")}
{fig("51-layout-composed-robot", "Composed robot: the URDF arm, every joint in degrees, command (amber) over the run (white).")}
{fig("51-layout-joint-tracking", "Joint tracking: one plot per joint, Position / Velocity / Effort tabs.")}
{fig("51-layout-events", "Events: the fault as a WARN row over every joint's position.")}
{fig("51-layout-trajectory-comparison", "Trajectory comparison: TCP error in mm, each joint's error in degrees, the deviation ×N as a magenta skeleton.")}
{fig("51-layout-robot-state", "Robot state (10 Hz): the now table, its own arm, state lanes, health lanes (this run has no diagnostics, and says so).")}
{fig("52-multi-run-pendulum-e001", "Multi-run: every E001 run on the +2° step, real and five sims overlaid (its own dataset, the overlay its default).")}
{fig("53-multi-run-ur5e", "Multi-run: every UR5e run on workspace-dev-029 overlaid, one colour per run.")}
</div>
<h3>Every robot dashboard view, and where it lives</h3>
<table class="inv"><tr><th>View</th><th>Where</th><th>What / why not yet</th></tr>{table}</table>
<h3>How (decided for you)</h3>
<ul>
  <li><b>One recording per run holds every page's data.</b> A catalog segment is one recording and the drop-down switches
  blueprints over it. Each use-case dashboard is logged into it by its own logger, so it is called, not copied.</li>
  <li><b>No page draws another's data:</b>
    <ul>
      <li>Trajectory comparison and Robot state both write <code>/positions/&lt;joint&gt;</code>, and each drew the other's lines
      (measured). Each dashboard's data outside <code>/world</code> now goes under its own root, with its blueprint
      prefixed to match.</li>
      <li><code>/world</code> stays shared, because arms hang on named frames and moving them cut the arm loose (measured).</li>
      <li>Each page's 3D view shows only the <code>/world</code> subtrees that page wrote, so the composed robot never shows the
      comparison's skeleton.</li>
    </ul></li>
  <li><b>Robot state at 10 Hz in the catalog.</b> It logs its whole page every tick: 54 s and 31 MB for a 150 s run at 50 Hz.
  The full-rate joints are in Composed robot, and the name says 10 Hz. A 150 s, 50 Hz run is 30 MB and 40 s of sync with
  every page. <code>--use-cases none</code> keeps only the composed data.</li>
  <li><b>Multi-run: combined recordings written by the sync</b>, the stock way that works here.
    <ul>
      <li>Why not a per-run blueprint: a blueprint draws one recording.</li>
      <li>Why not opening several segments: they open as separate recordings, not an overlay.</li>
      <li>Why not a dataset-level view: 0.44 has no dataset-level plot.</li>
    </ul>
  So runs of one robot on one target become one recording in a <code>&lt;robot&gt;_multi_run_&lt;target&gt;</code> dataset, with
  the overlay registered as its default. A blueprint inside a recording is ignored by a catalog (measured: it opened in
  Heuristic), and each group's sources differ.</li>
  <li><b>Names</b> are what the drop-down shows, said the way you'd say them. Rerun 0.44's <code>register_blueprint</code> has
  no description field, so the name carries the qualifier: "(10 Hz)", "(command vs measured)", "(multi-run)".</li>
</ul>
<h3>Proved (round 4)</h3>
<ul>
  <li><b>The real drop-down</b> (<code>docs/dashboard/hero_dropdown.cjs</code>): it opened in headless Chrome once the pointer
  moved onto the button in steps and rested. It listed all five, and each was picked from it on the same run (stills above).</li>
  <li><b>Tests:</b> <code>tests/test_rerun_catalog.py</code> (7 tests):
    <ul>
      <li>every page's data in the run, under its own root, with none at the top level;</li>
      <li>the trajectory comparison only on UR5e datasets;</li>
      <li>the multi-run dataset and its overlay;</li>
      <li>each page's 3D world (Composed robot never holds the comparison's skeleton);</li>
      <li>the real 0.44 server registering all five names with Composed robot the default.</li>
    </ul>
  Full suite: 89 passed, 10 skipped.</li>
</ul>
<h3>Needs you</h3>
<ul><li><b>One command for the Foxglove backdoor without sign-in:</b> <code>robot-dashboard lichtblick fetch</code> downloads
<code>lichtblick-web.tar.gz</code> (40.8 MB, v1.31.0 of 2026-11-16, from the github.com/lichtblick-suite/lichtblick releases,
MPL-2.0). It checks the size, refuses any archive member outside the build, and records its origin and sha256. I didn't
run it because a download needs your yes. Everything after it is built and tested against a fixture archive:
<code>robot-dashboard serve</code> serves the build, and Open in Foxglove then opens the run's chunks with the layout in
a Lichtblick tab (<code>tests/test_lichtblick.py</code>). Not verified against the real Lichtblick build, since it isn't
downloaded.</li></ul>
</section>
"""


def catalog_section() -> str:
    """Round 3 (2026-11-30, after the Foxglove/Rerun trials): Rerun 0.44's catalog IS the run dashboard; we generate."""
    return f"""
<section class="update">
<h2>Update (round 3): Rerun 0.44's catalog is the run dashboard; this repo generates what it shows</h2>
<p class="verdict"><b>Built and landed.</b> <code>robot-dashboard catalog</code> does four things:</p>
<ul>
  <li>converts every run folder to one .rrd;</li>
  <li>puts each robot's runs in one dataset;</li>
  <li>starts a pinned Rerun 0.44 catalog server on 127.0.0.1;</li>
  <li>registers our layouts on it by name: composed_robot (the default), joint_tracking, events_timeline, plus a runs table.</li>
</ul>
<p>The table, its filters and sorting, opening a run and switching layouts are Rerun's own; we write none of that UI. This
follows the trial session's recommendation (<code>reports/foxglove-rerun-as-dashboard-2026-11-30.html</code>). The app's
Home and Runs pages stay as they are and won't grow.</p>
<video src="{REL}/hero-catalog.mp4" autoplay muted loop playsinline controls></video>
<p class="small">The real 0.44 web viewer on the real server, headless and played at 7×. Path: the UR5e dataset's runs table
→ the faulted run, opened at its fault by a deep link (<code>#when=t@+1.9s</code>, the 1.9–2.4 s window selected) → the same
run in joint_tracking → events_timeline → the 150 s soak, whose three 60 s MCAP chunks open as one recording. The layouts
were switched between page loads through the catalog API, because egui's dropdown doesn't open under headless clicks. The
dropdown does show the current layout by name.</p>
<div class="grid2">
{fig("40-catalog-runs", "One dataset per robot; the runs table has a column per run.json field. Fault text, status (crashed shown as crashed), per-event counts (n_fault, n_cycle…) and tags come for free as recording properties.")}
{fig("41-fault-run-composed", "The faulted run opened by its deep link: the composed robot viewer is the dataset's default. The URDF arm, every joint in degrees, command (amber) over the run (white).")}
{fig("42-fault-run-joint-tracking", "The same run in joint_tracking: the layout spec's joint-tracking page, mapped onto the composed viewer's entities (one copy of the data serves every layout).")}
{fig("43-fault-run-events", "events_timeline: run.event() as a log (the fault in WARN) over every joint's position.")}
{fig("44-soak-three-chunks", "The 150 s soak: three 60 s MCAP chunks, one recording, one timeline (the converter reads every chunk through data_recorder).")}
</div>
<h3>What a run becomes</h3>
<ul>
  <li><b>One .rrd per run</b>, derived and regenerable; the run folder stays the record. They live in
  <code>~/.cache/robot-dashboard/catalog/&lt;dataset&gt;/</code>.
    <ul>
      <li><code>recording_id</code> is the run id, so the catalog's segment id is the run id. The recording is named after the run.</li>
      <li>It holds the composed viewer's data as one source named <code>run</code>, so one blueprint fits every run of a
      robot. The run's events are text logs on <code>/events/&lt;name&gt;</code>, WARN for fault, fail, error or abort.</li>
      <li>Every run.json field, the per-event counts and the tags become <code>run:*</code> recording properties.</li>
      <li>Duration is the log span. A 150 s soak written in 1.7 s of wall time is 150 s.</li>
    </ul></li>
  <li><b>Sync is incremental.</b> Only new or changed runs are converted, the .rrd of a vanished run is removed (only
  files the catalog wrote), and <code>--rebuild</code> converts everything again.</li>
  <li><b>No blueprint inside the .rrd.</b> One embedded in the recording overrode the dataset's default, left the switcher
  on <code>&lt;unnamed&gt;</code>, and hid the 3D arm (measured).</li>
</ul>
<h3>Foxglove, the deep-inspection backdoor</h3>
<p>The dashboard server now serves each run's own files read-only, with HTTP Range and CORS, at <code>/runs/&lt;run_id&gt;/&lt;file&gt;</code>
(path traversal is refused), and the layouts at <code>/foxglove/layouts/</code>. <code>/api/foxglove</code> returns
<code>foxglove://open?ds=remote-file&amp;ds.url=…</code> with one <code>ds.url</code> per chunk, so Foxglove stitches the run
without command-line file arguments. When <code>ROBOT_DASHBOARD_LICHTBLICK_URL</code> names a served Lichtblick build, it also
returns that link with <code>layoutUrl</code>, which brings the layout along. Not verified in Foxglove: it needs your sign-in.</p>
<h3>Proved (round 3)</h3>
<ul>
  <li><b>The real 0.44 server and web viewer</b> (stills and hero above): two datasets (6 + 6 runs), every layout
  registered by name with composed_robot the default, the runs table with our columns, a deep link at the fault, each
  layout rendering, and the soak's three chunks stitched.</li>
  <li><b>Tests:</b> <code>tests/test_rerun_catalog.py</code> (5 tests, runs from <code>record()</code>):
    <ul>
      <li>one dataset per robot;</li>
      <li>incremental sync;</li>
      <li>the entities, events and properties in a run's .rrd, with no blueprint embedded;</li>
      <li>every layout series resolving to an entity the .rrd holds;</li>
      <li>stale removal;</li>
      <li>the real pinned 0.44 server registering every layout, with segment id = run id and the property columns present.</li>
    </ul>
  Full suite: 87 passed, 10 skipped.</li>
</ul>
<h3>Decided for you</h3>
<ul>
  <li><b>One dataset per deployment</b>, not one for every run: a robot's runs share joints, so per-joint layouts fit all
  of them. The catalog lists each robot as a dataset.</li>
  <li><b>Rerun 0.44 in its own env</b> (<code>~/.local/share/robot-dashboard/rerun-0.44</code>, created by uv on first use).
  The shared 0.40 pin is untouched; 0.44 reads the 0.40 files and the 0.40-written blueprints. Undo: delete that folder.</li>
  <li><b>Display units</b> are robot_viewer's (degrees, N·m), not <code>data_recorder.schema.device_field</code>'s names. The
  catalog reuses the composed viewer's entities, so its plots are already in degrees and there is one copy of the data.</li>
</ul>
<h3>Left</h3>
<ul>
  <li><b>data_recorder</b> (reported to its session, not edited here): a <code>run.event()</code> logged ahead of the data
  moves the writer to a later chunk and strands everything after it. My first soak was 1.4 KB / 1.4 KB / 2 MB; it is fixed
  in the seeder by logging in time order.</li>
  <li><b>The Foxglove Run browser extension</b> and a served Lichtblick build: the trial's kit isn't in git, and Lichtblick is
  a download. Both are next if you want Foxglove as a browser too.</li>
  <li><b>Server lifetime:</b> the OSS catalog server is in-memory. <code>robot-dashboard catalog</code> rebuilds it at every
  launch, so a run recorded after launch needs a relaunch.</li>
</ul>
</section>
"""


def layouts_section() -> str:
    """Round 2 (2026-11-30, from the data_recorder session's brief): layouts, Foxglove + Rerun backdoors, sources."""
    from robot_dashboards import layouts
    from robot_dashboards.dashboard import catalog
    from robot_dashboards.layouts import foxglove

    lc = json.loads((MEDIA / "checks-layouts.json").read_text())["checks"]
    entries = catalog.entries([DEMO])
    fast = [e for e in entries if e.manifest["name"] == "workspace dev 029 fast"]
    soak = [e for e in entries if e.manifest["name"] == "soak 150 s"]
    info = layouts.inputs_of(fast)
    rows = []
    for lay in layouts.available():
        why = lay.ready(info)
        state = "ready" if why is None else ("needs adapter" if lay.adapter else "not for this run")
        fox = "yes" if (lay.spec or lay.foxglove) and not lay.adapter else "—"
        rows.append(f"<tr><td>{html.escape(lay.label)}</td><td>{lay.group}</td><td class='{state.split()[0]}'>{state}</td>"
                    f"<td>{fox}</td><td>{html.escape(why or lay.summary)}</td></tr>")
    ready = sum(1 for lay in layouts.available() if lay.ready(info) is None)
    doc = foxglove.layout_json(layouts.get("events_timeline").spec(info))
    problems = foxglove.validate(doc, {t.topic for t in info.topics})
    soak_chunks = [p.name for p in sorted(soak[0].path.glob("run.*.mcap"))] if soak else []
    sample = html.escape(json.dumps({k: doc["configById"][k] for k in list(doc["configById"])[:1]}, indent=1)[:900])
    return f"""
<section class="update">
<h2>Update (round 2): every view is a layout; Foxglove and Rerun are backdoors onto the same folder</h2>
<p class="verdict"><b>Built and landed.</b> One backend-free layout spec renders to a Rerun blueprint (what the app embeds,
and what Open in Rerun opens) and to a Foxglove layout JSON. The Viewer has a searchable layout switcher: Recent,
Standard, Use case, Custom. Every dashboard across the robot_* packages is listed: {ready} draw this run,
and the rest are greyed out with the reason (needs adapter: …). "+ Open" adds local run folders, roots or .mcap files, and
live Rerun or Foxglove connections, several at once. <b>Not verified in real Foxglove:</b> Foxglove 3.6.1 needs a sign-in
even for local files, and your copy is running, so driving it would take your focus. One click on your side proves it
(the Foxglove launcher below). Meanwhile every generated layout passes a validator built from the app's own bundle.</p>
<video src="{REL}/hero-layouts.mp4" autoplay muted loop playsinline controls></video>
<p class="small">Real app, headless: the composed viewer → layout switcher → Joint tracking → Events / timeline → Trajectory
comparison → Robot state → Sources (a bare .mcap and a Foxglove WebSocket opened) → Ctrl+K finds layouts. Played at 4× (each layout waits ~8 s for the software-rendered viewer).</p>
<div class="grid2">
{fig("21-layout-switcher", "The layout switcher: Standard first, then the use cases, ready ones first; the rest are greyed out with why. Search by name.")}
{fig("22-joint-tracking", "Joint tracking (generated from the run's topics): command (amber) over measured, one plot per joint, Position / Velocity / Effort tabs, in degrees.")}
{fig("23-events-timeline", "Events / timeline: run.event() (/events) as a log, the raw event messages, every joint's position under it.")}
{fig("24-trajectory-comparison", "Trajectory comparison, the robot_dashboards use case, fed by an adapter: target = the run's command, run = its measured.")}
{fig("25-robot-state", "Robot state, the use case, replayed tick by tick from the run's ServoState.")}
{fig("26-sources", "Sources: the root, a bare .mcap opened as a run (nothing copied), and a Foxglove WebSocket (copy its foxglove:// link).")}
</div>

<h3>Foxglove: what it opens, and the one step it needs from you</h3>
<ul>
  <li><b>Open in Foxglove</b> (button, Ctrl+K, or <code>robot-dashboard open-foxglove &lt;run&gt; --layout &lt;key&gt;</code>)
  runs <code>foxglove-studio run.0001.mcap run.0002.mcap …</code>. Foxglove merges every chunk of the run into one source. The
  150 s soak run has {len(soak_chunks)} chunks ({", ".join(soak_chunks)}), and all of them are passed. It writes the layout to
  <code>~/.cache/robot-dashboard/foxglove/layouts/&lt;deployment&gt;.&lt;layout&gt;.json</code>, never into the run folder,
  because run/1 lets nobody edit a closed run.</li>
  <li><b>Fewest clicks, verified in the 3.6.1 bundle and docs:</b> no flag and no <code>foxglove://</code> link loads a layout
  from a file. <code>layoutId</code> takes only a layout already saved in your account. So the minimum is
  <b>Layouts ▸ Import from file… once per robot and layout</b>; after that it is one pick in Foxglove's Layouts menu, for
  every run of that robot. The path is copied for you when you press the button. Automating the import needs the layouts
  API key (a secret), so it's parked.</li>
  <li><b>Live:</b> data_recorder's Foxglove sink → <code>foxglove://open?ds=foxglove-websocket&amp;ds.url=ws://127.0.0.1:8765</code>
  (param names confirmed in the app's code).</li>
  <li><b>Proof without sign-in:</b>
    <ul>
      <li>The validator checks every leaf against a config, flags orphan configs, checks Tab shape and that every
      path parses, and that each path names a topic the run has. Every ready layout passes on all 12 seeded runs, and
      each rule is shown failing in the tests.</li>
      <li>The shape matches Foxglove's own default layout (configById, layout, globalVariables, userNodes,
      playbackConfig), the Plot keys are its own Plot defaults, <code>foxglovePanelTitle</code> is its title key, and
      <code>.@degrees</code> is in its message-path functions.</li>
    </ul>
  This run's Events / timeline layout: {len(doc["configById"])} panels, problems: {problems or "none"}.</li>
</ul>
<p class="small">Events / timeline as Foxglove will lay it out. Drawn from the JSON, not a screenshot of Foxglove:</p>
<div class="fmosaic">{mosaic_html(doc)}</div>
<details><summary>A panel config, as written</summary><pre>{sample}</pre></details>

<h3>Rerun: the same folder</h3>
<p>Rerun 0.40 does open these MCAPs, but only as <code>McapMessage:data</code> JSON blobs with nothing to plot (measured
with <code>rerun rrd print</code>). So Open in Rerun (button, or <code>robot-dashboard open-rerun &lt;run&gt; --layout &lt;key&gt;</code>)
opens the converted page with the layout's blueprint inside, the same .rrd the app embeds, stitched across every chunk.</p>

<h3>Every view, as a layout (checked against <i>workspace dev 029 fast</i>, one UR5e run)</h3>
<table class="inv"><tr><th>Layout</th><th>Group</th><th>This run</th><th>Foxglove</th><th>What it shows / why not</th></tr>
{"".join(rows)}</table>

<h3>Proved (round 2)</h3>
<ul>
  <li><b>Real app</b> (<code>docs/dashboard/drive_layouts.cjs</code>):
    <ul>
      <li>The switcher lists {len([x for x in lc["switcher"] if not x.startswith("##")])} layouts in
      {len([x for x in lc["switcher"] if x.startswith("##")])} groups.</li>
      <li>Picking Joint tracking writes <code>{html.escape(lc["hash_joint"].split("&")[-1])}</code> into the URL, so the
      same link opens the same page.</li>
      <li>Four layouts drew in turn. Open in Foxglove is enabled for one run, and its export has
      {len(lc["foxglove_dry"]["problems"])} problems.</li>
      <li>A bare .mcap opened as a run ({html.escape(", ".join(lc["file_rows"]))}).</li>
      <li>Ctrl+K "layout events" → {html.escape(", ".join(lc["palette_layouts"]))}.</li>
    </ul></li>
  <li><b>Tests:</b> <code>tests/test_layouts.py</code> (9 tests, run folders from <code>record()</code> with a hidden sine and
  events):
    <ul>
      <li>topic and joint discovery;</li>
      <li>the spec;</li>
      <li>Foxglove validity on every ready layout;</li>
      <li>each validator rule failing;</li>
      <li>Rerun paths and values;</li>
      <li>every dashboard listed and none hidden;</li>
      <li>the three adapters drawing;</li>
      <li>the server's layouts, viewer, Foxglove export, sources and refusals;</li>
      <li>a run folder alone is that run only. This was a real bug: an empty root list fell back to data_recorder's
      default root.</li>
    </ul>
  Full suite: 82 passed, 10 skipped.</li>
</ul>
<h3>Decided for you</h3>
<ul>
  <li><b>Our own layout spec is the source</b>, and Rerun blueprints and Foxglove JSON are outputs. Each viewer stays a
  backdoor and neither is the truth. Undo: delete <code>layouts/</code>; the robot viewer path is unchanged.</li>
  <li><b>Foxglove opens one run</b>, because several runs share topic names and Foxglove would merge them. Comparing runs is the
  Rerun renderer's job (one source per run).</li>
  <li><b>Three use-case adapters now:</b> trajectory_comparison, robot_state and sim2real_arm (real + sim). The others say
  what topic they lack. traj_compare's dataset and workbench views read their own npz folders, so they are next in line.</li>
  <li><b>Layout files are one per robot and layout</b>, not one per run, so one import serves every run of that robot.</li>
  <li><b>Custom layouts:</b> a Foxglove layout JSON dropped in <code>~/.config/robot-dashboard/layouts/</code> shows
  under Custom and opens with Open in Foxglove.</li>
</ul>
<h3>Needs you</h3>
<ul><li><b>One look in Foxglove</b> to close "not verified in Foxglove": the launcher below opens the soak run in your
Foxglove; then Layouts ▸ Import from file… and pick the path it prints. Optional: a Foxglove API key would let the
dashboard save layouts for you (it's a secret, so I didn't fetch one). Recommendation: do the import by hand; once per robot
is cheap.</li></ul>
</section>
"""


def main() -> None:
    checks = json.loads((MEDIA / "checks.json").read_text())["checks"]
    before, dragged, after = checks["runlist_before"], checks["runlist_dragged"], checks["runlist_after_reload"]
    body = f"""
<header>
  <p class="eyebrow">robot_dashboards · 2026-11-30 · Claude Code (Opus 5.5)</p>
  <h1>Robot Dashboard: one door to every run</h1>
  <p class="small">Newest first: round 6 (robot tree, sim-to-real's run tab, layouts validated), round 5 (coverage,
  sim-to-real, traj_compare's views, the Foxglove step prepared),
  round 4 (every dashboard in Rerun's layout drop-down), round 3 (Rerun's catalog as the
  dashboard), then round 2 (layouts, Foxglove and Rerun
  backdoors, sources), then round 1 (the app).</p>
  <p class="verdict"><b>Built and landed.</b> <code>robot-dashboard serve</code> opens D1's side-rail shell with D4's Home,
  D2's Runs table, D3's Ctrl+K and D5's "Open in Rerun" on every run. <b>The default per-run view is the composed robot viewer</b>
  (<code>robot_dashboards.robot_viewer</code>), embedded. It reads run/1 folders only, through <code>data_recorder.runs</code>.
  Verified in the real app on 11 seeded runs. A run that is still recording, or crashed, is drawn up to its last flushed
  second, and the page says so (data_recorder e2e51ac flushes every second).</p>
</header>

{round6_section()}

{round5_section()}

{dropdown_section()}

{catalog_section()}

{layouts_section()}

<section>
<h2>Hero: Home → a run → overlay a second → Ctrl+K → Runs</h2>
<video src="{REL}/hero.mp4" autoplay muted loop playsinline controls poster=""></video>
<p class="small">Recorded from the real server and the real Rerun 0.40 web viewer, in headless Chrome with a software
rasterizer, played at 2.2×. <a href="{REL}/hero.gif">GIF version</a>. Path: Home's latest runs → <i>workspace dev 029 · real</i>
opens in the robot viewer. Ctrl-click <i>· mujoco</i> in the list to overlay it. Ctrl+K <code>pendulum backend:real</code> ↵
opens E001's real rack trace. Then the Runs page.</p>
</section>

<section>
<h2>Your question: what do the views look like, and which composed views are the default?</h2>
<p><b>The default per-run view is <code>robot_dashboards.robot_viewer</code></b>, the composed Rerun page from 2026-11-28/29
(<code>reports/composed-robot-viewer-2026-11-29.html</code>). You were thinking of <code>robot_model_viz</code>, but that is a
different package. Here is how the three candidates compare:</p>
<ul>
  <li><b>robot_viewer, single page</b> (<code>rv.save</code>), <b>the one now embedded</b>. Its input is exactly what a
  selection is: a robot description plus a <code>compare.Run</code>, one source per backend. It shows the URDF arm per source
  and one tab per part, with every selected run overlaid on each joint's position, velocity, effort and error plots.
  Each source keeps robot_viewer's own colour (real white, twin green, mujoco orange). It is one file with its blueprint
  inside, so it embeds and opens in native Rerun identically.</li>
  <li><b>robot_viewer per level</b> (<code>rv.save_levels</code> + Contents) is not the embed. It is one recording per level,
  and Rerun 0.40 opens on a level of its own choosing, as that report measured. In an iframe that gives a different page
  on each load. It is the right next view once a run carries a hardware tree with channels.</li>
  <li><b>robot_model_viz</b> (<code>/home/bam/robot_model_viz</code>) draws one page per model type: status, config,
  diagnostics, logs and events for a facility → servo / CPU tree. It takes a <code>Node</code> tree, not run streams.
  Nothing in run.json names that tree yet, so it is not wired.</li>
</ul>
<div class="grid2">
{fig("hero-2-one-run", "Robot viewer, one run: UR5e workspace dev 029 (real). URDF on the left; one plot per joint × signal, in degrees.")}
{fig("hero-3-two-runs", "Two runs overlaid: real (white) and mujoco (orange). The chips name each source and its run. The list keeps the selection.")}
{fig("hero-5-pendulum", "The CAN 11 pendulum's real E001 +2° step: a different robot, the same page, composed from its own URDF.")}
{fig("hero-4-palette", "Ctrl+K: runs, views and actions; <code>key:value</code> narrows by any column. ↵ opens, Ctrl+↵ adds to the selection.")}
</div>
<h3>Home (D4) and Runs (D2)</h3>
<div class="grid2">
{fig("01-home", "Home: runs today, faults (fault dumps, error/fault tags, crashed runs), recording now, storage by kind, deployments, latest runs. Each card opens Runs, filtered.")}
{fig("02-runs", "Runs: data-ui's table (stock), the same element as the side list at full width, so the selection never moves. Facets and query bar come from the kit.")}
{fig("03-runs-faults", "Home's Faults card opens Runs with <code>has:fault</code> in the query bar.")}
{fig("10-open-run", "A run still recording (or crashed): drawn up to data_recorder's last one-second flush, with the note above the viewer.")}
{fig("08-runs-peek", "A run's side peek: every run.json field, then Show in robot viewer · Open in Rerun · Keep. The bulk bar adds Robot viewer, Open in Rerun and Keep for the selection.")}
</div>
</section>

<section>
<h2>Proved</h2>
<ul>
  <li><b>Real app, driven headless</b> (<code>docs/dashboard/drive.cjs</code> against <code>robot-dashboard serve</code>):
  {checks["home_cards"]} Home cards; {checks["runs_rows"]} runs in the table. Ctrl+K ↵ gave
  <code>#robot_viewer?runs=…</code>. A Ctrl-click added the second run
  (chips: {html.escape(" / ".join(checks["chips"]))}). The viewer iframe measured {checks["viewer_frame"]["w"]:.0f} × {checks["viewer_frame"]["h"]:.0f} px.</li>
  <li><b>Every boundary drags and remembers.</b> The run list's splitter, dragged +200 px, went from {before["w"]:.0f} → {dragged["w"]:.0f} px
  and was {after["w"]:.0f} px after a reload (<code>getBoundingClientRect</code>). The rail resizes too (data-ui §27); its
  width also persisted across a reload in an earlier run. The selection survives a reload through the URL
  (<code>{html.escape(checks["hash_after_reload"])}</code>), so the same link opens the same page, for you or an agent.</li>
  <li><b>No sideways scroll</b> at 1440 px or 390 px.</li>
  <li><b>Open in Rerun</b> (dry): the server built the same page and answered <code>rerun --new &lt;page&gt;.rrd</code>. The
  headless check opens no window. The button itself starts the native viewer.</li>
  <li><b>Tests</b> (<code>tests/test_dashboard.py</code>, 10, real HTTP). Runs are written by <code>record()</code> into tmp_path. A
  hidden ground truth (sine per joint, epoch clock) comes back unchanged on a zero-based timeline. The built .rrd's read-back
  (robot_msg_viz's ruler) has every joint × source and the URDF arm per source, with the blueprint inside. Keep rewrites
  run.json. An open run is drawn in log-time order with its note. A run without a URDF draws plots only and says so.
  Full suite: 73 passed, 10 skipped.</li>
  <li><b>Seeds</b> (<code>examples/dashboard/seed_runs.py</code>) go only through <code>record()</code>, and it refuses
  <code>/archive/datasets/runs</code>. It seeds E001's six real backend traces (hardware_interface_agent), the real UR5e
  workspace trajectory with real/mujoco/fault/calibration variants, and one run left open.</li>
</ul>
</section>

<section>
<h2>Decided for you</h2>
<ul>
  <li><b>The single-page robot_viewer is the default view</b>, not the per-level one or robot_model_viz (reasons above). Undo: <code>views.DEFAULT_RUN_VIEW</code>.</li>
  <li><b>One source per selected run, named by its backend.</b> When two runs share a backend, the name is
  <code>backend_hhmmss</code>, because spaces in a Rerun entity path get escaped into unreadable paths. Each run's time
  starts at 0 so overlays line up, because <code>t</code> is the producer's clock.</li>
  <li><b>The URDF comes from the run's <code>attachments/*.urdf</code>, else a <code>urdf</code> tag.</b> Without either:
  a servo per joint, plots only, and the page says so.</li>
  <li><b>The embed is the pinned <code>rerun --serve-web</code> in an iframe</b>, started on the first view and stopped with the
  server. It is not the npm web viewer, so there is no bundler or network. Pages are cached under
  <code>~/.cache/robot-dashboard/viewer</code>, keyed by each run's size and mtime.</li>
  <li><b>data-ui vendored</b> (table view only, 6.5 MB, <code>dashboard/static/data-ui/VENDOR.json</code>). Re-vendor, never edit.</li>
  <li><b>Rail = Home, Runs, Robot viewer only.</b> Comparison and coverage are not on it yet: traj_compare reads its own run
  folders, not run/1, and a rail item that can't draw would be a fake. Adding one is one <code>View(...)</code> line plus its page.</li>
</ul>
</section>

<section>
<h2>Left, and for data_recorder (not edited: its session owns it)</h2>
<ul>
  <li><b>Fixed in data_recorder (e2e51ac, by its session):</b> an open run used to be a 42-byte MCAP header, so a crash lost
  everything. It now flushes every second and <code>read_messages</code> reads a footerless shard. The dashboard draws
  such runs instead of skipping them, sorted by log time.</li>
  <li><b>data_recorder: live sinks default on.</b> The uncommitted <code>live</code> default ("auto") streamed these seeds
  into your always-on 9090 viewer once, before I set <code>ROBOT_RUNS_LIVE=off</code>. The seeder and tests now set it off.</li>
  <li><b>Ctrl+K while focus is inside the Rerun iframe</b> opens Rerun's own command palette, because a cross-origin iframe
  keeps its keys. Click outside the viewer, or use the rail's search field.</li>
  <li><b>Next views</b>, in order: trajectory comparison (needs traj_compare to read run/1, or an adapter), coverage, then the
  per-level viewer once run.json carries a hardware tree.</li>
</ul>
</section>

<section>
<h2>Deliberately not done</h2>
<ul>
  <li>No test runs in <code>/archive/datasets/runs</code>. The real root is empty today, so a first launch shows an empty
  Home until <code>record()</code> writes there.</li>
  <li>No stable/preview channels and no dock icon yet. The <code>stable-preview-switcher</code> skill adds them when you want them.</li>
</ul>
</section>
"""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Dashboard</title>
<style>
:root {{ color-scheme: light dark; --bg: #fff; --fg: #1a1a1a; --muted: #666; --rule: #e5e5e5; --code: #f4f4f5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #111214; --fg: #e8e8ea; --muted: #9a9aa2; --rule: #2a2b2f; --code: #1d1e22; }} }}
body {{ margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.55 system-ui, sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 28px 16px 80px; }}
h1 {{ font-size: 26px; margin: 4px 0 12px; }} h2 {{ font-size: 19px; margin: 36px 0 10px; border-top: 1px solid var(--rule); padding-top: 22px; }}
h3 {{ font-size: 16px; margin: 24px 0 8px; }}
.eyebrow, .small, figcaption {{ color: var(--muted); font-size: 13px; }}
.verdict {{ font-size: 16px; }}
code {{ background: var(--code); padding: 1px 5px; border-radius: 4px; font-size: 13px; }}
video, img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--rule); display: block; }}
figure {{ margin: 0; }} figcaption {{ margin-top: 6px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(480px, 100%), 1fr)); gap: 18px; margin-top: 12px; }}
li {{ margin: 6px 0; }}
.update {{ border: 1px solid var(--rule); border-radius: 12px; padding: 4px 20px 16px; margin-top: 24px; }}
.inv {{ border-collapse: collapse; width: 100%; font-size: 13px; }} .inv td, .inv th {{ border-bottom: 1px solid var(--rule); padding: 4px 8px; text-align: left; vertical-align: top; }}
.inv td.ready {{ color: #3fb37f; }} .inv td.needs, .inv td.not {{ color: var(--muted); }}
.fmosaic {{ height: 320px; border: 1px solid var(--rule); border-radius: 8px; padding: 4px; }}
.fbox {{ display: flex; min-width: 0; min-height: 0; height: 100%; box-sizing: border-box; }}
.fsplit.row {{ flex-direction: row; }} .fsplit.column {{ flex-direction: column; }} .fsplit > div {{ min-width: 0; min-height: 0; padding: 2px; }}
.fpanel {{ flex-direction: column; gap: 2px; border: 1px solid var(--rule); border-radius: 6px; padding: 6px; font-size: 11px; overflow: hidden; background: var(--code); }}
.fpanel code {{ font-size: 10px; background: none; padding: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.ftabs {{ flex-direction: column; }} .fstrip {{ display: flex; gap: 4px; padding: 2px 4px 4px; font-size: 11px; }}
.ftab {{ padding: 0 8px; border-radius: 4px; color: var(--muted); }} .ftab.on {{ background: var(--code); color: var(--fg); }}
</style></head>
<body><main>{body}</main></body></html>
"""
    REPORT.write_text(page)
    print(REPORT, f"{REPORT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

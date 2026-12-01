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


def still(name: str, alt: str, width: int = 1200) -> str:
    image = Image.open(MEDIA / f"{name}.jpg").convert("RGB")
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=74, optimize=True)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="{html.escape(alt)}" loading="lazy">'


def fig(name: str, caption: str, width: int = 1200) -> str:
    return f"<figure>{still(name, caption, width)}<figcaption>{caption}</figcaption></figure>"


def main() -> None:
    checks = json.loads((MEDIA / "checks.json").read_text())["checks"]
    before, dragged, after = checks["runlist_before"], checks["runlist_dragged"], checks["runlist_after_reload"]
    body = f"""
<header>
  <p class="eyebrow">robot_dashboards · 2026-11-30 · Claude Code (Opus 5.5)</p>
  <h1>Robot Dashboard: one door to every run</h1>
  <p class="verdict"><b>Built and landed.</b> <code>robot-dashboard serve</code> opens D1's side-rail shell with D4's Home,
  D2's Runs table, D3's Ctrl+K and D5's "Open in Rerun" on every run. <b>The default per-run view is the composed robot viewer</b>
  (<code>robot_dashboards.robot_viewer</code>), embedded. It reads run/1 folders only, through <code>data_recorder.runs</code>.
  Verified in the real app on 11 seeded runs. A run that is still recording, or crashed, is drawn up to its last flushed
  second, and the page says so (data_recorder e2e51ac flushes every second).</p>
</header>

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
</style></head>
<body><main>{body}</main></body></html>
"""
    REPORT.write_text(page)
    print(REPORT, f"{REPORT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

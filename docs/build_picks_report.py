"""Builds reports/picks-2026-12-01.html: real robot runs in the Robot Dashboard (the recorder fix, the backfill, the Picks view).

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/docs/build_picks_report.py

Media stays in reports/media/picks-2026-12-01/ (gitignored) and is linked relatively; the numbers are pasted from the
measured runs on 2026-12-01 (see each figure's caption)."""

from pathlib import Path

OUT = Path("/home/bam/robot_dashboards/reports/picks-2026-12-01.html")
M = "media/picks-2026-12-01"

HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real Robot Picks</title><style>
:root{{--bg:#fafafa;--fg:#1b1b1f;--mut:#5c5c66;--card:#fff;--line:#e2e2e8;--ok:#1f8a4c;--bad:#c2410c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#131316;--fg:#ececf0;--mut:#a0a0ab;--card:#1c1c21;--line:#2c2c33;--ok:#4ade80;--bad:#fb923c}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0}}
main{{max-width:1000px;margin:0 auto;padding:24px 16px 64px}} h1{{font-size:24px;margin:0 0 6px}} h2{{font-size:18px;margin:32px 0 8px}}
.verdict{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px}} .mut{{color:var(--mut)}}
img,video{{max-width:100%;border:1px solid var(--line);border-radius:8px;display:block}} figure{{margin:16px 0}} figcaption{{color:var(--mut);font-size:13px;margin-top:4px}}
code{{font-size:13px;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:0 4px}} table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;border-bottom:1px solid var(--line);padding:6px 8px;vertical-align:top}} .ok{{color:var(--ok)}} .bad{{color:var(--bad)}}
</style></head><body><main>
<h1>Real robot runs in the Robot Dashboard</h1>
<p class="mut">2026-12-01 · data_recorder run folders → Robot Dashboard · <code>robot_dashboards</code> main @ <code>4b269e5</code>, bam_ws origin/main @ <code>2e174cccb</code></p>
<div class="verdict"><b>You can now see every real five-bar pick, plus the sim cells, on one Picks page.</b>
Each robot gets its own card with its rate, success and median cycle. Below the cards: picks per hour, why picks failed, and a table of every pick.
Click a pick to open its run. <b>Caveat:</b> live lift-drop sessions only reach the archive again once the arm is re-pinned onto <code>2e174cccb</code>.
I backfilled the sessions until then.<br><br>
<span class="mut">On "10 picks per minute": the cells at that rate today are the <b>sim</b> cells (kin / MuJoCo, 8.6–14.6 picks/min).
The real five-bar did 9 picks today at 0.33/min. Its best stretch was Nov 17–19: 896 of 925 picks succeeded (96.9 %) at 1.18/min, with a 47 s median cycle.</span></div>

<h2>Hero: today's real picks, then a busy real day</h2>
<figure><video src="{M}/video/hero.mp4" poster="{M}/video/f6.png" autoplay muted loop playsinline controls></video>
<figcaption>Recorded headlessly from <code>robot-dashboard serve</code> on the real archive (/archive/datasets/runs, 643 runs).
GIF fallback: <a href="{M}/video/hero.gif">hero.gif</a></figcaption></figure>

<h2>What was wrong</h2>
<table><tr><th>Problem</th><th>What it did</th><th>Now</th></tr>
<tr><td>Real sessions stopped reaching the run archive</td><td>Today's first lift-drop session (222549) had one pick with outcome <code>suspect</code>: the claw's stall width was outside the item's band.
The ladder couldn't classify it, so <code>sppm_record</code> raised and <b>the whole session wrote no run</b>. Its log was <code>fivebar_real/…222549/sppm_record.log</code>.</td>
<td class="ok"><code>suspect</code> now scores red as <code>not_grasped</code>: the hold was never confirmed, so it isn't a pick (bam_ws <code>2e174cccb</code>, test in <code>test_three_tier_1201.py</code>).
Live sessions pick this up with the next re-pin; SPPM Agent has asked the arm owner for it.</td></tr>
<tr><td>Missing real runs</td><td>The archive held 153 real runs. The rest, including 3 older sessions with <code>suspect</code>, were never converted.</td>
<td class="ok">Backfilled 54 more runs with the fixed recorder: 226 sessions checked, 0 errors, 19 skipped because they weren't pick sessions. That makes 207 real five-bar runs, Nov 14 → Dec 1.</td></tr>
<tr><td>Nothing showed picks</td><td>Home and Runs list runs, but nothing said "how fast, how well, why it failed".</td>
<td class="ok">New <b>Picks</b> page. It reads only each run's <code>events.jsonl</code>, never the MCAPs, and builds in 0.03–0.7 s on 643 runs (Runs view: 2.6–68 s).</td></tr>
</table>

<h2>The Picks page</h2>
<figure><img src="{M}/00-today-live.jpg"><figcaption>Today (the 24 h up to the last real pick). The real five-bar is first and never mixed with sim.
3 of its 9 picks failed: 2 missed (at grasp and at lift) and 1 <code>suspect</code>, the code that used to crash the recorder.</figcaption></figure>
<figure><img src="{M}/02-picks-busy-dark.png"><figcaption>Nov 17–19 on the real arm: picks per hour by outcome. Failures by code × stage: <code>refused_plan</code> declines lead,
then <code>not_held</code> at lift.</figcaption></figure>
<figure><img src="{M}/03-picks-by-tier-dark.png"><figcaption>The same picks by tier (green / yellow / red, the SPPM gate).</figcaption></figure>
<figure><img src="{M}/05-pick-in-viewer-dark.png"><figcaption>Clicking a failed pick opens its run in the composed robot viewer, with a note giving the pick's time window.</figcaption></figure>

<h2>Decided for you</h2>
<ul>
<li>Classified <code>suspect</code> as red (<code>not_grasped</code>), not yellow: the ledger counts no pick, so it's a miss. Undo: <code>git revert 2e174cccb</code> in bam_ws.</li>
<li>Wrote the 54 backfilled real runs into <code>/archive/datasets/runs</code>, the same place the live hook writes. Each one names its session in <code>tags.source_run</code>.</li>
<li>Picks rate = picks ÷ active time. Gaps of 60 s or less between picks count as active, so overnight idle doesn't dilute the number. Success = success ÷ (success + fail), with declines shown separately. Undo: <code>git revert 4b269e5</code> in robot_dashboards.</li>
<li>Didn't fast-forward the local <code>~/bam_ws</code> checkout (2,674 commits behind origin/main): 9 of its uncommitted peer files overlap the update, and the live recorder doesn't read it anyway.</li>
</ul>

<h2>Left / next</h2>
<ul>
<li><b>No 3D on any recorded run.</b> No run carries a URDF. On the real five-bar, <code>/servo/state</code> is in motor coordinates (J1, J2/C1 Craig angles, W1–W3), so drawing the arm needs the five-bar's FK, not just attaching a file. Today a real run's viewer draws plots only and took 52 s to build at load 78.</li>
<li>Clicking a pick opens its run but doesn't jump the Rerun timeline to the pick yet. Rerun ignored the time in the link.</li>
<li>At phone width the side rail doesn't collapse. That's the existing page layout, not something the Picks page added.</li>
</ul>
</main></body></html>"""

OUT.write_text(HTML)
print(OUT)

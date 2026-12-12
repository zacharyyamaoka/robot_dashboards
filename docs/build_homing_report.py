"""Build the homing repeatability report (reports/media/homing-repeatability-2026-12-01.html, self-contained).

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards --with-editable /home/bam/robot_diagnostics python docs/build_homing_report.py

Media (recorded from the real Rerun web viewer, robot_msg_viz tools/hero.cjs and tools/shoot.cjs) is read from
reports/media/homing/. The events table is computed here, from the FB arm's homed maps, by the shipped code.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
from pathlib import Path

from robot_diagnostics.adapters import bam_homed
from robot_diagnostics.stock.homing import compare_homing

MAIN = Path("/home/bam/robot_dashboards")
MEDIA = MAIN / "reports/media/homing"
OUT = MAIN / "reports/media/homing-repeatability-2026-12-01.html"


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def events() -> tuple[str, int, int]:
    stamps, cans = bam_homed.load()
    config = bam_homed.config(cans)
    rows, judged = [], 0
    for i in range(1, len(stamps)):
        drift = compare_homing(stamps[:i], stamps[i], config)
        for j in drift.joints:
            if j.deviation_deg is None:
                continue
            judged += 1
            if j.verdict not in ("warn", "fail"):
                continue
            when = dt.datetime.fromtimestamp(stamps[i].stamp_s, dt.UTC).strftime("%b %d %H:%M")
            limit = config.joint_limits.get(j.joint, config.limits).error_high
            rows.append(f"<tr class='{j.verdict}'><td>{when}</td><td>{html.escape(j.joint)}</td>"
                        f"<td class=n>{j.shift_deg:+.3f}°</td><td class=n>{j.deviation_deg:+.3f}°</td>"
                        f"<td class=n>{limit:.3f}°</td><td>{j.verdict}</td></tr>")
    return "\n".join(rows), len(stamps), judged


def main() -> None:
    rows, n_homings, n_judged = events()
    # WHY the GIF is linked, not inlined: inlined, the page passed the desktop preview's ~1.9 MB limit (2.46 MB)
    video, gif = data_uri(MEDIA / "hero.mp4", "video/mp4"), "homing/hero.gif"
    end, nov22, sample = (data_uri(MEDIA / f"{name}.webp", "image/webp") for name in ("fb_end", "fb_1122", "sample_end"))
    page = TEMPLATE.format(video=video, gif=gif, end=end, nov22=nov22, sample=sample, rows=rows, n_homings=n_homings,
                           n_judged=n_judged)
    OUT.write_text(page, encoding="utf-8")
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Homing repeatability</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d1d1f; --mute:#666; --line:#e3e3e0; --card:#fff; --ok:#4682c8; --warn:#c8870f; --fail:#c8322d; --code:#f2f2ef; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#141416; --fg:#ececec; --mute:#9a9a9a; --line:#2c2c30; --card:#1c1c1f; --code:#232327; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui, sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:26px; margin:0 0 6px; }} h2 {{ font-size:19px; margin:34px 0 8px; border-bottom:1px solid var(--line); padding-bottom:4px; }}
.verdict {{ font-size:17px; margin:10px 0 18px; }}
video, img {{ width:100%; border-radius:8px; border:1px solid var(--line); background:#000; }}
figure {{ margin:14px 0; }} figcaption {{ color:var(--mute); font-size:13px; margin-top:4px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; margin:8px 0; }}
th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; vertical-align:top; }}
td.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
tr.fail td:last-child {{ color:var(--fail); font-weight:600; }} tr.warn td:last-child {{ color:var(--warn); font-weight:600; }}
code {{ background:var(--code); padding:1px 5px; border-radius:4px; font-size:13px; }}
pre {{ background:var(--code); padding:10px; border-radius:6px; overflow-x:auto; font-size:13px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }} @media (max-width:700px) {{ .grid {{ grid-template-columns:1fr; }} }}
.tree text {{ fill:var(--fg); font-size:13px; }} .tree rect {{ fill:var(--card); stroke:var(--line); }} .tree .hl {{ stroke:var(--ok); stroke-width:2; }}
.tree line {{ stroke:var(--mute); }}
ul li {{ margin:3px 0; }}
</style></head><body><main>
<h1>Homing repeatability</h1>
<div class="verdict"><b>Every homing can now be logged, compared with the robot's earlier homings, and viewed over the robot's life.</b>
On the FB arm's real history it flags the events its own notes record. Landed on <code>main</code> in robot_diagnostics
<code>8cb7c83</code>, robot_skills <code>76b1da6</code>, robot_bt <code>dae8941</code>, robot_dashboards <code>a3cb134</code>.
<b>Live on the FB arm</b> since robot_diagnostics <code>89935a0</code> + robot_bt <code>39b4fd0</code>: after every Home, <code>RealArm</code> answers the check (today: pass).</div>

<figure><video controls autoplay muted loop playsinline><source src="{video}" type="video/mp4"><img src="{gif}" alt="hero"></video>
<figcaption>The real Rerun web viewer on the FB arm's {n_homings} homings since Nov 13 (playhead swept over 15 days in 12 s, then the
"every joint" tab). One plot per joint: distance from its baseline in degrees, inside its warn (amber) and fail (red) band;
blue = repeats, red = moved. The table follows the playhead. GIF fallback: <a href="{gif}" download="homing.gif">homing.gif</a>.</figcaption></figure>

<h2>What it found on the real arm</h2>
<p>The FB arm's homing already writes a dated <code>bam-homed/1</code> map for every map it adopts
(<code>/archive/datasets/bam_rig/full_arm/homed/</code>, 75 files), so the arm's homing history already existed; it just
wasn't being compared. Read as homings (a joint's homing = a new evidence path + reading, not a carried-over copy), that's
{n_homings} homings and {n_judged} joint comparisons. The warnings and failures:</p>
<table><tr><th>when (UTC)</th><th>joint</th><th>shift from previous</th><th>from baseline</th><th>limit</th><th>verdict</th></tr>
{rows}</table>
<ul>
<li><b>J1, Nov 21 (+0.46°)</b> is the slip the overhead hand-eye diagnosed that day ("J1's output slipped against its encoder"). It was found by a camera study; this check flags it from the homing alone.</li>
<li><b>J2 +13.7° and C1 +0.79°, Nov 22</b>: the first homing after the Nov 21 power cut and rebuild. They stay red through Nov 28 because nobody has accepted them as the new baseline yet. That's what <code>reset</code> is for.</li>
<li><b>J1 Nov 14–22</b>: the record's vertical rest, then top-stop seeks and camera re-anchors. These were deliberate re-zeroings, so they're correctly "moved".</li>
<li><b>W3 −8.27°, Nov 13</b>: its first homing disagrees with every later one by about 8°, which isn't a whole rotor turn (36°).</li>
<li><b>The claw, +38°</b>: its gear ratio isn't in any record, so its power-cycle period is unknown and a 38° jump can't be unwrapped. That's a gap in the records, not necessarily a fault.</li>
<li><b>W1 and W2 never fail</b>, although their raw readings jump by 36° and 72° across power cycles: those are whole rotor turns of a 10:1 joint with a rotor-only absolute encoder, and they're wrapped away.</li>
</ul>
<div class="grid">
<figure><img src="{nov22}" alt="Nov 22"><figcaption>Playhead on Nov 22 17:50: J2 and C1 "moved", with what each can blame.</figcaption></figure>
<figure><img src="{end}" alt="Nov 28"><figcaption>Playhead on Nov 28: the latest homing (claw and wrists).</figcaption></figure>
</div>

<h2>Two things a naive "zero now − zero then" gets wrong</h2>
<ul>
<li><b>Which frame the reading is in.</b> A moteus with only its rotor encoder knows a 10:1 output only modulo one rotor turn (36°) after a power cycle, and J1 only modulo 72°. Every <code>HomingStamp</code> carries each joint's <code>period_rad</code> and board boot id. Readings from different boots are compared modulo the period. A purely incremental encoder is compared only within one boot. The limitation: a slip of exactly a whole rotor turn is invisible, the same way the Nov 15 "BAD-stall-72deg-rotor-turn" map was.</li>
<li><b>What a move can blame.</b> When both hard stops are measured, the span separates the causes. If the reference moved and the span held, the encoder slipped against the link: homing has corrected it, but frames taught before are off. If the span changed, a stop moved or wore, or backlash grew, and the new zero itself may be wrong. With one reference you can't tell which, so the check says that, and points to the camera (<code>felt_vs_seen_plane</code>) as the outside oracle.</li>
</ul>

<h2>How it's wired</h2>
<svg class="tree" viewBox="0 0 760 190" width="100%" role="img" aria-label="EnsureHomed tree">
<rect x="300" y="8" width="160" height="30" rx="6"/><text x="380" y="28" text-anchor="middle">Fallback HomedOrHome</text>
<line x1="340" y1="38" x2="130" y2="62"/><line x1="420" y1="38" x2="520" y2="62"/>
<rect x="60" y="62" width="140" height="30" rx="6"/><text x="130" y="82" text-anchor="middle">IsHomed</text>
<rect x="430" y="62" width="180" height="30" rx="6"/><text x="520" y="82" text-anchor="middle">Sequence HomeThenCompare</text>
<line x1="480" y1="92" x2="330" y2="118"/><line x1="560" y1="92" x2="620" y2="118"/>
<rect x="270" y="118" width="120" height="30" rx="6"/><text x="330" y="138" text-anchor="middle">Home</text>
<rect x="520" y="118" width="200" height="30" rx="6"/><text x="620" y="138" text-anchor="middle">Fallback HandEyeStillValid</text>
<line x1="580" y1="148" x2="480" y2="160"/><line x1="660" y1="148" x2="690" y2="160"/>
<rect class="hl" x="400" y="160" width="160" height="26" rx="6"/><text x="480" y="178" text-anchor="middle">HomingRepeated (new)</text>
<rect class="hl" x="570" y="160" width="185" height="26" rx="6"/><text x="662" y="178" text-anchor="middle">ClearCameraCalibration (new)</text>
</svg>
<p>After a homing, <code>HomingRepeated</code> asks the driver for <code>homing_repeat_verdict()</code>. On <code>fail</code>,
<code>ClearCameraCalibration</code> forgets the camera calibration, so PreflightCheck's existing <code>IsCameraCalibrated → CalibrateCamera</code>
redoes the hand-eye before the next script that uses the camera. <code>warn</code>, a first homing, or a driver without the
method don't touch it. It never blocks bring-up: the new zero is still the best zero there is, and what it invalidates is the camera's frame.</p>

<h2>What was assembled (no new package)</h2>
<table><tr><th>piece</th><th>where</th><th>reused</th></tr>
<tr><td>the record, the log, the check</td><td>robot_diagnostics <code>stock/homing.py</code> (<code>stock.homing_repeatability</code>)</td><td>its <code>Limits</code> / <code>result</code> / registry; same shape as <code>stock.boot_continuity</code></td></tr>
<tr><td>the FB arm's history</td><td>robot_diagnostics <code>adapters/bam_homed.py</code></td><td>the rack's existing dated homed maps (read-only)</td></tr>
<tr><td>limits</td><td>0.1° / 0.05° default; FB arm: the S4 stop allocations (3.6 / 10 mrad)</td><td>homing_agent's accuracy gate; <code>sim2real.cards.servo_gates.STOP_ALLOCATION_MRAD</code></td></tr>
<tr><td>baseline window = 5</td><td>median of the last 5 homings</td><td>acceptance gate S4: "spread of 5 homes"</td></tr>
<tr><td>BT hook</td><td>robot_skills <code>HomingRepeated</code>, <code>ClearCameraCalibration</code>, <code>EnsureHomed.xml</code>; robot_bt <code>OptionalRobot</code></td><td>the <code>BoardsKeptPowerSinceHoming</code> pattern; PreflightCheck's camera branch</td></tr>
<tr><td>viewer</td><td>robot_dashboards <code>homing_repeatability</code></td><td>robot_msgs <code>JointState</code> / <code>Metrics</code> / <code>DiagnosticRecord</code> in; the dashboard registry, contract tests, gallery</td></tr>
</table>

<h2>Proof</h2>
<ul>
<li>robot_diagnostics: 467 passed. <code>tests/test_homing.py</code> covers repeat, warn and fail, one bad homing not moving the baseline, the 36° power-cycle wrap, incremental same-boot only, slip vs moved stop vs worn stop, reset, refused homings, the registry round trip, the log (a torn line skipped), and the real archive (J1's 0.46° flagged; W1 and W2 never fail). That last test goes red when the period wrap is removed.</li>
<li>robot_skills: 8 new tests pass. The tree test goes red with the old <code>EnsureHomed.xml</code>. The 39 other failures and 11 collection errors in that suite come from this venv missing <code>robot_models</code>, <code>cv2</code> and <code>mujoco</code>; the count is the same with my change removed.</li>
<li>robot_dashboards: 141 passed (the dashboard contract, gallery, site stills). The screenshots and video above come from the real Rerun web viewer. Two viewer bugs were found by looking and fixed: the plots opened about 30 s wide, so only the last homing showed (proved with a 6-point repro), and point colours were one homing late.</li>
</ul>

<h2>Decided for you</h2>
<ul>
<li><b>Fail at 0.1° per joint, warn at 0.05°</b>; on the FB arm, the S4 allocations. Undo: <code>HomingRepeatabilityConfig(limits=…)</code> / <code>joint_limits</code>.</li>
<li><b>A fail clears the camera calibration</b>; a warn doesn't. Undo: <code>git -C /home/bam/robot_skills revert 76b1da6</code>.</li>
<li><b>Baseline = median of the last 5</b>, so a real change stays red until it's accepted (<code>reset</code>) or repeated by 3 of the last 5 homings.</li>
<li><b>The log lives at <code>~/.local/share/robot_homing/&lt;robot&gt;.jsonl</code></b>, one append-only file per robot, outside every repo.</li>
<li><b>FB periods:</b> wrists 36° (deployment record 10:1), J1 72° (Nov 28 map note), J2 and C1 absolute, claw unknown.</li>
</ul>

<h2>Left</h2>
<ul>
<li><b>The claw's gear ratio</b> goes into the deployment record, so its 38° jump can be unwrapped or confirmed real. The claw is left out of the verdict until then; it doesn't move the camera's frame anyway.</li>
<li>Homings run through robot_skills' <code>Home</code> skill (the pendulum) can log with <code>check_and_log(stamp_from_result(result, robot))</code>; nothing calls it yet.</li>
</ul>

<h2>Also decided for you (after the first draft)</h2>
<ul>
<li><b>The Nov 22 J2/C1 rebuild and J1's Nov 22 overhead refine are the new baseline</b>, each cited in <code>adapters.bam_homed.ACCEPTED</code>: the hand-eye was refit after them. Nov 28 now reads C1 pass and J2 warn (−0.165°, the number the Nov 28 map note gives). Undo: delete the entry, or <code>git -C /home/bam/robot_diagnostics revert 89935a0</code>.</li>
<li><b>RealArm answers the check</b>: it reads the homed maps through robot_diagnostics' own environment and only reads files, never touching the arm. Called for real, it returns <code>pass</code> today. Undo: <code>git -C /home/bam/robot_behaviour_tree revert 39b4fd0</code>.</li>
</ul>

<h2>Deliberately not done</h2>
<ul>
<li>No writes to the live runner tree (<code>bam_ws-runner</code>) or to <code>homed_history.write_latest</code>: the archive is already the log, and it's read-only from here.</li>
<li>No audit (ask with <code>/llm-judge</code>).</li>
</ul>

<h2>Sample data (gallery)</h2>
<figure><img src="{sample}" alt="sample"><figcaption>The gallery sample: six joints, 24 homings over 60 days. J3 slips 0.35° at homing 15 and stays red until 3 of 5 agree; W2 creeps.</figcaption></figure>
</main></body></html>
"""

if __name__ == "__main__":
    main()

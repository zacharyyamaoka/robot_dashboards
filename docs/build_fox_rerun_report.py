"""Build reports/foxglove-rerun-as-dashboard-2026-11-30.html: can Rerun or Foxglove themselves be the run dashboard?

    /home/bam/robot_dashboards/.venv/bin/python /home/bam/robot_dashboards/docs/build_fox_rerun_report.py

Every image is a real screenshot taken by the two trial agents on 6 seeded run/1.1 runs (~/.cache/fox-rerun-demo/runs),
kept in reports/media/fox-rerun-2026-11-30/ with their full write-ups (rerun.md, foxglove.md) and scripts.
"""

from __future__ import annotations

import html
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MEDIA = "media/fox-rerun-2026-11-30"


def fig(name: str, caption: str) -> str:
    return (f'<figure><a href="{MEDIA}/{name}"><img src="{MEDIA}/{name}" loading="lazy" alt="{html.escape(caption)}"></a>'
            f"<figcaption>{caption}</figcaption></figure>")


def option(title: str, verdict: str, body: str, figs: list[tuple[str, str]]) -> str:
    return (f'<section class="opt"><h3>{title} <span class="tag {verdict}">{verdict}</span></h3>{body}'
            f'<div class="grid">{"".join(fig(n, c) for n, c in figs)}</div></section>')


RERUN = [
    option("R1 · Sources panel (open many .rrd)", "partial",
           "<p>Fine for 6 runs. At 102 runs it's a list of identical truncated names, with no columns, sort or filter, and "
           "properties only for the one selected run. Surprise: <code>rerun *.rrd</code> loads the files into a "
           "<b>built-in catalog</b>, so you get the same table as R2 with no server. It listens on every network "
           "interface (0.0.0.0) unless you pass <code>--bind 127.0.0.1</code>.</p>",
           [("rerun-1e-102-recordings-web-sources-panel-v044.png", "102 runs in the sources list: unusable"),
            ("rerun-1f-viewer-builtin-catalog-segment-table-v044.png", "rerun *.rrd → built-in catalog table")]),
    option("R2 · Catalog server: one dataset, a row per run ★", "pick",
           "<p><code>rerun server -d robot_runs=&lt;dir&gt;</code> gives one row per run, with a column per run.json field "
           "(robot, kind, deployment, backend, failed grasps…), sorting, filters, a card view with live joint previews, "
           "and click-to-open in <b>our</b> layout. Filtering 102 runs by robot = cell_b leaves 34. Use <b>0.44</b>: in 0.40 the "
           "registered layouts are ignored and runs open in Rerun's default grid. Needs a run folder → .rrd converter, "
           "because Rerun shows JSON MCAP as opaque blobs.</p>",
           [("rerun-2a-catalog-segment-table-v044.png", "Run table: robot, kind, failed grasps, joint preview"),
            ("rerun-2c-catalog-cards-previews-v044.png", "Card view with live previews"),
            ("rerun-2h-catalog-102-runs-filter-robot-v044.png", "102 runs filtered to robot = cell_b"),
            ("rerun-2d-catalog-open-run-composed-layout-v044.png", "Click a run → our composed layout (joints in rad: to fix)")]),
    option("R3 · Raw MCAP straight into Rerun", "no",
           "<p>Each 60 s chunk loads as its own recording with an empty view, and JSON messages are opaque blobs. "
           "Giving the chunks the same recording id stitches the timeline but still draws no plots, so convert instead.</p>",
           [("rerun-3c-mcap-json-is-opaque-blob-v044.png", "JSON MCAP = blobs, no plots")]),
    option("R4 · Layouts = blueprints, switched in the top bar", "pick",
           "<p>In 0.44 a top-bar drop-down switches composed robot, joint tracking and events, and keeps the same run open. "
           "That's Foxglove's layout switching, in Rerun.</p>",
           [("rerun-4a-blueprint-switcher-v044.png", "Layout drop-down"),
            ("rerun-4b-layout-joint-tracking-v044.png", "Joint tracking layout"),
            ("rerun-4c-layout-events-v044.png", "Events layout")]),
    option("R5 · Jump to the failed grasps", "pick",
           "<p>Click <code>+55s</code> in the failed-grasp log and the timeline jumps there. A link ending <code>#when=t@+53s</code> "
           "opens a run at that moment, so a catalog row or query result can link straight to a failure.</p>",
           [("rerun-5a-jump-to-failed-grasp-v044.png", "Click a failure → timeline jumps")]),
    option("R6 · Web viewer + a 60-line picker page", "partial",
           "<p>A run list with failure chips beside an embedded Rerun web viewer opens a run at its failure. It works, but R2's "
           "own table already does this inside Rerun.</p>",
           [("rerun-6a-thin-picker-iframe-deeplink-v044.png", "Thin picker + embedded web viewer")]),
]

FOX = [
    option("F1 · Open local files", "partial",
           "<p>A run's 3 chunks open as one continuous 0–150 s timeline: stitching for free. But opening <b>two runs</b> "
           "merges them into one source (message counts double, events collide), so you can't compare runs side by side.</p>",
           [("foxglove-1a-local-files-one-run-stitched.png", "One run's chunks = one timeline"),
            ("foxglove-1b-local-files-two-runs-merged.png", "Two runs merge into one source")]),
    option("F2 · Folders and recents", "no",
           "<p>No folder browser. The recents list is just truncated file URLs. <code>--source=&lt;run folder&gt;</code> opens one "
           "whole run from the command line.</p>",
           [("foxglove-2b-desktop-file-menu-recents.png", "Recents = file URLs")]),
    option("F3 · Data Platform (docs only)", "no",
           "<p>Foxglove's real browsing (Recordings, Events, Timeline, Search, Coverage) is all <b>Data Platform</b>, which "
           "means uploading. Free is 10 GB, Pro is $20/mo, and your org already shows \"storage limit reached\". Keeping data "
           "on your own storage (Primary or Edge sites) is <b>Enterprise</b> only. Not tried: nothing was uploaded.</p>", []),
    option("F4 · A \"Run browser\" panel (our extension, ~150 lines)", "pick",
           "<p>Lists runs from a local catalog with robot, kind and has-fails filters, shows each grasp as a success/fail "
           "chip, and seeks when you click one. \"Open\" switches runs by reloading with a new link, because a panel can't "
           "change the data source itself.</p>",
           [("foxglove-4a-extension-run-browser-panel.png", "Run browser panel + plots + events + 3D"),
            ("foxglove-4b-extension-event-click-to-seek.png", "Click a fail chip → seek")]),
    option("F5 · The WebSocket server as the run picker", "partial",
           "<p>One stock Call Service button per run, or a parameter you edit, switches the run. It plays live (no "
           "scrubbing), so it's good for live cells and weak for history.</p>",
           [("foxglove-5a-ws-run-picker-buttons.png", "Run picker as WS service buttons")]),
    option("F6 · Generated layout + a catalog page with deep links", "pick",
           "<p>A generated layout JSON loads from a URL and drives Plot, State Transitions, 3D and Raw Messages. A "
           "catalog page links each run into Foxglove with that layout. True Events markers on the timeline need Data "
           "Platform.</p>",
           [("foxglove-7a-catalog-page-deep-links.png", "Catalog page → deep links"),
            ("foxglove-7b-catalog-opened-run-with-layout.png", "Opened with the generated layout")]),
]

PAGE = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rerun Foxglove Dashboard</title><style>
:root{{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--card:#fff;--line:#e4e3df;--ok:#1f7a4d;--mid:#9a6b00;--no:#a33}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe7;--mute:#9b9a94;--card:#1f1f1d;--line:#33332f;--ok:#5fc48f;--mid:#e0b04a;--no:#e07070}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1180px;margin:0 auto;padding:24px 16px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:18px;margin:34px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}}
h3{{font-size:15px;margin:22px 0 6px}} .mute{{color:var(--mute)}} code{{font-size:13px}}
.verdict{{border-left:4px solid var(--ok);padding:10px 14px;background:var(--card)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}
figure img{{width:100%;display:block}} figcaption{{font-size:12.5px;color:var(--mute);padding:6px 10px}}
.tag{{font-size:11px;font-weight:600;padding:1px 7px;border-radius:9px;border:1px solid currentColor;vertical-align:middle}}
.pick{{color:var(--ok)}} .partial{{color:var(--mid)}} .no{{color:var(--no)}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
</style></head><body>
<h1>Rerun and Foxglove as the run dashboard</h1>
<p class="mute">2026-11-30 · tried for real on 6 seeded run/1.1 runs (3 robots × 2 shifts, 60 s chunks, grasp events), plus 102 for the scale test ·
rerun 0.40 / 0.44, Foxglove via Lichtblick (its open-source fork) · nothing was uploaded, and your signed-in Foxglove was never touched</p>
<div class="verdict"><b>Rerun can be the run dashboard today. Foxglove can't, without paying or building it ourselves.</b>
<ul>
<li><b>Rerun 0.44's catalog</b> works as a run browser: a sortable, filterable table of runs with live previews; click a run and it opens in our layout; layouts switch from a drop-down; you can jump to failures. Everything stays local, with no app of ours in between. The one part we build is a run folder → .rrd converter.</li>
<li><b>Foxglove</b> is excellent on <b>one</b> run: chunks stitch into one timeline, and our generated layouts load. But its browsing (recordings, events, search) is Data Platform, which means uploading, and keeping data local is Enterprise only. Open locally, two runs merge into one source.</li>
<li><b>Recommendation:</b> Rerun catalog = the dashboard. Foxglove (the local Lichtblick web build, with our Run browser panel and generated layouts) = deep inspection of one run, and live cells over WebSocket. Our own app shrinks to <i>generating</i> things: the catalog, the converter, the layouts and the deep links.</li>
</ul></div>

<h2>Side by side</h2>
<table><tr><th></th><th>Rerun (0.44 catalog)</th><th>Foxglove (local)</th></tr>
<tr><td>Browse and filter many runs</td><td class="pick">✅ table of runs: sort, filter, cards, previews</td><td class="no">❌ only via Data Platform (upload) or our panel</td></tr>
<tr><td>Stitch a run's chunks</td><td class="partial">via the converter (same recording id)</td><td class="pick">✅ opens several MCAPs as one</td></tr>
<tr><td>Compare two runs</td><td class="pick">✅ separate recordings</td><td class="no">❌ local files merge into one source</td></tr>
<tr><td>Layouts + switching</td><td class="pick">✅ blueprints, top-bar drop-down</td><td class="pick">✅ layout JSON, layouts menu</td></tr>
<tr><td>Jump to a failure</td><td class="pick">✅ click log, or <code>#when=</code> link</td><td class="partial">our panel's chips; native Events = Data Platform</td></tr>
<tr><td>Reads our MCAP as is</td><td class="no">❌ JSON = blobs → convert</td><td class="pick">✅ plots JSON directly</td></tr>
<tr><td>Live robot</td><td class="pick">✅ data-recorder viewer (gRPC)</td><td class="pick">✅ WebSocket sink</td></tr>
<tr><td>Cost / where data lives</td><td class="pick">free, local</td><td class="partial">local free; browsing = paid cloud</td></tr></table>

<h2>Rerun: each option</h2>{''.join(RERUN)}
<h2>Foxglove: each option</h2>{''.join(FOX)}

<h2>Fixes both tools exposed (sent to the tracks)</h2>
<ul>
<li><b>Absolute time.</b> The seeded runs logged t from 0, so Foxglove shows 1969-12-31 and time-based browsing breaks. Decision: MCAP log time is always epoch ns, and relative <code>t</code> is offset by the run's start. Sent to Data Save/Load.</li>
<li><b>Degrees.</b> Rerun shows joints in radians. The converter must apply the house display units (position_deg) like the live sink does. Goes to the dashboard's converter.</li>
<li><b>/tcp in 3D.</b> Foxglove's stock 3D panel can't draw our Pose dict. Either record a Foxglove pose-shaped channel or add a converter. Sent to Save/Load to choose.</li>
<li><b>Rerun 0.40 → 0.44.</b> Registered layouts only apply in 0.44. Upgrading is a cross-repo pin change (robot_msgs, data_recorder, dashboards), since .rrd files are tied to the Rerun version.</li>
</ul>
<p class="mute">Full write-ups with verified/docs-only marks and sources: <code>reports/media/fox-rerun-2026-11-30/rerun.md</code>, <code>foxglove.md</code>; scripts in <code>rerun-scripts/</code> and <code>foxglove-kit/</code>.</p>
</body></html>"""

out = HERE / "reports" / "foxglove-rerun-as-dashboard-2026-11-30.html"
out.write_text(PAGE)
print(out)

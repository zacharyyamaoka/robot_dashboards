"""Build the Monitor-layout proposals report (2026-12-05).

Stitches the five proposal fragments (p1..p5.html, each one design lens over the same six tabs) and the joint-rate
findings into one self-contained page: reports/monitor-proposals-2026-12-05.html.

    python3 /home/bam/robot_dashboards/docs/build_monitor_proposals_report.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

REPO = Path("/home/bam/robot_dashboards")
SRC = REPO / "reports/media/monitor-proposals-2026-12-05"
OUT = REPO / "reports/monitor-proposals-2026-12-05.html"

LENSES = [
    ("p1", "Status board", "Is it OK? Verdict tiles first, detail under them."),
    ("p2", "Spatial-first", "Everything painted onto the robot in 3D."),
    ("p3", "Oscilloscope", "Aligned lanes on one time axis; the playhead drives."),
    ("p4", "Health tree", "System → subsystem → part; tree left, detail right."),
    ("p5", "Incident-centric", "Quiet until something goes wrong; jump to the moment."),
]

CSS = """
:root{--bg:#fbfaf7;--ink:#1d1d1b;--mute:#6b6a65;--pane:#eef0f3;--line:#9aa1ab;--accent:#2f6fde;--card:#fff;--rule:#e3e1db}
@media (prefers-color-scheme:dark){:root{--bg:#141517;--ink:#e8e6e1;--mute:#9a988f;--pane:#23262b;--line:#5d6570;--accent:#5b9bff;--card:#1b1d20;--rule:#2c2f34}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}h1{font-size:26px;margin:0 0 6px}
.lede{font-size:17px;max-width:820px}.mute{color:var(--mute)}
nav.lens{position:sticky;top:0;z-index:5;background:var(--bg);display:flex;gap:6px;flex-wrap:wrap;padding:10px 0;border-bottom:1px solid var(--rule)}
nav.lens button{font:inherit;border:1px solid var(--rule);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer}
nav.lens button[aria-selected=true]{border-color:var(--accent);box-shadow:inset 0 -2px 0 var(--accent)}
table.cmp{border-collapse:collapse;width:100%;margin:12px 0 24px;font-size:14px}table.cmp td,table.cmp th{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left;vertical-align:top}
section.proposal{display:none}section.proposal.on{display:block}
section.proposal h2{font-size:22px;margin:18px 0 4px}.thesis{font-size:17px;margin:0}.best{color:var(--mute);margin:4px 0 14px}
.tab{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:12px 14px;margin:12px 0}
.tab h3{margin:0 0 2px;font-size:17px}.q{margin:0 0 8px;color:var(--mute);font-style:italic}
svg.wire{width:100%;height:auto;max-width:960px;display:block;background:var(--bg);border-radius:6px}
.trade{margin:18px 0}.rate{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:12px 18px;margin-top:28px;overflow-x:auto}
.rate pre{white-space:pre-wrap}.rate table{border-collapse:collapse}.rate td,.rate th{border-bottom:1px solid var(--rule);padding:4px 8px}
"""

JS = """
const bs=[...document.querySelectorAll('nav.lens button')];
function pick(id){bs.forEach(b=>b.setAttribute('aria-selected',b.dataset.id===id));
document.querySelectorAll('section.proposal').forEach(s=>s.classList.toggle('on',s.id===id));
try{localStorage.setItem('monitor-lens',id)}catch(e){}}
bs.forEach(b=>b.onclick=()=>pick(b.dataset.id));
let s='p1';try{s=localStorage.getItem('monitor-lens')||'p1'}catch(e){}pick(s);
"""


def markdown_to_html(text: str) -> str:
    """Just enough markdown for the findings file: headings, tables, lists, code, bold."""
    out, in_list, in_code, table = [], False, False, []

    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)

    def flush_table():
        if not table:
            return
        rows = [r for r in table if not re.fullmatch(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?", r.strip())]
        cells = [[inline(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows]
        out.append("<table>" + "".join(
            "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{c}</{'th' if i == 0 else 'td'}>" for c in row) + "</tr>"
            for i, row in enumerate(cells)) + "</table>")
        table.clear()

    for line in text.splitlines():
        if line.startswith("```"):
            out.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line))
            continue
        if line.lstrip().startswith("|"):
            table.append(line)
            continue
        flush_table()
        prev = out[-1] if out else ""
        if line.strip() and not re.match(r"\s*([-*] |#)", line) and prev.endswith(("</li>", "</p>")) and (
                line.startswith(" ") or prev.endswith("</p>")):
            tag = "</li>" if prev.endswith("</li>") else "</p>"  # WHY: soft-wrapped markdown continues the item
            out[-1] = prev[: -len(tag)] + " " + inline(line.strip()) + tag
            continue
        if re.match(r"\s*[-*] ", line):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(re.sub(r'^\s*[-*] ', '', line))}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        m = re.match(r"(#{1,4}) (.*)", line)
        if m:
            level = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
        else:
            out.append("")  # a blank line ends the paragraph
    flush_table()
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def build() -> Path:
    fragments = []
    for pid, name, _ in LENSES:
        path = SRC / f"{pid}.html"
        fragments.append(path.read_text() if path.exists()
                         else f'<section class="proposal" id="{pid}"><h2>{name}</h2><p>MISSING: {path}</p></section>')
    rows = "".join(f"<tr><td><b>{i + 1} · {n}</b></td><td>{t}</td></tr>" for i, (_, n, t) in enumerate(LENSES))
    buttons = "".join(f'<button data-id="{p}">{i + 1} · {n}</button>' for i, (p, n, _) in enumerate(LENSES))
    findings = SRC / "rate-findings.md"
    rate = markdown_to_html(findings.read_text()) if findings.exists() else "<p>MISSING rate findings</p>"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Monitor layout proposals</title><style>{CSS}</style></head><body><main>
<h1>Monitor layout — five proposals</h1>
<p class="lede">The Monitor is the outside view of any robot, one of three switchable Rerun layouts (Monitor · Composed Robot · Pick Pipeline).
Same six tabs in every proposal — Overview, Behaviour Tree, System Comms, Status, Logs, Diagnostics — organised by five different ideas.
Wireframes are mock-ups of Rerun blueprints, not screenshots. <span class="mute">Builder: docs/build_monitor_proposals_report.py</span></p>
<table class="cmp"><tr><th>Lens</th><th>Organising idea</th></tr>{rows}</table>
<div class="tab"><h3>My pick: 3 · Oscilloscope as the spine, with 1's verdict row and 5's jump-to-incident</h3>
<ul><li>You already liked the oscilloscope Overview in Pick Pipeline (feedback 12-04), and it is the most Rerun-native lens:
state lanes, time series and logs all share the playhead with no workarounds.</li>
<li>Borrow from 1: one calm verdict line at the top of every tab (green/yellow/red + the gate that decided it).</li>
<li>Borrow from 5: the Logs and Overview warn-lists are the incident list, and a click jumps the playhead (TextLogView does this natively).</li>
<li>Drop as tabs, keep as ideas: 2's health-tinted links go into the Overview 3D view; 4's tree belongs in the Composed Robot layout, not here.</li>
<li>All five need the same new feed first: per-topic rates (<code>/comms/rate/*</code>), uptime/utilization, BT status, and a verdict. That small summariser is step 1 whichever lens you pick.</li></ul></div>
<nav class="lens">{buttons}</nav>
{''.join(fragments)}
<div class="rate" id="rate"><h2>Why joint data arrives at ~1 Hz, and is Rerun lazy like Foxglove?</h2>{rate}</div>
</main><script>{JS}</script></body></html>"""
    OUT.write_text(page)
    return OUT


if __name__ == "__main__":
    print(build())

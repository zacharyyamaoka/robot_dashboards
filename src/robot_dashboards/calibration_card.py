"""The calibration card: one static page of small multiples from a bam-calibration-evidence/1 record (variant V4 of the
2026-12-01 belt-calibration babble round). No viewer, no server: it prints, it emails, it opens from file://.

    python -m robot_dashboards.calibration_card evidence.json out.html

One panel per quantity (belt height, two tilts, direction, each rail): every source a dot with its expected accuracy as
whiskers (thick ±1 sigma, thin ±2 sigma), CAD at zero, the truth dashed in sim, the fused value as a band. Above them the
one-sentence answer and which source to use; below them the raw evidence (the camera's pictures, the depth frame) and
the touch-off's joint residuals per touch (the joint-space layer as bars, Zach 2026-12-01: a 3D joint-space surface
"is not going to be that simple because it's multidimensional").
"""

from __future__ import annotations

import base64
import html
import io
import math
import sys
from pathlib import Path

import numpy as np

from robot_dashboards import calibration_evidence as ce

DEG = 180 / math.pi


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(rgb[:3])


def _png(arr: np.ndarray) -> str:
    from PIL import Image  # noqa: PLC0415

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _inferno(values, low, high):
    stops = np.array([[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51],
                      [249, 140, 10], [249, 201, 50], [252, 255, 164]], float)
    s = np.clip((np.asarray(values, float) - low) / max(high - low, 1e-12), 0, 1) * (len(stops) - 1)
    i = np.minimum(s.astype(int), len(stops) - 2)
    f = (s - i)[..., None]
    return np.round(stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def panel(ev: ce.Evidence, q: ce.Quantity) -> str:
    rows = ev.against_best(q.key)
    if not rows:
        return ""
    fused = ev.fused().get(q.key)
    tv = ev.truth_value(q.key)
    vals = [c.value for c in rows] + [0.0] + ([tv] if tv is not None else [])
    lo = min(min(c.value - 2 * c.sigma for c in rows), *vals)
    hi = max(max(c.value + 2 * c.sigma for c in rows), *vals)
    pad = 0.08 * (hi - lo or 1e-9)
    lo, hi = lo - pad, hi + pad
    W, left, right, top, rh = 420, 118, 16, 26, 26
    H = top + rh * len(rows) + 34

    def X(v):
        return left + (W - left - right) * (v - lo) / (hi - lo)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(q.label)}">']
    if fused:
        out.append(f'<rect x="{X(fused.value - 2 * fused.sigma):.1f}" y="{top - 6}" width="'
                   f'{max(X(fused.value + 2 * fused.sigma) - X(fused.value - 2 * fused.sigma), 1.5):.1f}" '
                   f'height="{rh * len(rows) + 6}" class="band"/>')
    for v, cls, name in ((0.0, "cad", "CAD"), (tv, "truth", "truth")):
        if v is not None:
            out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 10}" y2="{top + rh * len(rows)}" class="{cls}"/>'
                       f'<text x="{X(v):.1f}" y="{top - 13}" class="tick {cls}t" text-anchor="middle">{name}</text>')
    for k, c in enumerate(rows):
        y = top + rh * k + rh / 2
        col = _hex(ce.colour(c.source))
        flag = c.verdict in ("check", "outlier")
        ring = _hex(ce.AMBER if c.verdict == "check" else ce.RED) if flag else col
        out.append(f'<text x="4" y="{y + 4:.1f}" class="lab">{html.escape(ev.label(c.source))}</text>')
        out.append(f'<line x1="{X(c.value - 2 * c.sigma):.1f}" x2="{X(c.value + 2 * c.sigma):.1f}" y1="{y}" y2="{y}" '
                   f'stroke="{col}" stroke-width="1.5" opacity=".55"/>')
        out.append(f'<line x1="{X(c.value - c.sigma):.1f}" x2="{X(c.value + c.sigma):.1f}" y1="{y}" y2="{y}" '
                   f'stroke="{col}" stroke-width="5" stroke-linecap="round"/>')
        out.append(f'<circle cx="{X(c.value):.1f}" cy="{y}" r="5.5" fill="{col}" stroke="{ring}" '
                   f'stroke-width="{3 if flag else 1}"><title>{html.escape(ev.label(c.source))}: '
                   f'{c.value * q.scale:+.3f} ± {c.sigma * q.scale:.3g} {q.unit}</title></circle>')
    ax = top + rh * len(rows) + 6
    out.append(f'<line x1="{left}" x2="{W - right}" y1="{ax}" y2="{ax}" class="axis"/>')
    for v in np.linspace(lo, hi, 5):
        out.append(f'<text x="{X(v):.1f}" y="{ax + 16}" class="tick" text-anchor="middle">{v * q.scale:+.2g}</text>')
    out.append("</svg>")
    flags = [c for c in rows if c.verdict in ("check", "outlier")]
    note = ("; ".join(f"{ev.label(c.source)} {abs(c.z):.1f} sigma from {ev.label(rows[0].source)}" for c in flags)
            if flags else ("all agree" if len(rows) > 1 else f"only {ev.label(rows[0].source)} measures it"))
    head = (f'<div class="ph"><b>{html.escape(q.label)}</b> <span class="u">{q.unit}, from CAD</span>'
            f'<span class="v">{"fused " + format(fused.value * q.scale, "+.2f") if fused else ""}</span></div>')
    return (f'<figure class="pan{" warn" if flags else ""}">{head}{"".join(out)}'
            f'<figcaption>{html.escape(note)}</figcaption></figure>')


def joint_bars(ev: ce.Evidence) -> str:
    t = ev.source("touch")
    if t is None or not t.raw.get("touches"):
        return ""
    rows = [r for r in t.raw["touches"] if "dq_vs_plane_rad" in r]
    if not rows:
        return ""
    names = rows[0].get("joint_names", [f"j{i}" for i in range(len(rows[0]["q_contact_rad"]))])
    label = {"revolute_3": "J1", "revolute_6": "J2", "revolute_7": "C1", "revolute_11": "W1", "revolute_14": "W2",
             "revolute_17": "W3"}
    dq = np.array([r["dq_vs_plane_rad"] for r in rows]) * DEG
    truth = np.array([r.get("sim_truth", {}).get("dq_vs_truth_rad", [np.nan] * len(names)) for r in rows]) * DEG
    m = max(float(np.nanmax(np.abs(dq))), float(np.nanmax(np.abs(truth))) if np.isfinite(truth).any() else 0, 1e-6)
    W, H, gw = 640, 170, 640 / len(names)
    out = [f'<svg viewBox="0 0 {W} {H + 30}" role="img" aria-label="joint residuals per touch">']
    mid = H / 2
    out.append(f'<line x1="0" x2="{W}" y1="{mid}" y2="{mid}" class="axis"/>')
    bw = (gw - 16) / len(rows)
    for j, n in enumerate(names):
        x0 = j * gw + 8
        for i in range(len(rows)):
            v = dq[i, j]
            hgt = (H / 2 - 8) * v / m
            out.append(f'<rect x="{x0 + i * bw:.1f}" y="{min(mid, mid - hgt):.1f}" width="{bw * .8:.1f}" '
                       f'height="{abs(hgt):.1f}" fill="{_hex(ce.colour("touch"))}"><title>{rows[i]["id"]} {label.get(n, n)}: '
                       f'{v:+.4f}°</title></rect>')
            if np.isfinite(truth[i, j]):
                ht = (H / 2 - 8) * truth[i, j] / m
                out.append(f'<line x1="{x0 + i * bw:.1f}" x2="{x0 + i * bw + bw * .8:.1f}" y1="{mid - ht:.1f}" '
                           f'y2="{mid - ht:.1f}" class="truthbar"/>')
        out.append(f'<text x="{x0 + (gw - 16) / 2:.1f}" y="{H + 20}" text-anchor="middle" class="lab">'
                   f'{label.get(n, n)}</text>')
    out.append(f'<text x="4" y="12" class="tick">±{m:.3f}°</text></svg>')
    return "".join(out)


def raw_strip(ev: ce.Evidence) -> str:
    from PIL import Image  # noqa: PLC0415

    cells = []
    d = ev.source("depth")
    if d is not None:
        p = ev.path(d.raw.get("background"))
        if p:
            cells.append(("The camera's background picture (the empty belt)", _png(np.asarray(Image.open(p)))))
        p = ev.path(d.raw.get("depth_mm"))
        if p:
            mm = np.asarray(Image.open(p)).astype(float)
            valid = mm > 0
            lo, hi = np.percentile(mm[valid], [2, 98])
            img = _inferno(hi - mm, 0, hi - lo)   # near = bright
            img[~valid] = 0
            cells.append(("Its depth frame (inferno: brighter = nearer; black = no reading)", _png(img)))
    c = ev.source("charuco")
    if c is not None:
        p = ev.path(c.raw.get("board"))
        if p:
            cells.append((f"ChArUco on the belt ({c.raw.get('corners_seen', '?')} corners, "
                          f"{c.raw.get('reprojection_rms_px', '?')} px RMS)", _png(np.asarray(Image.open(p)))))
    return "".join(f'<figure class="raw"><img src="{src}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}'
                   f"</figcaption></figure>" for cap, src in cells)


CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#d9d6ce;--card:#fff;--band:rgba(80,80,80,.10);--amber:#c98a00;--red:#c2412d}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141413;--fg:#ecebe6;--mut:#a3a29c;--line:#3a3935;--card:#1e1e1c;--band:rgba(235,235,235,.10)}}
:root[data-theme=dark]{--bg:#141413;--fg:#ecebe6;--mut:#a3a29c;--line:#3a3935;--card:#1e1e1c;--band:rgba(235,235,235,.10)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1320px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:15px;color:var(--mut);font-weight:500;margin:0 0 6px}
.answer{font-size:24px;line-height:1.3;margin:0 0 14px;max-width:1000px}
.use{border-collapse:collapse;margin:0 0 18px;font-size:14px}.use td,.use th{padding:4px 12px 4px 0;text-align:left;border-bottom:1px solid var(--line)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:12px}
figure{margin:0}.pan{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.pan.warn{border-color:var(--amber)}.ph{display:flex;gap:8px;align-items:baseline}.u{color:var(--mut);font-size:13px}.v{margin-left:auto;color:var(--mut);font-size:13px}
svg{width:100%;height:auto;display:block}.lab{fill:var(--fg);font-size:12px}.tick{fill:var(--mut);font-size:11px}
.axis{stroke:var(--line)}.band{fill:var(--band)}.cad{stroke:#969696;stroke-width:2}.truth{stroke:#af7850;stroke-width:2;stroke-dasharray:4 3}
.truthbar{stroke:#af7850;stroke-width:2.5}.cadt{fill:#969696}.trutht{fill:#af7850}
figcaption{color:var(--mut);font-size:13px;margin-top:4px}.pan.warn figcaption{color:var(--amber)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--mut);margin:8px 0 14px}.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.bars{max-width:760px}.raws{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.raw img{width:100%;border-radius:6px;border:1px solid var(--line)}
h2{font-size:17px;margin:26px 0 8px}details{margin-top:18px;color:var(--mut);font-size:13px}
@media (max-width:640px){.grid{grid-template-columns:1fr}.answer{font-size:19px}}
"""


def render(ev: ce.Evidence) -> str:
    picks = ev.recommend()
    use = "".join(f"<tr><td>{html.escape(ce.BY_KEY[p.quantity].label)}</td><td><span class='sw' style='background:"
                  f"{_hex(ce.colour(p.source))}'></span>{html.escape(ev.label(p.source))}</td><td>"
                  f"{p.value * ce.BY_KEY[p.quantity].scale:+.2f} ± {p.sigma * ce.BY_KEY[p.quantity].scale:.2g} "
                  f"{ce.BY_KEY[p.quantity].unit}</td><td>{html.escape(p.why)}</td></tr>" for p in picks)
    legend = "".join(f"<span><span class='sw' style='background:{_hex(ce.colour(s.id))}'></span>{html.escape(s.label)}</span>"
                     for s in ev.sources)
    legend += ("<span><span class='sw' style='background:#969696'></span>CAD (0)</span><span><span class='sw' "
               "style='background:var(--band);border:1px solid var(--line)'></span>fused ±2σ</span>")
    if ev.truth:
        legend += "<span><span class='sw' style='background:#af7850'></span>truth (sim, dashed)</span>"
    legend += "<span>dot = value · thick = ±1σ expected accuracy · thin = ±2σ · amber ring = &gt;2σ from the most precise</span>"
    panels = "".join(panel(ev, q) for q in ev.quantities())
    bars = joint_bars(ev)
    why = "".join(f"<li><b>{html.escape(s.label)}</b>: {html.escape(s.why_sigma)}</li>" for s in ev.sources if s.why_sigma)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Belt calibration card</title><style>{CSS}</style></head><body><main>
<h1>Belt calibration · {html.escape(ev.cell)} · {html.escape(ev.stamp_utc)}{" · simulation" if ev.sim else ""}</h1>
<p class="answer">{html.escape(ev.headline())}</p>
<table class="use"><tr><th>quantity</th><th>use</th><th>value from CAD</th><th>why</th></tr>{use}</table>
<div class="legend">{legend}</div>
<div class="grid">{panels}</div>
<h2>The raw evidence</h2><div class="raws">{raw_strip(ev)}</div>
{f'<h2>Touch-off in joint space: each touch, each joint (contact joints minus the nominal joints for the fitted plane; brown = what the arm’s hidden joint-zero errors alone would read, sim)</h2><div class="bars">{bars}</div>' if bars else ''}
<details><summary>Where each expected accuracy comes from</summary><ul>{why}</ul></details>
</main></body></html>"""


def write(evidence: str | Path, out: str | Path) -> Path:
    out = Path(out)
    out.write_text(render(ce.load(evidence)))
    return out


if __name__ == "__main__":
    print(write(sys.argv[1], sys.argv[2]))

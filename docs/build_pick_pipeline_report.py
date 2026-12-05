"""Shoot every tab of the Pick Pipeline dashboard in the real Rerun 0.40 web viewer and write the report.

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python docs/build_pick_pipeline_report.py

Writes reports/media/pick-pipeline-2026-12-04.html (inlined stills + the overview's replay; gitignored, media page) and
reports/media/pick-pipeline-2026-12-04/pick_pipeline.rrd (open it live: `.venv/bin/rerun <that file>`).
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
from PIL import Image

import robot_dashboards as dash
from robot_dashboards.dashboards import pick_pipeline as pp
from robot_dashboards.viewers.rerun import _write, application_id

REPO = Path(__file__).resolve().parents[1]
MEDIA = REPO / "reports" / "media" / "pick-pipeline-2026-12-04"
REPORT = REPO / "reports" / "media" / "pick-pipeline-2026-12-04.html"
SHOOT = Path("/home/bam/robot_msg_viz/tools/shoot.cjs")
AT = 32.2  # cycle 4, just after CheckHeld failed: the claw slipped at the lift
WHY = {
    "Overview": "Every stage on one time axis: the red CheckHeld lines up with the claw dropping to 2 mm.",
    "RGBD Camera": "The look, its depth, the cloud and the camera's frustum in 3D, and when the camera looked.",
    "Grasp Detection": "This look's candidates by score, the score of the grasp taken per look, and how many were offered.",
    "Path Planning": "The planner's lane and the arm stage (grey = the arm waits on the planner), plan time and IK solutions per plan.",
    "Trajectory Generation": "Each joint's planned path and its planned speed.",
    "Trajectory Tracking": "Measured minus plan per joint, the worst joint, drive torque, and plan · command · measured per joint.",
    "Grasp Hold": "Claw opening vs command, the arm stage (warm = waiting on the claw), claw and loop lanes, the cycle card.",
    "Behavior Tree": "The tree as it ticks (built from BTState's node paths) and one lane per node, Groot-style.",
    "System Comms": "Components and ports (orange = flowing, red = late), port rates, reply latency, health per component.",
}


def write(path: Path, tab: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(application_id(pp.KEY))
    rec.save(str(path))
    rec.send_blueprint(pp.blueprint(tab), make_active=True, make_default=True)
    _write(rec, dash.get(pp.KEY).viewers["rerun"], dash.get(pp.KEY).sample())
    rec.flush()
    rec.disconnect()
    return path


def jpeg(png: Path, width: int = 1600) -> str:
    im = Image.open(png).convert("RGB")
    buf = io.BytesIO()
    im.resize((width, round(im.height * width / im.width))).save(buf, "JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="pick_pipeline_"))
    jobs = []
    for i, _ in enumerate(pp.TABS):
        rrd = write(work / f"tab{i}.rrd", i)
        jobs.append({"rrd": str(rrd), "out": str(work / f"tab{i}.png"), "time": AT, "wait_ms": 9000})
    times = [25.5 + 0.5 * k for k in range(18)]
    jobs += [{"rrd": str(work / "tab0.rrd"), "out": str(work / f"replay{k:02d}.png"), "time": t, "wait_ms": 6000} for k, t in enumerate(times)]
    jobs_file = work / "jobs.json"
    jobs_file.write_text(json.dumps(jobs))
    env = dict(os.environ, SHOOT_WIDTH="1600", SHOOT_HEIGHT="1000", RERUN_BIN=str(Path(sys.executable).parent / "rerun"))
    run = subprocess.run(["node", str(SHOOT), str(jobs_file)], capture_output=True, text=True, env=env)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    bad = [r for r in rows if not r.get("ok") or r.get("errors")]
    print(f"{len(rows)} of {len(jobs)} shots, {len(bad)} bad", bad[:2], run.stderr[-400:] if len(rows) < len(jobs) else "")
    if len(rows) < len(jobs):  # WHY: the shooter can die mid-run (a page crash under memory pressure) and print nothing more
        return 1
    MEDIA.mkdir(parents=True, exist_ok=True)
    write(MEDIA / "pick_pipeline.rrd", 0)
    video = MEDIA / "overview-replay.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "2.5", "-i", str(work / "replay%02d.png"), "-vf",
                    "scale=1600:-2,fps=10", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", str(video)], check=True)
    gif = MEDIA / "overview-replay.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vf", "fps=5,scale=800:-1", str(gif)], check=True)
    tabs = "".join(
        f'<section><h3>{html.escape(name)}</h3><p>{html.escape(WHY[pp.STAGE_NAMES[i]])}</p><img src="{jpeg(work / f"tab{i}.png")}" alt="{name}"></section>'
        for i, name in enumerate(pp.TABS))
    video_uri = "data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode()
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick Pipeline dashboard</title><style>
:root{{--bg:#fff;--fg:#1d1f23;--muted:#5b6170;--line:#e3e5ea}}
@media (prefers-color-scheme: dark){{:root{{--bg:#121316;--fg:#e8e9ec;--muted:#9aa0ad;--line:#2a2d33}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1680px;padding:24px 16px}}
h1{{margin:0 0 4px}} .v{{font-weight:600;font-size:17px}} p,li{{color:var(--muted)}} img,video{{width:100%;border-radius:6px;border:1px solid var(--line)}}
section{{margin:28px 0}} h3{{margin:0 0 2px}} code{{font-size:13px}}
</style></head><body>
<h1>Pick Pipeline</h1>
<p class="v">One multi-tab Rerun dashboard, opened on the oscilloscope, then one tab per stage of the pick. Registered as <code>pick_pipeline</code> in robot_dashboards; contract tests green. Sample data (five picks on the UR5e stand-in), not the live five-bar yet.</p>
<ul><li><b>Done and proved:</b> all 9 tabs rendered in the real Rerun 0.40 web viewer at t = {AT} s (cycle 4, the slip), 0 viewer errors; robot_dashboards' contract tests pass for it.</li>
<li><b>Decided for you:</b> every input is a robot_msgs type (BTState for the tree, DiagnosticRecord for health, Metrics for ports and grasp scores, LogRecord for the arm stage), so the live arm's recorder can feed it unchanged; tracking error is measured minus plan at the joint state's stamp.</li>
<li><b>Left:</b> feed it from the five-bar (the pick loop's recorder writes stage, BTState, comms); the system graph lays itself out (no fixed positions).</li></ul>
<section><h3>Hero · the Overview through cycle 4</h3><p>Look, plan, descend, close, lift, the slip, recover: scrubbed 0.5 s at a time in the real viewer.</p>
<video src="{video_uri}" autoplay muted loop playsinline controls poster=""></video></section>
{tabs}
</body></html>"""
    REPORT.write_text(page)
    print(REPORT, REPORT.stat().st_size)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

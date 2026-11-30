"""The 2026-11-29 report: the composed robot viewer on E001 (every backend) and two multi-part descriptions.

    env -u VIRTUAL_ENV uv run --no-sync --directory /home/bam/robot_dashboards python docs/build_composed_robot_viewer_report.py [--no-shoot]

1. writes each page as an .rrd (blueprint inside, one per tab shown) to reports/media/composed-robot-viewer-2026-11-29/rrd/;
2. shoots them in the real Rerun 0.40 web viewer, headless (robot_msg_viz's tools/shoot.cjs starts and stops its own
   `rerun --serve-web` and Chrome), into .../shots/;
3. writes reports/composed-robot-viewer-2026-11-29.html with the stills inlined (JPEG), so the page is one file.

The per-level viewer section (round 2's V4 + V2, `rv.save_levels`): `--levels` records it first. It writes fb_cell's
levels with the shipped launcher's code, drives the real web viewer that `rv.serve` starts (docs/robot_viewer_levels/
drive.py: clicks Contents -> Servos -> a part -> back -> ...), records the session, and cuts the hero (mp4 + GIF) into
reports/media/.../levels/. Its stills are inlined; the hero is linked from reports/media/ (too big to inline).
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "robot_viewer"))

import demo_cells  # noqa: E402
import e001  # noqa: E402
from PIL import Image  # noqa: E402

from robot_dashboards import robot_viewer as rv  # noqa: E402

MAIN = Path("/home/bam/robot_dashboards")  # WHY absolute: reports live in the main checkout, even from a worktree
MEDIA = MAIN / "reports" / "media" / "composed-robot-viewer-2026-11-29"
REPORT = MAIN / "reports" / "composed-robot-viewer-2026-11-29.html"
RERUN = str(MAIN / ".venv" / "bin" / "rerun")
SHOOT = Path("/home/bam/robot_msg_viz/tools/shoot.cjs")
WIDTH, HEIGHT = 1600, 1000

SIMS = ("mujoco_twin", "mujoco_frictionless", "analytical", "kinematic")


def pages() -> list[dict]:
    """(slug, caption, how it was written): every still in the report."""
    run, order = e001.e001_run()
    pendulum = e001.BOX / "assets" / "pendulum_can11.urdf"
    fb, fb_run, fb_urdf = demo_cells.build("fb_cell")
    grip, grip_run, grip_urdf = demo_cells.build("grip_ur5e")
    out = []

    def page(slug, caption, description, data, **options):
        path = rv.save(MEDIA / "rrd" / f"{slug}.rrd", description, data, **options)
        tabs = rv.tab_names(description, data, sources=options.get("sources"))
        out.append({"slug": slug, "caption": caption, "rrd": str(path), "tabs": tabs,
                    "tab": tabs[options.get("active_tab", 0)], "tree": rv.parts_of(description).describe()})

    page("e001-all", "E001, sims vs real: the +2° step on all six backends, one plot per signal, the command once "
         "(yellow); the last plot is each backend minus the real run", pendulum, run, sources=tuple(order))
    page("e001-sims", "E001, sims vs each other: the four in-process models only (no real run, so the error plot "
         "is against the twin of record)", pendulum, run, sources=SIMS, reference="mujoco_twin")
    page("e001-twin-vs-real", "E001, calibrated twin vs real: the twin of record and the archived real response",
         pendulum, run, sources=("real", "mujoco_twin"))
    page("e001-config", "E001, the Config tab: what each backend is (from the run) and the pendulum's joint "
         "(from the URDF)", pendulum, run, sources=tuple(order), active_tab=1)
    for i, caption in enumerate(("fb_cell, tab front_right: the first composed arm's six drives, each its stock "
                                 "servo view (position with command, velocity, effort, error vs real)",
                                 "fb_cell, tab front_left: the second arm, the same stock views, no layout written",
                                 "fb_cell, tab conveyor_belt: the conveyor's stock view (belt speed first, then travel)",
                                 "fb_cell, tab overhead_camera: the camera's stock view, one panel per backend",
                                 "fb_cell, the Config tab: sources and every part's description rows")):
        page(f"fb_cell-{i}", caption, fb, fb_run, urdf=fb_urdf, active_tab=i)
    for i, caption in enumerate(("grip_ur5e, the arm's own joints: the UR5e's six servos (the real bam_ruckig "
                                 "trajectory as command)",
                                 "grip_ur5e, tab grip_0: the gripper's stock view, both fingers of every backend "
                                 "overlaid")):
        page(f"grip-{i}", caption, grip, grip_run, urdf=grip_urdf, active_tab=i)
    return out


def shoot(rows: list[dict]) -> None:
    (MEDIA / "shots").mkdir(parents=True, exist_ok=True)
    jobs = [{"rrd": r["rrd"], "out": str(MEDIA / "shots" / f"{r['slug']}.png"), "time": "end"} for r in rows]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(jobs, handle)
    env = {**os.environ, "RERUN_BIN": RERUN, "SHOOT_WIDTH": str(WIDTH), "SHOOT_HEIGHT": str(HEIGHT),
           "SHOOT_WAIT_MS": "15000"}  # fmt: skip
    done = subprocess.run(["node", str(SHOOT), handle.name], capture_output=True, text=True, env=env, timeout=900)
    for line in done.stdout.splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            print(("OK  " if row["ok"] and not row["errors"] else "BAD ") + Path(row["out"]).name, row["errors"])
    if done.returncode:
        raise SystemExit(done.stderr)


def inline(png: Path, width: int = 960, quality: int = 42) -> str:
    # WHY 960 px at q42 (was 1200 at q60): the per-level section's stills had to fit under the 1.2 MB preview limit
    image = Image.open(png).convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


LEVELS = MEDIA / "levels"
LEVEL_STILLS = [
    ("01-contents", "Contents: every level twice, by part type → part (Cell, Arms, Servos (12), Cameras, Conveyors), then "
     "the description tree. Each entry is a link to that level's recording."),
    ("02-servo-l1-front-left", "Clicked Servos › l1 · front_left: the servo page (application servo_page) on that "
     "servo's own recording. Every source on each plot, the command once; real's driver fault at 2.6 s in the health "
     "lane, the derived state changes and the reset request and answer in the event stream; settings as read back; "
     "the contract and its utilities."),
    ("03-camera", "← back, then Cameras › overhead_camera: the camera/rgb page, every source's frames side by side in one "
     "view; the exposure configure and its read-back in the event stream and settings."),
    ("04-arm-front-left", "← back, then Arms › front_left: the arm's recording opens on its own page (▣ arm, V2's first "
     "tab): every servo's tracking error, and every part's health, events and diagnostics gathered, the entity path "
     "naming whose."),
    ("05-arm-tab-l1", "The arm recording's l1 tab: the same servo page, rooted at /part/l1 inside the arm's recording."),
]


def read_result(path: Path) -> dict:
    """drive.py's JSON (the launcher prints its serving lines before it)."""
    text = path.read_text()
    return json.loads(text[text.index("{\n"):]) if not text.startswith("{") else json.loads(text)


def record_levels() -> dict:
    """fb_cell's levels, driven in the real web viewer through the shipped serve(); the hero cut from the recording."""
    sys.path.insert(0, str(REPO / "docs" / "robot_viewer_levels"))
    import drive  # noqa: E402
    import levels as launcher  # examples/robot_viewer/levels.py  # noqa: E402

    description, run, urdf = demo_cells.build("fb_cell")
    folder = Path.home() / ".cache" / "robot_viewer" / "fb_cell"
    rv.save_levels(folder, description, run, channels=launcher.synthetic_channels(description, run), urdf=urdf)
    job = json.loads((LEVELS / "hero-job.json").read_text())
    result = drive.drive(folder, job)
    (LEVELS / "hero-result.json").write_text(json.dumps(result, indent=1))
    return result


HERO_SECONDS = 20.0  # WHY a speed-up, stated on the page: the headless software rasterizer takes ~2 min for the path


def hero_speed(result: dict) -> float:
    marks = dict(result["marks"])
    return max(1.0, round((marks["end"] - marks["start"]) / HERO_SECONDS))


def cut_hero(result: dict) -> None:
    marks = dict(result["marks"])
    video = result["video"]
    start, end = marks["start"], marks["end"]
    speed = hero_speed(result)
    mp4, gif = LEVELS / "hero.mp4", LEVELS / "hero.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", video,
                    "-vf", f"setpts=PTS/{speed},scale=1280:-2", "-r", "15", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "28", "-an", str(mp4)], check=True)  # fmt: skip
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=6,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                    str(gif)], check=True)  # fmt: skip
    first = Image.open(LEVELS / "shots" / "01-contents.png").convert("RGB")
    first.resize((1280, 800)).save(LEVELS / "hero-poster.jpg", "JPEG", quality=70)


def levels_section() -> str:
    result = read_result(LEVELS / "hero-result.json")
    stills = "\n".join(
        f'<figure id="lv-{slug}"><img src="{inline(LEVELS / "shots" / (slug + ".png"), 1100, 50)}" alt="{html.escape(cap)}">'
        f"<figcaption>{html.escape(cap)}</figcaption></figure>" for slug, cap in LEVEL_STILLS)  # fmt: skip
    handles = " → ".join(html.escape(h) for h in result.get("handles", []))
    return (LEVEL_TEMPLATE.replace("<!--STILLS-->", stills).replace("<!--HANDLES-->", handles)
            .replace("<!--SPEED-->", f"{hero_speed(result):g}")
            .replace("<!--ERRORS-->", html.escape("; ".join(e.split("\n")[0] for e in result.get("errors", [])) or "none")))


LEVEL_TEMPLATE = (REPO / "docs" / "robot_viewer_levels" / "report_section.html").read_text() \
    if (REPO / "docs" / "robot_viewer_levels" / "report_section.html").exists() else ""


def main(argv: list[str]) -> int:
    if "--levels" in argv:
        cut_hero(record_levels())
    elif "--cut" in argv:
        cut_hero(read_result(LEVELS / "hero-result.json"))
    rows = pages()
    if "--no-shoot" not in argv:
        shoot(rows)
    (MEDIA / "pages.json").write_text(json.dumps(rows, indent=1))
    body = (REPO / "docs" / "composed_robot_viewer_report.html").read_text()
    figures = "\n".join(
        f'<figure id="{r["slug"]}"><img src="{inline(MEDIA / "shots" / (r["slug"] + ".png"))}" alt="{html.escape(r["caption"])}">'
        f'<figcaption>{html.escape(r["caption"])} <span class="tabs">tabs: {" · ".join(map(html.escape, r["tabs"]))}'
        f'</span></figcaption></figure>' for r in rows)  # fmt: skip
    trees = {r["slug"].split("-")[0]: r["tree"] for r in rows}
    body = body.replace("<!--FIGURES-->", figures)
    body = body.replace("<!--LEVELS-->", levels_section() if (LEVELS / "hero-result.json").exists() else "")
    for key, text in trees.items():
        body = body.replace(f"<!--TREE:{key}-->", html.escape(text))
    REPORT.write_text(body)
    print(f"{REPORT} {REPORT.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

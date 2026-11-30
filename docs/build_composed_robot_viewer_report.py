"""The 2026-11-29 report: the composed robot viewer on E001 (every backend) and two multi-part descriptions.

    env -u VIRTUAL_ENV uv run --no-sync --directory /home/bam/robot_dashboards python docs/build_composed_robot_viewer_report.py [--no-shoot]

1. writes each page as an .rrd (blueprint inside, one per tab shown) to reports/media/composed-robot-viewer-2026-11-29/rrd/;
2. shoots them in the real Rerun 0.40 web viewer, headless (robot_msg_viz's tools/shoot.cjs starts and stops its own
   `rerun --serve-web` and Chrome), into .../shots/;
3. writes reports/composed-robot-viewer-2026-11-29.html with the stills inlined (JPEG), so the page is one file.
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


def inline(png: Path, width: int = 1200) -> str:
    image = Image.open(png).convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=60, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def main(argv: list[str]) -> int:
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
    for key, text in trees.items():
        body = body.replace(f"<!--TREE:{key}-->", html.escape(text))
    REPORT.write_text(body)
    print(f"{REPORT} {REPORT.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

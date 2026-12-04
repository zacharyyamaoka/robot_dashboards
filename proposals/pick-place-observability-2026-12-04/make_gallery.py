"""Build the babble gallery spec from the real Rerun renders (build.py's shots + frames.py's hero replays).

    python3 make_gallery.py SHOTS_DIR SPEC_OUT
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import VARIANTS  # noqa: E402


def jpeg(png: Path, width: int = 1400, quality: int = 72) -> str:
    im = Image.open(png).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def mp4(frames: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hero.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "1.25", "-i", str(frames / "%02d.png"),
                        "-vf", "scale=1280:-2,fps=10", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", str(out)], check=True)
        return "data:video/mp4;base64," + base64.b64encode(out.read_bytes()).decode()


CSS = """<style>
.rr{width:1400px;max-width:100%;font:13px/1.3 system-ui,sans-serif;background:#0d0d0d;color:#ddd;border-radius:6px;overflow:hidden}
.rr .bar{display:flex;gap:2px;padding:6px;background:#161616;flex-wrap:wrap}
.rr button{all:unset;cursor:pointer;padding:5px 10px;border-radius:4px;color:#aaa;border:1px solid #333}
.rr button:hover{color:#fff;border-color:#777}
.rr img{display:none;width:100%;height:auto}
.rr img.s-t0{display:block}
%s
</style>"""


# WHY groups: the walkthrough allows five steps; V1 has seven tabs, so its three motion tabs share one step (every
# button still works: it opens the step that shows its tab)
GROUPS = {"v1": [[0], [1], [2, 3, 4], [5], [6]]}


def groups(key: str, names) -> list[list[int]]:
    return GROUPS.get(key, [[i] for i in range(len(names))])


def preview(key: str, names: tuple[str, ...], shots: Path) -> str:
    rules = []
    for g, members in enumerate(groups(key, names)):
        rules.append(f'[data-story-state="t{g}"] .rr img{{display:none}}')
        if len(members) > 1:  # WHY side by side: stacked, the step is 3x taller and the shell shrinks the whole tile to fit it
            rules.append(f'[data-story-state="t{g}"] .rr .imgs{{display:grid;grid-template-columns:repeat({len(members)},minmax(0,1fr));gap:4px}}')
        for i in members:
            rules.append(f'[data-story-state="t{g}"] .rr img.s-t{i}{{display:block}}')
            rules.append(f'[data-story-state="t{g}"] .rr button.b-t{i}{{background:#2b4a6e;color:#fff;border-color:#4c7ab0}}')
    css = CSS.replace("%s", "\n".join(rules))
    step_of = {i: g for g, members in enumerate(groups(key, names)) for i in members}
    buttons = "".join(f'<button class="b-t{i}" data-story-to="t{step_of[i]}">{n}</button>' for i, n in enumerate(names))
    imgs = "".join(f'<img class="s-t{i}" alt="{key} tab {n}" src="{jpeg(shots / f"{key}_{i}.png")}">' for i, n in enumerate(names))
    return f'{css}<div class="rr"><div class="bar">{buttons}</div><div class="imgs">{imgs}</div></div>'


CAPTIONS = {
    "v1": ["Overview: the cell, the look, this cycle's card, then the arm-stage lane and every component's lane.",
           "Grasping: the look, this look's candidate scores, the chosen score per look, the claw.",
           "Planning: the pose in 3D beside the planner's result lane (red = no IK, retried), its time and IK count.",
           "Trajectory: planned vs measured TCP speed over the joints' plan and command.",
           "Tracking: measured − plan per joint, then each joint's plan · command · measured.",
           "Behaviour tree: the tree as it ticks (CheckHeld red, Recover running) over Groot-style per-leaf lanes.",
           "Comms: components and ports (orange = flowing), port rates, the bus's reply latency, health."],
    "v2": ["Task: TRYING TO (the BT's active leaf, the tree, its lanes) | DOING (the arm's stage, the 3D arm, the stage lane).",
           "Motion: planned speed, planner result and time | measured speed, tracking error, joints.",
           "Grasp: what it chose (the look, candidate scores) | what it closed on (claw gap, outcome, card).",
           "System: what comms should be | the measured rates, latency and health."],
    "v3": ["Now: the 3D arm big; the active BT node beside what the arm is doing, the camera, the last 4 s of stage, the claw.",
           "This cycle: the card, grasp scores and plan time, then one cycle of BT lanes, stage and tracking error.",
           "Session: outcome lane for the whole run, held rate · funnel · time split, every outcome and warning."],
    "v4": ["Scope: ① BT intent ② arm stage ③ arm/claw commands ④ planner ⑤ worst tracking ⑥ claw ⑦ comms, one time axis.",
           "3D + camera: the spatial views full size, with the cycle card.",
           "Signals: TCP speed, tracking, claw, planner time, port rate, latency in a grid."],
    "v5": ["Why picks fail: the funnel, held rate and attempts/min, the whole run's outcomes, every outcome and its card.",
           "Look + grasp: the look and its candidates, chosen score over the session.",
           "Plan + reach: planner result and time over the run, tracking error, the 3D arm.",
           "Close + hold: claw measured vs command, the stage and the outcome over the whole run, the card.",
           "Plumbing: the BT and its lanes; the system graph, health and latency."],
}

META = {
    "v1": dict(name="Stage Tabs", accent="#4c78a8",
               thesis="One tab per pipeline stage you listed (grasp, plan, trajectory, tracking, BT, comms) behind an overview.",
               bestWhen="You know which layer you suspect and want its full evidence on one page.",
               losesWhen="The fault crosses layers (a BT failure caused by a claw slip): you flip tabs and line up times in your head.",
               decisions=[("Tabs", "one per stage, in pipeline order"), ("First tab", "3D + camera + card over the stage and component lanes"),
                          ("Intent vs actual", "inside each stage tab (plan vs measured, chosen vs held)")],
               keep=["one tab per stage", "Comms tab with the live graph", "BT tab: tree over Groot lanes"]),
    "v2": dict(name="Mirror", accent="#e45756",
               thesis="Every tab splits left = what it is trying to do, right = what it is actually doing, per layer.",
               bestWhen="The question is always 'did it do what it meant to?' and you want that split everywhere.",
               losesWhen="A layer has no clean intent/actual pair (comms, grasp quality) and one side is filler.",
               decisions=[("Tabs", "by layer: task, motion, grasp, system"), ("Split", "trying to | doing, same row heights"),
                          ("New paths", "/intent and /actual one-line cards from the BT leaf and the arm stage")],
               keep=["trying to | doing cards", "BT tree beside the 3D arm", "planned | measured speed"]),
    "v3": dict(name="Zoom Levels", accent="#54a24b",
               thesis="Tabs by time scale: Now (live, what is it doing this second), This cycle, Session.",
               bestWhen="The arm runs all day and you glance at it: Now answers at a glance, Session says if it is getting better.",
               losesWhen="You need a layer's full detail (comms, trajectory generation): no tab owns it.",
               decisions=[("Tabs", "now · this cycle · session"), ("Now", "big 3D, active BT node beside the arm's stage, a 4 s stage window"),
                          ("Session", "outcome lane, funnel, held rate, time split, events")],
               keep=["Now tab", "Session tab", "This cycle: BT lanes over stage over tracking"]),
    "v4": dict(name="Oscilloscope", accent="#f58518",
               thesis="One master tab stacks every layer as a lane on ONE time axis, intent at the top, plumbing at the bottom.",
               bestWhen="The fault crosses layers: the red CheckHeld sits directly above the claw dropping to 2 mm.",
               losesWhen="On a laptop screen: ten BT lanes and six more rows are tight; the 3D arm is small.",
               decisions=[("Master tab", "7 rows ①–⑦ on one cursor-relative window"), ("Spatial", "a side column, full size one tab away"),
                          ("Drill-down", "a grid of the raw signals")],
               keep=["the ①–⑦ scope stack", "intent on top, plumbing at the bottom", "signals grid"]),
    "v5": dict(name="Failure Funnel", accent="#b279a2",
               thesis="Open on why picks fail (funnel, outcomes), then one tab per place a pick can fail, in funnel order.",
               bestWhen="You review a session to decide what to fix next.",
               losesWhen="You want to see what it is doing right now: the first tab is statistics.",
               decisions=[("First tab", "funnel · held rate · outcome lane · events"), ("Tabs", "look+grasp → plan+reach → close+hold → plumbing"),
                          ("Time range", "whole run on every lane, not a window")],
               keep=["funnel + outcome lane first", "tabs in funnel order", "whole-run lanes"]),
}

REQS = [
    ("fr1", "Intent vs actual at a glance", 25, "Your words: what the robot is trying to do vs what it is actually doing.",
     "The trying-to and doing evidence sit together, on one time axis or side by side.",
     ("Intent and outcome live on different tabs.", "Paired inside some tabs.", "Paired on the first tab, on one axis.")),
    ("fr2", "Live: what it is doing now", 20, "Once it is always running you want to introspect it at any moment (your point 7, and the stage lane you like).",
     "The first tab answers 'what is it doing this second' without a click.",
     ("First tab is statistics.", "First tab shows state, small.", "First tab is the live state, big.")),
    ("fr3", "Covers all six layers", 20, "Grasping, path planning, trajectory generation, tracking, BT, comms each need a home.",
     "Each layer has a view you can reach in one click.", ("Two or more layers missing.", "One layer missing or squeezed.", "Every layer owns a view.")),
    ("fr4", "From a failed pick to the layer that broke", 15, "Raising the 15 % held rate needs to know where each failure started.",
     "From a red outcome, the responsible layer is visible within one click.",
     ("Outcome only.", "Outcome plus a hint, layers elsewhere.", "Failure lines up with its cause on screen.")),
    ("fr5", "Grows into one robot_dashboards dashboard", 10, "It must become one registered dashboard over the standard recorder paths.",
     "Stock views, data_recorder/1 paths plus a few named additions.", ("Needs a custom viewer.", "Needs several new derived paths.", "Stock views over the standard paths.")),
    ("fr6", "Calm first glance", 10, "Your calm-UI rule: one answer first, detail on demand.",
     "The first tab reads in a few seconds at 1600×1000.", ("Cramped or noisy.", "Readable with effort.", "Reads at a glance.")),
]

SCORES = {  # variant: fr -> (score, evidence, confidence)
    "v1": {"fr1": (3, "Overview has stage + component lanes but no BT intent; plan-vs-measured lives on Trajectory/Tracking tabs.", "high"),
           "fr2": (4, "Overview: 3D, camera, card, stage lane and component lanes around the playhead.", "high"),
           "fr3": (5, "Seven tabs, one per layer you listed, each rendered with data.", "high"),
           "fr4": (3, "The card says 'slipped at lift'; finding the claw drop means opening Grasping.", "high"),
           "fr5": (5, "Stock views only; adds /bt, /system, /plan, /tracking prefixes.", "high"),
           "fr6": (4, "Overview is calm; seven tabs is a lot of chrome.", "medium")},
    "v2": {"fr1": (5, "Every tab is literally trying-to | doing; Task tab pairs the BT leaf with the arm stage.", "high"),
           "fr2": (4, "Task tab shows the active leaf, the 3D arm and the stage lane.", "high"),
           "fr3": (3, "Trajectory generation and tracking share Motion; grasp quality is thin.", "high"),
           "fr4": (3, "CheckHeld red and the claw drop are on different tabs.", "high"),
           "fr5": (4, "Needs /intent and /actual derived cards on top of stock paths.", "high"),
           "fr6": (3, "Six panes per tab; some halves are filler (System's 'expected').", "medium")},
    "v3": {"fr1": (4, "Now tab puts the active BT node beside what the arm is doing; This cycle stacks BT lanes over stage.", "high"),
           "fr2": (5, "Now is the first tab: big 3D, active node, camera, last 4 s of stage, claw.", "high"),
           "fr3": (3, "No comms/system graph tab; trajectory generation only via tracking.", "high"),
           "fr4": (4, "Session: outcome lane + every outcome; This cycle lines BT lanes over the stage.", "medium"),
           "fr5": (5, "Stock views over the shared paths.", "high"),
           "fr6": (4, "Three tabs, each with one job.", "medium")},
    "v4": {"fr1": (5, "BT intent lanes sit directly above the arm stage, commands, tracking, claw and comms on one axis.", "high"),
           "fr2": (4, "Scope is the first tab, a 10 s window around now; the 3D arm is a side column.", "high"),
           "fr3": (4, "Every layer is a row; the system graph is missing (rates only in Signals).", "high"),
           "fr4": (4, "CheckHeld FAILURE lines up with the claw dropping to 2 mm on the same screen.", "high"),
           "fr5": (5, "Stock StateTimeline/TimeSeries views over the shared paths.", "high"),
           "fr6": (3, "Dense: ten BT lanes take a third of the height; planner and comms rows are thin.", "high")},
    "v5": {"fr1": (2, "Intent is never beside actual; the funnel is outcome-only.", "high"),
           "fr2": (2, "First tab is session statistics.", "high"),
           "fr3": (4, "Every layer has a tab except trajectory generation.", "medium"),
           "fr4": (5, "Opens on outcomes; tabs follow the funnel to the failing stage.", "medium"),
           "fr5": (4, "Rerun bar charts have no category labels, so the funnel needs a legend card.", "high"),
           "fr6": (4, "Whole-run lanes read calmly; bar labels missing.", "medium")},
}


def main() -> int:
    shots, spec_out = Path(sys.argv[1]), Path(sys.argv[2])
    variants = []
    for key, (_, names) in VARIANTS.items():
        m = META[key]
        variants.append({
            "id": key, "name": m["name"], "thesis": m["thesis"], "accent": m["accent"], "bestWhen": m["bestWhen"],
            "losesWhen": m["losesWhen"], "decisions": [{"label": a, "value": b} for a, b in m["decisions"]],
            "keepParts": m["keep"],
            "proof": [f"All {len(names)} tabs rendered in the real Rerun 0.40 web viewer (headless Chrome, 1600×1000, playhead t = 32.2 s, cycle 4 just after the slip)."],
            "scores": {fr: {"score": s, "evidence": e, "confidence": c} for fr, (s, e, c) in SCORES[key].items()},
            "gateResults": {"g1": {"pass": True, "evidence": "GraphView, StateTimelineView, TimeSeriesView, TextDocument/Log, BarChart, Spatial2D/3D only."},
                            "g2": {"pass": True, "evidence": "Blueprint lives in robot_dashboards/proposals; robot_msgs untouched."},
                            "g3": {"pass": True, "evidence": "Reads the one shared recording written by _fixture.py."}},
            "previewLabel": "the real Rerun tabs: click one",
            "story": {"title": "Tabs", "steps": [{"label": " + ".join(names[i] for i in members),
                                                  "caption": " ".join(CAPTIONS[key][i] for i in members), "state": f"t{g}",
                                                  "target": f".b-t{members[0]}"} for g, members in enumerate(groups(key, names))]},
            "preview": preview(key, names, shots / "shots"),
            "media": [{"label": "Replay through cycle 4 (the slip)",
                       "caption": "First tab, scrubbed 1 s at a time through cycle 4: look, plan, descend, close, lift, the slip, recover.",
                       "html": f'<video src="{mp4(shots / "frames" / key)}" muted loop autoplay playsinline controls style="width:100%"></video>'}],
        })
    spec = {
        "schemaVersion": 3, "title": "Pick and Place dashboard: five layouts", "kicker": "robot_dashboards · /babble 5 · 2026-12-04",
        "brief": ("One multi-tab Rerun Pick and Place dashboard to see what the robot is trying to do vs what it is doing, across "
                  "grasping, path planning, trajectory generation, tracking, the behaviour tree and comms, live while it runs. "
                  "All five read the same recording: five pick cycles (held, air close, held, slipped at lift, held) on the UR5e "
                  "stand-in, shaped like today's five-bar logs."),
        "count": 5, "defaultId": "v4",
        "defaultWhy": ("Oscilloscope 85 and Zoom Levels 82 are co-leaders (within 3 points), so the call is fragile. Oscilloscope wins on "
                       "intent vs actual (the red CheckHeld sits directly above the claw drop). Zoom Levels wins on 'what is it doing now'. "
                       "Splice: V3's Now and Session tabs around V4's Scope as the cycle tab, plus V1's per-stage tabs for drill-down."),
        "decisionHinge": ("FR1 vs FR2. Move 10 points from 'intent vs actual' to 'live now' and Zoom Levels leads 84 to 83. Which do you look "
                          "at more: the live arm, or why the last pick failed?"),
        "invariants": ["Same recording, same playhead (t = 32.2 s), same 1600×1000 viewport for every tab.",
                       "Stock Rerun 0.40 views; lives in robot_dashboards, never robot_msgs.",
                       "Entity paths: data_recorder/1 plus /stage, /bt, /system, /grasp, /plan, /traj, /tracking, /session."],
        "boundary": ("Real Rerun renders of each layout over SIMULATED data (a UR5e stand-in, numbers shaped like today's logs). "
                     "Not wired to the live recorder, the BT engine or like_keras yet."),
        "axes": [
            {"name": "Tabs organised by", "values": ["pipeline stage (V1)", "trying to | doing (V2)", "time scale (V3)", "one master scope (V4)", "failure funnel (V5)"]},
            {"name": "First tab", "values": ["overview (V1)", "task mirror (V2)", "now (V3)", "scope (V4)", "why picks fail (V5)"]},
            {"name": "Time window", "values": ["10 s around now (V1, V2, V4)", "4 s now / one cycle (V3)", "whole run (V5)"]},
        ],
        "requirements": [{"id": i, "name": n, "weight": w, "why": why, "passCondition": p,
                          "anchors": {"1": a[0], "3": a[1], "5": a[2]}} for i, n, w, why, p, a in REQS],
        "hardGates": [{"id": "g1", "name": "Stock Rerun views only", "why": "A custom panel needs a custom viewer build everyone must run."},
                      {"id": "g2", "name": "Lives in robot_dashboards", "why": "Your rule: only per-type views belong in robot_msgs."},
                      {"id": "g3", "name": "One shared recording", "why": "So only the layout differs between variants."}],
        "variants": variants,
    }
    spec_out.write_text(json.dumps(spec, indent=1))
    tot = {k: sum(w * SCORES[k][i][0] / 5 for i, _, w, *_ in REQS) for k in SCORES}
    print(tot)
    return 0


if __name__ == "__main__":
    sys.exit(main())

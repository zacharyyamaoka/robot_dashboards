"""The babble deck for the 2026-11-29 robot-viewer navigation round: writes gallery-spec.json, then builds and checks it.

    python3 /home/bam/robot_dashboards/docs/proposals/robot-viewer-2026-11-29/make_gallery.py

Stills are the real Rerun 0.40 web viewer, headless (drive.cjs), converted to WebP into the gitignored
reports/media/robot-viewer-2026-11-29/web/, so the page stays a small text file. Criteria and gates below were written
before the five were built; the scores after every variant was built, driven and shot.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GALLERY = Path("/home/bam/.claude-bam/skills/babble/scripts/gallery.py")
OUT = Path("/home/bam/robot_dashboards/reports/robot-viewer-proposals-2026-11-29.html")
MEDIA = Path("/home/bam/robot_dashboards/reports/media/robot-viewer-2026-11-29")
M = "media/robot-viewer-2026-11-29/web"
SPEC = HERE / "gallery-spec.json"
SOURCE = (HERE / "build.py").read_text()
VIEWS = (HERE / "contract_views.py").read_text()

CSS = """<style>
.rv{font:13px/1.4 system-ui,sans-serif;color:#e8e8ea;background:#111;border-radius:8px;overflow:hidden}
.rv img{display:block;width:100%;height:auto}
.rv .st{display:none}.rv .chips{display:flex;gap:6px;padding:8px;flex-wrap:wrap;background:#1b1b1f}
.rv button{font:inherit;padding:4px 10px;border-radius:14px;border:1px solid #555;background:#26262b;color:#eee;cursor:pointer}
.prototype:not([data-story-state]) .st.s1,.prototype[data-story-state=s1] .st.s1,.prototype[data-story-state=s2] .st.s2,
.prototype[data-story-state=s3] .st.s3{display:block}
.prototype:not([data-story-state]) button[data-story-to=s1],.prototype[data-story-state=s1] button[data-story-to=s1],
.prototype[data-story-state=s2] button[data-story-to=s2],.prototype[data-story-state=s3] button[data-story-to=s3]
{background:#3b5bdb;border-color:#748ffc}
.row3{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;background:#111}
.row2{display:grid;grid-template-columns:repeat(2,1fr);gap:4px;background:#111}
.row3 figure,.row2 figure{margin:0}.row3 figcaption,.row2 figcaption{font:12px system-ui;color:#bbb;padding:4px}
.row3 img,.row2 img{width:100%;display:block}
pre.code{margin:0;padding:12px;background:#0d0d10;color:#dfe3ea;font:11.5px/1.45 ui-monospace,monospace;
white-space:pre-wrap;max-height:620px;overflow:auto}
</style>"""


def web(name: str) -> str:
    return f"{M}/{name}.webp"


def to_webp() -> None:
    """Every still -> WebP (q 82) beside it, for the deck."""
    out = MEDIA / "web"
    out.mkdir(parents=True, exist_ok=True)
    for png in sorted((MEDIA / "shots").glob("*.png")):
        target = out / f"{png.stem}.webp"
        if not target.exists() or target.stat().st_mtime < png.stat().st_mtime:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(png), "-c:v", "libwebp", "-quality", "82",
                            str(target)], check=True)  # fmt: skip


def preview(steps: list[tuple[str, str]]) -> str:
    imgs = "".join(f'<img class="st s{i}" src="{web(n)}" alt="{html.escape(label)}" loading="eager">'
                   for i, (n, label) in enumerate(steps, start=1))
    chips = "".join(f'<button data-story-to="s{i}">{html.escape(label)}</button>'
                    for i, (_, label) in enumerate(steps, start=1))
    return f'{CSS}<div class="rv">{imgs}<div class="chips">{chips}</div></div>'


def stills(label: str, caption: str, names: list[tuple[str, str]]) -> dict:
    cls = "row2" if len(names) <= 2 else "row3"
    figs = "".join(f'<figure><img src="{web(n)}" alt="{html.escape(c)}"><figcaption>{html.escape(c)}</figcaption>'
                   f"</figure>" for n, c in names)
    return {"label": label, "caption": caption, "html": f'{CSS}<div class="{cls}">{figs}</div>'}


def code(label: str, caption: str, *functions: str, source: str = SOURCE) -> dict:
    parts = []
    for name in functions:
        match = re.search(rf"^(def {name}\(.*?)(?=^\S)", source, re.S | re.M) or \
            re.search(rf"^({name} *[:=].*?)(?=^\S)", source, re.S | re.M)  # fmt: skip
        assert match, name
        parts.append(match.group(1).rstrip())
    return {"label": label, "caption": caption, "html": f'{CSS}<pre class="code">{html.escape(chr(10).join(parts))}</pre>'}


def text(label: str, caption: str, body: str) -> dict:
    return {"label": label, "caption": caption, "html": f'{CSS}<pre class="code">{html.escape(body)}</pre>'}


def story(title: str, steps: list[tuple[str, str]]) -> dict:
    return {"title": title, "steps": [{"label": label, "caption": caption, "state": f"s{i}",
                                       "target": f'button[data-story-to="s{i}"]'}
                                      for i, (label, caption) in enumerate(steps, start=1)]}


def score(s: int, evidence: str, confidence: str) -> dict:
    return {"score": s, "evidence": evidence, "confidence": confidence}


def pages() -> dict:
    return stills("The type pages it navigates (identical in all five)",
                  "One page per type, each launched alone: camera = the REAL D435 twin from like_keras's station; "
                  "hyperspectral = robot_models' ideal camera; conveyor, gripper synthetic; E001 = the servo page on the "
                  "real arm and five backends with E002's diagnostics and logs.",
                  [("alone-camera", "camera/rgbd · link_camera (real twin run)"),
                   ("alone-hyperspectral", "camera/hyperspectral · sorting_camera"),
                   ("alone-conveyor", "conveyor · belt (synthetic)"), ("alone-gripper", "gripper (synthetic)"),
                   ("e001-servo", "servo · E001: real arm + 5 backends (real)"),
                   ("alone-arm", "arm · right_arm launched alone")])


def same_page(inside: str, label: str) -> dict:
    return stills("Launch at any level: the same page alone and inside the cell",
                  "Left: build.py writes only the right elbow's subtree and opens its page. Right: the same page reached "
                  "inside this proposal's cell viewer. Same views, same paths, same data.",
                  [("alone-servo", "right_arm › elbow launched alone"), (inside, label)])


GATES = {
    "g1": {"pass": True, "evidence": "build.py only writes .rrd files; nothing opens a bus. The real data was captured "
                                     "once from like_keras's no-device station (BAM_LANE_NO_DEVICES=1)."},
    "g2": {"pass": True, "evidence": "Every still is the stock Rerun 0.40 web viewer on the saved .rrd(s), headless, "
                                     "0 viewer errors, no panic (drive.cjs JSON lines)."},
    "g3": {"pass": True, "evidence": "robot_models is not edited; robot_dashboards imports it read-only "
                                     "(PYTHONPATH) for Contract keys and Ideal parts' answers."},
}

VARIANTS = [
    {
        "id": "v1", "name": "Type shelves", "accent": "#4c8dff",
        "thesis": "The top tab row is the part types (Cell · Arms · Stations · Groups · Servos (13) · Cameras (5) · "
                  "Grippers · Conveyors · Encoders); each shelf is a tab row of its parts; every tab is a full page.",
        "bestWhen": "You think 'show me the cameras', then pick one: Zach's V1 grouping, two clicks to any part.",
        "losesWhen": "You want to walk the tree (right_arm, then its elbow): an arm is only an 'Arms' tab, its parts "
                     "live on other shelves.",
        "decisions": [
            {"label": "Navigation", "value": "nested Tabs: type, then part (V1 of round 1)"},
            {"label": "Too many tabs", "value": "two rows; the busiest (Servos, 13) scrolls with Rerun's ◂ ▸"},
            {"label": "Page declared", "value": "robot_dashboards PAGES[Contract.key] (a function per type)"},
        ],
        "keepParts": ["type shelf row with counts", "PAGES keyed by Contract.key", "part (arm) tab titles"],
        "steps": [("v1-servos-scrolled", "Servos (13), scrolled"), ("v1-link-camera", "Cameras › link_camera (real)"),
                  ("v1-open", "Cell shelf")],
        "story": [("Servos (13), scrolled", "Top row: the types with counts. Servos' 13 tabs overflow the second row; "
                                            "Rerun's ▸ arrow scrolls it. Every servo page is the same page, its own "
                                            "data."),
                  ("Cameras › link_camera", "The REAL D435 twin from like_keras's station: frames, the configure to "
                                            "4 ms in the event stream, settings as read back, its contract."),
                  ("Cell shelf", "The first shelf is the cell's own page: 3D, every servo's tracking error, every "
                                 "part's health, the whole cell's event stream.")],
        "media": lambda: [same_page("v1-servo-elbow", "Servos › elbow · right_arm inside V1"), pages(),
                          code("How the page is chosen", "One function per Contract key; the shelves come from "
                               "by_type(); nothing per robot.", "page", "PAGES", "_shelves", "v1_type_shelves")],
        "scores": {
            "fr1": score(3, "Type → part is native (2 clicks, measured). The tree only shows as arm/station pages that "
                            "aggregate their parts; no tab path follows the tree.", "high"),
            "fr2": score(5, "Every page has streams, status+health timeline, events, diagnostics+logs, settings and "
                            "about (stills).", "high"),
            "fr3": score(4, "Alone-vs-inside stills match; but an arm's page sits on 'Arms', so opening an arm alone "
                            "shows its page without its parts' tabs.", "high"),
            "fr4": score(4, "22 parts: 9 shelves, Servos holds 13 and scrolls (measured with ▸). 100 servos would be a "
                            "long scroll in one shelf.", "high"),
            "fr5": score(4, "PAGES dict keyed by Contract.key in robot_dashboards; robot_models untouched.", "high"),
            "fr6": score(5, "Only Tabs and views; works the same in web and desktop (no tricks).", "medium"),
        },
    },
    {
        "id": "v2", "name": "Tree tabs", "accent": "#2fb380",
        "thesis": "Nested tabs mirror the description tree; every inner level's own page is its first tab "
                  "(▣ right_arm), then its children; a part's tab is its page.",
        "bestWhen": "You walk the hardware: cell → right_arm → elbow, exactly like hw.right_arm.elbow.",
        "losesWhen": "You want every camera side by side: they sit under different parents (wrist cameras inside "
                     "arms, link_camera inside the station).",
        "decisions": [
            {"label": "Navigation", "value": "one tab row per tree level, left to right as the description"},
            {"label": "Level pages", "value": "▣ <group> is the group's own page, first in its row"},
            {"label": "Too many tabs", "value": "a row only ever holds one node's children (≤ 8 here)"},
        ],
        "keepParts": ["▣ own-page-first tab", "rows = tree depth", "arm page with 3D + every part's health"],
        "steps": [("v2-right-arm", "right_arm"), ("v2-right-elbow", "right_arm › elbow"), ("v2-open", "cell")],
        "story": [("right_arm", "Row 1 is the cell's children, row 2 right_arm's; ▣ right_arm is the arm's page, its 3D, its six servos' tracking error, the elbow's "
                                "error and wrist_3's warn in its health lanes."),
                  ("right_arm › elbow", "Second click: the faulted elbow, full page; the fault, the reset request and "
                                        "answer in its event stream."),
                  ("cell", "▣ cell, the first tab of row 1, is the cell's own page.")],
        "media": lambda: [same_page("v2-right-elbow", "right_arm › elbow inside V2"),
                          stills("The real part, three levels down", "pendulum_station › pendulum › can11_hinge: "
                                 "the like_keras station run (MuJoCo twin of record). Note what it shows: reads stay "
                                 "flat while the 1.0 → 5.1 s identify runs; the wiggle is only in its answer "
                                 "(peak-to-peak 9.77°).", [("v2-station-hinge", "can11_hinge (real twin run)")]),
                          pages(),
                          code("The whole navigation", "A recursion over the tree; a group's first tab is its own page.",
                               "_tree_tabs", "v2_tree_tabs")],
        "scores": {
            "fr1": score(3, "The tree is native (one row per level, measured clicks). Grouping by type is absent: the "
                            "five cameras sit under four parents.", "high"),
            "fr2": score(5, "Same pages as every variant; group pages gather their subtree's health and events.",
                         "high"),
            "fr3": score(5, "Each level's page is literally its first tab; alone-vs-inside stills match, and an arm "
                            "opened alone is that arm's subtree with the same rows.", "high"),
            "fr4": score(4, "22 parts never exceed 8 tabs per row; depth grows instead (3 rows for can11_hinge).",
                         "high"),
            "fr5": score(4, "Same PAGES registry as V1.", "high"),
            "fr6": score(5, "Only nested Tabs (measured: Rerun's active_tab resolves names for views only, so "
                            "positions are used for containers).", "medium"),
        },
    },
    {
        "id": "v3", "name": "Contents + both trees", "accent": "#e0a030",
        "thesis": "One blueprint, three top tabs: Contents (a markdown map, both orders), By type (V1) and By tree "
                  "(V2); every page is built twice.",
        "bestWhen": "You want both navigations in one window and a single map to read where things are.",
        "losesWhen": "You click a Contents link expecting the page: Rerun selects the part instead (measured) and "
                     "lists the 30+ views showing it.",
        "decisions": [
            {"label": "Contents links", "value": "recording://cell/<path>: select the part, never switch tab"},
            {"label": "Navigation", "value": "By type and By tree tabs, or a view row in the Blueprint panel"},
            {"label": "Cost", "value": "every page twice: 7.1 MB .rrd vs 5.2 MB, a 2x deeper Blueprint tree"},
        ],
        "keepParts": ["Contents page listing both orders", "By type / By tree as sibling tabs"],
        "steps": [("v3-open", "Contents"), ("v3-link-clicked", "a link clicked"), ("v3-bytree", "By tree")],
        "story": [("Contents", "Both orders on one markdown page: by type with counts, then the tree."),
                  ("A link clicked", "elbow (right_arm) clicked: the selection panel lists the views that show it; "
                                     "the page does not change. This is Rerun 0.40's link behaviour."),
                  ("By tree", "The By tree tab is V2 inside V3; By type is V1 inside V3.")],
        "media": lambda: [stills("Rerun's own tree: the Blueprint panel", "Its filter (🔍 'right_arm') matches entity "
                                 "paths inside views too, so it surfaces 3D entities before pages. Clicking a VIEW row "
                                 "brings its tab forward (measured); clicking a CONTAINER row only selects it.",
                                 [("v3-bp-search", "Blueprint filter: right_arm")]),
                          same_page("v2-right-elbow", "the same page under By tree"), pages(),
                          code("Contents: what a link can do", "Measured 2026-11-29 in 0.40's web viewer.",
                               "log_contents_v3", "v3_both")],
        "scores": {
            "fr1": score(4, "Both orders exist as tabs and as the Contents map; but the map is read-only in effect "
                            "(links select, measured), so navigation is still tabs.", "high"),
            "fr2": score(4, "Same pages; a link's 'Shown in' lists 30+ views because every page exists twice.",
                         "high"),
            "fr3": score(4, "Same page functions; alone and inside match.", "medium"),
            "fr4": score(3, "Two full trees of tabs: the Blueprint panel doubles in depth and the file grows 37 %.",
                         "high"),
            "fr5": score(4, "Same PAGES registry.", "high"),
            "fr6": score(3, "The Contents page promises navigation Rerun does not do inside one recording; a "
                            "reader will click and nothing moves.", "high"),
        },
    },
    {
        "id": "v4", "name": "One recording per level", "accent": "#c25cf0",
        "thesis": "Every level is its own recording; its APPLICATION is its part type, so Rerun keeps one blueprint "
                  "per type (the type's page) and its Sources panel lists type → part; a Contents recording links to "
                  "every level and the links really switch.",
        "bestWhen": "You want 'each part type has its own viewer' literally, the same file whether you open one servo "
                    "or the cell, and no tab rows at all.",
        "losesWhen": "You need it offline from plain files (links need the .rrd URLs served, tested in the web "
                     "viewer), or a playhead shared across parts (each recording keeps its own).",
        "decisions": [
            {"label": "Navigation", "value": "Contents links (http URL of a loaded .rrd) + Sources panel + ← back"},
            {"label": "Page declared", "value": "application id = part type: one blueprint per type, paths at /part"},
            {"label": "Too many tabs", "value": "no tabs; the Sources panel groups 28 recordings under 13 types"},
        ],
        "keepParts": ["application = part type", "/part-relative paths", "Contents recording with links",
                      "Sources panel as type → part"],
        "steps": [("v4-contents", "Contents"), ("v4-elbow", "link → elbow"), ("v4-camera", "link → link_camera")],
        "story": [("Contents", "One page, both orders; the Sources panel on the left already groups every recording "
                               "by its type (application)."),
                  ("Link → elbow (right_arm)", "Clicking the link switched the active recording to right_arm/elbow "
                                               "(WebHandle read back 'right_arm/elbow'): the servo application's one "
                                               "page, this servo's data."),
                  ("Link → link_camera", "Back (← in the toolbar returned to 'contents', measured), then a camera: "
                                         "the camera/rgbd application's page on the REAL D435 twin.")],
        "media": lambda: [stills("Back, and up the tree", "← returns to Contents; the right_arm link opens the arm "
                                 "application's page on that arm's subtree (rerooted at /part).",
                                 [("v4-back", "← back to Contents"), ("v4-right-arm", "link → right_arm (arm page)")]),
                          same_page("v4-elbow", "the same page as servo recording 13 in V4"), pages(),
                          code("Application = type, recording = level", "One .rrd per level; the blueprint travels "
                               "with the type.", "V4_APPS", "v4_files")],
        "scores": {
            "fr1": score(5, "Contents lists both orders and its links switch (measured 3 times, WebHandle confirms); "
                            "the Sources panel is type → part natively.", "high"),
            "fr2": score(5, "Same pages; a group recording carries its subtree so its page has every part's "
                            "health and events.", "high"),
            "fr3": score(5, "The level's .rrd IS the launch: the cell viewer is the same files loaded together.",
                         "high"),
            "fr4": score(5, "No tab rows: 28 recordings in a grouped list plus one Contents page.", "high"),
            "fr5": score(5, "A type's page is one blueprint per application, keyed by Contract.key: 'one viewer per "
                            "part type' is a Rerun concept here, not a convention.", "high"),
            "fr6": score(3, "Real but narrow: links switch only to an already-loaded recording by its exact URL (so "
                            "the files are served); desktop untested; playhead not shared; groups duplicate their "
                            "parts' data; a differently shaped arm needs its own application.", "high"),
        },
    },
    {
        "id": "v5", "name": "Flat strip from contract specs", "accent": "#f0605a",
        "thesis": "Every level is one tab in one strip, left to right in tree order, named by its breadcrumb "
                  "(right_arm › elbow); each page is rendered from a ViewSpec its type declares AS DATA beside the "
                  "robot_models Contract.",
        "bestWhen": "You want Zach's 'tabs cover the entire page, organised left to right' with nothing nested, and "
                    "the page owned next to the part type.",
        "losesWhen": "The cell grows: 28 tabs already overflow one strip, and nothing groups them by type.",
        "decisions": [
            {"label": "Navigation", "value": "one flat Tabs row, breadcrumb names, tree order"},
            {"label": "Page declared", "value": "ViewSpec data per Contract key (robot_models side), rendered by "
                                                "robot_dashboards"},
            {"label": "Purity", "value": "robot_models' own import checker passes with the spec planted in it"},
        ],
        "keepParts": ["breadcrumb tab names", "ViewSpec as data", "purity check against robot_models' ruler"],
        "steps": [("v5-scrolled", "scrolled right"), ("v5-elbow", "right_arm › elbow"), ("v5-open", "cell")],
        "story": [("Scrolled right", "28 tabs in one strip, breadcrumb names; four clicks on ▸ to reach the right "
                                     "arm. The strip only grows."),
                  ("right_arm › elbow", "The page, rendered from VIEWS['servo'] (data), identical to the other four."),
                  ("cell", "The first tab: the cell page, rendered from VIEWS['cell'].")],
        "media": lambda: [text("The page as data (contract_views.py)", "What robot_models would hold: stdlib only. "
                               "build.py plants it into a copy of robot_models and runs tests/test_import_direction.py's "
                               "violations(): [] clean, and a planted `import rerun` goes red.",
                               VIEWS[VIEWS.index("CHANNELS ="):VIEWS.index("def spec_for")]),
                          code("robot_dashboards' renderer", "The only place rerun meets a part type.", "render_spec",
                               "v5_purity"),
                          same_page("v5-elbow", "right_arm › elbow inside V5"), pages()],
        "scores": {
            "fr1": score(2, "One strip in tree order: neither 'by type' nor a real tree (no nesting); breadcrumbs "
                            "only label.", "high"),
            "fr2": score(5, "Same pages, rendered from data.", "high"),
            "fr3": score(4, "Same spec renders alone or inside; groups list their parts.", "medium"),
            "fr4": score(2, "28 tabs overflow at ~9 visible; 4 ▸ clicks to reach right_arm (measured).", "high"),
            "fr5": score(4, "Passes robot_models' purity ruler, but a page is split over two repos and robot_models "
                            "gains a viewer vocabulary (Pane kinds).", "high"),
            "fr6": score(5, "Plain Tabs.", "medium"),
        },
    },
]

REQUIREMENTS = [
    {"id": "fr1", "name": "Both navigations: type → part, and the tree", "weight": 25,
     "why": "Zach: 'two primary ways we support to navigate: 1 is group by part type and then the specific part; the "
            "other is a tree'.",
     "passCondition": "From the cell, any part is reachable both by its type and by its tree path, in a few clicks.",
     "anchors": {"1": "one order only, by scrolling", "3": "one order native, the other implied",
                 "5": "both orders native and clickable"}},
    {"id": "fr2", "name": "Full visibility on every page", "weight": 10,
     "why": "'show me like the logs, its config, the status, the diagnostics, its like event stream'.",
     "passCondition": "Streams, status, diagnostics, events, logs, settings and identity on the level's own page.",
     "anchors": {"1": "streams only", "3": "some channels, or on another page", "5": "all on the page, legible"}},
    {"id": "fr3", "name": "Same page at any level, alone or inside", "weight": 20,
     "why": "'launch the viewer on any single level ... it will launch the standard viewer for that type'.",
     "passCondition": "Opening a servo, an arm or the cell alone gives the same page as reaching it inside the cell.",
     "anchors": {"1": "a different layout alone", "3": "same views, different framing", "5": "identical, by "
                                                                                         "construction"}},
    {"id": "fr4", "name": "Survives too many tabs (22 parts)", "weight": 20,
     "why": "'what if I have too many tabs though?'",
     "passCondition": "A 22-part cell stays navigable without hunting along one strip.",
     "anchors": {"1": "one strip, overflows", "3": "overflows in one place", "5": "never more than a few per row"}},
    {"id": "fr5", "name": "Each type's page declared once, keyed by its robot_models Contract", "weight": 15,
     "why": "'this is tied to robot models I think? ... each robot model will have a standard viewer for itself'; "
            "robot_models must stay viewer-free.",
     "passCondition": "One declaration per Contract key; robot_models' import-direction ruler still green.",
     "anchors": {"1": "per robot", "3": "per type, ad hoc", "5": "one per Contract key, enforced by structure"}},
    {"id": "fr6", "name": "Only what Rerun 0.40 really does", "weight": 10,
     "why": "No invented features; it has to work when Zach opens it.",
     "passCondition": "Every navigation step measured in the stock viewer; nothing that misleads a click.",
     "anchors": {"1": "relies on behaviour Rerun lacks", "3": "works with caveats a user will hit",
                 "5": "plain, measured, no caveats"}},
]


def spec() -> dict:
    variants = []
    for v in VARIANTS:
        variants.append({
            "id": v["id"], "name": v["name"], "thesis": v["thesis"], "accent": v["accent"],
            "bestWhen": v["bestWhen"], "losesWhen": v["losesWhen"], "decisions": v["decisions"],
            "keepParts": v["keepParts"],
            "proof": ["Built by build.py into real .rrd files and driven (clicks) in the stock Rerun 0.40 web viewer, "
                      "headless, by drive.cjs: 0 viewer errors, no panic.",
                      "Same pages and data as the other four; only navigation and where the page is declared differ."],
            "previewLabel": "real Rerun stills", "preview": preview(v["steps"]),
            "story": story(f"{v['name']}: three states", v["story"]),
            "media": v["media"](), "scores": v["scores"], "gateResults": GATES,
        })
    return {
        "schemaVersion": 3,
        "title": "Five ways to navigate a robot viewer whose pages follow the hardware tree",
        "kicker": "Babble round 2 · 2026-11-29 · robot_dashboards",
        "brief": "Every level of the hardware tree (a part, an arm, a station, the cell) has ONE full page decided by "
                 "its type, with its data streams, status, diagnostics, event stream, logs and settings; launchable at "
                 "any level; navigable both by part type → part and by the tree. A 22-part cell tests 'too many tabs'.",
        "count": 5,
        "boundary": "Real Rerun 0.40 .rrd files with blueprints, driven headlessly in the stock web viewer. REAL: "
                    "pendulum_station (like_keras hw_parts station: MuJoCo twin servo + D435 twin, every port "
                    "recorded) and the E001/E002 servo page. SYNTHETIC: the two UR5e arms (round 1's sample on the "
                    "real bam_ruckig trajectory, the 2.6 s elbow fault), grippers, belt, encoder, overhead and "
                    "hyperspectral cameras; their settings and utilities are robot_models Ideal parts' real answers.",
        "invariants": ["The same per-type pages and the same data in all five (V4 splits it into one recording per "
                       "level)",
                       "22 parts under 6 inner nodes: 2 UR5e arms (6 servos, gripper, wrist camera each), the real "
                       "pendulum station, infeed belt + encoder, overhead + hyperspectral cameras",
                       "Stills 1440×900, dark, playhead at the end unless a click says otherwise",
                       "Read-only; nothing opens a bus"],
        "axes": [
            {"name": "How you move between pages",
             "values": ["tabs: type, then part (V1)", "tabs: the tree, one row per level (V2)",
                        "a Contents page + both tab trees (V3)", "Contents links + Sources panel, no tabs (V4)",
                        "one flat strip in tree order (V5)"]},
            {"name": "Where a type's page is declared",
             "values": ["robot_dashboards PAGES[Contract.key] (V1, V2, V3)", "a Rerun application per type (V4)",
                        "ViewSpec data beside the Contract (V5)"]},
            {"name": "What 'too many tabs' becomes",
             "values": ["a scrolling shelf (V1)", "depth (V2)", "a doubled tree (V3)", "a grouped list (V4)",
                        "a scrolling strip (V5)"]},
        ],
        "requirements": REQUIREMENTS,
        "variants": variants,
        "hardGates": [
            {"id": "g1", "name": "Read-only", "why": "A viewer never commands; no bus is opened."},
            {"id": "g2", "name": "Stock Rerun 0.40 from saved .rrd files", "why": "No custom viewer or server beyond "
                                                                                 "serving the files."},
            {"id": "g3", "name": "robot_models stays viewer-free", "why": "Its import-direction ruler (stdlib, numpy, "
                                                                          "robot_msgs only) must stay green."},
        ],
        "defaultId": "v4",
        "defaultWhy": "One recording per level scores 96: the only variant where both orders are clickable (Contents "
                      "links switch recordings, the Sources panel is type → part), where 'launch at any level' is the "
                      "file itself, and where 'one viewer per part type' is a Rerun concept (an application keeps one "
                      "blueprint). Tree tabs (83) is the closest: simpler and fully offline, but no type grouping.",
        "decisionHinge": "FR6 (Rerun caveats). V4's links only switch to recordings already loaded from the exact URL "
                         "(the files must be served), the playhead is per recording, and the desktop viewer is "
                         "untested. If a shared playhead across parts matters more than both orders, V2 wins; a splice "
                         "is natural: V4's files and applications, each group recording carrying V2's tree tabs.",
        "checks": ["Exactly five structural directions", "Same pages and viewport for every variant",
                   "Criteria and gates fixed before building", "Scores carry evidence and confidence"],
    }


def main() -> int:
    to_webp()
    SPEC.write_text(json.dumps(spec(), indent=1, ensure_ascii=False) + "\n")
    with tempfile.TemporaryDirectory() as scratch:
        fresh = Path(scratch) / OUT.name
        build = subprocess.run([sys.executable, str(GALLERY), "build", "--spec", str(SPEC), "--output", str(fresh)],
                               capture_output=True, text=True)  # fmt: skip
        print(build.stdout, build.stderr)
        if build.returncode:
            return build.returncode
        shutil.move(str(fresh), OUT)
    check = subprocess.run([sys.executable, str(GALLERY), "check", "--input", str(OUT), "--strict"],
                           capture_output=True, text=True)  # fmt: skip
    print(check.stdout, check.stderr, f"{OUT.stat().st_size / 1e6:.2f} MB")
    return check.returncode


if __name__ == "__main__":
    sys.exit(main())

"""The views behind the rail: one line each, the rail is generated from this list (proposals 2026-11-30 §3).

Every view takes the same input, a selection of runs; `takes` says how many. Add a view by adding a `View` here and its
page in static/app.js (`PAGES[key]`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class View:
    key: str
    label: str
    icon: str  # a key of static/app.js ICONS
    summary: str
    takes_min: int = 0  # runs it needs selected (0: a page of its own, like Home)
    takes_max: int | None = None
    group: str = ""  # the rail's group heading


VIEWS: tuple[View, ...] = (
    View("home", "Home", "home", "What did the robots do today: runs, faults, storage by kind, the latest runs."),
    View("runs", "Runs", "runs", "Every run under every root: filter by tag, sort, select the runs every view draws."),
    # WHY a page of its own: the arm (and the sim cells) pick continuously and Zach wants to "see exactly what's going on
    # and view the runs" (2026-12-01): pick rate, success, failures, every pick one click from the viewer
    View("picks", "Picks", "picks", "Every pick of every run: rate, success, failures by code and stage, a pick table "
         "whose rows open the run in the viewer at that pick."),
    # WHY the default per-run view: Zach, 2026-11-30, "The default view should be our composed rerun views" —
    # robot_dashboards.robot_viewer, the page composed from the robot description, every backend overlaid.
    View("robot_viewer", "Viewer", "robot", "The selected runs drawn with a layout: the composed robot viewer by "
         "default, then joint tracking, events, the use-case dashboards and custom layouts (layouts/).",
         takes_min=1, takes_max=8, group="Views"),  # fmt: skip
)

DEFAULT_RUN_VIEW = "robot_viewer"


def as_json() -> list[dict]:
    return [asdict(v) for v in VIEWS]

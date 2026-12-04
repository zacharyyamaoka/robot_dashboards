"""Five multi-tab Pick and Place layouts over ONE recording (`_fixture.py`). Each `Vn(active_tab)` returns a Blueprint.

    V1 Stage Tabs      one tab per stage of the pipeline: overview, grasp, plan, trajectory, tracking, BT, comms
    V2 Mirror          every tab is two columns, "trying to" on the left and "doing" on the right, per layer
    V3 Zoom Levels     tabs by time scale: now (live), this cycle, the session
    V4 Oscilloscope    one master tab: every layer as a lane on one time axis; drill-down tabs behind it
    V5 Failure Funnel  tabs in the order a pick can fail: outcome funnel first, then look → grasp → plan → reach → hold
"""

from __future__ import annotations

import rerun.blueprint as rrb
import rerun.blueprint.archetypes as rba
from data_recorder import schema

CAMERA = "overhead_d435"
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint")
STILL = dict(force_link=rba.ForceLink(enabled=False), force_many_body=rba.ForceManyBody(enabled=False),
             force_center=rba.ForceCenter(enabled=False), force_collision_radius=rba.ForceCollisionRadius(enabled=False),
             force_position=rba.ForcePosition(enabled=False))


def window(before: float = 9.0, after: float = 1.5):
    rng = rrb.TimeRange(start=rrb.TimeRangeBoundary.cursor_relative(seconds=-before),
                        end=rrb.TimeRangeBoundary.cursor_relative(seconds=after))
    return dict(time_view=rrb.TimeAxis(view_range=rng),
                time_ranges=rrb.VisibleTimeRange("t", start=rng.start, end=rng.end))


def series_window(before: float = 9.0, after: float = 1.5):
    return dict(time_ranges=rrb.VisibleTimeRange("t", start=rrb.TimeRangeBoundary.cursor_relative(seconds=-before),
                                                 end=rrb.TimeRangeBoundary.cursor_relative(seconds=after)))


WHOLE = dict(time_view=rrb.TimeAxis(link="Independent", view_range=rrb.TimeRange(
    start=rrb.TimeRangeBoundary.absolute(seconds=0.0), end=rrb.TimeRangeBoundary.absolute(seconds=42.5))))


# ── building blocks (stock Rerun 0.40 views only) ─────────────────────────────

def cell(name="3D · arm as measured · cloud · gold = chosen grasp"):
    return rrb.Spatial3DView(origin="/", name=name, contents=[f"+ /{schema.URDF_ENTITY}/**", "+ /world/**",
                             f"+ /devices/{CAMERA}/points/**", f"+ /devices/{CAMERA}/frustum/**"],
                             eye_controls=rrb.EyeControls3D(position=[1.25, -1.05, 0.95], look_target=[0.3, 0.1, 0.25], eye_up=[0, 0, 1]))


def camera(name="overhead camera · the look"):
    return rrb.Spatial2DView(origin=f"/devices/{CAMERA}/image", name=name)


def depth():
    return rrb.Spatial2DView(origin=f"/devices/{CAMERA}/depth", name="depth (m)")


def stage(**w):
    return rrb.StateTimelineView(origin="/stage", name="arm stage (warm = waiting on the claw)", **(w or window()))


def lanes(**w):
    return rrb.StateTimelineView(origin="/lanes", name="components: arm · claw · camera · planner · loop", **(w or window()))


def bt_lanes(**w):
    return rrb.StateTimelineView(origin="/bt/status", name="behaviour tree · one lane per leaf (Groot timeline)", **(w or window()))


def bt_tree():
    return rrb.GraphView(origin="/bt/tree", name="behaviour tree · now (yellow running, green ok, red failed)", **STILL)


def bt_now():
    return rrb.TextDocumentView(origin="/bt/now", name="active node")


def system_graph():
    return rrb.GraphView(origin="/system/graph", name="system · components and ports (orange = messages flowing)", **STILL)


def rates():
    return rrb.TimeSeriesView(origin="/system/rate", name="port rate [Hz]", **series_window(12))


def latency():
    return rrb.TimeSeriesView(origin="/system/latency_ms", name="bus reply latency [ms]", **series_window(12))


def health(**w):
    return rrb.StateTimelineView(origin="/system/health", name="comms health", **(w or window(12)))


def joints(names=JOINTS, title="plan · command · measured"):
    return rrb.Vertical(*(rrb.TimeSeriesView(origin=f"/{schema.JOINT_FIELDS['positions']}/{schema.path_part(j)}",
                                             name=f"J{i + 1} {j.removesuffix('_joint')} [deg] · {title}",
                                             plot_legend=rrb.PlotLegend(visible=True, corner="RightBottom"), **series_window())
                          for i, j in enumerate(names)), name="joints")


def claw(name="claw opening [mm] · measured vs command"):
    return rrb.TimeSeriesView(origin="/devices", contents=["+ /devices/can_17/gap_mm/**"], name=name,
                              plot_legend=rrb.PlotLegend(visible=True, corner="RightBottom"), **series_window())


def tracking():
    return rrb.TimeSeriesView(origin="/tracking", name="tracking error · measured − plan [deg]", **series_window())


def tcp_speed():
    return rrb.TimeSeriesView(origin="/traj/tcp_speed", name="TCP speed · planned vs measured [mm/s]",
                              plot_legend=rrb.PlotLegend(visible=True, corner="RightTop"), **series_window())


def grasp_scores():
    return rrb.BarChartView(origin="/grasp/scores", name="this look's grasp candidates · score (best first)")


def grasp_trend():
    return rrb.TimeSeriesView(origin="/grasp", contents=["+ /grasp/chosen_score"], name="chosen grasp score per look")


def plan_result(**w):
    return rrb.StateTimelineView(origin="/plan/result", name="planner result", **(w or window()))


def plan_time():
    return rrb.TimeSeriesView(origin="/plan", contents=["+ /plan/time_s", "+ /plan/ik_solutions"],
                              name="planner time [s] · IK solutions found")


def card():
    return rrb.TextDocumentView(origin="/notes/cycle", name="this cycle: trying to · did · times")


def events():
    return rrb.TextLogView(origin="/events", name="every cycle's outcome · warnings")


def outcome(**w):
    return rrb.StateTimelineView(origin="/outcome", name="cycle outcome", **(w or WHOLE))


def session_rates():
    return rrb.TimeSeriesView(origin="/session", contents=["+ /session/held_rate", "+ /session/attempts_per_min"],
                              name="held rate [%] · attempts / min")


def time_split():
    return rrb.BarChartView(origin="/session/time_split_s", name="where this cycle's time went [s]")


def funnel():
    return rrb.BarChartView(origin="/session/funnel", name="funnel: looked · chose · planned · reached · closed on it · held")


def legend():
    return rrb.TextDocumentView(origin="/session/legend", name="bar order")


def page(root, active_tab):
    return rrb.Blueprint(root, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="collapsed", timeline="t", play_state="paused"), collapse_panels=False)


def tabs(active_tab, *pages):
    return rrb.Tabs(*pages, active_tab=active_tab)


# ── V1 Stage Tabs ─────────────────────────────────────────────────────────────

V1_TABS = ("Overview", "Grasping", "Planning", "Trajectory", "Tracking", "Behaviour tree", "Comms")


def V1(active_tab: int = 0):
    overview = rrb.Vertical(rrb.Horizontal(cell(), rrb.Vertical(camera(), card()), column_shares=[1.6, 1]),
                            stage(), lanes(), row_shares=[3, 1, 1.4], name="Overview")
    grasping = rrb.Horizontal(camera(), rrb.Vertical(grasp_scores(), grasp_trend(), claw()),
                              name="Grasping")
    planning = rrb.Horizontal(cell("3D · the plan's pose and the grasp"), rrb.Vertical(plan_result(), plan_time(), lanes()),
                              column_shares=[1.4, 1], name="Planning")
    trajectory = rrb.Vertical(tcp_speed(), joints(title="plan (target) vs command"), row_shares=[1, 2.5], name="Trajectory")
    track = rrb.Vertical(tracking(), joints(), row_shares=[1, 2.5], name="Tracking")
    bt = rrb.Vertical(rrb.Horizontal(bt_tree(), bt_now(), column_shares=[3, 1]), bt_lanes(), row_shares=[1.3, 1], name="Behaviour tree")
    comms = rrb.Horizontal(system_graph(), rrb.Vertical(rates(), latency(), health()), column_shares=[1.4, 1], name="Comms")
    return page(tabs(active_tab, overview, grasping, planning, trajectory, track, bt, comms), active_tab)


# ── V2 Mirror: trying to | doing ──────────────────────────────────────────────

V2_TABS = ("Task", "Motion", "Grasp", "System")


def _mirror(name, left, right, shares=None):
    return rrb.Horizontal(rrb.Vertical(*left, name="trying to", row_shares=shares),
                          rrb.Vertical(*right, name="doing", row_shares=shares), name=name)


def V2(active_tab: int = 0):
    task = _mirror("Task", [rrb.TextDocumentView(origin="/intent", name="TRYING TO · the BT's active leaf"), bt_tree(), bt_lanes()],
                   [rrb.TextDocumentView(origin="/actual", name="DOING · the arm's stage"), cell("3D · what the arm is doing"), stage()],
                   shares=[0.5, 1.4, 1.3])
    motion = _mirror("Motion", [rrb.TimeSeriesView(origin="/traj/tcp_speed/plan", name="planned TCP speed [mm/s]", **series_window()),
                                plan_result(), plan_time()],
                     [rrb.TimeSeriesView(origin="/traj/tcp_speed/measured", name="measured TCP speed [mm/s]", **series_window()),
                      tracking(), joints(title="measured vs plan")])
    grasp = _mirror("Grasp", [camera("the look: what it chose"), grasp_scores()],
                    [claw("claw: what it closed on [mm]"), outcome(**window(9)), card()])
    system = _mirror("System", [rrb.TextDocumentView(origin="/session/legend", name="expected: state + command 100 Hz, bus reply < 5 ms"),
                                system_graph()], [rates(), latency(), health()])
    return page(tabs(active_tab, task, motion, grasp, system), active_tab)


# ── V3 Zoom levels: now · this cycle · session ────────────────────────────────

V3_TABS = ("Now", "This cycle", "Session")


def V3(active_tab: int = 0):
    now = rrb.Horizontal(cell("3D · now"),
                         rrb.Vertical(rrb.Horizontal(bt_now(), rrb.TextDocumentView(origin="/actual", name="arm")),
                                      camera(), stage(**window(4, 1)), claw(), row_shares=[0.7, 1.4, 0.7, 1]),
                         column_shares=[1.3, 1], name="Now")
    cycle = rrb.Vertical(rrb.Horizontal(card(), grasp_scores(), plan_time(), column_shares=[1.4, 1, 1]),
                         bt_lanes(**window(8.5, 0)), stage(**window(8.5, 0)), tracking(), row_shares=[1.2, 1.6, 0.6, 1],
                         name="This cycle")
    session = rrb.Vertical(outcome(), rrb.Horizontal(session_rates(), funnel(), time_split()), events(), row_shares=[0.6, 1.5, 1],
                           name="Session")
    return page(tabs(active_tab, now, cycle, session), active_tab)


# ── V4 Oscilloscope: every layer on one time axis ─────────────────────────────

V4_TABS = ("Scope", "3D + camera", "Signals")


def V4(active_tab: int = 0):
    w = window(9, 1.5)
    scope = rrb.Horizontal(
        rrb.Vertical(rrb.StateTimelineView(origin="/bt/status", name="① behaviour tree (intent)", **w),
                     rrb.StateTimelineView(origin="/stage", name="② arm stage", **w),
                     rrb.StateTimelineView(origin="/lanes", contents=["+ /lanes/arm/**", "+ /lanes/claw/**"], name="③ arm · claw commands", **w),
                     rrb.StateTimelineView(origin="/plan/result", name="④ planner", **w),
                     rrb.TimeSeriesView(origin="/tracking", contents=["+ /tracking/worst_deg"], name="⑤ worst tracking error [deg]", **series_window(9, 1.5)),
                     rrb.TimeSeriesView(origin="/devices", contents=["+ /devices/can_17/gap_mm/**"], name="⑥ claw [mm]", **series_window(9, 1.5)),
                     rrb.StateTimelineView(origin="/system/health", name="⑦ comms", **w),
                     row_shares=[3.6, 0.9, 1.0, 0.9, 0.9, 0.9, 0.9]),
        rrb.Vertical(cell("3D"), camera(), card(), row_shares=[1.3, 1, 1]), column_shares=[2.6, 1], name="Scope")
    spatial = rrb.Horizontal(cell(), rrb.Vertical(camera(), card()), column_shares=[1.6, 1], name="3D + camera")
    signals = rrb.Grid(tcp_speed(), tracking(), claw(), plan_time(), rates(), latency(), grid_columns=2, name="Signals")
    return page(tabs(active_tab, scope, spatial, signals), active_tab)


# ── V5 Failure funnel ─────────────────────────────────────────────────────────

V5_TABS = ("Why picks fail", "Look + grasp", "Plan + reach", "Close + hold", "Plumbing")


def V5(active_tab: int = 0):
    why = rrb.Vertical(rrb.Horizontal(funnel(), session_rates(), legend(), column_shares=[1.4, 1.2, 0.8]), outcome(),
                       rrb.Horizontal(events(), card()), row_shares=[1.4, 0.5, 1.2], name="Why picks fail")
    look = rrb.Horizontal(camera(), rrb.Vertical(grasp_scores(), grasp_trend()), name="Look + grasp")
    reach = rrb.Horizontal(rrb.Vertical(plan_result(**WHOLE), plan_time(), tracking()), cell(), name="Plan + reach")
    hold = rrb.Vertical(claw(), rrb.StateTimelineView(origin="/stage", name="arm stage", **WHOLE), outcome(), card(),
                        row_shares=[1.5, 0.6, 0.5, 1], name="Close + hold")
    plumbing = rrb.Horizontal(rrb.Vertical(bt_tree(), bt_lanes(**WHOLE)), rrb.Vertical(system_graph(), health(**WHOLE), latency()),
                              name="Plumbing")
    return page(tabs(active_tab, why, look, reach, hold, plumbing), active_tab)


VARIANTS = {"v1": (V1, V1_TABS), "v2": (V2, V2_TABS), "v3": (V3, V3_TABS), "v4": (V4, V4_TABS), "v5": (V5, V5_TABS)}

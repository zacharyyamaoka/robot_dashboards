"""The SPPM viewer as layouts: one Rerun layout per back end over `sppm-run/1` run folders, plus Recent failures.

    from robot_dashboards.layouts import sppm

    sppm.save("run.rrd", [entry])                         # the layout its back end picks (kin / mujoco / real)
    sppm.save("run.rrd", [entry], key="sppm_physics")     # or a named one
    sppm.recent_failures(runs=[...])                      # the failure clips: runs.query("pick", outcome=fail, pad_s=2)
    sppm.save_failures("failures.rrd", runs=[...])        # those clips back to back, a click on one lands on it

    robot-dashboard sppm <run folder or root> ... --out sppm.rrd [--failures]

The three layouts (Zach, Daily Note 2026-12-01, "SPPM (Single Arm)": "an SPPM viewer = per-backend layouts"):

- **SPPM Kinematics** (`sppm_kinematics`, back end `kin`): the arm in 3D, the stage + pick + collision lanes, the events,
  the declines, the per-joint executed motion.
- **SPPM Physics** (`sppm_physics`, back end `mujoco`): planned (the tape on `/plan/servo_command_trajectory`) against
  executed (`/servo/command`) against measured (`/servo/state`) per joint in degrees, the tracking error, the contacts
  lane, the run's videos, and traj_compare's own Target vs run page (the plan as target, the measured run as the run)
  as a tab, logged by traj_compare itself.
- **SPPM Reality** (`sppm_reality`, back end `real`): the cameras, the twin overlay (the commanded arm drawn over the
  measured one; an attached `*overlay*.mp4` beside the cameras when the run has one), effort / temperature, the picks.

Every pick speaks the soft model's three tiers (contract `sppm-run/1.1` §6, bam_pick_ladder `soft`): **green** clean,
**yellow** succeeded with warnings or a miss named ahead of time, **red** an error. The pick lane is coloured by tier,
the lanes row and the Run page head with the run's `G · Y · R` counts and its gate (no red), and the tier is the span's
own (1.1) or, on an old `sppm-run/1` run, the contract's `pick_tier` (bam_pick_ladder.soft); never a table here, and a
pick neither can classify is `unscored` (grey), never a default colour. WHY (Zach, 2026-12-01, /rate bad): "please make
sure all rung matrices for the SPPM gates then show as not just pass fail but the 3 tier system which better kinda
captures the complexity of grasping"; "nudget neighbour gives you a warning ... to pass we just want no red."

Each has a **Recent failures** tab: one clickable line per red pick (and failed pick soft cannot score), and rejected
collision, logged at the start of its 2 s padded clip, so a click on the line moves the time cursor to the clip; beside
it **Warnings**, one line per yellow pick with its warning ids, never mixed into the failures. `save_failures` is the
same loop across many runs (the failures report's loop, which Zach found "very helpful", 2026-11-11): the clips from
`data_recorder.runs.query("pick", where={"outcome": "fail"}, pad_s=2)` and `runs.events("collision")`, back to back.

Names come from the frozen run contract (/home/bam/sppm_agent/specs/sppm-run-contract.md): back ends `kin | mujoco |
real`, events `pick / stage / collision / decline` and their fields, topics `/servo/state`, `/servo/command`,
`/plan/servo_command_trajectory`, `/world/object`. Read as data; the tests check these names against the contract
module. It is a box's tool, not a package: only an untiered pick's tier is asked of it, loaded lazily from its file
(`$SPPM_CONTRACT`, else ~/sppm_agent/tools/sppm_run_contract.py); absent, such a pick is `unscored`.

Entity layout (all under `/sppm` except the 3D arms, which robot_msgs mounts on `/world/<name>/robot`):
`/sppm/joints/<joint>/{plan,command,measured}`, `/sppm/tracking_error/<joint>`, `/sppm/effort/<joint>`,
`/sppm/temperature/<joint>`, `/sppm/lanes/{stage,pick,collision}`, `/sppm/events`, `/sppm/declines`,
`/sppm/failures`, `/sppm/summary`, `/sppm/video/<name>`; traj_compare's page under `/target_vs_run`. Angles in degrees
on screen (Zach's rule), prismatic joints in mm; the run folder stays SI.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT = "sppm-run/1.1"
CONTRACTS = ("sppm-run/1", "sppm-run/1.1")  # 1.1 only adds the pick's tier + warnings: both read here
BACKENDS = ("kin", "mujoco", "real")
KEYS = {"kin": "sppm_kinematics", "mujoco": "sppm_physics", "real": "sppm_reality"}
LABELS = {"sppm_kinematics": "SPPM Kinematics", "sppm_physics": "SPPM Physics", "sppm_reality": "SPPM Reality"}
TOPICS = {"state": "/servo/state", "command": "/servo/command", "plan": "/plan/servo_command_trajectory",
          "object": "/world/object"}  # fmt: skip
EVENT_NAMES = ("pick", "stage", "collision", "decline")
FAILED_OUTCOMES = ("fail", "decline_error")
PAD_S = 2.0  # the failure clip's pad, both sides: the runs.query(..., pad_s=2) of the brief
GAP_S = 1.0  # between two clips in save_failures
DEG = 180.0 / np.pi
MM = 1000.0
ROOT = "/sppm"
TV_ROOT = "target_vs_run"
COLOURS = {"measured": (235, 235, 240), "command": (255, 220, 120), "plan": (70, 110, 190), "error": (240, 90, 90)}
# WHY "0_plan": Rerun 0.40 draws a plot's series in entity-path order, so the wide pale plan sorts first and lies UNDER
# the executed and measured lines (traj_compare's rule for its target)
ENTITY = {"plan": "0_plan", "command": "command", "measured": "measured"}
OUTCOME_LEVEL = {"success": "INFO", "declined": "INFO", "fail": "ERROR", "decline_error": "WARN"}
TIERS = ("green", "yellow", "red")
UNSCORED = "unscored"
TIER_LEVEL = {"green": "INFO", "yellow": "WARN", "red": "ERROR", UNSCORED: "WARN"}
LADDER_WORLD = {"kin": "kinematic", "mujoco": "mujoco", "real": "real"}  # bam_pick_ladder names.WORLDS keys
CONTRACT_ENV = "SPPM_CONTRACT"  # the contract module's path, when not /home/bam/sppm_agent's
CONTRACT_PATH = Path.home() / "sppm_agent" / "tools" / "sppm_run_contract.py"


# ── reading one run folder ─────────────────────────────────────────────────────────────────────────────────────


@dataclass
class Joints:
    t: np.ndarray
    names: tuple[str, ...]
    position: np.ndarray
    velocity: np.ndarray | None = None
    effort: np.ndarray | None = None
    temperature: np.ndarray | None = None


@dataclass
class Run:
    """One SPPM run folder on its own clock (seconds from the run's start)."""

    run_id: str
    name: str
    backend: str
    path: Path
    tags: dict[str, str]
    urdf: Path | None
    state: Joints | None
    command: Joints | None
    plan: Joints | None  # every case's tape at its log time, concatenated: the planned motion of the whole run
    object_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    object_pose: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # x y z qx qy qz qw
    events: list[dict[str, Any]] = field(default_factory=list)  # {name, start, end, fields} on the run clock
    videos: list[Path] = field(default_factory=list)


def _array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, dict) and "data" in value:
        data = np.asarray(value["data"], dtype=np.float64)
        shape = value.get("shape")
        return data.reshape(shape) if shape else data
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _stack(rows: list[np.ndarray | None]) -> np.ndarray | None:
    if not rows or any(r is None for r in rows):
        return None
    try:
        return np.stack(rows)
    except ValueError:
        return None


def _joints(times: list[float], values: list[dict]) -> Joints | None:
    if not values:
        return None
    names = tuple(str(n) for n in values[0].get("name") or ())
    order = np.argsort(np.asarray(times), kind="stable")
    values = [values[i] for i in order]
    position = _stack([_array(v.get("position")) for v in values])
    if position is None or not names:
        return None
    return Joints(np.asarray(times)[order], names, position, _stack([_array(v.get("velocity")) for v in values]),
                  _stack([_array(v.get("effort")) for v in values]),
                  _stack([_array(v.get("temperature")) for v in values]))  # fmt: skip


def _plan(times: list[float], values: list[dict]) -> Joints | None:
    pieces_t, pieces_q, names = [], [], ()
    ordered = sorted(zip(times, values), key=lambda p: p[0])
    for k, (t_log, value) in enumerate(ordered):
        t = _array(value.get("t"))
        q = _array(value.get("positions"))
        if t is None or q is None or q.ndim != 2 or len(t) != len(q):
            continue
        names = names or tuple(str(n) for n in value.get("joint_names") or ())
        # WHY cut at the next plan's log time: a newer plan supersedes the rest of this one (a case that ended early,
        # a replan); left whole, two tapes overlap on the clock and the plot zigzags between them
        until = ordered[k + 1][0] if k + 1 < len(ordered) else np.inf
        keep = (t_log + t) < until
        pieces_t.append(t_log + t[keep])
        pieces_q.append(q[keep])
    if not pieces_t:
        return None
    return Joints(np.concatenate(pieces_t), names, np.concatenate(pieces_q))


def read(entry: Any) -> Run:
    """A run folder (`data_recorder.runs.Entry`) as an SPPM run: joints, plan, object, events, videos, on its clock."""
    from data_recorder import runs as recorder

    from robot_dashboards.dashboard import catalog

    manifest = entry.manifest
    t0 = float(manifest.get("t0_epoch") or 0.0)
    # WHY two offsets: read_messages gives the producer's clock (run-relative when run.json says clock "relative"),
    # while every event's start / end is epoch (run/1.2); both go onto the run's own clock here
    message_t0 = 0.0 if manifest.get("clock") == "relative" else t0
    by_topic: dict[str, tuple[list[float], list[Any]]] = defaultdict(lambda: ([], []))
    for topic, t, value in recorder.read_messages(entry.path):
        if topic == "/events" or topic in TOPICS.values():
            by_topic[topic][0].append(float(t) - message_t0)
            by_topic[topic][1].append(value)
    events = []
    for value in by_topic.get("/events", ([], []))[1]:
        if isinstance(value, dict) and value.get("name"):
            start = float(value.get("start") or t0) - t0
            end = float(value.get("end") if value.get("end") is not None else value.get("start") or t0) - t0
            events.append({"name": value["name"], "start": start, "end": max(end, start), "fields": value.get("fields") or {}})
    events.sort(key=lambda e: (e["start"], e["name"]))
    obj_t, obj_pose = [], []
    for t, value in zip(*by_topic.get(TOPICS["object"], ([], []))):
        pose = value.get("pose", value) if isinstance(value, dict) else {}
        p, q = pose.get("position") or {}, pose.get("orientation") or {}
        obj_t.append(t)
        obj_pose.append([p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0), q.get("x", 0.0), q.get("y", 0.0),
                         q.get("z", 0.0), q.get("w", 1.0)])  # fmt: skip
    videos = sorted({*entry.path.glob("attachments/*.mp4"), *entry.path.glob("media/*.mp4")})
    return Run(run_id=entry.run_id, name=str(manifest.get("name") or entry.run_id), backend=str(manifest.get("backend")),
               path=entry.path, tags=dict(manifest.get("tags") or {}), urdf=catalog.urdf_of(entry),
               state=_joints(*by_topic.get(TOPICS["state"], ([], []))),
               command=_joints(*by_topic.get(TOPICS["command"], ([], []))),
               plan=_plan(*by_topic.get(TOPICS["plan"], ([], []))),
               object_t=np.asarray(obj_t), object_pose=np.asarray(obj_pose).reshape(-1, 7), events=events,
               videos=videos)  # fmt: skip


def events_named(run: Run, name: str) -> list[dict[str, Any]]:
    return [e for e in run.events if e["name"] == name]


# ── tiers: green / yellow / red (sppm-run/1.1 §6) ────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def _contract() -> Any | None:
    """The SPPM run contract module (stdlib; it imports bam_pick_ladder lazily), or None when it is not on this
    machine. WHY load it rather than copy its rule: the tier is bam_pick_ladder.soft's alone; a second classifier here
    would drift from the gate the ladder scores."""
    path = Path(os.environ.get(CONTRACT_ENV) or CONTRACT_PATH)
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("sppm_run_contract", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("sppm_run_contract", module)
        spec.loader.exec_module(module)
        return module
    except Exception:
        return None


def world_of(run: Run) -> str:
    return str(run.tags.get("world") or LADDER_WORLD.get(run.backend, run.backend))


def _tier(fields: dict[str, Any], world: str) -> tuple[str, str]:
    if fields.get("tier") in TIERS:
        return str(fields["tier"]), str(fields.get("warnings") or "")
    contract = _contract()
    if contract is None:
        return UNSCORED, ""
    try:
        tier, warnings = contract.pick_tier(dict(fields), world)
    except Exception:  # no ladder here, or a world soft does not know: said as unscored, never guessed
        return UNSCORED, ""
    return (tier, warnings) if tier in TIERS else (UNSCORED, "")


def tier_of(run: Run, fields: dict[str, Any]) -> tuple[str, str]:
    """(tier, warnings) of one pick span: its own on an sppm-run/1.1 run, else bam_pick_ladder.soft's via the contract
    (`pick_tier`), else ("unscored", "")."""
    return _tier(fields, world_of(run))


def tier_counts(run: Run) -> dict[str, int]:
    counts = {tier: 0 for tier in (*TIERS, UNSCORED)}
    for e in events_named(run, "pick"):
        counts[tier_of(run, e["fields"])[0]] += 1
    return counts


def run_gate(run: Run) -> dict[str, Any]:
    """The contract's tiered gate over the run's picks ({green, yellow, red, unscored, n, lb, bar, passes}); without the
    contract or its ladder, the counts with lb / bar / passes None (the Wilson rule is the ladder's, not ours)."""
    picks = [e["fields"] for e in events_named(run, "pick")]
    contract = _contract()
    if contract is not None and picks:
        try:
            world = world_of(run)
            # WHY tier each span first: gate() reads a 1.1 span's own tier, an old one through soft, exactly as here
            return contract.gate([{**f, "tier": t} if t in TIERS else dict(f)
                                  for f, (t, _) in ((f, _tier(f, world)) for f in picks)], world)  # fmt: skip
        except Exception:
            pass
    counts = tier_counts(run)
    return {**counts, "n": sum(counts.values()), "lb": None, "bar": None, "passes": None}


def tier_line(run: Run) -> str:
    """The run's one-line tier header: `G 3 · Y 1 · R 0 · no red ✓ · Wilson lb 0.61 / 0.95 (n 4) · gate ✗`."""
    gate = run_gate(run)
    no_red = gate["red"] == 0 and gate["unscored"] == 0
    parts = [f"G {gate['green']} · Y {gate['yellow']} · R {gate['red']}"]
    if gate["unscored"]:
        parts.append(f"unscored {gate['unscored']}")
    parts.append(f"no red {'✓' if no_red else '✗'}")
    if gate.get("lb") is not None:
        parts.append(f"Wilson lb {gate['lb']:.2f} / {gate['bar']:.2f} (n {gate['n']})")
        parts.append(f"gate {'✓' if gate['passes'] else '✗'}")
    return " · ".join(parts)


def _pick_text(f: dict[str, Any], tier: str, warnings: str, hits: Sequence[str] = ()) -> str:
    why = f.get("failure_code") or f.get("decline_reason") or ""
    return (f"{tier.upper()} · case {f.get('case')} · {f.get('outcome')}"
            f"{' · warnings ' + warnings.replace(',', ', ') if warnings else ''}"
            f" · {f.get('stage_failed', '-')} · {f.get('failure_mode', '-')}"
            f"{' · ' + why if why else ''}{' · hit ' + ', '.join(hits) if hits else ''} · {f.get('object', '')}")


def warning_lines(run: Run, pad_s: float = PAD_S) -> list[tuple[float, str, str]]:
    """(clip start, level, text) per yellow pick, its warning ids named. What the Warnings view lists, never mixed into
    Recent failures: yellow passes the gate (Zach: "to pass we just want no red"), it is shown, never hidden."""
    lines = []
    for pick in events_named(run, "pick"):
        f = pick["fields"]
        tier, warnings = tier_of(run, f)
        if tier == "yellow":
            text = _pick_text(f, tier, warnings) + f"  [clip {pick['start'] - pad_s:.1f}–{pick['end'] + pad_s:.1f} s]"
            lines.append((max(0.0, pick["start"] - pad_s), TIER_LEVEL[tier], text))
    return sorted(lines)


def failure_lines(run: Run, pad_s: float = PAD_S) -> list[tuple[float, str, str]]:
    """(clip start, level, text) per red pick (and per unsuccessful pick soft cannot score: it blocks "no red" too), and
    per rejected collision outside one (a collision inside a failed pick is folded into its line: the cause, one clip
    not two). What Recent failures lists; yellows are warning_lines'."""
    rejected = [e for e in events_named(run, "collision") if e["fields"].get("accepted") in (False, "False")]
    tiered = [(e, *tier_of(run, e["fields"])) for e in events_named(run, "pick")]
    failed = [(e, tier, warnings) for e, tier, warnings in tiered
              if tier == "red" or (tier == UNSCORED and e["fields"].get("outcome") != "success")]  # fmt: skip
    folded: set[int] = set()
    lines = []
    # WHY a yellow pick's collision is not folded here: its hit stays its own line, the pick's line is a warning
    for pick, tier, warnings in failed:
        f = pick["fields"]
        hits = []
        for k, hit in enumerate(rejected):
            if hit["fields"].get("case") == f.get("case") and pick["start"] <= hit["start"] <= pick["end"]:
                folded.add(k)
                name = f"{hit['fields'].get('link_a')} ↔ {hit['fields'].get('link_b')}"
                if name not in hits:
                    hits.append(name)
        text = _pick_text(f, tier, warnings, hits) + f"  [clip {pick['start'] - pad_s:.1f}–{pick['end'] + pad_s:.1f} s]"
        # an unscored pick keeps its outcome's level (a fail is still an ERROR line); it just gets no tier colour
        level = "ERROR" if tier == "red" else OUTCOME_LEVEL.get(str(f.get("outcome")), "WARN")
        lines.append((max(0.0, pick["start"] - pad_s), level, text))
    for k, hit in enumerate(rejected):
        if k in folded:
            continue
        f = hit["fields"]
        text = (f"case {f.get('case')} · collision {f.get('link_a')} ↔ {f.get('link_b')} · {f.get('stage', '-')}"
                f"{' · ' + f['code'] if f.get('code') else ''}  [at {hit['start']:.2f} s]")
        lines.append((max(0.0, hit["start"] - pad_s), "WARN", text))
    return sorted(lines)


def summary_markdown(run: Run) -> str:
    picks = [e["fields"] for e in events_named(run, "pick")]
    counts: dict[str, int] = defaultdict(int)
    for f in picks:
        counts[str(f.get("outcome"))] += 1
    rejected = sum(1 for e in events_named(run, "collision") if e["fields"].get("accepted") in (False, "False"))
    tag = run.tags
    rows = "\n".join(f"- {k}: **{counts.get(k, 0)}**" for k in ("success", "fail", "declined", "decline_error"))
    contract = tag.get("contract", "?")
    warn = "" if contract in CONTRACTS else f"\n\n**Not an `{CONTRACT}` run** (contract tag: `{contract}`): names may not match.\n"
    derived = "" if contract == CONTRACT else " (tiers from bam_pick_ladder.soft via the contract: an `sppm-run/1` run)"
    return (f"# {run.name}\n\n**{tier_line(run)}**{derived}\n\n"
            "green = clean · yellow = succeeded with warnings, or a named miss · red = an error. Gate: no red.\n\n"
            f"- cell: **{tag.get('cell', '?')}**\n- back end: **{run.backend}** · seed {tag.get('seed', '?')}"
            f" · planner {tag.get('planner', '?')} · grasp source {tag.get('grasp_source', '?')}\n"
            f"- picks: **{len(picks)}** · rejected collisions: **{rejected}**\n\n{rows}\n\n"
            "SPPM is scored only by the ruler (bam_pick_ladder → bam_trajgen_bench `sppm-3`); this page counts outcomes,"
            f" it never scores.{warn}")


# ── logging ────────────────────────────────────────────────────────────────────────────────────────────────────


def _part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_") or "x"


def _linear_joints(urdf: Path | None) -> set[str]:
    if urdf is None:
        return set()
    try:
        from robot_dashboards.dashboards._motion_state_helpers import urdf_tree

        return {j.name for j in urdf_tree(str(urdf)).joints() if j.joint_type == "prismatic"}
    except Exception:
        return set()


def _scale(joint: str, linear: set[str]) -> tuple[float, str]:
    return (MM, "mm") if joint in linear else (DEG, "°")


def _series(rec: Any, entity: str, t: np.ndarray, values: np.ndarray, name: str, colour: Any, width: float = 1.5) -> None:
    import rerun as rr
    from robot_msg_viz import TIMELINE

    rec.log(entity, rr.SeriesLines(names=name, colors=[colour], widths=[width]), static=True)
    rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=np.asarray(t, dtype=np.float64))],
                     columns=rr.Scalars.columns(scalars=np.asarray(values, dtype=np.float64)))  # fmt: skip


def _on(t_from: np.ndarray, values: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    return np.interp(t_to, t_from, values) if len(t_from) else np.full(len(t_to), np.nan)


def log_joints(rec: Any, run: Run, linear: set[str], plan: bool = True) -> list[str]:
    """Plan / command / measured per joint, tracking error (command − measured on the measured samples), effort and
    temperature when the state carries them. Returns the joints drawn."""
    joints = list(run.state.names if run.state else run.command.names if run.command else ())
    for j, joint in enumerate(joints):
        scale, _ = _scale(joint, linear)
        base = f"{ROOT}/joints/{_part(joint)}"
        sources = [("measured", run.state), ("command", run.command)] + ([("plan", run.plan)] if plan else [])
        for label, data in sources:
            if data is not None and joint in data.names:
                k = data.names.index(joint)
                width = 4.0 if label == "plan" else 1.5
                _series(rec, f"{base}/{ENTITY[label]}", data.t, data.position[:, k] * scale, label, COLOURS[label], width)
        if run.state is not None and run.command is not None and joint in run.command.names:
            k = run.command.names.index(joint)
            commanded = _on(run.command.t, run.command.position[:, k], run.state.t)
            _series(rec, f"{ROOT}/tracking_error/{_part(joint)}", run.state.t,
                    (commanded - run.state.position[:, j]) * scale, joint, _joint_colour(j))  # fmt: skip
        for signal, values in (("effort", run.state.effort if run.state else None),
                               ("temperature", run.state.temperature if run.state else None)):
            if values is not None and values.ndim == 2 and values.shape[1] > j and np.isfinite(values[:, j]).any():
                _series(rec, f"{ROOT}/{signal}/{_part(joint)}", run.state.t, values[:, j], joint, _joint_colour(j))
    return joints


def _joint_colour(j: int) -> tuple[int, int, int]:
    from robot_dashboards.robot_viewer import CYCLE

    return CYCLE[j % len(CYCLE)]


def log_arm(rec: Any, run: Run, name: str, data: Joints | None, colour: tuple[int, ...]) -> bool:
    """The run's URDF at /world/<name>/robot, its joints driven by `data` (robot_msgs' recipe, as robot_viewer)."""
    if run.urdf is None or data is None:
        return False
    import rerun as rr
    from robot_msg_viz import TIMELINE
    from robot_msg_viz._engine import part as entity_part

    from robot_dashboards.dashboards._motion_state_helpers import log_arm as draw_arm

    tree = draw_arm(rec, run.urdf, name, colour)
    for joint in tree.joints():
        if joint.joint_type == "fixed":
            continue
        entity = f"/world/{name}/robot/joint_transforms/{entity_part(joint.name)}"
        if joint.name not in data.names:
            rec.log(entity, joint.compute_transform(0.0, clamp=False), static=True)
            continue
        k = data.names.index(joint.name)
        rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=data.t)],
                         columns=joint.compute_transform_columns(data.position[:, k].tolist(), clamp=False))  # fmt: skip
    return True


def log_object(rec: Any, run: Run) -> bool:
    if not len(run.object_t):
        return False
    import rerun as rr
    from robot_msg_viz import TIMELINE

    rec.send_columns("/world/object", indexes=[rr.TimeColumn(TIMELINE, duration=run.object_t)],
                     columns=rr.Transform3D.columns(translation=run.object_pose[:, :3],
                                                    quaternion=run.object_pose[:, 3:]))  # fmt: skip
    rec.log("/world/object/marker", rr.Boxes3D(half_sizes=[[0.015, 0.015, 0.015]], colors=[(230, 90, 90)],
                                               fill_mode="solid"), static=True)  # fmt: skip
    return True


def log_lanes(rec: Any, run: Run, offset: float = 0.0, colours: bool = True) -> None:
    """Stage, pick and collision as state lanes; every event as a text log line (declines also on their own log)."""
    import rerun as rr
    from robot_msg_viz import TIMELINE

    def at(t: float) -> None:
        rec.set_time(TIMELINE, duration=offset + t)

    for e in run.events:
        f, name = e["fields"], e["name"]
        if name == "stage":
            at(e["start"])
            rec.log(f"{ROOT}/lanes/stage", rr.StateChange(state=str(f.get("stage"))))
        elif name == "pick":
            at(e["start"])
            rec.log(f"{ROOT}/lanes/pick", rr.StateChange(state=pick_state(run, f)))
            at(e["end"])
            rec.log(f"{ROOT}/lanes/pick", rr.StateChange(state="between picks"))
        elif name == "collision":
            ok = f.get("accepted") in (True, "True")
            at(e["start"])
            rec.log(f"{ROOT}/lanes/collision", rr.StateChange(
                state=f"{'accepted' if ok else 'COLLISION'}: {f.get('link_a')} ↔ {f.get('link_b')}"))  # fmt: skip
            # WHY at least 0.25 s: a one-sample contact is a zero-width span the lane never shows
            at(max(e["end"], e["start"] + 0.25))
            rec.log(f"{ROOT}/lanes/collision", rr.StateChange(state="no contact"))
        level = "INFO"
        if name == "pick":
            level = TIER_LEVEL[tier_of(run, f)[0]]
        elif name == "collision" and f.get("accepted") in (False, "False"):
            level = "WARN"
        text = f"{name} · " + " · ".join(f"{k}={v}" for k, v in f.items())
        at(e["start"])
        rec.log(f"{ROOT}/events", rr.TextLog(text, level=level))
        if name == "decline":
            rec.log(f"{ROOT}/declines", rr.TextLog(f"case {f.get('case')} · {f.get('reason')}"
                                                  f"{' · ' + str(f['detail']) if f.get('detail') else ''}", level="INFO"))
    at(0.0)
    rec.log(f"{ROOT}/lanes/collision", rr.StateChange(state="no contact"))
    if colours:
        lane_colours(rec, run)


QUIET, GOOD, WARN, BAD = (90, 90, 96), (70, 150, 90), (230, 160, 40), (220, 60, 60)
TIER_COLOURS = {"green": GOOD, "yellow": WARN, "red": BAD, UNSCORED: QUIET}
FAILURES_TAB = "Recent failures · red, then warnings · yellow"  # its name, also `tab=` to open it


def pick_state(run: Run, fields: dict[str, Any]) -> str:
    """The pick lane's state for one pick: `case 3 · fail · red` (the outcome kept, the tier beside it)."""
    return f"case {fields.get('case')} · {fields.get('outcome')} · {tier_of(run, fields)[0]}"


def pick_lane_colours(run: Run) -> dict[str, tuple[int, int, int]]:
    """{pick lane state: colour}, coloured by tier (green / amber / red / grey unscored)."""
    return {pick_state(run, e["fields"]): TIER_COLOURS[tier_of(run, e["fields"])[0]] for e in events_named(run, "pick")}


def lane_colours(rec: Any, run: Run) -> None:
    """Fixed colours for the pick and collision lanes. WHY (Zach's calm-UI rule): amber and red only for problems, so
    "no contact" and a success are never the red or amber that Rerun's automatic palette may give them. The pick lane
    is coloured by tier, not outcome (Zach 2026-12-01: "not just pass fail but the 3 tier system")."""
    import rerun as rr

    picks = pick_lane_colours(run)
    rec.log(f"{ROOT}/lanes/pick", rr.StateConfiguration(values=["between picks", *picks],
                                                        colors=[QUIET, *picks.values()]), static=True)  # fmt: skip
    hits = {}
    for e in events_named(run, "collision"):
        ok = e["fields"].get("accepted") in (True, "True")
        hits[f"{'accepted' if ok else 'COLLISION'}: {e['fields'].get('link_a')} ↔ {e['fields'].get('link_b')}"] = (
            QUIET if ok else BAD)
    rec.log(f"{ROOT}/lanes/collision", rr.StateConfiguration(values=["no contact", *hits],
                                                             colors=[(45, 45, 50), *hits.values()]), static=True)  # fmt: skip


def log_failures(rec: Any, run: Run, offset: float = 0.0, prefix: str = "") -> int:
    import rerun as rr
    from robot_msg_viz import TIMELINE

    lines = failure_lines(run)
    for t, level, text in lines:
        rec.set_time(TIMELINE, duration=offset + t)
        rec.log(f"{ROOT}/failures", rr.TextLog(prefix + text, level=level))
    if not lines:
        rec.set_time(TIMELINE, duration=offset)
        rec.log(f"{ROOT}/failures", rr.TextLog(prefix + "no red picks or rejected collisions", level="INFO"))
    yellows = warning_lines(run)
    for t, level, text in yellows:
        rec.set_time(TIMELINE, duration=offset + t)
        rec.log(f"{ROOT}/warnings", rr.TextLog(prefix + text, level=level))
    if not yellows:
        rec.set_time(TIMELINE, duration=offset)
        rec.log(f"{ROOT}/warnings", rr.TextLog(prefix + "no yellow picks", level="INFO"))
    return len(lines)


def log_videos(rec: Any, run: Run) -> list[str]:
    """Each attached MP4 at /sppm/video/<name>. Frame times: a `<name>.csv` beside it with a `t` column (run clock),
    else the video's own timestamps from the run's start. Returns the entity paths."""
    import rerun as rr
    from robot_msg_viz import TIMELINE

    out = []
    for mp4 in run.videos:
        entity = f"{ROOT}/video/{_part(mp4.stem)}"
        asset = rr.AssetVideo(path=str(mp4))
        rec.log(entity, asset, static=True)
        stamps_ns = np.asarray(asset.read_frame_timestamps_nanos())
        csv = mp4.with_suffix(".csv")
        if csv.is_file():
            import csv as csv_lib

            with csv.open() as handle:
                times = np.asarray([float(row["t"]) for row in csv_lib.DictReader(handle)])
            n = min(len(times), len(stamps_ns))
            times, stamps_ns = times[:n], stamps_ns[:n]
        else:
            times = stamps_ns / 1e9
        rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=times)],
                         columns=rr.VideoFrameReference.columns_nanos(stamps_ns))  # fmt: skip
        out.append(entity)
    return out


def log_target_vs_run(rec: Any, run: Run) -> Any | None:
    """traj_compare's Target vs run page (the plan as its target, the measured joints as the run), logged by traj_compare
    under /target_vs_run, its blueprint moved there; None when the run has no plan, state or URDF."""
    if run.plan is None or run.state is None or run.urdf is None:
        return None
    from robot_msgs.trajectory import JointTrajectory
    from traj_compare.rerun_target_run import _view

    from robot_dashboards.rerun_catalog import _Writer, narrow_3d, prefix_blueprint

    shared = [j for j in run.state.names if j in run.plan.names]
    if not shared:
        return None
    measured = run.state.position[:, [run.state.names.index(j) for j in shared]]
    planned = run.plan.position[:, [run.plan.names.index(j) for j in shared]]
    order = np.argsort(run.plan.t, kind="stable")
    t_plan, keep = np.unique(run.plan.t[order], return_index=True)
    view = _view(JointTrajectory(t=run.state.t, joint_names=list(shared), positions=measured),
                 JointTrajectory(t=t_plan, joint_names=list(shared), positions=planned[order][keep]),
                 run.urdf, None, None, "measured", None, None, "ruler", {"wrenches": None, "events": None, "plots": None})
    writer = _Writer(rec, TV_ROOT)
    view.log(writer)
    page = prefix_blueprint(view.blueprint(), TV_ROOT)
    if writer.world:
        narrow_3d(page, writer.world)
    return getattr(page, "root_container", page)


# ── blueprints ─────────────────────────────────────────────────────────────────────────────────────────────────


def _joint_grid(joints: Sequence[str], linear: set[str], title: str) -> Any:
    import rerun.blueprint as rrb

    views = [rrb.TimeSeriesView(origin=f"{ROOT}/joints/{_part(j)}", name=f"{j} [{_scale(j, linear)[1]}]") for j in joints]
    return rrb.Grid(*views, name=title)


def _lanes_row(tiers: str = "") -> Any:
    import rerun.blueprint as rrb

    # WHY the tier counts in the lane's name: the one line every SPPM layout always shows, so G · Y · R and the gate
    # are read without opening a tab
    name = f"stage · pick ({tiers}) · collision" if tiers else "stage · pick · collision"
    return rrb.Horizontal(
        rrb.StateTimelineView(origin=f"{ROOT}/lanes", name=name),
        rrb.TextLogView(origin=f"{ROOT}/events", name="events"),
        column_shares=[3, 2],
    )


def _scene(name: str, arms: Sequence[str]) -> Any:
    import rerun.blueprint as rrb

    contents = ["/world"] + [f"/world/{a}/**" for a in arms] + ["/world/object/**"]
    return rrb.Spatial3DView(origin="/world", contents=contents, name=name)


def blueprint(key: str, run: Run, joints: Sequence[str], linear: set[str], *, has_3d: bool, videos: Sequence[str] = (),
              target_vs_run: Any = None, has_effort: bool = False, has_temperature: bool = False,
              tab: int | str | None = None) -> Any:
    import rerun.blueprint as rrb

    failures = rrb.Horizontal(
        rrb.TextLogView(origin=f"{ROOT}/failures", name="Recent failures · red (click one: the cursor lands on its clip)"),
        rrb.TextLogView(origin=f"{ROOT}/warnings", name="Warnings · yellow (passes the gate; click one for its clip)"),
        column_shares=[1, 1], name=FAILURES_TAB)  # fmt: skip
    summary = rrb.TextDocumentView(origin=f"{ROOT}/summary", name="Run")
    error = rrb.TimeSeriesView(origin=f"{ROOT}/tracking_error", name="tracking error (command − measured) [° / mm]")
    video_views = [rrb.Spatial2DView(origin=v, name=v.rsplit("/", 1)[-1].replace("_", " ")) for v in videos]
    if key == "sppm_kinematics":
        top = rrb.Horizontal(_scene("arm", ["measured"]) if has_3d else summary,
                             rrb.Vertical(summary, rrb.TextLogView(origin=f"{ROOT}/declines", name="declines"),
                                          row_shares=[3, 2]) if has_3d else rrb.TextLogView(origin=f"{ROOT}/declines", name="declines"),
                             column_shares=[3, 2])  # fmt: skip
        tabs = [_joint_grid(joints, linear, "joints [° / mm]"), failures, error]
    elif key == "sppm_physics":
        scene = [_scene("arm · measured + commanded", ["measured", "command"])] if has_3d else []
        top = rrb.Horizontal(*(scene + video_views or [summary]))
        tabs = [_joint_grid(joints, linear, "planned vs executed [° / mm]"), error,
                rrb.Vertical(rrb.StateTimelineView(origin=f"{ROOT}/lanes", contents=[f"{ROOT}/lanes/collision"],
                                                   name="contacts"),
                             rrb.TextLogView(origin=f"{ROOT}/events", name="collision events"), name="contacts"),
                failures, summary]  # fmt: skip
        if target_vs_run is not None:
            target_vs_run.name = "target vs run (traj_compare)"
            tabs.insert(2, target_vs_run)
    elif key == "sppm_reality":
        # WHY the commanded arm over the measured one is the twin overlay here: a run folder carries the joints, not the
        # rendered overlay; an attached *overlay*.mp4 (data_recorder.overlay's render) shows beside the cameras
        scene = [_scene("twin overlay · measured + commanded", ["measured", "command"])] if has_3d else []
        top = rrb.Horizontal(*(video_views + scene or [summary]))
        tabs = [_joint_grid(joints, linear, "q vs command [° / mm]"), error]
        if has_effort:
            tabs.append(rrb.TimeSeriesView(origin=f"{ROOT}/effort", name="effort / i_q (ServoState.effort)"))
        if has_temperature:
            tabs.append(rrb.TimeSeriesView(origin=f"{ROOT}/temperature", name="temperature [°C]"))
        tabs += [failures, summary]
    else:
        raise KeyError(f"no SPPM layout {key!r}; known: {list(LABELS)}")
    if isinstance(tab, str):  # WHY by index: Rerun resolves an active tab's name only for views, not containers
        names = [str(getattr(t, "name", "") or "") for t in tabs]
        tab = names.index(tab) if tab in names else None
    return rrb.Blueprint(rrb.Vertical(top, rrb.Tabs(*tabs, active_tab=tab), _lanes_row(tier_line(run)), row_shares=[5, 4, 2],
                                      name=LABELS[key]),
                         collapse_panels=True)


# ── the public calls ───────────────────────────────────────────────────────────────────────────────────────────


def key_for(backend: str) -> str:
    if backend not in KEYS:
        raise ValueError(f"backend {backend!r} is not an SPPM back end ({', '.join(BACKENDS)})")
    return KEYS[backend]


def save(out: str | Path, entries: Sequence[Any], key: str | None = None, *, target_vs_run: bool = True,
         tab: int | str | None = None) -> list[str]:
    """One run's SPPM layout as an .rrd (blueprint inside). `key` None: the layout of the run's back end; `tab` the
    middle tab open at start (0 = the joints). Notes back."""
    return write(out, entries, key, target_vs_run=target_vs_run, tab=tab)[0]


def write(out: str | Path, entries: Sequence[Any], key: str | None = None, *, target_vs_run: bool = True,
          tab: int | str | None = None) -> tuple[list[str], Any]:
    """`save`, also returning the blueprint it sent (the tests check every view of it against the file)."""
    import rerun as rr

    if len(entries) != 1:
        raise ValueError(f"an SPPM layout draws one run; got {len(entries)} (Recent failures takes many: save_failures)")
    run = read(entries[0])
    key = key or key_for(run.backend)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # WHY an application id per run and layout: Rerun keeps one blueprint per application id, so `robot-dashboard sppm`
    # opening an R1 Physics run beside an R3 one under one id would draw both with whichever blueprint loaded last
    rec = rr.RecordingStream(f"sppm_{key}_{run.run_id}", recording_id=f"{run.run_id}:{key}")
    rec.save(str(out))
    rec.send_recording_name(f"{LABELS[key]} · {run.name}")
    notes: list[str] = []
    linear = _linear_joints(run.urdf)
    joints = log_joints(rec, run, linear, plan=key != "sppm_kinematics" or run.plan is not None)
    has_3d = log_arm(rec, run, "measured", run.state, (*COLOURS["measured"], 255))
    if key != "sppm_kinematics":
        log_arm(rec, run, "command", run.command, (*COLOURS["command"], 90))
    log_object(rec, run)
    log_lanes(rec, run)
    log_failures(rec, run)
    rec.log(f"{ROOT}/summary", rr.TextDocument(summary_markdown(run), media_type=rr.MediaType.MARKDOWN), static=True)
    videos = log_videos(rec, run) if key != "sppm_kinematics" else []
    page = None
    if key == "sppm_physics" and target_vs_run:
        try:
            page = log_target_vs_run(rec, run)
        except Exception as error:  # traj_compare refused this run: said, and the rest of the page still draws
            notes.append(f"target vs run: {type(error).__name__}: {error}")
        if page is None and not notes:
            notes.append("target vs run: needs a plan, a measured state and a URDF")
    if not has_3d:
        notes.append("no 3D arm: the run attaches no URDF")
    if key == "sppm_reality" and not videos:
        notes.append("no camera video attached to this run (attachments/*.mp4)")
    if run.tags.get("contract") not in CONTRACTS:
        notes.append(f"not an {CONTRACT} run (contract tag {run.tags.get('contract')!r})")
    effort = run.state is not None and run.state.effort is not None
    temperature = run.state is not None and run.state.temperature is not None
    sent = blueprint(key, run, joints, linear, has_3d=has_3d, videos=videos, target_vs_run=page, has_effort=effort,
                     has_temperature=temperature, tab=tab)  # fmt: skip
    rec.send_blueprint(sent, make_active=True, make_default=True)
    rec.flush()
    rec.disconnect()
    return notes, sent


# ── Recent failures across runs ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Failure:
    """One failure clip: a failed pick or decline error (`runs.query("pick", ...)`) or a rejected collision."""

    kind: str  # "pick" | "collision"
    run_id: str
    path: Path
    start: float  # epoch s, padded
    end: float
    event_start: float
    fields: dict[str, Any]
    collisions: tuple[str, ...] = ()  # the rejected collisions inside a failed pick, folded into its clip
    run_name: str = ""
    tier: str = "red"  # red | yellow | unscored (an unsuccessful pick soft cannot score); a collision clip is with reds
    warnings: str = ""

    def title(self) -> str:
        f = self.fields
        if self.kind == "pick":
            return _pick_text(f, self.tier, self.warnings, self.collisions).removesuffix(f" · {f.get('object', '')}")
        return f"case {f.get('case')} · collision {f.get('link_a')} ↔ {f.get('link_b')} · {f.get('stage', '-')}"


def recent_failures(runs: Any = None, limit: int | None = 50, pad_s: float = PAD_S) -> list[Failure]:
    """The failure clips of `runs` (paths/ids, None = data_recorder's catalog): first the reds, newest first — every
    pick with outcome fail or decline_error (runs.query("pick", where=..., pad_s=2)) that is red (or that soft cannot
    score) and every rejected collision (runs.events) — then the yellow picks as warnings, newest first, never mixed."""
    from data_recorder import runs as recorder

    import dataclasses

    picks: list[Failure] = []
    names: dict[Path, tuple[str, str]] = {}

    def name_of(path: Path) -> str:
        return run_of(path)[0]

    def run_of(path: Path) -> tuple[str, str]:
        if path not in names:
            manifest = recorder.Entry.load(path).manifest
            tags = manifest.get("tags") or {}
            world = str(tags.get("world") or LADDER_WORLD.get(str(manifest.get("backend")), "?"))
            names[path] = (f"{tags.get('cell', path.name)} · {tags.get('world', '?')} · seed {tags.get('seed', '?')}",
                           world)  # fmt: skip
        return names[path]

    for outcome in FAILED_OUTCOMES:
        # WHY topics=/events: the clip's span is what is wanted here; its joints are read once per run by save_failures
        for clip in recorder.query("pick", where={"outcome": outcome}, pad_s=pad_s, topics=["/events"], runs=runs):
            e = clip.event
            tier, warnings = _tier(dict(e.fields), run_of(e.path)[1])
            picks.append(Failure("pick", e.run_id, e.path, clip.start, clip.end, e.start, dict(e.fields),
                                 run_name=name_of(e.path), tier=tier, warnings=warnings))  # fmt: skip
    # the picks that did not fail but are yellow (a knocked neighbour, a named miss): warnings, from the same events
    for e in recorder.events("pick", where={"outcome": lambda v: v not in FAILED_OUTCOMES}, runs=runs):
        tier, warnings = _tier(dict(e.fields), run_of(e.path)[1])
        if tier == "yellow" or (tier == UNSCORED and e.fields.get("outcome") != "success"):
            picks.append(Failure("pick", e.run_id, e.path, e.start - pad_s, e.end + pad_s, e.start, dict(e.fields),
                                 run_name=name_of(e.path), tier=tier, warnings=warnings))  # fmt: skip
    found = [p for p in picks if p.tier != "green"]
    for e in recorder.events("collision", where={"accepted": lambda v: v in (False, "False")}, runs=runs):
        hit = f"{e.fields.get('link_a')} ↔ {e.fields.get('link_b')}"
        # WHY fold: a rejected collision inside a failed pick of the same case is that pick's cause, one clip not two
        owner = next((k for k, p in enumerate(found) if p.kind == "pick" and p.tier != "yellow" and p.path == e.path
                      and p.fields.get("case") == e.fields.get("case") and p.start <= e.start <= p.end), None)  # fmt: skip
        if owner is not None:
            if hit not in found[owner].collisions:
                found[owner] = dataclasses.replace(found[owner], collisions=(*found[owner].collisions, hit))
            continue
        found.append(Failure("collision", e.run_id, e.path, e.start - pad_s, e.end + pad_s, e.start, dict(e.fields),
                             run_name=name_of(e.path)))  # fmt: skip
    reds = sorted((f for f in found if f.tier != "yellow"), key=lambda f: f.event_start, reverse=True)
    yellows = sorted((f for f in found if f.tier == "yellow"), key=lambda f: f.event_start, reverse=True)
    # WHY reds first: the gate is "no red" (Zach 2026-12-01), so the clips that fail it lead; a limit cuts yellows first
    found = reds + yellows
    return found[:limit] if limit else found


def save_failures(out: str | Path, runs: Any = None, limit: int | None = 50, pad_s: float = PAD_S) -> list[Failure]:
    """The Recent failures preset: each clip's joints, lanes and events, back to back (oldest first), and one line per
    clip at its start on `/sppm/failures`, so a click lands on it. Returns the clips drawn."""
    import rerun as rr
    import rerun.blueprint as rrb
    from data_recorder import runs as recorder
    from robot_msg_viz import TIMELINE

    failures = sorted(recent_failures(runs, limit, pad_s), key=lambda f: f.event_start)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("sppm_recent_failures", recording_id="sppm-recent-failures")
    rec.save(str(out))
    rec.send_recording_name(f"SPPM · recent failures · {len(failures)} clips")
    cache: dict[Path, Run] = {}
    joints_seen: list[str] = []
    clip_events: list[dict[str, Any]] = []
    offset = 0.0
    rows = ["| # | at [s] | tier | clip | run |", "|---|---|---|---|---|"]
    for n, failure in enumerate(failures, start=1):
        if failure.path not in cache:
            cache[failure.path] = read(recorder.Entry.load(failure.path))
        run = cache[failure.path]
        t0 = float(recorder.Entry.load(failure.path).manifest.get("t0_epoch") or 0.0)
        lo, hi = failure.start - t0, failure.end - t0
        clip = _clip(run, lo, hi)
        linear = _linear_joints(run.urdf)
        for j, joint in enumerate(clip.state.names if clip.state else ()):
            if joint not in joints_seen:
                joints_seen.append(joint)
            scale, _ = _scale(joint, linear)
            for label, data in (("measured", clip.state), ("command", clip.command), ("plan", clip.plan)):
                if data is not None and joint in data.names and len(data.t):
                    k = data.names.index(joint)
                    rec.set_time(TIMELINE, duration=offset)
                    rec.send_columns(f"{ROOT}/joints/{_part(joint)}/{ENTITY[label]}",
                                     indexes=[rr.TimeColumn(TIMELINE, duration=offset + data.t - lo)],
                                     columns=rr.Scalars.columns(scalars=data.position[:, k] * scale))  # fmt: skip
        clip.events = [{**e, "start": e["start"] - lo, "end": e["end"] - lo} for e in clip.events]
        log_lanes(rec, clip, offset, colours=False)
        clip_events.extend(clip.events)
        rec.set_time(TIMELINE, duration=offset)
        if failure.tier == "yellow":
            rec.log(f"{ROOT}/warnings", rr.TextLog(f"#{n} · {failure.title()} · {failure.run_name}", level="WARN"))
        else:
            level = "WARN" if failure.kind == "collision" or failure.tier == UNSCORED else "ERROR"
            rec.log(f"{ROOT}/failures", rr.TextLog(f"#{n} · {failure.title()} · {failure.run_name}", level=level))
        rows.append(f"| {n} | {offset:.1f} | {failure.tier} | {failure.title()} | {failure.run_name} |")
        offset += (hi - lo) + GAP_S
    lane_colours(rec, Run("", "", "", Path("."), {}, None, None, None, None, events=clip_events))
    for label, colour in COLOURS.items():
        if label != "error":
            for joint in joints_seen:
                rec.log(f"{ROOT}/joints/{_part(joint)}/{ENTITY[label]}", rr.SeriesLines(
                    names=label, colors=[colour], widths=[4.0 if label == "plan" else 1.5]), static=True)  # fmt: skip
    rec.log(f"{ROOT}/summary", rr.TextDocument(
        f"# Recent failures\n\n**red {sum(f.kind == 'pick' and f.tier == 'red' for f in failures)} · unscored "
        f"{sum(f.tier == UNSCORED for f in failures)} · rejected collisions {sum(f.kind == 'collision' for f in failures)}"
        f" · yellow {sum(f.tier == 'yellow' for f in failures)}** (yellow passes the gate: no red)\n\n{len(failures)} clips (±{pad_s:g} s), oldest first, back to back on one timeline. "
        "Click a line in *Recent failures* to land on its clip.\n\n" + "\n".join(rows),
        media_type=rr.MediaType.MARKDOWN), static=True)  # fmt: skip
    views = [rrb.TimeSeriesView(origin=f"{ROOT}/joints/{_part(j)}", name=j) for j in joints_seen]
    rec.send_blueprint(rrb.Blueprint(rrb.Vertical(
        rrb.Horizontal(rrb.TextLogView(origin=f"{ROOT}/failures", name="Recent failures · red (click one)"),
                       *([rrb.TextLogView(origin=f"{ROOT}/warnings", name="Warnings · yellow (click one)")]
                         if any(f.tier == "yellow" for f in failures) else []),
                       rrb.TextDocumentView(origin=f"{ROOT}/summary", name="clips")),
        rrb.Grid(*views, name="joints [° / mm]") if views else rrb.TextDocumentView(origin=f"{ROOT}/summary"),
        _lanes_row(), row_shares=[3, 4, 2], name="SPPM · Recent failures"), collapse_panels=True),
        make_active=True, make_default=True)  # fmt: skip
    rec.flush()
    rec.disconnect()
    return failures


def _clip(run: Run, lo: float, hi: float) -> Run:
    def cut(data: Joints | None) -> Joints | None:
        if data is None:
            return None
        m = (data.t >= lo) & (data.t <= hi)
        return Joints(data.t[m], data.names, data.position[m])

    events = [e for e in run.events if e["end"] >= lo and e["start"] <= hi]
    return Run(run.run_id, run.name, run.backend, run.path, run.tags, run.urdf, cut(run.state), cut(run.command),
               cut(run.plan), events=events)  # fmt: skip


# ── the registry entries (robot_dashboards.layouts) ───────────────────────────────────────────────────────────


def needs(backend: str):
    def check(info: Any) -> str | None:
        if info.runs != 1:
            return "draws one run"
        if info.backends[0] != backend:
            return f"for back end {backend} runs (this run is {info.backends[0]})"
        if not info.has_events:
            return "no /events: an SPPM run logs pick / stage / collision / decline events"
        return None

    return check


def spec(key: str):
    """The Foxglove twin of each layout (layouts.spec): joints, events, the plan and object raw. Rerun is the real page."""

    def build(info: Any) -> Any:
        from robot_dashboards.layouts import joint_tracking, raw_topics  # noqa: F401
        from robot_dashboards.layouts import spec as L

        tabs = [("Joints", joint_tracking(info)), ("Events", L.Split("row", (L.EventLog(), L.RawMessages("/events")), (0.6, 0.4)))]
        for topic in (TOPICS["plan"], TOPICS["object"]):
            if info.topic(topic) is not None:
                tabs.append((topic, L.RawMessages(topic)))
        return L.Tabs(tuple(tabs))

    return build


def describe_failures(failures: Sequence[Failure]) -> str:
    return json.dumps([{"run": f.run_id, "kind": f.kind, "title": f.title(), "start": f.start, "end": f.end}
                       for f in failures], indent=1)  # fmt: skip

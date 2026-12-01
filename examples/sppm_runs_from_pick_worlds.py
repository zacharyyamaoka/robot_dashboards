"""Real SPPM test runs: an old bam_pick_worlds run's cases rewritten as `sppm-run/1` run folders (one per world).

    env -u VIRTUAL_ENV uv run --directory /home/bam/robot_dashboards python examples/sppm_runs_from_pick_worlds.py \
        /home/bam/bam_ws/reports/media/pick-worlds-2026-11-10/r1-run32x3-oracle-flange --seed 20260731 --out /tmp/sppm-runs

WHY this exists: the SPPM viewer layouts (robot_dashboards.layouts.sppm) read run folders written per the frozen SPPM
run contract (/home/bam/sppm_agent/specs/sppm-run-contract.md), and the sim producer that writes them natively runs in a
parallel lane. Until its runs land, this replays the measured joints, targets, tapes, contacts and outcomes of an
existing pick-worlds run through `data_recorder.runs.record(**record_kwargs(...))` so the layouts are tested on real
picks, not on a made-up sine. It is a test-data tool: the producer lane, not this, writes the runs of record.

Mapping (the contract's §2-§4): kinematic -> backend `kin`, mujoco -> `mujoco`; cases back to back on the run clock
(GAP_S apart); per sample `/servo/state` (q, qd measured) and `/servo/command` (q_target); the tape once per case on
`/plan/servo_command_trajectory`; the object on `/world/object`; events `pick` / `stage` (contract `stage_spans`) /
`collision` (one per robot-body/scene-body contact, first to last sample) / `decline`. A world's failure code goes in
`failure_code`; `failure_mode` stays `unclassified`, because which failures-report id a 2026-11-10 failure is was never
recorded and the contract forbids a guess.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("ROBOT_RUNS_LIVE", "off")

from data_recorder.runs import record  # noqa: E402
from robot_msgs.control import ServoCommand, ServoState  # noqa: E402
from robot_msgs.geometry import Point, Pose, PoseStamped, Quaternion  # noqa: E402
from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: E402

CONTRACT_TOOLS = Path(os.environ.get("SPPM_CONTRACT_TOOLS", "/home/bam/sppm_agent/tools"))
sys.path.insert(0, str(CONTRACT_TOOLS))
import sppm_run_contract as C  # noqa: E402

WORLDS = {"kinematic": "kin", "mujoco": "mujoco"}
GAP_S = 1.0
OBJECT_EVERY = 5  # one object pose per 5 samples: enough for the 3D view, a fifth of the bytes


def _episodes(run_dir: Path) -> dict[tuple[int, str, int], dict[str, Any]]:
    rows = {}
    for line in (run_dir / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[(int(row["seed"]), row["world"], int(row["case"]))] = row
    return rows


def _stage_at(spans: list[tuple[str, float, float]], t: float) -> str:
    for stage, start, end in spans:
        if start <= t <= end:
            return stage
    return spans[-1][0] if spans else "approach"


def _outcome(row: dict[str, Any]) -> str:
    if row.get("declined"):
        return "decline_error" if row.get("prediction_outcome") == "decline_error" else "declined"
    return "success" if row["passed"] else "fail"


BAM_WS = Path(os.environ.get("BAM_WS", "/home/bam/bam_ws"))
WORKTREE = re.compile(r"/home/bam/bam_ws/\.claude/worktrees/[^/]+/")
# package:// roots the old runs' URDFs name, in the main checkout
PACKAGES = {"robotiq_arg85_description": BAM_WS / "src/external/descriptions/robotiq_arg85_description"}


def _urdf(seed_dir: Path, out_dir: Path) -> Path | None:
    """The run's own URDF with its mesh paths repaired: the cache named meshes in agent worktrees that a sweep has since
    deleted, and ROS package:// URIs nobody resolves here; both point at the same files in the main bam_ws checkout."""
    found = next(iter(sorted(seed_dir.glob("model_cache/**/*.urdf"))), None)
    if found is None:
        return None
    text = WORKTREE.sub(str(BAM_WS) + "/", found.read_text())
    for package, root in PACKAGES.items():
        text = text.replace(f"package://{package}/", f"{root}/")
    out_dir.mkdir(parents=True, exist_ok=True)
    repaired = out_dir / found.name
    repaired.write_text(text)
    return repaired


def convert(run_dir: Path, seed: int, out: Path, cases: list[int] | None = None, worlds=("kinematic", "mujoco"),
            real_fixture: Path | None = None) -> list[Path]:
    """`real_fixture` (an MP4): ALSO write the MuJoCo world as a real-shaped FIXTURE run (backend real, R3 only) with
    that video attached as its camera and a synthetic effort / temperature, to exercise the Reality layout until real
    SPPM runs exist. Its name says SYNTHETIC; it is test data, never evidence."""
    seed_dir = run_dir / f"seed{seed}"
    rows = _episodes(run_dir)
    any_row = next(r for (s, _, _), r in rows.items() if s == seed)
    robot, objects, belt = any_row["robot_rung"], any_row["objects_rung"], any_row["belt_rung"]
    grasp_type = "TD4" if str(any_row["episode_id"]).startswith("four_dof") else "Full6"
    urdf = _urdf(seed_dir, out / ".urdf")
    written = []
    jobs = [(world, WORLDS[world]) for world in worlds] + ([("mujoco", "real")] if real_fixture else [])
    for world, backend in jobs:
        kwargs = C.record_kwargs(robot=robot, grasp_type=grasp_type, belt=belt, objects=objects, backend=backend,
                                 seed=seed, planner="btg", grasp_source=str(any_row.get("grasp_source") or "oracle"),
                                 world=C.LADDER_WORLD[backend])  # fmt: skip
        kwargs["name"] += f" · from {run_dir.name}"
        fixture = backend == "real"
        if fixture:
            kwargs["name"] += " · SYNTHETIC real-shaped fixture (MuJoCo joints, stand-in camera)"
            kwargs["kind"] = "dev"  # WHY not evidence: a fixture must never be kept as the score of record
            kwargs["tags"] = {**kwargs["tags"], "fixture": "synthetic-real"}
        with record(**kwargs, root=out) as run:
            if urdf is not None:
                run.attach(urdf, "robot.urdf")
            if fixture:
                run.attach(real_fixture, "camera_stand_in.mp4")
            offset = 0.0
            case_files = sorted((seed_dir / world).glob("case_*.json"))
            for path in case_files:
                case = int(path.stem.split("_")[1])
                if cases is not None and case not in cases:
                    continue
                offset = _case(run, path, seed_dir, rows[(seed, world, case)], case, grasp_type, offset, fixture)
        written.append(run.path)
    return written


def _event(run: Any, name: str, t: float, end: float | None = None, **fields: Any) -> None:
    fields = {k: v for k, v in fields.items() if v is not None}
    problems = C.check_event(name, fields)
    if problems:
        raise ValueError(f"{name} {fields}: {problems}")
    run.event(name, t=t, end=end, **fields)


def _case(run: Any, path: Path, seed_dir: Path, row: dict[str, Any], case: int, grasp_type: str, offset: float,
          fixture: bool = False) -> float:
    doc = json.loads(path.read_text())
    tape = json.loads((seed_dir / "trajectories" / path.name).read_text()) if (seed_dir / "trajectories" / path.name).is_file() else None
    samples = doc.get("samples") or {}
    t = [float(x) for x in samples.get("t", [])]
    outcome = _outcome(row)
    names = list(tape["joint_names"]) if tape else [f"joint_{j}" for j in range(len(samples["q"][0]))]
    t_end = (t[-1] if t else 0.0)
    spans = []
    planned = row.get("first_failure") != "planning_failed"
    if tape and planned:  # WHY: an unplanned case has no plan of record (its cached tape is a failed attempt)
        run.log("/plan/servo_command_trajectory", ServoCommandTrajectory(
            t=tape["t"], joint_names=names, positions=tape["q"], velocities=tape.get("qd")), t=offset)  # fmt: skip
    if tape and t:
        waypoints = dict(zip(tape["waypoint_names"], tape["t_waypoint"]))
        spans = C.stage_spans(waypoints, t0=0.0, t_end=max(t_end, float(tape["t"][-1])))
    for k, tk in enumerate(t):
        q = samples["q"][k]
        qd = samples["qd"][k] if samples.get("qd") else None
        effort = temperature = None
        if fixture and qd is not None:
            # synthetic, said in the run's name: an effort that follows speed, a winding warming with time
            effort = [0.8 * v for v in qd]
            temperature = [32.0 + 0.05 * (offset + tk) + 0.5 * j for j in range(len(q))]
        run.log("/servo/state", ServoState(name=names, position=q, velocity=qd, effort=effort, temperature=temperature),
                t=offset + tk)
        if samples.get("q_target"):
            run.log("/servo/command", ServoCommand(name=names, position=samples["q_target"][k]), t=offset + tk)
        if k % OBJECT_EVERY == 0 and samples.get("object_position"):
            p, qx = samples["object_position"][k], samples["object_quaternion"][k]
            # WHY xyzw read as stored: bam_pick_worlds logs MuJoCo quaternions as wxyz
            run.log("/world/object", PoseStamped(pose=Pose(position=Point(*p), orientation=Quaternion(
                x=qx[1], y=qx[2], z=qx[3], w=qx[0]))), t=offset + tk)  # fmt: skip
    for stage, start, end in spans:
        _event(run, "stage", offset + start, offset + end, case=case, stage=stage)
    contacts: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for contact in doc.get("contacts") or []:
        key = (str(contact.get("robot_body") or contact.get("body_a")), str(contact.get("scene_body") or contact.get("body_b")),
               bool(contact.get("accepted")))
        contacts.setdefault(key, []).append(contact)
    first_failure_t = None
    for (link_a, link_b, accepted), hits in contacts.items():
        times = [float(h["time_s"]) for h in hits]
        if not accepted:
            first_failure_t = min(times) if first_failure_t is None else min(first_failure_t, min(times))
        code = "conveyor_collision" if "conveyor" in link_b and not accepted else None
        _event(run, "collision", offset + min(times), offset + max(times), case=case, link_a=link_a, link_b=link_b,
               accepted=accepted, stage=_stage_at(spans, min(times)) if spans else None, code=code)  # fmt: skip
    scene = doc.get("scene") or {}
    fields: dict[str, Any] = dict(case=case, outcome=outcome, object=str(row.get("object_type") or scene.get("object_type")),
                                  grasp_type=grasp_type, planned=planned,
                                  passed=bool(row["passed"]), cycle_s=round(t_end, 3),
                                  placed_bin=(doc.get("outcome") or {}).get("placed_bin") or None,
                                  destination_bin=scene.get("destination_bin") or None)  # fmt: skip
    if outcome == "fail":
        fields["stage_failed"] = _stage_at(spans, first_failure_t if first_failure_t is not None else t_end) if spans else "approach"
        fields["failure_mode"] = C.UNCLASSIFIED
        fields["failure_code"] = str(row.get("first_failure") or (row.get("failure_codes") or ["unknown"])[0])
    if outcome in ("declined", "decline_error"):
        fields["decline_reason"] = str(row["declined"])
        fields["prediction"] = str(row.get("prediction_outcome") or "")  or None
        _event(run, "decline", offset, None, case=case, reason=str(row["declined"]),
               detail=str(row.get("cause") or "")[:200] or None)  # fmt: skip
    _event(run, "pick", offset, offset + max(t_end, 0.05), **fields)
    return offset + max(t_end, 0.05) + GAP_S


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, nargs="*")
    parser.add_argument("--world", choices=tuple(WORLDS), nargs="*", default=list(WORLDS))
    parser.add_argument("--real-fixture", type=Path, help="also write a SYNTHETIC real-shaped run with this MP4 as camera")
    args = parser.parse_args()
    for path in convert(args.run_dir, args.seed, args.out, args.cases, tuple(args.world), args.real_fixture):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

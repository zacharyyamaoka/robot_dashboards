"""traj_compare's dataset views fed from run folders: the dataset report and the runs workbench, no npz folders of theirs.

    runs = dataset_runs(entries)                    # each run/1 folder as a traj_compare.dataset.Run
    site = write_dataset_site(entries, out)         # traj_compare's dataset report (targets, league, per-run pages)
    bench = write_workbench(entries, out)           # traj_compare's runs workbench over that site

The adapter: a run folder's commanded joints are the reference, its measured joints one series named by its backend
(real, mujoco, ...), its run.json tags + kind + backend the tags. traj_compare then writes its own folders (npz +
manifest) under `out`, derived and regenerable, as it always has; only where the data comes from changed. Both are
HTML pages (data-ui), not Rerun recordings, so they are app layouts, not catalog blueprints.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def dataset_runs(entries: Sequence[Any]) -> list[Any]:
    from traj_compare.dataset import Run

    from robot_dashboards.layouts.usecases import _command, _joint, _state, _streams

    runs = []
    for entry in entries:
        made = _streams(entry)
        command, state = _command(made), _state(made)
        if command is None or state is None:
            continue  # nothing to compare: the report says how many runs it holds
        m = entry.manifest
        tags = {str(k): str(v) for k, v in (m.get("tags") or {}).items()}
        tags |= {"kind": str(m.get("kind")), "backend": str(m.get("backend")), "deployment": str(m.get("deployment"))}
        runs.append(Run(name=entry.run_id, reference=_joint(command), measured={str(m.get("backend")): _joint(state)},
                        tags=tags, title=str(m.get("name") or entry.run_id)))  # fmt: skip
    return runs


def write_dataset_site(entries: Sequence[Any], out: Path, title: str | None = None) -> Path:
    """traj_compare's dataset report over these runs (every run page built now, so a static server can serve it)."""
    from traj_compare.dataset import write_dataset_report

    runs = dataset_runs(entries)
    if not runs:
        raise ValueError("no run here has both a command and a measured joint stream")
    title = title or str(entries[0].manifest.get("deployment") or "runs")
    return write_dataset_report(runs, Path(out), title=title, group_by=("target",), drill_down="eager",
                                rerun_server=False)  # fmt: skip


def write_workbench(entries: Sequence[Any], out: Path, title: str | None = None) -> Path:
    """traj_compare's runs workbench (dataset · target · playback) over the dataset site of these runs."""
    from traj_compare.runs_workbench import write_runs_workbench

    out = Path(out)
    name = title or str(entries[0].manifest.get("deployment") or "runs")
    site = write_dataset_site(entries, out / "site", name).parent
    return write_runs_workbench({name: site}, out / "workbench", title=name)


def _needs_pairs(info: Any) -> str | None:
    measured = [t for t in info.topics if t.type.split("/")[-1] in ("ServoState", "JointState")]
    commanded = [t for t in info.topics if t.type.split("/")[-1] == "ServoCommand"]
    return None if measured and commanded else "needs a command and a measured joint stream per run"

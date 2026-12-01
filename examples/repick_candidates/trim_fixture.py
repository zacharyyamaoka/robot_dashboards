"""Trim a bam_repick_extract.py output folder into the test fixture (assets/data/repick_candidates_<run>/): the widest and the narrowest
opening's solutions, the cloud strided to ~2500 points, the arm's meshes re-clustered at 8 mm.

    cd ~/robot_dashboards && env -u VIRTUAL_ENV uv run python examples/repick_candidates/trim_fixture.py ~/.cache/robot_dashboards/repick_candidates/pick_loop_full_arm_repick_plan_220121 src/robot_dashboards/assets/data/repick_candidates_220121
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from robot_dashboards.repick_candidates.bam_repick_extract import _decimate


def main(source: Path, out: Path) -> None:
    data = json.loads((source / "candidates.json").read_text())
    arrays = dict(np.load(source / "candidates.npz"))
    gaps = sorted({(r.get("opening") or {}).get("gap_mm") for r in data["solutions"]} - {None})
    keep = {gaps[0], gaps[-1]} if gaps else {None}
    rows = [r for r in data["solutions"] if (r.get("opening") or {}).get("gap_mm") in keep]
    small: dict[str, np.ndarray] = {}
    for k, row in enumerate(rows):
        if row.get("links_key"):
            small[f"sol{k}_links"] = arrays[row["links_key"]]
            row["links_key"] = f"sol{k}_links"
    for mesh in data["meshes"]:
        v, f = _decimate(arrays[f"mesh{mesh['index']}_v"].astype(float), arrays[f"mesh{mesh['index']}_f"].astype(np.int64), 0.008)
        small[f"mesh{mesh['index']}_v"], small[f"mesh{mesh['index']}_f"] = v, f
        mesh["triangles"] = len(f)
    step = max(1, len(arrays["cloud_xyz"]) // 2500)
    small["cloud_xyz"], small["cloud_rgb"] = arrays["cloud_xyz"][::step], arrays["cloud_rgb"][::step]
    out.mkdir(parents=True, exist_ok=True)
    data["solutions"] = rows
    data["trimmed_from"] = str(source)
    (out / "candidates.json").write_text(json.dumps(data, indent=1) + "\n")
    np.savez_compressed(out / "candidates.npz", **small)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

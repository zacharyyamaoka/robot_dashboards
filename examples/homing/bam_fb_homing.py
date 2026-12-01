"""The BAM FB arm's real homing history in the homing_repeatability dashboard.

Reads every dated homed map the rack wrote since 2026-11-13 (robot_diagnostics adapters.bam_homed, read-only), judges
each homing against the ones before it (stock.homing compare_homing), and writes one dashboard tick per homing.

    env -u VIRTUAL_ENV uv run --with-editable ../robot_diagnostics python examples/homing/bam_fb_homing.py --out fb.rrd
    env -u VIRTUAL_ENV uv run --with-editable ../robot_diagnostics python examples/homing/bam_fb_homing.py --show

`--log <jsonl>` reads a homing-stamp/1 log instead (stock.homing.HomingLog, ~/.local/share/robot_homing/<robot>.jsonl).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from robot_diagnostics.adapters import bam_homed
from robot_diagnostics.stock.homing import HomingLog, HomingRepeatabilityConfig, compare_homing, series
from robot_msgs.sensor import JointState
from robot_msgs.std import DiagnosticRecord, Header, Metrics

import robot_dashboards as dash
from robot_dashboards.dashboards.homing_repeatability import slug

LEVEL = {"pass": "ok", "warn": "warn", "fail": "error", "not_run": "unknown"}


def ticks(stamps, config: HomingRepeatabilityConfig):
    """One dashboard tick per homing: the inputs homing_repeatability draws, from compare_homing's numbers."""

    out = []
    t0 = stamps[0].stamp_s
    for i, now in enumerate(stamps):
        drift = compare_homing(stamps[:i], now, config)
        header = Header(stamp=now.stamp_s, frame_id="")
        # the reading of each joint homed now, in now's frame (series() unwraps the earlier ones the same way)
        reading = {j: series(stamps[: i + 1], j)[-1][1] / (180 / math.pi) for j in now.zero_rad}
        dev = {j.joint: j.deviation_deg / (180 / math.pi) for j in drift.joints if j.deviation_deg is not None}
        shift = {j.joint: j.shift_deg / (180 / math.pi) for j in drift.joints if j.shift_deg is not None}
        names, values, records = [], [], []
        for j in drift.joints:
            limits = config.joint_limits.get(j.joint, config.limits)
            names += [f"fail_rad.{j.joint}", f"warn_rad.{j.joint}"]
            values += [math.radians(limits.error_high), math.radians(limits.warn_high)]
            if j.spread_deg is not None:
                names.append(f"spread_rad.{j.joint}"), values.append(math.radians(j.spread_deg))
            if j.span_change_deg is not None:
                names.append(f"span_change_rad.{j.joint}"), values.append(math.radians(j.span_change_deg))
            level = LEVEL[j.verdict]
            records.append(DiagnosticRecord(header=header, path=f"{now.robot}.homing.{slug(j.joint)}", level=level,
                                            code=j.code or ("Unknown" if level == "unknown" else ""),
                                            message=j.cause, mode="operational"))
        inputs = {"reading": JointState(name=tuple(reading), position=list(reading.values()), header=header),
                  "limits": Metrics(names=tuple(names), values=values, header=header, path=f"{now.robot}.homing"),
                  "verdicts": records}
        if dev:
            inputs["deviation"] = JointState(name=tuple(dev), position=list(dev.values()), header=header)
            inputs["shift"] = JointState(name=tuple(shift), position=list(shift.values()), header=header)
        out.append((now.stamp_s - t0, inputs))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--homed-dir", type=Path, default=bam_homed.HOMED_DIR)
    parser.add_argument("--log", type=Path, help="a homing-stamp/1 JSONL log instead of the homed maps")
    parser.add_argument("--out", type=Path, help="write an .rrd")
    parser.add_argument("--show", action="store_true", help="open the Rerun viewer")
    parser.add_argument("--web", action="store_true", help="with --show: the web viewer")
    args = parser.parse_args()
    if args.log:
        stamps, config = HomingLog(args.log).read(), HomingRepeatabilityConfig()
    else:
        stamps, cans = bam_homed.load(args.homed_dir)
        config = bam_homed.config(cans)
    if not stamps:
        raise SystemExit("no homings found")
    run = ticks(stamps, config)
    print(f"{len(stamps)} homings, {stamps[0].robot}")
    if args.out:
        print(dash.save(args.out, "homing_repeatability", run))
    if args.show or not args.out:
        dash.show("homing_repeatability", run, web=args.web)


if __name__ == "__main__":
    main()

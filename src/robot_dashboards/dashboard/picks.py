"""Picks: every `pick` event of every run, as the Robot Dashboard's Picks view reads them (GET /api/picks.json).

    picks.read(roots)                         # every pick as a flat row (cached per run)
    picks.report(roots, since=, until=, backend=, robot=)   # the whole reply: groups, hours, failures, rows, build_s

Read only from each run's `events.jsonl` sidecar (through `data_recorder.runs.events`, which also puts pre-run/1.2
run-relative times on the epoch clock) and its `run.json`. WHY never the MCAPs: the archive is a loaded HDD and the
run list already takes seconds (Zach's brief, 2026-12-01). A run without a sidecar has no picks here.

Each run's picks are cached keyed on its events.jsonl and run.json (mtime_ns, size): a refresh stats two files per run
and re-reads only what grew.

A pick row (one per `pick` event; missing is null, never 0):
    run_id, run, robot, backend, kind, deployment, group ("<robot> · <backend>"), case, object, grasp_type,
    outcome (success | fail | declined), tier (green | yellow | red | null), failure_code, stage_failed, failure_mode,
    decline_reason, warnings, cycle_s, plan_wall_s, motion_s, <stage>_s per stage span of the pick's case,
    start / end (epoch s), started (local "YYYY-MM-DD HH:MM:SS"), hour (local "YYYY-MM-DD HH:00"),
    view_start / view_end (s on the robot viewer's timeline, whose 0 is the run's first chunk start).
"""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from data_recorder import runs as recorder

SCHEMA = "robot-dashboard-picks/1"
STAGES = ("approach", "grasp", "lift", "carry", "place", "return")
DAY_S = 24 * 3600.0
# WHY bridge gaps up to 60 s when measuring active time: picks run back to back with ~1 s between them (the arm going
# home, the next plan), and that is working time; a longer gap is the cell idle (a stop, a reset), never counted.
ACTIVE_GAP_S = 60.0
BACKEND_ORDER = ("real",)  # real first; then the rest by name (Zach: real and sim are never mixed into one number)

_cache: dict[str, tuple[tuple, list[dict[str, Any]]]] = {}
_lock = threading.Lock()
# WHY one reader at a time: the page asks three times at once (its cards, the chart's and the table's data:), and on a
# cold cache each would read the same sidecars off the loaded HDD; the second waits and then finds them cached
_reading = threading.Lock()


# ── reading ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _folders(roots: Sequence[Path]) -> list[Path]:
    """Every run folder under these paths: a root (<root>/<date>/<run_id>/run.json) or a run folder itself."""
    found: list[Path] = []
    for root in roots:
        root = Path(root)
        if (root / "run.json").is_file():
            found.append(root)
            continue
        found.extend(p.parent for p in root.glob("*/*/run.json"))
    return found


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _local(epoch: float, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.fromtimestamp(epoch).strftime(fmt)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN is missing


def _text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) or None
    return str(value)


def _view_zero(manifest: dict[str, Any]) -> float:
    """The robot viewer's 0 for this run, epoch s: its first chunk's start (catalog.robot_run subtracts the first message
    time; run/1.1 files[] carry it), else the run's t0."""
    starts = [float(f["t_start"]) for f in manifest.get("files", []) if isinstance(f.get("t_start"), (int, float))]
    if starts and min(starts) > 1e9:
        return min(starts)
    if manifest.get("t0_epoch"):
        return float(manifest["t0_epoch"])
    text = manifest.get("started_utc")
    return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp() if text else 0.0


def _run_picks(folder: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    events = recorder.events(runs=[folder])
    stages: dict[Any, list[Any]] = {}
    for event in events:
        if event.name == "stage":
            stages.setdefault(event.fields.get("case"), []).append(event)
    robot = manifest.get("robot") or manifest.get("deployment")
    backend = manifest.get("backend")
    zero = _view_zero(manifest)
    out: list[dict[str, Any]] = []
    for index, event in enumerate(e for e in events if e.name == "pick"):
        f = dict(event.fields)
        case = f.get("case")
        row: dict[str, Any] = {
            "id": f"{manifest.get('run_id', folder.name)}#{index}",
            "run_id": manifest.get("run_id", folder.name),
            "run": manifest.get("name") or manifest.get("run_id", folder.name),
            "robot": robot,
            "backend": backend,
            "kind": manifest.get("kind"),
            "deployment": manifest.get("deployment"),
            "group": f"{robot or '—'} · {backend or '—'}",
            "case": case,
            "object": _text(f.get("object")),
            "grasp_type": _text(f.get("grasp_type")),
            "outcome": _text(f.get("outcome")) or ("success" if f.get("passed") else "fail"),
            "tier": _text(f.get("tier")),
            "failure_code": _text(f.get("failure_code")),
            "stage_failed": _text(f.get("stage_failed")),
            "failure_mode": _text(f.get("failure_mode")),
            "decline_reason": _text(f.get("decline_reason")),
            "warnings": _text(f.get("warnings")),
            # WHY the span when cycle_s is missing: older runs only carry start/end; the pick span is its cycle
            "cycle_s": _number(f.get("cycle_s")) if f.get("cycle_s") is not None else round(event.end - event.start, 3),
            "plan_wall_s": _number(f.get("plan_wall_s")),
            "motion_s": _number(f.get("motion_s")),
            "start": event.start,
            "end": event.end,
            "started": _local(event.start),
            "hour": _local(event.start, "%Y-%m-%d %H:00"),
            "view_start": round(event.start - zero, 3),
            "view_end": round(event.end - zero, 3),
        }
        spans = [s for s in stages.get(case, []) if event.start - 1e-3 <= s.start <= event.end + 1e-3]
        for stage in STAGES:
            took = [s.end - s.start for s in spans if s.fields.get("stage") == stage]
            # a stage the pick never reached is null; else its spans summed (a retried stage counts every attempt)
            row[f"{stage}_s"] = round(sum(took), 3) if took else _number(f.get(f"{stage}_s"))
        out.append(row)
    return out


def read(roots: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every pick under these roots, oldest first, and what this call read ({runs, read, cached})."""
    with _reading:
        return _read(roots)


def warm(roots: Sequence[Path]) -> threading.Thread:
    """Fill the cache in the background (the server calls it at start), so the first visit to Picks is not the one that
    reads every sidecar off the HDD."""
    thread = threading.Thread(target=read, args=(list(roots),), name="picks-warm", daemon=True)
    thread.start()
    return thread


def _read(roots: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    stats = {"runs": 0, "read": 0, "cached": 0}
    seen: set[str] = set()
    for folder in _folders(roots):
        sidecar = folder / recorder.EVENTS_FILE
        events_stamp = _stamp(sidecar)
        if events_stamp is None:  # no sidecar: no picks (and never the MCAP fallback)
            continue
        stats["runs"] += 1
        key = str(folder)
        seen.add(key)
        stamp = (events_stamp, _stamp(folder / "run.json"))
        with _lock:
            hit = _cache.get(key)
        if hit and hit[0] == stamp:
            stats["cached"] += 1
            rows.extend(hit[1])
            continue
        try:
            manifest = json.loads((folder / "run.json").read_text())
            found = _run_picks(folder, manifest)
        except (OSError, ValueError, KeyError) as error:  # a run being rewritten: skipped this time, read next refresh
            print(f"picks: skipped {folder.name}: {type(error).__name__}: {error}", flush=True)
            continue
        stats["read"] += 1
        with _lock:
            _cache[key] = (stamp, found)
        rows.extend(found)
    with _lock:
        for gone in set(_cache) - seen:
            if not Path(gone).exists():
                _cache.pop(gone, None)
    rows.sort(key=lambda r: (r["start"], r["run_id"]))
    return rows, stats


# ── summaries ───────────────────────────────────────────────────────────────────────────────────────────────────────
def active_seconds(spans: Iterable[tuple[float, float]], gap_s: float = ACTIVE_GAP_S) -> float:
    """Time the cell was picking: the union of the pick spans, with gaps up to `gap_s` bridged (ACTIVE_GAP_S's WHY)."""
    total, cur = 0.0, None
    for start, end in sorted(spans):
        if cur is None:
            cur = [start, end]
        elif start - cur[1] <= gap_s:
            cur[1] = max(cur[1], end)
        else:
            total += cur[1] - cur[0]
            cur = [start, end]
    if cur is not None:
        total += cur[1] - cur[0]
    return total


def _group_key(row: dict[str, Any]) -> tuple:
    backend = row["backend"] or ""
    rank = BACKEND_ORDER.index(backend) if backend in BACKEND_ORDER else len(BACKEND_ORDER)
    return (rank, backend, row["robot"] or "")


def summary(rows: Sequence[dict[str, Any]], *, now: float, since: float, until: float) -> dict[str, Any]:
    """One group's top line: picks in the last hour and today (local), and over [since, until): counts per outcome,
    success rate (of the picks tried: success / (success + fail); declined is counted apart), picks per minute over the
    active time, median cycle (picks tried)."""
    midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    inside = [r for r in rows if since <= r["end"] < until]
    outcomes = Counter(r["outcome"] for r in inside)
    tried = outcomes["success"] + outcomes["fail"]
    active = active_seconds((r["start"], r["end"]) for r in inside)
    cycles = [r["cycle_s"] for r in inside if r["outcome"] != "declined" and r["cycle_s"] is not None]
    tiers = Counter(r["tier"] for r in inside if r["tier"])
    first = rows[0] if rows else {}
    return {
        "group": first.get("group"), "robot": first.get("robot"), "backend": first.get("backend"),
        "last_hour": sum(1 for r in rows if now - 3600.0 <= r["end"] <= now),
        "today": sum(1 for r in rows if midnight <= r["end"] <= now),
        "picks": len(inside),
        "success": outcomes["success"], "fail": outcomes["fail"], "declined": outcomes["declined"],
        "other": len(inside) - tried - outcomes["declined"],
        "success_rate": round(outcomes["success"] / tried, 4) if tried else None,
        "active_min": round(active / 60.0, 2),
        "per_min": round(len(inside) / (active / 60.0), 3) if active > 0 else None,
        "median_cycle_s": round(statistics.median(cycles), 2) if cycles else None,
        "tiers": dict(tiers),
        "last_pick": max((r["end"] for r in rows), default=None),
    }  # fmt: skip


def failures(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """failure_code × stage_failed over the picks that did not succeed, with each one's share of them. A decline is
    listed under its decline_reason (stage "—": it never started)."""
    missed = [r for r in rows if r["outcome"] != "success"]
    counts = Counter((r["outcome"], r["failure_code"] or r["decline_reason"] or "unclassified", r["stage_failed"])
                     for r in missed)  # fmt: skip
    total = len(missed) or 1
    out = [{"outcome": o, "failure_code": code, "stage_failed": stage, "count": n, "share": round(n / total, 4)}
           for (o, code, stage), n in counts.items()]  # fmt: skip
    return sorted(out, key=lambda x: (-x["count"], x["outcome"], x["failure_code"], x["stage_failed"] or ""))


def hours(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Picks per local hour: [{hour, total, outcome: {...}, tier: {...}}], oldest first; idle hours left out."""
    by: dict[str, dict[str, Any]] = {}
    for r in rows:
        h = by.setdefault(r["hour"], {"hour": r["hour"], "total": 0, "outcome": Counter(), "tier": Counter()})
        h["total"] += 1
        h["outcome"][r["outcome"]] += 1
        h["tier"][r["tier"] or "none"] += 1
    return [{**h, "outcome": dict(h["outcome"]), "tier": dict(h["tier"])} for _, h in sorted(by.items())]


def _when(value: Any) -> float | None:
    """A window end as epoch s: a number, or an ISO date / datetime (local when it has no zone)."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def report(roots: Sequence[Path], *, since: Any = None, until: Any = None, backend: str | None = None,
           robot: str | None = None, now: float | None = None) -> dict[str, Any]:  # fmt: skip
    """The Picks view's reply. Every group's top line over the window (real first); the hours, the failure breakdown and
    the rows of the picked group only. Default window: the 24 h up to the picked group's last pick (no group picked:
    the last real pick, else the last pick of any backend); default group: the first with picks in it (real first)."""
    started = time.perf_counter()
    now = time.time() if now is None else now
    every, stats = read(roots)
    until_s, since_s = _when(until), _when(since)
    defaulted = until_s is None and since_s is None
    def wanted(r: dict[str, Any]) -> bool:
        return (backend in (None, "", "all") or r["backend"] == backend) and (robot in (None, "", "all") or r["robot"] == robot)

    if until_s is None:
        mine = [r["end"] for r in every if wanted(r)] if (backend or robot) else []
        real = [r["end"] for r in every if r["backend"] == "real"]
        last = max(mine or real or [r["end"] for r in every] or [now])
        # WHY +1 s: the window is [since, until) and the last pick must be inside it
        until_s = last + 1.0 if since_s is None else now + 1.0
    if since_s is None:
        since_s = until_s - DAY_S
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for r in every:
        grouped.setdefault(_group_key(r), []).append(r)
    groups = [summary(rows, now=now, since=since_s, until=until_s) for _, rows in sorted(grouped.items())]
    if backend is None and robot is None:
        busy = next((g for g in groups if g["picks"]), groups[0] if groups else None)
        if busy:
            backend, robot = busy["backend"], busy["robot"]
    picked = [r for r in every if since_s <= r["end"] < until_s and wanted(r)]
    picked.sort(key=lambda r: r["start"], reverse=True)
    return {
        "schema": SCHEMA,
        # data-ui's runtime shape, so the same reply feeds the stock table and chart (`data:` of /api/picks.base)
        "id": "robot-picks", "title": "Picks", "titleProperty": "object",
        "window": {"since": since_s, "until": until_s, "since_local": _local(since_s), "until_local": _local(until_s),
                   "default": defaulted},
        "filter": {"backend": backend, "robot": robot},
        "now": now,
        "groups": groups,
        "selected": summary(picked, now=now, since=since_s, until=until_s) if picked else None,
        "hours": hours(picked),
        "failures": failures(picked),
        "rows": picked,
        "read": stats,
        "build_s": round(time.perf_counter() - started, 3),
    }  # fmt: skip


def base(query: str, view: str) -> str:
    """The .base the Picks view's data-ui elements load: `table` (the picks) or `chart` (picks per hour, by outcome or
    by tier). Its `data:` is /api/picks.json with the page's window and filter, so both read the one reply."""
    data = "picks.json" + (f"?{query}" if query else "")
    props = """\
properties:
  started: {displayName: Time}
  group: {displayName: Robot · backend}
  robot: {displayName: Robot}
  backend: {displayName: Backend}
  object: {displayName: Object}
  outcome: {displayName: Outcome, colors: {success: 1, fail: "var(--data-bad)", declined: muted}}
  tier: {displayName: Tier, colors: {green: "var(--data-good)", yellow: "var(--data-warn)", red: "var(--data-bad)"}}
  failure_code: {displayName: Failure (failure_code)}
  stage_failed: {displayName: Failed at (stage_failed)}
  decline_reason: {displayName: Declined because}
  cycle_s: {displayName: Cycle (s)}
  plan_wall_s: {displayName: Plan (s)}
  motion_s: {displayName: Motion (s)}
  approach_s: {displayName: Approach (s)}
  grasp_s: {displayName: Grasp (s)}
  lift_s: {displayName: Lift (s)}
  carry_s: {displayName: Carry (s)}
  place_s: {displayName: Place (s)}
  return_s: {displayName: Return (s)}
  run: {displayName: Run}
  case: {displayName: Case}
  grasp_type: {displayName: Grasp type}
  warnings: {displayName: Warnings}
  hour: {displayName: Hour}
"""
    if view == "chart":
        # WHY two views, not one with a toggle: data-ui's chart draws a view's Vega-Lite as written; the page's
        # Outcome / Tier switch picks the view, and its own Encode bar keeps the linear / log switch
        bars = """\
      mark: {{type: bar, width: {{band: 0.8}}}}
      encoding:
        x: {{field: hour, type: temporal, timeUnit: yearmonthdatehours, title: null}}
        y: {{aggregate: count, title: picks per hour}}
        color: {{field: {field}, title: {title}}}
        order: {{field: {field}}}"""
        return (f"# The Robot Dashboard's picks per hour (robot_dashboards.dashboard.picks.base).\ndata: {data}\n{props}"
                "views:\n"
                f"  - type: chart\n    name: By outcome\n    chart:\n{bars.format(field='outcome', title='Outcome')}\n"
                f"  - type: chart\n    name: By tier\n    chart:\n{bars.format(field='tier', title='Tier')}\n")  # fmt: skip
    return (f"# The Robot Dashboard's picks (robot_dashboards.dashboard.picks.base).\ndata: {data}\n"
            "facets:\n  - outcome\n  - tier\n  - failure_code\n  - object\n  - group\n" + props +
            "views:\n  - type: table\n    name: Picks\n"
            "    order: [started, group, object, outcome, tier, failure_code, stage_failed, cycle_s, approach_s, grasp_s,"
            " lift_s, carry_s, place_s, return_s, plan_wall_s, decline_reason, run]\n"
            "    sort:\n      - {property: started, direction: DESC}\n")  # fmt: skip


__all__ = ["SCHEMA", "STAGES", "active_seconds", "base", "failures", "hours", "read", "report", "summary", "warm"]

if __name__ == "__main__":  # python -m robot_dashboards.dashboard.picks: the reply's top line on the real roots, timed
    for attempt in ("cold", "warm"):
        reply = report([Path(p) for p in os.environ.get("ROBOT_RUNS_ROOT", "").split(os.pathsep) if p] or recorder.roots())
        print(attempt, reply["build_s"], "s", reply["read"], json.dumps(reply["groups"][:2], indent=1))

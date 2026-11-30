"""A part's standard channels — what every page shows beside its data streams — and its contract, as Rerun entities.

    rv.Channels(
        diagnostics=[(t, "real", DiagnosticRecord(...)), ...],   # status (mode) and health (level) over time, per source
        logs=[(t, "real", LogRecord(...)), ...],                 # the driver's log lines
        events=[(t, "INFO", "utility request: reset"), ...],     # utility calls and answers, configure, commands
        settings=[(t, {"exposure_time": 0.004}), ...],           # settings() as read back, each time it changed
    )

Passed to ``save_levels(..., channels={tree path or part name: Channels})``. Every field is optional; a part with none
still shows each panel, saying what is missing (health "unknown", "not read back in this run") instead of an empty view.
State changes are derived: a DiagnosticRecord whose level or mode differs from that source's previous one adds a
``health: ok → error (MoteusFault.33)`` / ``status: operational → initialization`` line to the event stream.

Entities under a level root R (``/part``, or ``/part/<child>`` inside a group's recording):
``R/status/<source>`` and ``R/health/<source>`` StateChange lanes, ``R/events``, ``R/diagnostics``, ``R/logs`` TextLogs,
``R/settings`` and ``R/about`` TextDocuments (the contract, its utilities, the description rows, the sources).

WHY the contract is read from robot_models when it is importable and from CONTRACT_FACTS otherwise: robot_dashboards does
not depend on robot_models (a viewer must not pull a model library in), yet the page should show the contract as
robot_models states it; tests/test_robot_viewer_levels.py holds the copy equal to robot_models when both are here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import rerun as rr
from robot_msg_viz import TIMELINE

# (read type, command type, settings type, calls, utilities: (name, title, side effect, summary)) per Contract key,
# copied from robot_models.interfaces (CONTRACTS, <type>.UTILITIES) on 2026-11-29.
_CALLS = ("read", "status", "diagnostics", "settings", "configure", "utilities", "run", "close")
_CAMERA_UTILITIES = (
    ("check_comms", "Check communication", "query", "take one frame and report its size and how fast it came"),
    ("reset", "Reset…", "interrupts", "restart the camera: the stream drops and comes back at the stored settings"),
    ("identify", "Identify (snapshot)", "interrupts", "take one frame and report what it shows"),
)
CONTRACT_FACTS: dict[str, tuple[str | None, str | None, str | None, tuple[str, ...], tuple[tuple[str, ...], ...]]] = {
    "servo": ("ServoState", "ServoCommand", "ServoSettings", (*_CALLS, "command"), (
        ("check_comms", "Check communication", "query", "read it once and report the joint that answered and how fast"),
        ("reset", "Reset…", "interrupts", "restart it: live settings return to the stored ones, the joint stops"),
        ("identify", "Identify (wiggle)", "moves",
         "a slow +-5 deg wiggle about where it is, three cycles at ~1 Hz, then hold where it started"))),
    "camera/rgb": ("Image", None, "CameraSettings", (*_CALLS, "camera_info"), _CAMERA_UTILITIES),
    "camera/rgbd": ("RgbdFrame", None, "CameraSettings", (*_CALLS, "camera_info"), _CAMERA_UTILITIES),
    "camera/hyperspectral": ("SpectralFrame", None, "CameraSettings", (*_CALLS, "camera_info"), _CAMERA_UTILITIES),
    "gripper": ("JointState", "GripperCommand", "GripperSettings", (*_CALLS, "command"), (
        ("check_comms", "Check communication", "query", "read its width once and report how fast it answered"),
        ("reset", "Reset…", "interrupts", "restart it: live settings return to the stored ones, the jaws stop"),
        ("identify", "Identify (twitch)", "moves", "open the jaws a few millimetres and back"))),
    "conveyor": ("JointState", "ServoCommand", "ConveyorSettings", (*_CALLS, "command"), (
        ("check_comms", "Check communication", "query", "read the belt once and report how fast it answered"),
        ("reset", "Reset…", "interrupts", "restart the drive: the belt stops, live settings return to the stored ones"),
        ("identify", "Identify (jog)", "moves", "run the belt slowly forward for one second, then stop"))),
    "encoder": ("JointState", None, "EncoderSettings", _CALLS, (
        ("check_comms", "Check communication", "query", "read the angle once and report how fast it answered"),
        ("reset", "Reset…", "interrupts", "restart it: live settings return to the stored ones"))),
}  # fmt: skip

LEVELS = ("ok", "warn", "error", "unknown")
MODES = ("initialization", "operational", "maintenance", "software_update", "offline")
HEALTH_STATES = rr.StateConfiguration(values=list(LEVELS), labels=list(LEVELS),
                                      colors=np.array([0x3FA66BFF, 0xE0A030FF, 0xE0484BFF, 0x777777FF], dtype=np.uint32))  # fmt: skip
MODE_STATES = rr.StateConfiguration(values=list(MODES), labels=list(MODES),
                                    colors=np.array([0x8A8F9AFF, 0x4C8DFFFF, 0xE0A030FF, 0xB07CE0FF, 0x444444FF],
                                                    dtype=np.uint32))  # fmt: skip
_TEXT_LEVEL = {"ok": "INFO", "warn": "WARN", "error": "ERROR", "unknown": "DEBUG"}


@dataclass(frozen=True)
class Channels:
    """One part's standard channels over a run (module docstring). Times are on the run's clock, in seconds.

    `diagnostics` / `logs` rows are ``(t, source, record)`` or ``(t, record)`` (source "real"); `events` rows are
    ``(t, text)`` or ``(t, level, text)``; `settings` rows ``(t, {field: value})``; `utilities` overrides the contract's
    ``(name, title, side effect, summary)`` rows (a driver with utilities of its own)."""

    diagnostics: Sequence[tuple] = ()
    logs: Sequence[tuple] = ()
    events: Sequence[tuple] = ()
    settings: Sequence[tuple[float, Mapping[str, Any]]] = ()
    utilities: Sequence[tuple[str, str, str, str]] | None = None


def contract_facts(key: str) -> dict[str, Any] | None:
    """{read, command, settings, calls, utilities} of a Contract key: robot_models' own, else the copy."""
    try:  # WHY optional: robot_dashboards never depends on robot_models (module docstring)
        import importlib

        interfaces = importlib.import_module("robot_models.interfaces")
        contract = interfaces.CONTRACTS[key]
        # WHY the module's UTILITIES: Contract.utilities names them; the rows (title, side effect) live beside it
        rows = importlib.import_module(f"robot_models.interfaces.{key.split('/')[0]}").UTILITIES

        def name(t: Any) -> str | None:
            return None if t is None else t.__name__

        return {"read": name(contract.read_type), "command": name(contract.command_type),
                "settings": name(contract.settings_type), "calls": tuple(contract.calls),
                "utilities": tuple((u.name, u.title, u.side_effect, u.summary) for u in rows),
                "from": "robot_models.interfaces.CONTRACTS"}  # fmt: skip
    except (ImportError, KeyError, AttributeError):
        pass
    if key not in CONTRACT_FACTS:
        return None
    read, command, settings, calls, utilities = CONTRACT_FACTS[key]
    return {"read": read, "command": command, "settings": settings, "calls": calls, "utilities": utilities,
            "from": "robot_dashboards' copy of robot_models (robot_models is not importable here)"}  # fmt: skip


def _rows(rows: Sequence[tuple]) -> list[tuple[float, str, Any]]:
    out = []
    for row in rows:
        if len(row) == 2:
            out.append((float(row[0]), "real", row[1]))
        else:
            out.append((float(row[0]), str(row[1]), row[2]))
    return sorted(out, key=lambda r: r[0])


def _events(rows: Sequence[tuple]) -> list[tuple[float, str, str]]:
    return sorted(((float(r[0]), "INFO", str(r[1])) if len(r) == 2 else (float(r[0]), str(r[1]), str(r[2]))
                   for r in rows), key=lambda r: r[0])  # fmt: skip


def _value(value: Any) -> str:
    if value is None:
        return "— (not supported)"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def settings_markdown(values: Mapping[str, Any], t: float | None) -> str:
    when = f" at {t:.2f} s" if t is not None else ""
    body = "\n".join(f"| `{k}` | {_value(v)} |" for k, v in values.items()) or "| (no fields) | |"
    return f"**Settings, as read back{when}**\n\n| field | value |\n|---|---|\n{body}"


def _log_level(record: Any) -> str:
    level = int(getattr(record, "level", 20))
    return "ERROR" if level >= 40 else "WARN" if level >= 30 else "INFO" if level >= 20 else "DEBUG"


def log_channels(rec: rr.RecordingStream, root: str, channels: Channels | None, hidden: frozenset[str] = frozenset()) -> None:
    """Every channel panel of one part's page gets data: the recorded rows, or a line saying none was recorded.

    `hidden`: sources of the run left out of this tier (``sources=``); their rows are dropped like their streams."""
    ch = channels or Channels()
    events = _events(ch.events)
    diagnostics = [r for r in _rows(ch.diagnostics) if r[1] not in hidden]
    lanes: set[str] = set()
    last: dict[str, tuple[str, str]] = {}
    for t, source, record in diagnostics:
        level, mode = str(getattr(record, "level", "unknown")), str(getattr(record, "mode", ""))
        if source not in lanes:
            rec.log(f"{root}/health/{source}", HEALTH_STATES, static=True)
            rec.log(f"{root}/status/{source}", MODE_STATES, static=True)
            lanes.add(source)
        rec.set_time(TIMELINE, duration=t)
        rec.log(f"{root}/health/{source}", rr.StateChange(state=level))
        if mode:
            rec.log(f"{root}/status/{source}", rr.StateChange(state=mode))
        code, message = str(getattr(record, "code", "") or ""), str(getattr(record, "message", "") or "")
        rec.log(f"{root}/diagnostics", rr.TextLog(f"[{source}] {level} {code or '—'} · {message or '(no message)'}",
                                                  level=_TEXT_LEVEL.get(level, "DEBUG")))  # fmt: skip
        before = last.get(source)
        if before is not None and before[0] != level:
            events.append((t, _TEXT_LEVEL.get(level, "INFO"),
                           f"[{source}] health: {before[0]} → {level}" + (f" ({code})" if code else "")))
        if before is not None and mode and before[1] != mode:
            events.append((t, "INFO", f"[{source}] status: {before[1]} → {mode}"))
        last[source] = (level, mode)
    if not diagnostics:
        # WHY "unknown", never left blank: a part nobody evaluated is never green (robot_msgs DiagnosticRecord LEVELS)
        rec.log(f"{root}/health/unrecorded", HEALTH_STATES, static=True)
        rec.set_time(TIMELINE, duration=0.0)
        rec.log(f"{root}/health/unrecorded", rr.StateChange(state="unknown"))
        rec.log(f"{root}/diagnostics", rr.TextLog("no DiagnosticRecord for this part in this run", level="DEBUG"))
    logs = [r for r in _rows(ch.logs) if r[1] not in hidden]
    for t, source, record in logs:
        rec.set_time(TIMELINE, duration=t)
        rec.log(f"{root}/logs", rr.TextLog(f"[{source}] {getattr(record, 'message', record)}", level=_log_level(record)))
    if not logs:
        rec.set_time(TIMELINE, duration=0.0)
        rec.log(f"{root}/logs", rr.TextLog("no log lines for this part in this run", level="DEBUG"))
    previous = None
    for t, values in sorted(((float(t), dict(v)) for t, v in ch.settings), key=lambda r: r[0]):
        if previous is not None and values != previous:
            changed = ", ".join(f"{k} {_value(previous.get(k))} → {_value(v)}" for k, v in values.items()
                                if previous.get(k) != v)  # fmt: skip
            events.append((t, "INFO", f"settings read back changed: {changed}"))
        rec.set_time(TIMELINE, duration=t)
        rec.log(f"{root}/settings", rr.TextDocument(settings_markdown(values, t), media_type="text/markdown"))
        previous = values
    if not ch.settings:
        rec.log(f"{root}/settings", rr.TextDocument("### Settings\n\nNot read back in this run.",
                                                    media_type="text/markdown"), static=True)  # fmt: skip
    for t, level, text in sorted(events, key=lambda r: r[0]):
        rec.set_time(TIMELINE, duration=t)
        rec.log(f"{root}/events", rr.TextLog(text, level=level))
    if not events:
        rec.set_time(TIMELINE, duration=0.0)
        rec.log(f"{root}/events", rr.TextLog("no events (utility calls, state changes, configure) in this run",
                                             level="DEBUG"))  # fmt: skip

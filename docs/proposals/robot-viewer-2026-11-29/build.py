"""Babble round 2026-11-29: five ways to NAVIGATE a composed robot viewer whose every page belongs to one level of the
hardware tree, the page decided by that level's part type.

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_models/src uv run --directory /home/bam/robot_dashboards \
        python docs/proposals/robot-viewer-2026-11-29/build.py

Writes reports/media/robot-viewer-2026-11-29/rrd/: v1..v5 (one .rrd each: the 22-part cell), v4/ (one .rrd per level
plus contents.rrd), alone/ (a level launched on its own) and e001-servo.rrd (the servo page on E001's six backends).

Zach (Daily Note 2026-11-29:2398): "every single part type defines its own viewer. So it follows the exact same hierarchy
as the hardware interface ... launch the viewer on any single level"; "the part type controls the entire view, including a
3d viewer if it wants it"; "two primary ways ... 1 is group by part type and then the specific part; the other is a
tree"; "show me like the logs, its config, the status, the diagnostics, its like event stream etc."

Fixed across the five (only the navigation and where a page is declared differ):
- ONE page per level, full page, chosen by the level's type: servo, camera/rgb, camera/rgbd, camera/hyperspectral,
  gripper, conveyor, encoder (robot_models.interfaces.CONTRACTS keys), and arm / station / group / cell for the inner
  nodes. Every page shows that level's data streams, status + health over time, diagnostics, event stream (utility
  calls and answers, configure, mode changes), driver logs, settings as they read back, and what the part is.
- the same recording content in v1, v2, v3 and v5 (only the blueprint differs); v4 splits the same content into one
  recording per level.

Entity layout, per part at root R = /cell/<tree path> (v4: R = /part):
  R/read/<signal>/{command,state,error}   scalars; angles in degrees      R/image  camera frames
  R/status  StateChange (robot_msgs MODES)  R/health  StateChange (DiagnosticRecord level)
  R/diagnostics  TextLog (every DiagnosticRecord)  R/events  TextLog  R/logs  TextLog
  R/settings  TextDocument (as read back, re-logged on change)  R/about  TextDocument (type, contract, utilities)

Data, honestly:
- REAL: `pendulum_station/pendulum/can11_hinge` and `pendulum_station/link_camera` are like_keras examples/hw_parts run
  once (capture_station.py): robot_models HardwareInterfaceServo over sim2real's MuJoCo twin of record, and the D435 twin;
  every value is the part's own answer on its like_keras ports (states, DiagnosticRecords, settings read-backs, the
  identify response, the configure to 4 ms, the frames). It is a twin, not the bench.
- REAL: e001-servo.rrd is hardware_interface_agent E001 (the real arm and five backends, via its tools/export_rerun.py)
  and E002's channel records (diagnostics, logs) on the same servo page.
- SYNTHETIC: the two UR5e arms (round 2026-11-28's sample: the real bam_ruckig trajectory, states = it delayed 90 ms
  with sag and noise, the right elbow's driver fault at 2.6 s, wrist_3 heating), their grippers, the infeed belt and
  encoder, the overhead and hyperspectral cameras. Their settings, utilities and dry-run answers come from robot_models'
  Ideal parts (real contract code); their streams, events and logs are sample numbers.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

HERE = Path(__file__).resolve().parent
MEDIA = Path("/home/bam/robot_dashboards/reports/media/robot-viewer-2026-11-29")
OUT = MEDIA / "rrd"
STATION = MEDIA / "station"
HWI = Path("/home/bam/hardware_interface_agent")
DEG = 180.0 / math.pi


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# WHY import round 1, never copy it: the arms, their faults and the camera renders are that round's sample, unchanged
R1 = _load("rv_round1", HERE.parent / "robot-viewer-2026-11-28" / "build.py")
T = R1.T  # 0 .. 5 s at 25 Hz


# ── the hardware tree: 22 parts under 6 inner nodes ───────────────────────────────────────────────────────────────


@dataclass
class Node:
    """One level of the tree. `type` is a robot_models Contract key for a part, or arm / station / group / cell."""

    name: str
    type: str
    children: list[Node] = field(default_factory=list)
    real: bool = False
    detail: dict = field(default_factory=dict)  # the description row: bus, id, joint, model

    @property
    def is_part(self) -> bool:
        return not self.children and self.type not in ("arm", "station", "group", "cell")


UR_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def _arm(name: str, bus: str) -> Node:
    servos = [Node(j, "servo", detail={"joint": f"{j}_joint", "bus": bus, "can_id": i + 1, "model": "UR5e joint (sample)"})
              for i, j in enumerate(UR_JOINTS)]
    return Node(name, "arm", servos + [Node("gripper", "gripper", detail={"bus": bus, "can_id": 7, "model": "2-finger (sample)"}),
                                       Node("wrist_camera", "camera/rgb", detail={"model": "256x192 rgb (sample render)"})])


CELL = Node("cell", "cell", [
    _arm("left_arm", "can0"),
    _arm("right_arm", "can1"),
    Node("pendulum_station", "station", [
        Node("pendulum", "arm", [Node("can11_hinge", "servo", real=True,
                                      detail={"joint": "can11_hinge", "bus": "CAN 11", "model": "MuJoCo twin of record (sim2real)"})]),
        Node("link_camera", "camera/rgbd", real=True, detail={"model": "D435 twin (bam_ws intel_rgbd)"}),
    ]),
    Node("infeed", "group", [
        Node("belt", "conveyor", detail={"bus": "can2", "can_id": 1, "model": "belt on a servo (sample)"}),
        Node("belt_encoder", "encoder", detail={"bus": "can2", "can_id": 2, "model": "14-bit absolute (sample)"}),
    ]),
    Node("overhead_camera", "camera/rgb", detail={"model": "256x192 rgb (sample render)"}),
    Node("sorting_camera", "camera/hyperspectral", detail={"model": "ideal hyperspectral (robot_models M0)"}),
])


def walk(node: Node, prefix: str = "") -> list[tuple[str, Node]]:
    """(tree path, node) depth-first, parents before children; the root is ''."""
    out = [(prefix, node)]
    for child in node.children:
        out += walk(child, f"{prefix}/{child.name}" if prefix else child.name)
    return out


def find(path: str) -> Node:
    return dict(walk(CELL))[path]


def parts(node: Node = CELL) -> list[tuple[str, Node]]:
    return [(p, n) for p, n in walk(node) if n.is_part]


def ent(path: str) -> str:
    return "/cell" + (f"/{path}" if path else "")


TYPE_TITLES = {"servo": "Servos", "camera/rgb": "Cameras", "camera/rgbd": "Cameras", "camera/hyperspectral": "Cameras",
               "gripper": "Grippers", "conveyor": "Conveyors", "encoder": "Encoders", "arm": "Arms", "station": "Stations",
               "group": "Groups", "cell": "Cell"}  # fmt: skip
TYPE_ORDER = ["cell", "arm", "station", "group", "servo", "camera", "gripper", "conveyor", "encoder"]
TYPE_ICON = {"servo": "⚙", "camera": "◉", "gripper": "✋", "conveyor": "⇶", "encoder": "◔", "arm": "🦾", "station": "▣",
             "group": "▤", "cell": "▦"}  # fmt: skip


def family(type_: str) -> str:
    return type_.split("/")[0]


# ── the data: one PartData per part ───────────────────────────────────────────────────────────────────────────────


@dataclass
class PartData:
    t: np.ndarray
    signals: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # signal -> series -> values (on t)
    units: dict[str, str] = field(default_factory=dict)
    frames: list[tuple[float, np.ndarray]] = field(default_factory=list)
    spectrum: tuple[np.ndarray, np.ndarray] | None = None  # (wavelengths nm, centre-pixel values)
    status: list[tuple[float, str]] = field(default_factory=list)
    health: list[tuple[float, str, str, str]] = field(default_factory=list)  # t, level, code, message
    events: list[tuple[float, str, str]] = field(default_factory=list)  # t, level, text
    logs: list[tuple[float, str, str]] = field(default_factory=list)
    settings: list[tuple[float, dict]] = field(default_factory=list)
    utilities: list[tuple[str, str, str]] = field(default_factory=list)  # title, side effect, summary
    contract: dict = field(default_factory=dict)


def _ideal(type_: str, name: str):
    import robot_models.interfaces as rm

    if type_ == "servo":
        return rm.IdealServo(name)
    if type_.startswith("camera/"):
        return rm.IdealCamera(name, type_.split("/")[1])
    return {"gripper": rm.IdealGripper, "conveyor": rm.IdealConveyor, "encoder": rm.IdealEncoder}[type_](name)


def _contract(type_: str) -> dict:
    import robot_models.interfaces as rm

    c = rm.CONTRACTS[type_]
    nm = lambda t: "none" if t is None else t.__name__  # noqa: E731
    return {"key": c.key, "read": nm(c.read_type), "command": nm(c.command_type), "settings": nm(c.settings_type),
            "calls": ", ".join(c.calls)}


def _settings_dict(value) -> dict:
    from robot_models.interfaces import settings_values

    return {k: v for k, v in settings_values(value).items()}


def _standard(name: str, type_: str) -> PartData:
    """What a robot_models Ideal part of this type answers: settings, utilities, the contract, a first diagnostic."""
    part = _ideal(type_, name)
    data = PartData(t=T)
    data.contract = _contract(type_)
    data.utilities = [(u.title, u.side_effect, u.summary) for u in part.utilities()]
    data.settings = [(0.0, _settings_dict(part.settings()))]
    d = part.diagnostics()
    data.status = [(0.0, "initialization"), (0.12, "operational")]
    data.health = [(0.0, d.level, d.code, d.message), (0.12, "ok", "", "reading")]
    data.events = [(0.0, "INFO", "opened (robot_models Ideal part: settings and utilities are its real answers)"),
                   (0.12, "INFO", "status: initialization → operational")]
    data.logs = [(0.0, "INFO", f"{name}: {data.contract['key']} open, simulated=True")]
    part.close()
    return data


def _servo_from_trace(name: str, trace) -> PartData:
    data = _standard(name, "servo")
    data.signals = {
        "position": {"command": trace.cmd_q * DEG, "state": trace.q * DEG, "error": (trace.cmd_q - trace.q) * DEG},
        "velocity": {"command": trace.cmd_qd * DEG, "state": trace.qd * DEG},
        "effort": {"command": trace.cmd_eff, "state": trace.eff},
        "temperature": {"state": trace.temp},
    }
    data.units = {"position": "°", "velocity": "°/s", "effort": "N·m", "temperature": "°C"}
    hot = np.nonzero(trace.temp >= R1.WARN_C)[0]
    if len(hot):
        t = float(T[hot[0]])
        data.health.append((t, "warn", "TemperatureHigh", f"{trace.temp[hot[0]]:.1f} °C ≥ {R1.WARN_C:.0f} °C"))
        data.events.append((t, "WARN", f"health: ok → warn (TemperatureHigh, {trace.temp[hot[0]]:.1f} °C)"))
        data.logs.append((t, "WARN", f"motor temperature {trace.temp[hot[0]]:.1f} °C"))
    fault = np.nonzero(trace.fault)[0]
    if len(fault):
        t = float(T[fault[0]])
        data.health.append((t, "error", "MoteusFault.33", "motor driver fault: the state stopped, the command goes on"))
        data.events += [(t, "ERROR", "health: ok → error (MoteusFault.33, motor driver fault)"),
                        (4.0, "INFO", "utility request: reset (Reset…, interrupts) from the operator"),
                        (4.0, "INFO", "status: operational → initialization"),
                        (4.3, "INFO", "utility answer: reset done (live settings back to the stored ones)"),
                        (4.3, "INFO", "status: initialization → operational")]
        data.status += [(4.0, "initialization"), (4.3, "operational")]
        data.health.append((4.3, "ok", "", "after reset"))
        data.logs += [(t, "ERROR", "fault 33 (motor driver) on read; torque off"), (4.0, "INFO", "reset requested"),
                      (4.3, "INFO", "board restarted; stored config loaded")]
    return data


def _gripper(name: str, close_at: float) -> PartData:
    data = _standard(name, "gripper")
    cmd = np.where(T < close_at, 0.085, 0.0)
    width = np.maximum(0.032, 0.085 - np.clip((T - close_at - 0.05) / 0.4, 0, 1) * 0.085)  # an item stops it at 32 mm
    force = np.where(width <= 0.0321, 22.0 + 0.4 * np.sin(9 * T), 0.0)
    data.signals = {"width": {"command": cmd * 1e3, "state": width * 1e3}, "force": {"state": force}}
    data.units = {"width": "mm", "force": "N"}
    data.events += [(close_at, "INFO", "command: close (GripperCommand width 0 mm, max effort 40 N)"),
                    (close_at + 0.45, "INFO", "holding: stopped at 32 mm, 22 N (an item)")]
    return data


def _conveyor(name: str) -> PartData:
    data = _standard(name, "conveyor")
    cmd = np.where(T < 0.4, 0.0, 0.25)
    speed = 0.25 * np.clip((T - 0.4) / 0.25, 0, 1) + np.random.default_rng(3).normal(0, 0.003, len(T))
    data.signals = {"speed": {"command": cmd, "state": speed}, "travel": {"state": np.cumsum(speed) / R1.RATE_HZ}}
    data.units = {"speed": "m/s", "travel": "m"}
    data.events += [(0.3, "INFO", "utility request: identify (Identify (jog)) dry run"),
                    (0.31, "INFO", f"utility answer: {_dry(name, 'conveyor', 'identify')}"),
                    (0.4, "INFO", "command: run at 0.25 m/s")]
    return data


def _encoder(name: str, belt: PartData) -> PartData:
    data = _standard(name, "encoder")
    angle = (belt.signals["travel"]["state"] / 0.04) * DEG % 360  # 40 mm drum radius
    data.signals = {"angle": {"state": angle}}
    data.units = {"angle": "°"}
    return data


def _dry(name: str, type_: str, utility: str) -> str:
    part = _ideal(type_, name)
    result = part.run(utility, dry_run=True)
    part.close()
    return f"{result.name} dry run: {result.message}"


def _camera(name: str, type_: str, frames: list[np.ndarray]) -> PartData:
    data = _standard(name, type_)
    stride = 2  # round 1 rendered a frame every second tick
    data.frames = [(float(T[i * stride]), f) for i, f in enumerate(frames) if i * stride < len(T)]
    exposure = np.where(T < 1.5, 8.0, 4.0) if name == "overhead_camera" else np.full(len(T), 4.0)
    data.signals = {"exposure": {"state": exposure}}
    data.units = {"exposure": "ms"}
    if name == "overhead_camera":
        data.events += [(1.5, "INFO", "configure: exposure_time 8 ms → 4 ms (auto_exposure off)"),
                        (1.52, "INFO", "settings read back: exposure_time 4 ms")]
        data.settings.append((1.52, {**data.settings[0][1], "exposure_time": 0.004}))
    return data


def _hyperspectral(name: str) -> PartData:
    import robot_models.interfaces as rm

    data = _standard(name, "camera/hyperspectral")
    cam = rm.IdealCamera(name, "hyperspectral")
    frame = cam.read()
    cube = np.asarray(frame.data, dtype=np.float32)
    wl = np.asarray(frame.wavelengths, dtype=np.float32)
    cam.close()
    band = cube[..., cube.shape[-1] // 2]
    img = (255 * (band - band.min()) / max(1e-6, float(np.ptp(band)))).astype(np.uint8)
    data.frames = [(0.0, img)]
    centre = cube[cube.shape[0] // 2, cube.shape[1] // 2]
    data.spectrum = (wl, centre)
    data.signals = {"exposure": {"state": np.full(len(T), 4.0)}}
    data.units = {"exposure": "ms"}
    data.logs.append((0.0, "INFO", f"cube {cube.shape[0]}x{cube.shape[1]}x{cube.shape[2]} bands, {wl[0]:.0f}–{wl[-1]:.0f} nm"))
    return data


def _station() -> dict[str, PartData]:
    """The REAL like_keras station run (capture_station.py)."""
    meta = json.loads((STATION / "station.json").read_text())
    arrays = np.load(STATION / "station.npz")
    t = arrays["t"]
    pos = (arrays["position"] - meta["start_rad"]) * DEG
    cmd = np.full(len(t), meta["step_rad"] * DEG)
    servo = PartData(t=t)
    servo.contract = _contract("servo")
    from robot_models.interfaces.servo import UTILITIES

    servo.utilities = [(u.title, u.side_effect, u.summary) for u in UTILITIES]
    servo.signals = {"position": {"command": cmd, "state": pos, "error": cmd - pos},
                     "velocity": {"state": arrays["velocity"] * DEG}, "effort": {"state": arrays["effort"]}}
    servo.units = {"position": "° from where it started", "velocity": "°/s", "effort": "N·m"}
    servo.settings = [(t_, s) for t_, s in meta["servo_settings"][:1]]
    last = None
    for t_, d in meta["servo_diag"]:
        key = (d["level"], d["code"], d["mode"])
        if key != last:
            servo.health.append((t_, d["level"], d["code"], d["message"]))
            servo.status.append((t_, d["mode"]))
            last = key
    servo.events = [(0.0, "INFO", f"command: hold {meta['step_rad'] * DEG:.1f}° past where it started (station Driver)"),
                    (meta["identify_asked_at"], "INFO", "utility request: identify (Identify (wiggle), moves) — CommandRequest identify-1")]
    for e in meta["events"]:
        vals = ", ".join(f"{k} {v}" for k, v in e["result"].items())
        servo.events.append((e["t"], "INFO", f"utility answer: {e['request_id']} {e['status']} — {e['text']} ({vals})"))
    servo.logs = [(t_, "INFO", f"DiagnosticRecord {d['level']} mode={d['mode']} uptime {d['uptime_s']:.2f} s")
                  for t_, d in meta["servo_diag"][::10]]

    cam = PartData(t=np.array(meta["frames_t"]))
    cam.contract = _contract("camera/rgbd")
    from robot_models.interfaces.camera import UTILITIES as CAM_UTILITIES

    cam.utilities = [(u.title, u.side_effect, u.summary) for u in CAM_UTILITIES]
    cam.frames = list(zip(meta["frames_t"], arrays["frames"], strict=True))
    cam.signals = {"depth_centre": {"state": np.array(meta["depth_centre_m"])}}
    cam.units = {"depth_centre": "m (median depth)"}
    seen = []
    for t_, s in meta["camera_settings"]:
        if not seen or s != seen[-1][1]:
            seen.append((t_, s))
    cam.settings = seen
    cam.events = [(seen[0][0], "INFO", f"settings read back: exposure_time {seen[0][1]['exposure_time'] * 1e3:.1f} ms")]
    for t_, s in seen[1:]:
        cam.events += [(t_ - 0.02, "INFO", "configure: exposure_time → 4 ms (station Tuner)"),
                       (t_, "INFO", f"settings read back: exposure_time {s['exposure_time'] * 1e3:.1f} ms")]
    last = None
    for t_, d in meta["camera_diag"]:
        key = (d["level"], d["mode"])
        if key != last:
            cam.health.append((t_, d["level"], d["code"], d["message"]))
            cam.status.append((t_, d["mode"]))
            last = key
    cam.logs = [(t_, "INFO", f"DiagnosticRecord {d['level']} mode={d['mode']} uptime {d['uptime_s']:.2f} s")
                for t_, d in meta["camera_diag"][::10]]
    return {"pendulum_station/pendulum/can11_hinge": servo, "pendulum_station/link_camera": cam,
            "_pendulum_q": PartData(t=t, signals={"q": {"state": arrays["position"]}})}


EYE: dict[str, rrb.EyeControls3D] = {}  # world root -> camera, set once the scene exists


def cell_data() -> tuple[dict[str, PartData], object]:
    traces = R1.traces_for("dual_arm")
    scene = R1.scene_for("dual_arm", traces)
    from robot_dashboards.dashboards._motion_state_helpers import eye

    reach = np.array([[-0.9, -1.0, 0.0], [0.9, 1.6, 1.2]])  # both arms and the pendulum station at y = 1.25
    EYE.update({"/world": eye(reach, distance_radii=2.4, elevation=0.7), "/world/left_arm": scene.eye,
                "/world/right_arm": scene.eye,
                "/world/pendulum_station": eye(np.array([[-0.4, 0.9, 0.0], [0.4, 1.6, 1.3]]), distance_radii=2.0)})
    data: dict[str, PartData] = {}
    for arm in ("left_arm", "right_arm"):
        for j in UR_JOINTS:
            data[f"{arm}/{j}"] = _servo_from_trace(j, traces[f"{arm}/{j}"])
        data[f"{arm}/gripper"] = _gripper("gripper", 2.0 if arm == "left_arm" else 1.2)
        data[f"{arm}/wrist_camera"] = _camera("wrist_camera", "camera/rgb", scene.frames[f"{arm}/wrist_camera"])
    data.update(_station())
    data["infeed/belt"] = _conveyor("belt")
    data["infeed/belt_encoder"] = _encoder("belt_encoder", data["infeed/belt"])
    data["overhead_camera"] = _camera("overhead_camera", "camera/rgb", scene.frames["overhead_camera"])
    data["sorting_camera"] = _hyperspectral("sorting_camera")
    return data, scene


# ── logging a level under any root (the cell's /cell/<path>, or v4's /part) ──────────────────────────────────────────

HEALTH = rr.StateConfiguration(values=["ok", "warn", "error", "unknown"], labels=["ok", "warn", "error", "unknown"],
                               colors=np.array([0x3FA66BFF, 0xE0A030FF, 0xE0484BFF, 0x777777FF], dtype=np.uint32))  # fmt: skip
MODES = rr.StateConfiguration(values=["initialization", "operational", "maintenance", "offline"],
                              colors=np.array([0x8A8F9AFF, 0x4C8DFFFF, 0xE0A030FF, 0x444444FF], dtype=np.uint32))  # fmt: skip
SERIES = {"command": (255, 220, 120), "state": (235, 235, 240), "error": (240, 110, 110)}
SOURCE_COLOURS = {"real": (235, 235, 240), "mujoco_twin": (95, 200, 120), "remote": (90, 150, 255),
                  "mujoco_frictionless": (255, 160, 60), "analytical": (200, 120, 230), "kinematic": (80, 210, 215)}  # fmt: skip


def _md_table(rows: dict) -> str:
    def fmt(v):
        if v is None:
            return "— (not supported)"
        if isinstance(v, float):
            return f"{v:g}"
        return str(v)

    return "| field | value |\n|---|---|\n" + "\n".join(f"| `{k}` | {fmt(v)} |" for k, v in rows.items())


def about_md(path: str, node: Node, data: PartData | None) -> str:
    where = " › ".join(["cell", *path.split("/")]) if path else "cell"
    head = f"## {TYPE_ICON[family(node.type)]} {node.name}\n**{node.type}** · `{where}` · " + (
        f"**real run** ({node.detail.get('source', 'like_keras station, MuJoCo twin')})" if node.real else "synthetic sample")
    if not node.is_part:
        kids = "\n".join(f"- {TYPE_ICON[family(c.type)]} **{c.name}** · {c.type}" for c in node.children)
        return f"{head}\n\n### Children\n{kids}"
    c = data.contract
    rows = {"contract": c["key"], "read()": c["read"], "command()": c["command"], "settings": c["settings"],
            **{k: v for k, v in node.detail.items() if k != "source"}}
    util = "\n".join(f"| {title} | `{effect}` | {summary} |" for title, effect, summary in data.utilities)
    return (f"{head}\n\n{_md_table(rows)}\n\n### Utilities\n| utility | side effect | what it does |\n|---|---|---|\n{util}")


def log_part(rec: rr.RecordingStream, root: str, path: str, node: Node, data: PartData) -> None:
    rec.log(f"{root}/about", rr.TextDocument(about_md(path, node, data), media_type="text/markdown"), static=True)
    rec.log(f"{root}/status", MODES, static=True)
    rec.log(f"{root}/health", HEALTH, static=True)
    for signal, series in data.signals.items():
        for name in series:
            unit = data.units.get(signal, "")
            colour = SOURCE_COLOURS.get(name, SERIES.get(name, (200, 200, 200)))
            if name == "command":
                rec.log(f"{root}/read/{signal}/{name}", rr.SeriesPoints(colors=[colour], names=[f"{signal} command ({unit})"],
                                                                         marker_sizes=[1.6]), static=True)  # fmt: skip
            else:
                rec.log(f"{root}/read/{signal}/{name}", rr.SeriesLines(colors=[colour], names=[f"{signal} {name} ({unit})"],
                                                                        widths=[1.6]), static=True)  # fmt: skip
    events = sorted([(t, "status", s) for t, s in data.status] + [(t, "health", h) for t, *h in data.health]
                    + [(t, "settings", s) for t, s in data.settings] + [(t, "event", e) for t, *e in data.events]
                    + [(t, "log", g) for t, *g in data.logs] + [(t, "frame", f) for t, f in data.frames],
                    key=lambda x: x[0])  # fmt: skip
    for t, kind, value in events:
        rec.set_time("t", duration=float(t))
        if kind == "status":
            rec.log(f"{root}/status", rr.StateChange(state=value))
        elif kind == "health":
            level, code, message = value
            rec.log(f"{root}/health", rr.StateChange(state=level))
            lvl = {"ok": "INFO", "warn": "WARN", "error": "ERROR"}.get(level, "DEBUG")
            rec.log(f"{root}/diagnostics", rr.TextLog(f"{level} {code or '—'} · {message or '(no message)'}", level=lvl))
        elif kind == "settings":
            rec.log(f"{root}/settings", rr.TextDocument(f"### Settings (as read back at {t:.2f} s)\n\n{_md_table(value)}",
                                                        media_type="text/markdown"))  # fmt: skip
        elif kind == "event":
            level, text = value
            rec.log(f"{root}/events", rr.TextLog(text, level=level))
        elif kind == "log":
            level, text = value
            rec.log(f"{root}/logs", rr.TextLog(text, level=level))
        elif kind == "frame":
            image = value if value.ndim == 3 else np.repeat(value[..., None], 3, axis=2)
            rec.log(f"{root}/image", rr.Image(image).compress(jpeg_quality=80))
    if data.spectrum is not None:
        rec.set_time("t", duration=0.0)
        rec.log(f"{root}/read/spectrum", rr.BarChart(data.spectrum[1], abscissa=data.spectrum[0]))
    for signal, series in data.signals.items():
        for name, values in series.items():
            n = min(len(values), len(data.t))
            rec.send_columns(f"{root}/read/{signal}/{name}", indexes=[rr.TimeColumn("t", duration=data.t[:n])],
                             columns=rr.Scalars.columns(scalars=np.asarray(values[:n], dtype=np.float64)))


def log_group(rec: rr.RecordingStream, root: str, path: str, node: Node) -> None:
    rec.log(f"{root}/about", rr.TextDocument(about_md(path, node, None), media_type="text/markdown"), static=True)


def log_world(rec: rr.RecordingStream, scene, data: dict[str, PartData], arms: tuple[str, ...] = ("left_arm", "right_arm")) -> None:
    """The 3D: round 1's two UR5e (and its camera images, which it logs at /cell/<camera>/image) plus the station's
    pendulum from the REAL station positions."""
    scene.log_static(rec)
    q = data["_pendulum_q"]
    pivot = np.array([0.0, 1.25, 0.9])
    rec.log("/world/pendulum_station/stand", rr.LineStrips3D([[[0, 1.25, 0], [0, 1.25, 0.92]]], radii=0.012,
                                                             colors=[(150, 155, 165)]), static=True)  # fmt: skip
    for k in range(len(T)):
        rec.set_time("t", duration=float(T[k]))
        scene.log_tick(rec, k)
    for t, angle in zip(q.t[::2], q.signals["q"]["state"][::2], strict=False):
        rec.set_time("t", duration=float(t))
        bob = pivot + 0.35 * np.array([math.sin(angle), 0.0, -math.cos(angle)])
        rec.log("/world/pendulum_station/rod", rr.LineStrips3D([[pivot, bob]], radii=0.008, colors=[(235, 235, 240)]))
        rec.log("/world/pendulum_station/bob", rr.Points3D([bob], radii=0.035, colors=[(255, 120, 80)]))


def log_cell(rec: rr.RecordingStream, data: dict[str, PartData], scene) -> None:
    log_world(rec, scene, data)
    for path, node in walk(CELL):
        if node.is_part:
            log_part(rec, ent(path), path, node, data[path])
        else:
            log_group(rec, ent(path), path, node)


# ── the pages: one per type, every one full visibility ────────────────────────────────────────────────────────────

LEGEND = rrb.PlotLegend(corner="LeftTop", visible=True)


def channels(root: str, *, subtree: list[str] | None = None) -> rrb.Vertical:
    """The standard channels every page carries: status + health over time, the event stream, diagnostics and logs,
    settings and what the part is. `subtree`: a group's channels gather these of every part below it, listed by path.
    WHY listed, not `root/**/events`: Rerun 0.40's entity filter takes `**` only at the end of a path (measured: a
    mid-path `**` matched nothing)."""
    kids = [f"{root}/{rel}" for rel in subtree or []]
    # WHY health only below a group: 22 parts x 2 lanes do not fit; mode changes still reach the event stream
    rows = [f"{k}/health" for k in kids] if subtree else [f"{root}/status", f"{root}/health"]
    timeline = rrb.StateTimelineView(origin=root, contents=rows, name="health of every part below" if subtree else "status · health")
    events = rrb.TextLogView(origin=root, contents=[f"{k}/events" for k in kids] if subtree else [f"{root}/events"],
                             name="event stream" + (" (every part below)" if subtree else ""),
                             columns=rrb.TextLogColumns(timeline_columns=["t"],
                                                        text_log_columns=["loglevel", "entitypath", "body"] if subtree else ["loglevel", "body"]))  # fmt: skip
    if subtree:
        return rrb.Vertical(timeline, events, rrb.TextDocumentView(origin=f"{root}/about", name="about"), row_shares=[1.6, 1.4, 0.8])
    diag = rrb.TextLogView(origin=root, contents=[f"{root}/diagnostics", f"{root}/logs"], name="diagnostics · logs",
                           columns=rrb.TextLogColumns(timeline_columns=["t"], text_log_columns=["loglevel", "entitypath", "body"]))  # fmt: skip
    docs = rrb.Horizontal(rrb.TextDocumentView(origin=f"{root}/settings", name="settings (read back)"),
                          rrb.TextDocumentView(origin=f"{root}/about", name="about · contract · utilities"))
    return rrb.Vertical(timeline, events, diag, docs, row_shares=[0.8, 1, 0.9, 1.4])


def _plot(root: str, signal: str, title: str, error: bool = False) -> rrb.TimeSeriesView:
    contents = [f"{root}/read/{signal}/**"] + ([] if error else [f"- {root}/read/{signal}/error"])
    return rrb.TimeSeriesView(origin=f"{root}/read/{signal}", contents=contents, name=title, plot_legend=LEGEND)


def servo_page(root: str, name: str) -> rrb.Container:
    streams = rrb.Vertical(_plot(root, "position", "position ° · command ··· state —"),
                           _plot(root, "velocity", "velocity °/s"), _plot(root, "effort", "effort N·m"),
                           rrb.TimeSeriesView(origin=f"{root}/read", contents=[f"{root}/read/position/error", f"{root}/read/temperature/**"],
                                              name="tracking error ° · temperature °C", plot_legend=LEGEND),  # fmt: skip
                           row_shares=[1.5, 1, 1, 1])
    return rrb.Horizontal(streams, channels(root), column_shares=[1.35, 1], name=name)


def camera_page(root: str, name: str, kind: str) -> rrb.Container:
    image = rrb.Spatial2DView(origin=f"{root}/image", name="image (colour)" if kind != "hyperspectral" else "band (middle wavelength)")
    second = (rrb.BarChartView(origin=f"{root}/read/spectrum", name="spectrum at the centre pixel (nm)") if kind == "hyperspectral"
              else rrb.TimeSeriesView(origin=f"{root}/read", name="exposure ms · depth m", plot_legend=LEGEND))  # fmt: skip
    return rrb.Horizontal(rrb.Vertical(image, second, row_shares=[2.2, 1]), channels(root), column_shares=[1.35, 1], name=name)


def actuator_page(root: str, name: str, signals: list[tuple[str, str]]) -> rrb.Container:
    streams = rrb.Vertical(*[_plot(root, s, t) for s, t in signals])
    return rrb.Horizontal(streams, channels(root), column_shares=[1.35, 1], name=name)


def group_page(root: str, name: str, world: str | None, rels: list[str]) -> rrb.Container:
    """An arm / station / group / the cell: the 3D if it has a body, every part's tracking error, and the channels of
    every part below it, gathered by origin (no per-child view: the same page fits any arm)."""
    left: list = []
    if world is not None:
        left.append(rrb.Spatial3DView(origin="/world", contents=[f"{world}/**", "/world/items/**"] if world != "/world" else ["/world/**"],
                                      name="3D", eye_controls=EYE.get(world)))  # fmt: skip
    left.append(rrb.TimeSeriesView(origin=root, contents=[f"{root}/{r}/read/position/error" for r in rels],
                                   name="tracking error ° (every servo below)", plot_legend=LEGEND))  # fmt: skip
    return rrb.Horizontal(rrb.Vertical(*left, row_shares=[1.6, 1][: len(left)]), channels(root, subtree=rels),
                          column_shares=[1.3, 1], name=name)


def below(node: Node) -> list[str]:
    """Every part under `node`, as paths relative to it."""
    return [p for p, n in walk(node) if n.is_part]


def world_of(path: str, node: Node) -> str | None:
    if node.type == "cell":
        return "/world"
    if node.type == "arm" and path in ("left_arm", "right_arm"):
        return f"/world/{path}"
    if node.type in ("station", "arm") and path.startswith("pendulum_station"):
        return "/world/pendulum_station"
    return None


def page(path: str, node: Node, name: str, root: str | None = None, world: str | None = "auto") -> rrb.Container:
    """THE page of one level, by its type (the registry every proposal but v5 uses: PAGES below)."""
    root = root or ent(path)
    return PAGES[node.type](root, name, path, node, world)


PAGES: dict[str, Callable[..., rrb.Container]] = {
    "servo": lambda root, name, path, node, world: servo_page(root, name),
    "camera/rgb": lambda root, name, path, node, world: camera_page(root, name, "rgb"),
    "camera/rgbd": lambda root, name, path, node, world: camera_page(root, name, "rgbd"),
    "camera/hyperspectral": lambda root, name, path, node, world: camera_page(root, name, "hyperspectral"),
    "gripper": lambda root, name, path, node, world: actuator_page(root, name, [("width", "width mm · command ··· state —"), ("force", "grip force N")]),
    "conveyor": lambda root, name, path, node, world: actuator_page(root, name, [("speed", "belt speed m/s · command ··· state —"), ("travel", "travel m")]),
    "encoder": lambda root, name, path, node, world: actuator_page(root, name, [("angle", "drum angle °")]),
    **{k: (lambda root, name, path, node, world: group_page(root, name, world_of(path, node) if world == "auto" else world,
                                                             below(node)))
       for k in ("arm", "station", "group", "cell")},
}  # fmt: skip


# ── the navigations ───────────────────────────────────────────────────────────────────────────────────────────────


def short(path: str) -> str:
    """A tab title: the part, and its arm when the name repeats (`elbow · right_arm`)."""
    bits = path.split("/")
    if len(bits) == 1:
        return bits[0]
    return f"{bits[-1]} · {bits[-2]}"


def by_type(node: Node = CELL) -> list[tuple[str, list[tuple[str, Node]]]]:
    """[(type title, [(path, node)])]: group by part type, then the part (Zach's V1)."""
    shelves: dict[str, list] = {}
    for path, n in walk(node):
        shelves.setdefault(family(n.type), []).append((path, n))
    return [(TYPE_TITLES.get(f, f) if f != "camera" else "Cameras", shelves[f]) for f in TYPE_ORDER if f in shelves]


def contents_md(link: Callable[[str, Node], str], title: str, note: str) -> str:
    """The table of contents, both ways: by type then part, and the description tree. `link(path, node)` is the target."""
    out = [f"# {title}", note, "", "## By part type → part"]
    for shelf, items in by_type():
        label = lambda p: (p.split("/")[-1] + (f" ({p.split('/')[-2]})" if "/" in p else "")) if p else "cell"  # noqa: E731
        out.append(f"**{shelf}** ({len(items)}): " + ", ".join(f"[{label(p)}]({link(p, n)})" for p, n in items))
        out.append("")
    out.append("## The tree")
    for path, n in walk(CELL):
        depth = path.count("/") + (1 if path else 0)
        real = " · **real**" if n.real else ""
        out.append(f"{'  ' * depth}- {TYPE_ICON[family(n.type)]} [{n.name}]({link(path, n)}) · {n.type}{real}")
    return "\n".join(out)


def _at(contents: list, name: str | None) -> int:
    """active_tab by position: Rerun 0.40 matches a NAMED active_tab only against views, never containers."""
    if name is None:
        return 0
    names = [str(getattr(c, "name", "")) for c in contents]
    hits = [i for i, n in enumerate(names) if n == name or n.startswith(name)]
    if not hits:
        raise KeyError(f"no tab {name!r} in {names}")
    return hits[0]


def _shelves(tab: str | None = None, sub: str | None = None) -> list[rrb.Container]:
    out = []
    for shelf, items in by_type():
        pages = [page(p, n, short(p) if p else "cell") for p, n in items]
        name = "Cell" if shelf == "Cell" else f"{shelf} ({len(pages)})"
        active = _at(pages, sub) if (tab and shelf.startswith(tab) and sub) else 0
        out.append(rrb.Tabs(*pages, name=name, active_tab=active))
    return out


def v1_type_shelves(tab: str | None = None, sub: str | None = None) -> rrb.Blueprint:
    """V1 · Type shelves: the top tabs are part types (Cell, Arms, Servos, Cameras, ...), each a row of its parts."""
    shelves = _shelves(tab, sub)
    return _frame(rrb.Tabs(*shelves, active_tab=_at(shelves, tab) if tab else 0))


def _tree_tabs(path: str, node: Node, active: list[str] | None = None) -> rrb.Container:
    if node.is_part:
        return page(path, node, node.name)
    own = page(path, node, f"▣ {node.name}")
    head, rest = (active[0], active[1:]) if active else (None, None)
    kids = [_tree_tabs(f"{path}/{c.name}" if path else c.name, c, rest if c.name == head else None) for c in node.children]
    return rrb.Tabs(own, *kids, name=node.name, active_tab=1 + [c.name for c in node.children].index(head) if head else 0)


def v2_tree_tabs(active: list[str] | None = None) -> rrb.Blueprint:
    """V2 · Tree tabs: nested tabs mirror the description tree; every inner level's own page is its first tab."""
    return _frame(_tree_tabs("", CELL, active))


def v3_both(top: str = "Contents") -> rrb.Blueprint:
    """V3 · Both trees: Contents, By type and By tree side by side in one blueprint (every page built twice)."""
    toc = rrb.TextDocumentView(origin="/contents", name="Contents")
    by_type_tab = rrb.Tabs(*_shelves(), name="By type")
    by_tree_tab = _tree_tabs("", CELL)
    by_tree_tab.name = "By tree"  # type: ignore[attr-defined]
    return _frame(rrb.Tabs(toc, by_type_tab, by_tree_tab, active_tab=["Contents", "By type", "By tree"].index(top)),
                  selection="expanded")


def log_contents_v3(rec: rr.RecordingStream) -> None:
    """V3's Contents page: both orders, each entry an entity link (`recording://cell/<path>`). Measured 2026-11-29 in
    the 0.40 web viewer: a click SELECTS the part (the selection panel names the views showing it) and does NOT bring
    its tab forward; the Blueprint panel's tree is what switches tabs."""
    rec.log("/contents", rr.TextDocument(contents_md(lambda p, n: f"recording://cell/{p}" if p else "recording://cell",
                                                     "Contents · 28 levels",
                                                     "A link selects that level (its data in the selection panel). "
                                                     "To open its page use the Blueprint panel on the left: By type › "
                                                     "Servos › elbow, or By tree › right_arm › elbow."),
                                         media_type="text/markdown"), static=True)


def v5_flat(active: str | None = None) -> rrb.Blueprint:
    """V5 · Flat strip: every level is one tab, left to right in tree order, named by its breadcrumb; each page is
    rendered from the ViewSpec its type declares as data (contract_views.py, robot_models' side)."""
    import contract_views as cv  # this round's stand-in for robot_models.interfaces.views (pure data)

    tabs = [render_spec(cv.spec_for(n.type), ent(p), crumb(p), world_of(p, n), below(n)) for p, n in walk(CELL)]
    return _frame(rrb.Tabs(*tabs, active_tab=[crumb(p) for p, _ in walk(CELL)].index(active) if active else 0))


def render_spec(spec, root: str, name: str, world: str | None, rels: list[str]) -> rrb.Container:
    """robot_dashboards' side of V5: a ViewSpec (data) -> Rerun views. The only place rerun meets a part type."""
    left = []
    for pane in spec.panes:
        if pane.kind == "plot":
            signals = sorted({f.split(".")[0] for f in pane.fields})
            if len(signals) == 1 and not any(f.endswith(".error") for f in pane.fields):
                left.append(_plot(root, signals[0], pane.title))
            else:
                contents = [f"{root}/read/{f.replace('.', '/')}" if "." in f else f"{root}/read/{f}/**" for f in pane.fields]
                left.append(rrb.TimeSeriesView(origin=f"{root}/read", contents=contents, name=pane.title, plot_legend=LEGEND))
        elif pane.kind == "image":
            left.append(rrb.Spatial2DView(origin=f"{root}/image", name=pane.title))
        elif pane.kind == "spectrum":
            left.append(rrb.BarChartView(origin=f"{root}/read/spectrum", name=pane.title))
        elif pane.kind == "body_3d" and world is not None:
            left.append(rrb.Spatial3DView(origin="/world", contents=[f"{world}/**", "/world/items/**"] if world != "/world" else ["/world/**"],
                                          name=pane.title, eye_controls=EYE.get(world)))  # fmt: skip
        elif pane.kind == "subtree_error":
            left.append(rrb.TimeSeriesView(origin=root, contents=[f"{root}/{r}/read/position/error" for r in rels], name=pane.title,
                                           plot_legend=LEGEND))
    shares = [1.5 if i == 0 else 1 for i in range(len(left))]
    return rrb.Horizontal(rrb.Vertical(*left, row_shares=shares), channels(root),
                          column_shares=[1.35, 1], name=name) if not spec.subtree else \
        rrb.Horizontal(rrb.Vertical(*left, row_shares=shares), channels(root, subtree=rels), column_shares=[1.3, 1], name=name)


def v5_purity() -> list[str]:
    """robot_models' own import-direction checker over a copy of robot_models with contract_views.py planted in it as
    interfaces/views.py: [] means V5's data could live in robot_models as it is."""
    import shutil
    import tempfile

    checker = _load("rm_import_direction", Path("/home/bam/robot_models/tests/test_import_direction.py"))
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "robot_models"
        shutil.copytree(Path("/home/bam/robot_models/src/robot_models"), copy, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(HERE / "contract_views.py", copy / "interfaces" / "views.py")
        clean = checker.violations(copy)
        (copy / "interfaces" / "views_bad.py").write_text("import rerun\n")  # held red: a viewer import must fail it
        dirty = checker.violations(copy)
    return clean + [f"(held red) {d}" for d in dirty]


def crumb(path: str) -> str:
    return "cell" if not path else " › ".join(path.split("/"))


def _frame(root: rrb.Container, blueprint_panel: str = "expanded", selection: str = "collapsed") -> rrb.Blueprint:
    return rrb.Blueprint(root, rrb.BlueprintPanel(state=blueprint_panel), rrb.SelectionPanel(state=selection),
                         rrb.TimePanel(state="collapsed", timeline="t"), collapse_panels=False)


# ── writing ───────────────────────────────────────────────────────────────────────────────────────────────────────


def write(path: Path, app: str, blueprint: rrb.Blueprint, log: Callable[[rr.RecordingStream], None], name: str | None = None,
          recording_id: str | None = None) -> Path:  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(app, recording_id=recording_id or f"{app}-{path.stem}")
    rec.save(str(path))
    if name:
        rec.send_recording_name(name)
    # WHY the blueprint first: sent after 5 MB of data, the web viewer drew its own heuristic layout for seconds
    rec.send_blueprint(blueprint, make_active=True, make_default=True)
    log(rec)
    rec.flush()
    return path


def reroot(rec_log: Callable, prefix_from: str, prefix_to: str):
    """A recording whose entity paths start at `prefix_to` instead of `prefix_from` (v4: every level at /part)."""

    class Rerooted:
        def __init__(self, rec):
            self.rec = rec

        def _p(self, path):
            return prefix_to + path[len(prefix_from):] if path.startswith(prefix_from) else path

        def log(self, path, *a, **k):
            return self.rec.log(self._p(path), *a, **k)

        def send_columns(self, path, *a, **k):
            return self.rec.send_columns(self._p(path), *a, **k)

        def __getattr__(self, item):
            return getattr(self.rec, item)

    return lambda rec: rec_log(Rerooted(rec))


V4_APPS = {"servo": "rv_servo", "camera/rgb": "rv_camera_rgb", "camera/rgbd": "rv_camera_rgbd",
           "camera/hyperspectral": "rv_camera_hyperspectral", "gripper": "rv_gripper", "conveyor": "rv_conveyor",
           "encoder": "rv_encoder", "arm": "rv_arm", "station": "rv_station", "group": "rv_group", "cell": "rv_cell"}  # fmt: skip


V4_BASE = "http://127.0.0.1:47811/v4/"


def v4_files(link_base: str) -> list[Path]:
    """V4 · One recording per level: application = the level's TYPE (so its blueprint is that type's one page, shared
    by every recording of the type), recording = the level. Entities sit at /part, so one blueprint fits every servo.
    contents.rrd links each level by its .rrd URL: Rerun switches to a loaded recording when its link is clicked."""
    data, scene = cell_data()
    out = []
    order = walk(CELL)
    for i, (path, node) in enumerate(order):
        fname = f"{i:02d}-{(path or 'cell').replace('/', '.')}.rrd"

        def log(rec, path=path, node=node):
            if not node.is_part:
                log_world(rec, scene, data)
            for sub, n in walk(node, path):
                (log_part(rec, ent(sub), sub, n, data[sub]) if n.is_part else log_group(rec, ent(sub), sub, n))

        bp = rrb.Blueprint(page(path, node, f"{node.type} page", root="/part",
                                world="/world" if node.type in ("cell", "arm", "station") else None),
                           rrb.BlueprintPanel(state="expanded"), rrb.SelectionPanel(state="collapsed"),
                           rrb.TimePanel(state="collapsed", timeline="t"), collapse_panels=False)  # fmt: skip
        # WHY a shape suffix for groups: Rerun keeps ONE blueprint per application, and a group's page lists its parts
        # (no mid-path `**`), so the UR5e arms share rv_arm and the one-joint pendulum arm needs its own application
        app = V4_APPS[node.type] + ("" if node.is_part or path in ("left_arm", "right_arm") or node.type == "cell"
                                    else "_" + node.name)
        out.append(write(OUT / "v4" / fname, app, bp, reroot(log, ent(path), "/part"), name=crumb(path),
                         recording_id=path or "cell"))
    # open.py (and drive.cjs's serve_dir) serve the folder at http://127.0.0.1:47811/v4/<name>: the URL each link names
    names = {p: f"{i:02d}-{(p or 'cell').replace('/', '.')}.rrd" for i, (p, _) in enumerate(order)}

    def contents(rec):
        rec.log("/contents", rr.TextDocument(contents_md(lambda p, n: f"{link_base}{names[p]}", "Contents · 28 levels",
                                                         "Each link opens that level's page: its type's one page, on that "
                                                         "level's recording. ← in the toolbar comes back here."),
                                             media_type="text/markdown"), static=True)

    toc = rrb.Blueprint(rrb.TextDocumentView(origin="/contents", name="Contents"), rrb.BlueprintPanel(state="expanded"),
                        rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(state="collapsed"), collapse_panels=False)  # fmt: skip
    out.insert(0, write(OUT / "v4" / "contents.rrd", "rv_contents", toc, contents, name="contents", recording_id="contents"))
    return out


def e001_servo() -> Path:
    """The servo page on REAL data: E001's six sources overlaid and E002's channel records (hardware_interface_agent)."""
    export = _load("hwi_export_rerun", HWI / "tools" / "export_rerun.py")
    runs = HWI / "runs" / "E001-pendulum-step"
    ds = export.dataset(json.loads((runs / "traces.json").read_text()), json.loads((runs / "evidence.json").read_text()))
    from robot_dashboards import robot_viewer as rv

    src = rv.sources_of(ds.runs[0], sources=export.SOURCES)
    records = export.channel_records(json.loads((HWI / "runs" / "E002-channels" / "evidence.json").read_text())["backends"]) \
        if (HWI / "runs" / "E002-channels" / "evidence.json").exists() else []
    root = "/e001/can11_hinge"
    node = Node("can11_hinge", "servo", real=True, detail={"bus": "CAN 11", "run": ds.runs[0].title,
                                                           "source": "hardware_interface_agent E001 + E002: the real arm and five backends"})

    def log(rec):
        data = PartData(t=np.zeros(0))
        data.contract = _contract("servo")
        from robot_models.interfaces.servo import UTILITIES

        data.utilities = [(u.title, u.side_effect, u.summary) for u in UTILITIES]
        log_part(rec, root, "e001/can11_hinge", node, data)
        for source in src.order:
            for joint, sig in src.measured[source].items():
                for signal, values in (("position", sig.position), ("velocity", sig.velocity), ("effort", sig.effort)):
                    if values is None:
                        continue
                    scale = 1.0 if signal == "effort" else DEG
                    rec.log(f"{root}/read/{signal}/{source}", rr.SeriesLines(colors=[SOURCE_COLOURS.get(source, (200, 200, 200))],
                                                                               names=[f"{source}"], widths=[1.6]), static=True)  # fmt: skip
                    rec.send_columns(f"{root}/read/{signal}/{source}", indexes=[rr.TimeColumn("t", duration=sig.t)],
                                     columns=rr.Scalars.columns(scalars=np.asarray(values) * scale))
            for joint, sig in src.commanded[source].items():
                if sig.position is not None and source == next(s for s in src.order if src.commanded[s]):
                    rec.log(f"{root}/read/position/command", rr.SeriesPoints(colors=[SERIES["command"]], names=["command"], marker_sizes=[1.6]), static=True)
                    rec.send_columns(f"{root}/read/position/command", indexes=[rr.TimeColumn("t", duration=sig.t)],
                                     columns=rr.Scalars.columns(scalars=np.asarray(sig.position) * DEG))
        for t, source, record in records:
            rec.set_time("t", duration=float(t))
            kind = type(record).__name__
            if kind == "DiagnosticRecord":
                rec.log(f"{root}/health", rr.StateChange(state=record.level)) if source == "real" else None
                rec.log(f"{root}/status", rr.StateChange(state=record.mode)) if source == "real" else None
                rec.log(f"{root}/diagnostics", rr.TextLog(f"[{source}] {record.level} {record.code or '—'} · {record.message}",
                                                          level={"ok": "INFO", "warn": "WARN", "error": "ERROR"}.get(record.level, "DEBUG")))  # fmt: skip
            elif kind == "LogRecord":
                rec.log(f"{root}/logs", rr.TextLog(f"[{source.split('.')[0]}] {record.message}",
                                                   level={20: "INFO", 30: "WARN", 40: "ERROR"}.get(int(record.level), "DEBUG")))  # fmt: skip
        rec.set_time("t", duration=0.0)
        rec.log(f"{root}/events", rr.TextLog(f"E001: {ds.runs[0].title}; sources: {', '.join(src.order)}", level="INFO"))
        rec.log(f"{root}/settings", rr.TextDocument("### Settings\n\nE001 did not read the board's settings back (not in its evidence).",
                                                    media_type="text/markdown"))

    bp = _frame(servo_page(root, "servo · can11_hinge (E001, six sources)"), blueprint_panel="collapsed")
    return write(OUT / "e001-servo.rrd", "rv_e001", bp, log, name="E001 servo")


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(HERE))
    data, scene = cell_data()
    full = lambda rec: log_cell(rec, data, scene)  # noqa: E731
    built = []
    # the five proposals' opening pages, plus the states the stills need
    built.append(write(OUT / "v1.rrd", "rv_v1", v1_type_shelves(), full))
    built.append(write(OUT / "v1-servos-elbow.rrd", "rv_v1", v1_type_shelves("Servos", "elbow · right_arm"), full))
    built.append(write(OUT / "v1-cameras.rrd", "rv_v1", v1_type_shelves("Cameras", "link_camera · pendulum_station"), full))
    built.append(write(OUT / "v2.rrd", "rv_v2", v2_tree_tabs(), full))
    built.append(write(OUT / "v2-right-elbow.rrd", "rv_v2", v2_tree_tabs(["right_arm", "elbow"]), full))
    built.append(write(OUT / "v2-station-hinge.rrd", "rv_v2", v2_tree_tabs(["pendulum_station", "pendulum", "can11_hinge"]), full))
    built.append(write(OUT / "v3.rrd", "rv_v3", v3_both(), lambda rec: (full(rec), log_contents_v3(rec))))
    built.append(write(OUT / "v5.rrd", "rv_v5", v5_flat(), full))
    built.append(write(OUT / "v5-elbow.rrd", "rv_v5", v5_flat(crumb("right_arm/elbow")), full))
    for (p, label) in (("right_arm/elbow", "servo"), ("right_arm", "arm"), ("pendulum_station/link_camera", "camera"),
                       ("sorting_camera", "hyperspectral"), ("infeed/belt", "conveyor"), ("left_arm/gripper", "gripper")):
        node = find(p)

        def alone(rec, p=p, node=node):
            if not node.is_part:
                log_world(rec, scene, data)
            for sub, n in walk(node, p):
                (log_part(rec, ent(sub), sub, n, data[sub]) if n.is_part else log_group(rec, ent(sub), sub, n))

        built.append(write(OUT / "alone" / f"{label}.rrd", f"rv_alone_{label}", _frame(page(p, node, crumb(p)), "collapsed"), alone))
    link_base = argv[0] if argv else V4_BASE
    built += v4_files(link_base)
    built.append(e001_servo())
    print("v5 purity (robot_models import-direction checker):", v5_purity())
    for b in built:
        print(f"{b.stat().st_size / 1e6:6.2f} MB  {b.relative_to(MEDIA)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

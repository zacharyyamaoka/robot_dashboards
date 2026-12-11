"""Record like_keras's hw_parts station once, every port of both parts, for this round's real-data pages.

    bash /home/bam/robot_dashboards/docs/proposals/robot-viewer-2026-11-29/capture_station.sh

The station is like_keras examples/hw_parts (d0b3f26): `hw.pendulum.can11_hinge` (robot_models HardwareInterfaceServo
over sim2real's MuJoCo twin of record) and `hw.link_camera` (bam_ws intel_rgbd's D435 twin as a robot_models rgbd
camera), wrapped by robot_components.hardware (like_keras.part until A75). Its own script holds the hinge 5 deg past where it found it, asks it to identify
itself after 1 s and sets the camera's exposure to 4 ms. This file runs that same script's components (imported, not
copied) and adds listeners on the ports the script does not read: both parts' `diagnostics`, `settings` and the camera's
frames. Nothing here opens a device (run.sh's BAM_LANE_NO_DEVICES=1, no DISPLAY).

Output: reports/media/robot-viewer-2026-11-29/station/station.npz (+ station.json): times are the driver clock in s.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np

import like_keras as lk
from robot_components import hardware as lkp  # like_keras.part until like_keras A75
from examples.hw_parts import station

OUT = Path("/home/bam/robot_dashboards/reports/media/robot-viewer-2026-11-29/station")
SECONDS = 5.0


def listener(kind: type, name: str) -> type:
    """A component that keeps every `kind` value reaching it with the time it arrived (like_keras checks port types)."""

    class Listen(lk.Component):
        value = lk.In(kind, fresh=True)

        def activate(self) -> None:
            self.seen: list = []

        def forward(self, value):
            if value is not None:
                self.seen.append((self.now(), value))

    Listen.__name__ = Listen.__qualname__ = name  # WHY a class per listener: like_keras names a component after its class
    return Listen


class Frames(lk.Component):
    """Keeps every third colour frame, downscaled 2x (an rrd stays small), and the depth's centre value."""

    frame = lk.In(object, fresh=True)

    def activate(self) -> None:
        self.seen: list = []
        self.count = 0

    def forward(self, frame):
        if frame is None:
            return
        self.count += 1
        if self.count % 3 == 1:
            rgb = np.asarray(frame.color.data)[::2, ::2].copy()
            depth = np.asarray(frame.depth.data, dtype=np.float32)
            self.seen.append((self.now(), rgb, float(np.nanmedian(depth[depth > 0])) if np.any(depth > 0) else 0.0))


def main() -> int:
    hw = station.hardware_tree("mujoco")
    with lk.System("capture") as cell:
        driver, tuner = station.Driver(), station.Tuner()
        from robot_models.interfaces import ServoSettings
        from robot_msgs.sensor import CameraSettings
        from robot_msgs.std import DiagnosticRecord

        servo_diag, servo_settings = listener(DiagnosticRecord, "ServoDiag")(), listener(ServoSettings, "ServoSettings")()
        camera_diag, camera_settings = listener(DiagnosticRecord, "CameraDiag")(), listener(CameraSettings, "CameraSettings")()
        from robot_msgs.interaction import UserResponse

        answers = listener(UserResponse, "Answers")()
        frames = Frames()
        joint = hw.pendulum.can11_hinge(command=driver.command, utility_request=driver.request)
        driver(joint_state=joint.read, response=joint.utility_response)
        servo_diag(value=joint.diagnostics)
        servo_settings(value=joint.settings)
        answers(value=joint.utility_response)
        camera = hw.link_camera(configure=tuner.configure)
        tuner(settings=camera.settings)
        camera_diag(value=camera.diagnostics)
        camera_settings(value=camera.settings)
        frames(frame=camera.read)
    dep = lk.Deployment(cell)
    dep.place(cell.driver, cell.tuner, cell.servo_diag, cell.servo_settings, cell.camera_diag, cell.camera_settings,
              cell.frames, cell.answers, hz=50)
    lkp.place_parts(dep, cell.hw)
    dep.start()
    threading.Event().wait(SECONDS)
    driver.answered.wait(60.0)
    threading.Event().wait(0.5)
    dep.stop()
    t0 = driver.t0 if driver.t0 is not None else 0.0

    def rel(t: float) -> float:
        return round(float(t) - t0, 4)

    def diag(record) -> dict:
        return {"level": record.level, "code": record.code, "message": record.message, "mode": record.mode,
                "uptime_s": record.uptime_s, "path": record.path}

    def settings(value) -> dict:
        return {f: getattr(value, f) for f in value.__dataclass_fields__ if f != "header"}

    states = driver.states
    events = []
    # WHY arrival time: a response's header carries its request's stamp; when it was answered is when it arrived
    for t, r in answers.seen:
        events.append({"t": rel(t), "part": "pendulum/can11_hinge",
                       "kind": "utility_response", "request_id": r.request_id, "status": r.status, "text": r.text,
                       "result": dict(lkp.utility_result(r).values) if r.status == "done" else {}})
    meta = {
        "t0": t0,
        "start_rad": driver.start,
        "step_rad": station.STEP_RAD,
        "servo_name": states[0].name[0] if states else "",
        "servo_diag": [(rel(t), diag(d)) for t, d in servo_diag.seen],
        "camera_diag": [(rel(t), diag(d)) for t, d in camera_diag.seen],
        "servo_settings": [(rel(t), settings(s)) for t, s in servo_settings.seen],
        "camera_settings": [(rel(t), settings(s)) for t, s in camera_settings.seen],
        "events": events,
        "identify_asked_at": 1.0,
        "frames_t": [rel(t) for t, _, _ in frames.seen],
        "depth_centre_m": [d for _, _, d in frames.seen],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "station.npz",
        t=np.array([rel(t) for t in driver.times]),
        position=np.array([float(s.position[0]) for s in states]),
        velocity=np.array([float(s.velocity[0]) if s.velocity is not None else np.nan for s in states]),
        effort=np.array([float(s.effort[0]) if s.effort is not None else np.nan for s in states]),
        frames=np.stack([f for _, f, _ in frames.seen]) if frames.seen else np.zeros((0, 1, 1, 3), np.uint8),
    )
    (OUT / "station.json").write_text(json.dumps(meta, indent=1, default=str))
    station.close(hw)
    print(json.dumps({"states": len(states), "servo_diag": len(servo_diag.seen), "camera_diag": len(camera_diag.seen),
                      "frames": len(frames.seen), "events": [(e["status"], e["result"]) for e in events]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

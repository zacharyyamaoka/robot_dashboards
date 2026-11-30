#!/usr/bin/env bash
# Run capture_station.py the way like_keras examples/hw_parts/run.sh runs the station: bam_rack_twin's venv (MuJoCo twin
# of record), robot_models + intel_rgbd on the path, no device (BAM_LANE_NO_DEVICES=1), no window (EGL, no DISPLAY).
#   bash /home/bam/robot_dashboards/docs/proposals/robot-viewer-2026-11-29/capture_station.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LK=/home/bam/like_keras
RACK=${BAM_RACK_TWIN:-/home/bam/bam_ws/src/dev/bam_rack_twin}
SENSORS=${BAM_SENSORS:-/home/bam/bam_ws/src/core/mdp/agent/sensors}
export BAM_LANE_NO_DEVICES=1 MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONPATH=$LK:$LK/src:/home/bam/robot_models/src:$SENSORS/intel_rgbd/src:$SENSORS/generic_rgbd_camera/src
cd "$LK"
exec env -u VIRTUAL_ENV -u DISPLAY -u WAYLAND_DISPLAY "$RACK/.venv/bin/python" "$HERE/capture_station.py" "$@"

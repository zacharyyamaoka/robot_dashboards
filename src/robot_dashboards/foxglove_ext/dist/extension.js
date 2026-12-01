// Robot Dashboard converters: robot_msgs JSON -> Foxglove schemas, so stock panels draw robot_msgs topics.
// Hand-written CommonJS, no build step (a .foxe is a zip of package.json + this file). Works in Foxglove and in
// Lichtblick (same extension API: registerMessageConverter).
//
// WHY a converter, not a recorder change (data_recorder PEP 0001 section 6, 2026-11-30): the record keeps robot_msgs'
// own types (`/tcp` stays geometry/Pose); Foxglove's 3D panel draws foxglove.PoseInFrame, which carries a frame and a
// time, so the viewer side adds them.
"use strict";

const FRAME = "world"; // a bare Pose has no frame: drawn in the scene root (robot_msgs Pose = the robot base frame)

function stampOf(seconds, event) {
  if (typeof seconds === "number" && seconds > 0) {
    const sec = Math.floor(seconds);
    return { sec, nsec: Math.round((seconds - sec) * 1e9) };
  }
  const t = event && (event.receiveTime || event.publishTime);
  return t ? { sec: t.sec, nsec: t.nsec } : { sec: 0, nsec: 0 };
}

function pose(p) {
  const position = (p && p.position) || {};
  const orientation = (p && p.orientation) || {};
  return {
    position: { x: +position.x || 0, y: +position.y || 0, z: +position.z || 0 },
    orientation: { x: +orientation.x || 0, y: +orientation.y || 0, z: +orientation.z || 0,
                   w: orientation.w === undefined ? 1 : +orientation.w },
  };
}

function poseToPoseInFrame(msg, event) {
  return { timestamp: stampOf(undefined, event), frame_id: FRAME, pose: pose(msg) };
}

function poseStampedToPoseInFrame(msg, event) {
  const header = (msg && msg.header) || {};
  return { timestamp: stampOf(header.stamp, event), frame_id: header.frame_id || FRAME, pose: pose(msg && msg.pose) };
}

function activate(extensionContext) {
  extensionContext.registerMessageConverter({ fromSchemaName: "geometry/Pose", toSchemaName: "foxglove.PoseInFrame",
                                              converter: poseToPoseInFrame });
  extensionContext.registerMessageConverter({ fromSchemaName: "geometry/PoseStamped",
                                              toSchemaName: "foxglove.PoseInFrame",
                                              converter: poseStampedToPoseInFrame });
}

module.exports = { activate, poseToPoseInFrame, poseStampedToPoseInFrame };

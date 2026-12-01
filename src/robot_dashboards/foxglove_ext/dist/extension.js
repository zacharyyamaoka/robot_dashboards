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

// ── the Run browser panel: every run the Robot Dashboard knows (GET <dashboard>/api/catalog.json), one click opens it ──
// WHY a panel: Foxglove's own run browsing is its paid Data Platform; the dashboard already lists the run folders.

const DEFAULT_CATALOG = "http://127.0.0.1:8790/api/catalog.json";

function esc(text) {
  return String(text == null ? "" : text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

// The rows a catalog document shows: newest first as the dashboard sends them, filtered by free words over the run's
// name, deployment, backend, kind and fault.
function catalogRows(doc, query) {
  const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
  return ((doc && doc.runs) || []).filter((run) => {
    const hay = [run.name, run.deployment, run.backend, run.kind, run.fault, run.id].join(" ").toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

// Where a click on a run goes: Lichtblick's link when the dashboard serves it (the layout rides along, no sign-in),
// else Foxglove's remote-file link (one ds.url per chunk).
function openLink(run) {
  return run.lichtblick_link || run.foxglove_link || null;
}

// Where an event chip seeks: the player's clock. run/1.2 MCAPs log epoch time, so the event's epoch start; an older run
// (no t0_epoch) logs its own clock, so t_run_start.
function seekTime(run, event) {
  const seconds = run.t0_epoch ? Number(event.start) : Number(event.t_run_start);
  const sec = Math.floor(seconds);
  return { sec, nsec: Math.round((seconds - sec) * 1e9) };
}

function renderRows(rows, current) {
  if (!rows.length) return '<p class="muted">No runs (check the dashboard is running: robot-dashboard serve).</p>';
  return rows.map((run, i) => {
    const events = (run.events || []).slice(0, 12).map((e, k) =>
      `<button class="ev${/fault|fail|error/i.test(e.name) ? " bad" : ""}" data-run="${i}" data-ev="${k}">${esc(e.name)} ${Number(e.t_run_start).toFixed(1)}s</button>`).join("");
    return `<div class="run${run.id === current ? " cur" : ""}"><button class="open" data-run="${i}" title="${esc(run.id)}">` +
      `<b>${esc(run.name)}</b> <span>${esc(run.deployment)} · ${esc(run.backend)} · ${esc(run.kind)}` +
      `${run.fault ? ` · <i>${esc(run.fault)}</i>` : ""}</span></button><div class="evs">${events}</div></div>`;
  }).join("");
}

const STYLE = `<style>.rb{font:12px system-ui;padding:6px;overflow:auto;height:100%;box-sizing:border-box}.rb input{width:100%;margin-bottom:6px}
.run{border-bottom:1px solid #8884;padding:4px 0}.run.cur{background:#4a90e222}.open{all:unset;cursor:pointer;display:block}
.open span{opacity:.7}.ev{font:11px system-ui;margin:2px;cursor:pointer}.ev.bad{color:#e55}.muted{opacity:.6}</style>`;

function initRunBrowser(panelContext) {
  const state = Object.assign({ catalogUrl: DEFAULT_CATALOG, query: "" }, panelContext.initialState || {});
  const root = panelContext.panelElement;
  let doc = { runs: [] };
  let rows = [];
  const current = (() => { try { return (globalThis.location && globalThis.location.search || "").match(/runs%2F([^%&]+)%2F/)?.[1] || ""; } catch (e) { return ""; } })();
  const draw = () => {
    rows = catalogRows(doc, state.query);
    root.innerHTML = `${STYLE}<div class="rb"><input placeholder="filter runs" value="${esc(state.query)}">${renderRows(rows, current)}</div>`;
  };
  const load = () => Promise.resolve(globalThis.fetch ? globalThis.fetch(state.catalogUrl) : null)
    .then((r) => (r ? r.json() : { runs: [] })).then((d) => { doc = d; draw(); })
    .catch(() => { root.innerHTML = `${STYLE}<p class="muted">Cannot reach ${esc(state.catalogUrl)}: start robot-dashboard serve.</p>`; });
  root.addEventListener("input", (e) => { state.query = e.target.value; panelContext.saveState && panelContext.saveState(state); draw(); });
  root.addEventListener("click", (e) => {
    const el = e.target.closest ? e.target.closest("button") : null;
    if (!el) return;
    const run = rows[Number(el.dataset.run)];
    if (!run) return;
    if (el.dataset.ev !== undefined) {
      const event = run.events[Number(el.dataset.ev)];
      if (panelContext.seekPlayback) panelContext.seekPlayback(seekTime(run, event));
      return;
    }
    const link = openLink(run);
    if (link && globalThis.location) globalThis.location.assign(link);
  });
  draw();
  return load();
}

function activate(extensionContext) {
  if (extensionContext.registerPanel) {
    extensionContext.registerPanel({ name: "Run browser", initPanel: (panelContext) => { initRunBrowser(panelContext); } });
  }
  extensionContext.registerMessageConverter({ fromSchemaName: "geometry/Pose", toSchemaName: "foxglove.PoseInFrame",
                                              converter: poseToPoseInFrame });
  extensionContext.registerMessageConverter({ fromSchemaName: "geometry/PoseStamped",
                                              toSchemaName: "foxglove.PoseInFrame",
                                              converter: poseStampedToPoseInFrame });
}

module.exports = { activate, poseToPoseInFrame, poseStampedToPoseInFrame, catalogRows, openLink, seekTime, renderRows,
                   initRunBrowser };

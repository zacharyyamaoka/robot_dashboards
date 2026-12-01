// The Robot Dashboard's page logic: the rail (generated from /api/views.json), the run list's selection (the one input
// every view takes), Home (D4), the robot viewer (robot_viewer's composed Rerun page, embedded), Ctrl+K (D3) and
// Open in Rerun (D5's backdoor). State lives in the URL hash, `#<page>?runs=<id>,<id>`, so the same link (typed by a
// person or an agent) opens the same page with the same runs (human/AI parity).

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

const ICONS = {
  home: '<path d="M4 11l8-6 8 6v8a1 1 0 0 1-1 1h-4v-6h-6v6H5a1 1 0 0 1-1-1z"/>',
  runs: '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="7" cy="6" r=".5"/>',
  robot: '<path d="M6 20h12M9 20l1-6M15 20l-1-6M10 14l-3-5 6-4 4 3"/><circle cx="17" cy="8" r="1.6"/>',
  brand: '<path d="M5 19l4-8 4 4 6-10"/><circle cx="5" cy="19" r="1.5"/><circle cx="19" cy="5" r="1.5"/>',
};
const svg = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ICONS.runs}</svg>`;

const state = { views: [], defaultRunView: 'robot_viewer', rows: [], byId: new Map(), selection: [], page: 'home', viewerKey: '' };

// ── URL state ───────────────────────────────────────────────────────────────────────────────────────────────────
function readHash() {
  const raw = location.hash.replace(/^#/, '');
  const [page, query = ''] = raw.split('?');
  const runs = (new URLSearchParams(query).get('runs') || '').split(',').filter(Boolean);
  return { page: page || 'home', runs };
}
function writeHash() {
  const q = state.selection.length ? `?runs=${state.selection.join(',')}` : '';
  const next = `#${state.page}${q}`;
  if (location.hash !== next) history.replaceState(null, '', next);
}

// ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
async function loadRows() {
  state.rows = (await (await fetch('/api/runs.json')).json()).rows;
  state.byId = new Map(state.rows.map((r) => [r.id, r]));
}

// ── the rail ────────────────────────────────────────────────────────────────────────────────────────────────────
function fillRail() {
  const rail = $('#rail');
  rail.innerHTML = `<span data-brand-icon>${svg('brand')}</span>` + state.views.map((v) =>
    `<a href="#${v.key}" data-id="${v.key}" ${v.group ? `data-group="${esc(v.group)}"` : ''} title="${esc(v.summary)}">${svg(v.icon)}${esc(v.label)}</a>`).join('');
}

// ── pages ───────────────────────────────────────────────────────────────────────────────────────────────────────
function go(page, { runs } = {}) {
  if (!state.views.some((v) => v.key === page)) page = 'home';
  if (runs) setSelection(runs, { push: true });
  state.page = page;
  $('#shell').dataset.page = page;
  for (const section of document.querySelectorAll('.page')) section.hidden = section.dataset.page !== page;
  const rail = $('#rail');
  if (rail) rail.current = page;
  const list = $('#runs');
  if (list && list.selectView) {
    // WHY two views of one element: the side list is narrow (D1), the Runs page is the same list full width (D2)
    try { list.selectView(page === 'runs' ? 'Runs' : 'Compact'); } catch {}
  }
  if (page === 'home') renderHome();
  if (page === 'robot_viewer') loadViewer();
  writeHash();
}

function setSelection(ids, { push = false } = {}) {
  const known = ids.filter((id) => state.byId.size === 0 || state.byId.has(id));
  state.selection = [...new Set(known)];
  const list = $('#runs');
  if (push && list && list.select) {
    // WHY clear the query first: data-views drops selected rows its filter hides (§15), so a run picked from Home or
    // Ctrl+K while the list shows, say, only faults would fall out of the selection again
    const shown = new Set(((list.model && list.model.rows) || []).map((r) => r.id));
    if (state.selection.some((id) => !shown.has(id))) { try { list.setQuery(''); } catch {} }
    state.pushing = true;
    try { list.select(state.selection, { mode: 'replace' }); } catch {}
    state.pushing = false;
  }
  const n = state.selection.length;
  $('#sel-count').textContent = n ? `${n} selected` : 'none selected';
  writeHash();
  if (state.page === 'robot_viewer') scheduleViewer();
}

// ── Home (D4) ───────────────────────────────────────────────────────────────────────────────────────────────────
const KIND_ORDER = ['dev', 'sim', 'evidence', 'calibration', 'fault'];
const localDay = (iso) => (iso ? new Date(iso).toLocaleDateString('en-CA') : '');
const utc = (r) => r.started_utc;
const when = (iso) => (iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—');
const mb = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`);

function countBy(rows, key) {
  const out = new Map();
  for (const r of rows) out.set(r[key] ?? '—', (out.get(r[key] ?? '—') || 0) + 1);
  return [...out.entries()].sort((a, b) => b[1] - a[1]);
}

function renderHome() {
  const rows = state.rows;
  const today = new Date().toLocaleDateString('en-CA');
  const todays = rows.filter((r) => localDay(utc(r)) === today);
  const faults = rows.filter((r) => r.fault);
  const live = rows.filter((r) => r.status === 'recording');
  const bytes = new Map();
  for (const r of rows) bytes.set(r.kind, (bytes.get(r.kind) || 0) + (r.bytes || 0));
  const total = [...bytes.values()].reduce((a, b) => a + b, 0) || 1;
  const kinds = [...bytes.entries()].sort((a, b) => KIND_ORDER.indexOf(a[0]) - KIND_ORDER.indexOf(b[0]));
  const series = (k) => `var(--dv-series-${(KIND_ORDER.indexOf(k) + 8) % 8 + 1})`;
  const deployments = countBy(rows, 'deployment');
  const roots = state.roots.join(', ');
  $('#page-home').innerHTML = `
    <div class="home-head"><h1>Today</h1><span class="sub">${esc(new Date().toLocaleDateString([], { weekday: 'long', month: 'short', day: 'numeric' }))} · ${rows.length} runs under ${esc(roots)}</span></div>
    <div class="cards">
      <button class="card" data-act="filter" data-query="" data-today="1">
        <span class="label">Runs today</span><span class="big">${todays.length}</span>
        <span class="line">${todays.length ? esc(countBy(todays, 'deployment').map(([d, n]) => `${d} ${n}`).join(' · ')) : 'none yet today'}</span>
      </button>
      <button class="card" data-act="filter" data-query="has:fault">
        <span class="label">Faults</span><span class="big ${faults.length ? 'warn' : ''}">${faults.length}</span>
        <ul>${faults.slice(0, 3).map((r) => `<li><span>${esc(r.name)} · ${esc(r.fault)}</span><span>${esc(when(utc(r)))}</span></li>`).join('') || '<li><span class="muted">no faults</span><span></span></li>'}</ul>
      </button>
      <button class="card" data-act="filter" data-query="status:recording">
        <span class="label">Recording now</span><span class="big">${live.length}</span>
        <span class="line">${live.length ? esc(live.map((r) => r.name).join(' · ')) : 'nothing is recording'}</span>
      </button>
      <button class="card" data-act="go" data-page="runs">
        <span class="label">Storage by kind</span><span class="big">${esc(mb([...bytes.values()].reduce((a, b) => a + b, 0)))}</span>
        <div class="bar">${kinds.map(([k, b]) => `<i style="width:${(100 * b) / total}%;background:${series(k)}" title="${esc(k)}"></i>`).join('')}</div>
        <ul>${kinds.map(([k, b]) => `<li><span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${series(k)}"></i> ${esc(k)}</span><span>${esc(mb(b))}</span></li>`).join('')}</ul>
      </button>
      <div class="card" style="cursor:default">
        <span class="label">Deployments</span>
        <ul>${deployments.map(([d, n]) => `<li><span><a href="#runs" data-act="filter" data-query="deployment:${esc(JSON.stringify(String(d)))}">${esc(d)}</a></span><span>${n}</span></li>`).join('')}</ul>
      </div>
    </div>
    <div class="recent"><h2>Latest runs</h2>
      ${rows.slice(0, 8).map((r) => `<button data-act="view-run" data-id="${esc(r.id)}" title="Open in the robot viewer">
        <span>${esc(r.name)}</span><span class="muted">${esc(r.deployment)} · ${esc(r.backend)}</span>
        <span class="muted">${esc(r.kind)}${r.fault ? ` · <span class="warn">${esc(r.fault)}</span>` : ''}</span><span class="muted">${esc(when(utc(r)))}</span></button>`).join('') || '<p class="muted" style="padding:12px 16px">No runs yet. data_recorder.runs.record() writes them.</p>'}
    </div>`;
}

// ── the robot viewer ────────────────────────────────────────────────────────────────────────────────────────────
let viewerTimer = 0;
function scheduleViewer() { clearTimeout(viewerTimer); viewerTimer = setTimeout(loadViewer, 250); }

async function loadViewer() {
  const ids = state.selection;
  const frame = $('#viewer');
  $('#viewer-empty').hidden = ids.length > 0;
  frame.hidden = ids.length === 0;
  $('#viewer-chips').innerHTML = '';
  $('#viewer-notes').hidden = true;
  if (!ids.length) { $('#viewer-status').textContent = ''; state.viewerKey = ''; return; }
  const key = ids.join(',');
  if (key === state.viewerKey && frame.src) { renderChips(state.viewerInfo); return; }
  $('#viewer-status').textContent = `building ${ids.length} run${ids.length > 1 ? 's' : ''}…`;
  const reply = await (await fetch(`/api/viewer?runs=${encodeURIComponent(key)}`)).json();
  if (key !== state.selection.join(',')) return; // the selection moved on while this one built
  if (!reply.ok) {
    $('#viewer-status').textContent = '';
    $('#viewer-notes').hidden = false;
    $('#viewer-notes').textContent = `Could not draw these runs: ${reply.error}`;
    frame.hidden = true;
    return;
  }
  state.viewerKey = key;
  state.viewerInfo = reply;
  frame.src = reply.viewer_url;
  renderChips(reply);
  $('#viewer-status').textContent = `${(reply.bytes / 1e6).toFixed(1)} MB · built in ${reply.build_s} s`;
  if (reply.notes && reply.notes.length) {
    $('#viewer-notes').hidden = false;
    $('#viewer-notes').textContent = reply.notes.join(' · ');
  }
}

function renderChips(reply) {
  $('#viewer-chips').innerHTML = reply.sources.map(({ run, source, colour }) => {
    const row = state.byId.get(run) || {};
    const [r, g, b] = colour;
    return `<span class="chip" title="${esc(run)}"><i style="background:rgb(${r},${g},${b})"></i><span>${esc(source)} · ${esc(row.name)}</span></span>`;
  }).join('');
  const kept = state.selection.every((id) => (state.byId.get(id) || {}).keep);
  document.querySelector('[data-act="keep-selection"]').textContent = kept ? 'Unkeep' : 'Keep';
}

// ── actions ─────────────────────────────────────────────────────────────────────────────────────────────────────
function toast(text) {
  const el = $('#toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { el.hidden = true; }, 2600);
}

async function openInRerun(ids) {
  if (!ids.length) return toast('Select a run first');
  const reply = await (await fetch(`/api/open-in-rerun?runs=${encodeURIComponent(ids.join(','))}`, { method: 'POST' })).json();
  toast(reply.ok ? `Opening ${ids.length} run${ids.length > 1 ? 's' : ''} in the Rerun viewer…` : `Could not open: ${reply.error}`);
}

async function keep(ids, value) {
  if (!ids.length) return toast('Select a run first');
  const reply = await (await fetch(`/api/keep?run=${encodeURIComponent(ids.join(','))}&keep=${value ? 1 : 0}`, { method: 'POST' })).json();
  if (!reply.ok) return toast(`Could not change keep: ${reply.error}`);
  toast(value ? `Kept ${ids.length}: nothing retires ${ids.length > 1 ? 'them' : 'it'}` : `Unkept ${ids.length}`);
  await refresh();
}

async function refresh() {
  await loadRows();
  const list = $('#runs');
  const selection = [...state.selection];
  if (list && list.reload) {
    list.addEventListener('data-views-render', () => { try { list.select(selection, { mode: 'replace' }); } catch {} }, { once: true });
    list.reload();
  }
  if (state.page === 'home') renderHome();
  if (state.page === 'robot_viewer' && state.viewerInfo) renderChips(state.viewerInfo);
}

function filterRuns(query, { today = false } = {}) {
  const list = $('#runs');
  go('runs');
  let text = query || '';
  if (today) text = `started:>="${new Date().toLocaleDateString('en-CA')}"`;
  try { list.setQuery(text); } catch {}
}

document.addEventListener('click', (event) => {
  const target = event.target.closest('[data-act]');
  if (!target) return;
  const act = target.dataset.act;
  if (act === 'filter') { event.preventDefault(); filterRuns(target.dataset.query, { today: !!target.dataset.today }); }
  else if (act === 'go') go(target.dataset.page);
  else if (act === 'view-run') go(state.defaultRunView, { runs: [target.dataset.id] });
  else if (act === 'open-in-rerun') openInRerun(state.selection);
  else if (act === 'open-in-rerun-run') openInRerun([target.dataset.id]);
  else if (act === 'keep-run') keep([target.dataset.id], target.dataset.keep === '1');
  else if (act === 'keep-selection') keep(state.selection, !state.selection.every((id) => (state.byId.get(id) || {}).keep));
});

// ── Ctrl+K (D3) ─────────────────────────────────────────────────────────────────────────────────────────────────
const palette = { items: [], active: 0 };

function paletteItems(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const fields = words.filter((w) => /^[a-z_]+:/.test(w)).map((w) => w.split(/:(.*)/s).slice(0, 2));
  const free = words.filter((w) => !/^[a-z_]+:/.test(w));
  const hay = (parts) => parts.join(' ').toLowerCase();
  const matches = (parts) => free.every((w) => hay(parts).includes(w));
  const items = [];
  for (const v of state.views) {
    if (!fields.length && matches([v.label, v.key, 'view go'])) items.push({ group: 'Views', title: v.label, detail: v.takes_min ? `${state.selection.length} selected` : v.summary, run: () => go(v.key) });
  }
  const actions = [
    { title: 'Open selection in Rerun', detail: 'the native viewer', run: () => openInRerun(state.selection), when: state.selection.length },
    { title: 'Keep selection', detail: 'pin: nothing retires it', run: () => keep(state.selection, true), when: state.selection.length },
    { title: 'Clear selection', detail: '', run: () => setSelection([], { push: true }), when: state.selection.length },
  ];
  for (const kind of new Set(state.rows.map((r) => r.kind))) actions.push({ title: `Show ${kind} runs`, detail: `kind:${kind}`, run: () => filterRuns(`kind:${kind}`), when: 1 });
  for (const dep of new Set(state.rows.map((r) => r.deployment).filter(Boolean))) actions.push({ title: `Show ${dep}`, detail: `deployment:${dep}`, run: () => filterRuns(`deployment:"${dep}"`), when: 1 });
  if (!fields.length) for (const a of actions) if (a.when && matches([a.title, a.detail])) items.push({ group: 'Actions', ...a });
  const runs = state.rows.filter((r) => fields.every(([k, v]) => String(r[k] ?? '').toLowerCase().includes(v)) &&
    matches([r.name, r.id, r.deployment, r.backend, r.kind, r.robot, r.tags, r.fault]));
  for (const r of runs.slice(0, 30)) {
    items.push({ group: 'Runs', title: r.name, detail: `${r.deployment ?? '—'} · ${r.backend} · ${r.kind} · ${when(utc(r))}`, id: r.id,
      run: (add) => go(state.defaultRunView, { runs: add ? [...state.selection, r.id] : [r.id] }) });
  }
  return items;
}

function drawPalette() {
  const input = $('#palette-input');
  palette.items = paletteItems(input.value);
  palette.active = Math.min(palette.active, Math.max(0, palette.items.length - 1));
  let group = '';
  $('#palette-list').innerHTML = palette.items.map((it, i) => {
    const head = it.group !== group ? `<li class="head" role="presentation">${esc((group = it.group))}</li>` : '';
    return `${head}<li class="item" role="option" data-i="${i}" aria-selected="${i === palette.active}"><span class="t">${esc(it.title)}</span><span class="d">${esc(it.detail)}</span></li>`;
  }).join('') || '<li class="head">nothing matches</li>';
  const active = $('#palette-list [aria-selected="true"]');
  if (active) active.scrollIntoView({ block: 'nearest' });
}

function openPalette() {
  $('#palette').hidden = false;
  const input = $('#palette-input');
  input.value = '';
  palette.active = 0;
  drawPalette();
  input.focus();
}
function closePalette() { $('#palette').hidden = true; }
function runPalette(i, add = false) {
  const it = palette.items[i];
  if (!it) return;
  closePalette();
  it.run(add);
}

document.addEventListener('keydown', (event) => {
  // WHY capture Ctrl+K everywhere (D3): it is the one key that reaches any run, view or action from any page
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    if ($('#palette').hidden) openPalette(); else closePalette();
    return;
  }
  if ($('#palette').hidden) return;
  if (event.key === 'Escape') { event.preventDefault(); closePalette(); }
  else if (event.key === 'ArrowDown') { event.preventDefault(); palette.active = Math.min(palette.items.length - 1, palette.active + 1); drawPalette(); }
  else if (event.key === 'ArrowUp') { event.preventDefault(); palette.active = Math.max(0, palette.active - 1); drawPalette(); }
  else if (event.key === 'Enter') { event.preventDefault(); runPalette(palette.active, event.ctrlKey || event.metaKey); }
}, true);
$('#palette-input').addEventListener('input', () => { palette.active = 0; drawPalette(); });
$('#palette-list').addEventListener('click', (e) => { const li = e.target.closest('li.item'); if (li) runPalette(Number(li.dataset.i), e.ctrlKey || e.metaKey); });
$('#palette').addEventListener('click', (e) => { if (e.target.id === 'palette') closePalette(); });
// NOTE: while focus is inside the embedded Rerun viewer, Ctrl+K is Rerun's own command palette (a cross-origin iframe
// keeps its keys); click anywhere outside it, or the rail's search field, for this one.

// ── start ───────────────────────────────────────────────────────────────────────────────────────────────────────
async function start() {
  const info = await (await fetch('/api/views.json')).json();
  state.views = info.views;
  state.defaultRunView = info.default_run_view;
  state.roots = info.roots;
  fillRail();
  await loadRows();
  // WHY import after the rail's light DOM is written: <data-rail> reads its destinations when it upgrades (§27)
  await import('/static/data-ui/data-ui.js');
  const rail = $('#rail');
  rail.addEventListener('data-rail-navigate', (e) => { e.preventDefault(); go(e.detail.id); });
  rail.addEventListener('data-rail-search', () => openPalette());
  const list = $('#runs');
  list.addEventListener('data-views-select', (e) => {
    if (state.pushing) return;
    const ids = e.detail.ids || [];
    if (ids.join(',') !== state.selection.join(',')) setSelection(ids);
  });
  // the bulk bar's actions (data-ui §15): the views and Rerun take the selection, plus the kit's own copy and export
  list.actions = [
    { id: 'robot-viewer', label: 'Robot viewer', min: 1, max: 8, run: (rows) => go('robot_viewer', { runs: rows.map((r) => r.id) }) },
    { id: 'open-in-rerun', label: 'Open in Rerun', min: 1, max: 8, run: (rows) => openInRerun(rows.map((r) => r.id)) },
    { id: 'keep', label: 'Keep', min: 1, run: (rows) => keep(rows.map((r) => r.id), true) },
    'copy-ids', 'export-csv',
  ];
  list.peekExtra = (row) => `<div class="peek-actions">
      <button type="button" class="dv-btn primary" data-act="view-run" data-id="${esc(row.id)}">Show in robot viewer</button>
      <button type="button" class="dv-btn" data-act="open-in-rerun-run" data-id="${esc(row.id)}">Open in Rerun</button>
      <button type="button" class="dv-btn" data-act="keep-run" data-id="${esc(row.id)}" data-keep="${row.keep ? 0 : 1}">${row.keep ? 'Unkeep' : 'Keep'}</button>
    </div>`;
  list.addEventListener('data-views-open', (e) => {
    // in the side list a click picks the run the view draws; on the full Runs page it opens the side peek (with
    // Show in robot viewer, Open in Rerun, Keep)
    if (state.page === 'runs') return;
    const id = e.detail.row && e.detail.row.id;
    if (!id) return;
    try { list.closePeek(); } catch {}
    const add = state.lastClickAdds;
    setSelection(add ? [...state.selection.filter((x) => x !== id), id] : [id], { push: true });
  });
  list.addEventListener('pointerdown', (e) => { state.lastClickAdds = e.ctrlKey || e.metaKey || e.shiftKey; }, true);
  const { page, runs } = readHash();
  list.addEventListener('data-views-render', () => {
    if (runs.length) setSelection(runs, { push: true });
    go(page);
  }, { once: true });
  window.addEventListener('hashchange', () => { const h = readHash(); if (h.page !== state.page) go(h.page, { runs: h.runs.length ? h.runs : undefined }); });
}

start();

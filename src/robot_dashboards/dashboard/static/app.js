// The Robot Dashboard's page logic: the rail (generated from /api/views.json), the run list's selection (the one input
// every view takes), Home (D4), the robot viewer (robot_viewer's composed Rerun page, embedded), Ctrl+K (D3) and
// Open in Rerun (D5's backdoor). State lives in the URL hash, `#<page>?runs=<id>,<id>`, so the same link (typed by a
// person or an agent) opens the same page with the same runs (human/AI parity).

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

const ICONS = {
  home: '<path d="M4 11l8-6 8 6v8a1 1 0 0 1-1 1h-4v-6h-6v6H5a1 1 0 0 1-1-1z"/>',
  runs: '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="7" cy="6" r=".5"/>',
  picks: '<path d="M5 13l4 4L19 7"/><path d="M4 21h16"/>',
  robot: '<path d="M6 20h12M9 20l1-6M15 20l-1-6M10 14l-3-5 6-4 4 3"/><circle cx="17" cy="8" r="1.6"/>',
  brand: '<path d="M5 19l4-8 4 4 6-10"/><circle cx="5" cy="19" r="1.5"/><circle cx="19" cy="5" r="1.5"/>',
};
const svg = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ICONS.runs}</svg>`;

const state = { views: [], layouts: [], layout: 'composed_robot', defaultLayout: 'composed_robot', defaultRunView: 'robot_viewer', rows: [], byId: new Map(), selection: [], page: 'home', viewerKey: '',
  picks: { backend: '', robot: '', since: '', until: '', data: null }, pickWindow: null };

// ── URL state ───────────────────────────────────────────────────────────────────────────────────────────────────
function readHash() {
  const raw = location.hash.replace(/^#/, '');
  const [page, query = ''] = raw.split('?');
  const params = new URLSearchParams(query);
  const runs = (params.get('runs') || '').split(',').filter(Boolean);
  return { page: page || 'home', runs, layout: params.get('layout') || '', params };
}
function writeHash() {
  const parts = [];
  if (state.selection.length) parts.push(`runs=${state.selection.join(',')}`);
  if (state.layout && state.layout !== state.defaultLayout) parts.push(`layout=${state.layout}`);
  // WHY in the URL: a pick link (an agent, a bookmark) reopens the same window, robot and pick (human/AI parity)
  if (state.page === 'picks') for (const k of ['backend', 'robot', 'since', 'until']) if (state.picks[k]) parts.push(`${k}=${encodeURIComponent(state.picks[k])}`);
  if (state.page === 'robot_viewer' && state.pickWindow && state.selection.join(',') === state.pickWindow.run) parts.push(`t=${state.pickWindow.start}-${state.pickWindow.end}`);
  const q = parts.length ? `?${parts.join('&')}` : '';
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
  if (page === 'picks') loadPicks();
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

// ── Picks ─────────────────────────────────────────────────────────────────────────────────────────────────────
// One calm answer first (a card per robot · backend, real first), then the hours, the failures and every pick. Numbers
// come from /api/picks.json (picks.py); the chart and the table are data-ui's stock views over the same reply.
const pct = (x) => (x == null ? '—' : `${(100 * x).toFixed(x >= 0.995 || x < 0.1 ? 0 : 1)}%`);
const num = (x, d = 1) => (x == null ? '—' : Number(x).toFixed(d));
const toInput = (epoch) => { const d = new Date(epoch * 1000); d.setMinutes(d.getMinutes() - d.getTimezoneOffset()); return d.toISOString().slice(0, 16); };
const fromInput = (text) => (text ? String(new Date(text).getTime() / 1000) : '');

function picksQuery({ resolved = false } = {}) {
  const p = state.picks;
  const q = new URLSearchParams();
  if (p.backend) q.set('backend', p.backend);
  if (p.robot) q.set('robot', p.robot);
  // resolved: the window the server picked, so the chart and the table read exactly what the cards say
  const since = resolved && p.data ? String(p.data.window.since) : p.since;
  const until = resolved && p.data ? String(p.data.window.until) : p.until;
  if (since) q.set('since', since);
  if (until) q.set('until', until);
  return q.toString();
}

async function loadPicks() {
  $('#picks-status').textContent = 'reading picks…';
  const reply = await (await fetch(`/api/picks.json?${picksQuery()}`)).json();
  if (reply.ok === false) { $('#picks-status').textContent = `Could not read picks: ${reply.error}`; return; }
  const p = state.picks;
  p.data = reply;
  p.backend = reply.filter.backend || '';
  p.robot = reply.filter.robot || '';
  $('#picks-status').textContent = `${reply.read.runs} runs · built in ${reply.build_s} s`;
  $('#picks-window').textContent = `${when(new Date(reply.window.since * 1000).toISOString())} → ${when(new Date(reply.window.until * 1000).toISOString())}${reply.window.default ? ' · the 24 h up to the last real pick' : ''}`;
  $('#picks-since').value = toInput(reply.window.since);
  $('#picks-until').value = toInput(reply.window.until);
  const ever = reply.groups.filter((g) => g.last_pick != null);
  $('#picks-group').innerHTML = ever.map((g) => `<option value="${esc(`${g.backend ?? ''}|${g.robot ?? ''}`)}"${g.backend === p.backend && g.robot === p.robot ? ' selected' : ''}>${esc(g.group)}</option>`).join('');
  renderPickCards(reply);
  renderFailures(reply);
  const q = picksQuery({ resolved: true });
  for (const [id, view] of [['#picks-chart', 'chart'], ['#picks-table', 'table']]) {
    const src = `/api/picks.base?view=${view}&${q}`;
    if ($(id).getAttribute('src') !== src) $(id).setAttribute('src', src);
  }
  writeHash();
}

function renderPickCards(reply) {
  const p = state.picks;
  const ever = reply.groups.filter((g) => g.last_pick != null);
  const isOn = (g) => g.backend === p.backend && g.robot === p.robot;
  // WHY two sizes: a card per robot · backend that picked in this window (the answer), every other one a quiet chip
  // with its today / last hour, so twelve sim cells never push the chart off the screen
  const big = ever.filter((g) => g.picks || isOn(g));
  const small = ever.filter((g) => !big.includes(g));
  const chips = small.length ? `<div class="pick-chips"><span class="muted">No picks in this window:</span>${small.map((g) => `<button class="pick-chip" data-act="picks-group" data-backend="${esc(g.backend ?? '')}" data-robot="${esc(g.robot ?? '')}" title="Show this robot · backend (its last 24 h of picks)">
      <span class="be be-${esc(g.backend)}">${esc(g.backend ?? '—')}</span> ${esc(g.robot ?? '—')} <span class="muted">· ${g.today} today · ${g.last_hour} last hour</span></button>`).join('')}</div>` : '';
  $('#picks-cards').innerHTML = big.map((g) => {
    const on = g.backend === p.backend && g.robot === p.robot;
    const tried = g.success + g.fail;
    const tiers = Object.entries(g.tiers || {});
    return `<button class="card pick-card${on ? ' on' : ''}" data-act="picks-group" data-backend="${esc(g.backend ?? '')}" data-robot="${esc(g.robot ?? '')}" aria-pressed="${on}" title="Show this robot · backend below">
      <span class="label"><span class="be be-${esc(g.backend)}">${esc(g.backend ?? '—')}</span> ${esc(g.robot ?? '—')}</span>
      <span class="big">${g.today}<small> today</small></span>
      <span class="line">${g.last_hour} in the last hour · last pick ${esc(when(new Date(g.last_pick * 1000).toISOString()))}</span>
      ${g.picks ? `<ul>
        <li><span>Rate <span class="muted">(per minute picking)</span></span><span>${num(g.per_min, 2)} /min <span class="muted">over ${g.active_min >= 90 ? `${num(g.active_min / 60, 1)} h` : `${num(g.active_min, 0)} min`}</span></span></li>
        <li><span>Success <span class="muted">(of picks tried)</span></span><span>${pct(g.success_rate)} · ${g.success} of ${tried}</span></li>
        <li><span>Failed · declined</span><span><span class="${g.fail ? 'bad' : ''}">${g.fail}</span> · ${g.declined}</span></li>
        <li><span>Median cycle</span><span>${num(g.median_cycle_s, 1)} s</span></li>
        ${tiers.length ? `<li><span>Tier</span><span>${tiers.map(([t, n]) => `<span class="tier tier-${esc(t)}">${esc(t)} ${n}</span>`).join(' ')}</span></li>` : ''}
      </ul>` : '<span class="line muted">no picks in this window</span>'}
    </button>`;
  }).join('') + chips || '<p class="muted">No picks yet: a run writes them as `pick` events (data_recorder events.jsonl).</p>';
}

function renderFailures(reply) {
  const rows = reply.failures;
  const sel = reply.selected;
  const missed = rows.reduce((a, r) => a + r.count, 0);
  $('#picks-failures-body').innerHTML = !sel ? '<p class="muted pad">No picks in this window.</p>' : !rows.length
    ? `<p class="pad">Every one of the ${sel.picks} picks succeeded.</p>`
    : `<p class="pad muted">${missed} of ${sel.picks} picks did not succeed: ${sel.fail} failed, ${sel.declined} declined.</p>
      <table class="fails"><thead><tr><th>Failure <span class="muted">failure_code</span></th><th>Failed at <span class="muted">stage_failed</span></th><th class="n">Picks</th><th class="n">Share</th></tr></thead><tbody>
      ${rows.map((r) => `<tr class="${r.outcome}"><td><i class="dot ${r.outcome}" title="${esc(r.outcome)}"></i>${esc(r.failure_code)}${r.outcome === 'declined' ? ' <span class="muted">declined</span>' : ''}</td>
        <td>${esc(r.stage_failed ?? '—')}</td><td class="n">${r.count}</td>
        <td class="n"><span class="share"><i style="width:${(100 * r.share).toFixed(1)}%"></i></span>${pct(r.share)}</td></tr>`).join('')}
      </tbody></table>`;
}

function openPick(row) {
  if (!row || !row.run_id) return;
  state.pickWindow = { run: row.run_id, start: row.view_start, end: row.view_end,
    label: `case ${row.case ?? '—'} · ${row.object ?? '—'} · ${row.outcome}${row.failure_code ? ` (${row.failure_code})` : ''}` };
  if (!state.byId.has(row.run_id)) return toast(`Run ${row.run_id} is not in the run list yet: refresh the page`);
  go('robot_viewer', { runs: [row.run_id] });
}

// the boundary between the chart and the table: a horizontal splitter (data-ui's resize.js does widths only), the
// chart's height remembered like every panel width
const CHART_KEY = 'robot-dashboard/picks-chart-h';
function setChartHeight(px, save = true) {
  const main = $('#picks-main');
  const h = Math.round(Math.max(160, Math.min(main.clientHeight - 160, px)));
  main.style.setProperty('--picks-chart-h', `${h}px`);
  if (save) { try { localStorage.setItem(CHART_KEY, String(h)); } catch {} }
}
function wirePicks() {
  try { const h = Number(localStorage.getItem(CHART_KEY)); if (h > 0) $('#picks-main').style.setProperty('--picks-chart-h', `${h}px`); } catch {}
  const bar = $('#picks-hsplit');
  let drag = null;
  bar.addEventListener('pointerdown', (e) => { if (e.button) return; e.preventDefault(); bar.setPointerCapture(e.pointerId); drag = { y: e.clientY, h: $('#picks-chart-panel').getBoundingClientRect().height }; bar.classList.add('drag'); });
  bar.addEventListener('pointermove', (e) => { if (drag) setChartHeight(drag.h + e.clientY - drag.y, false); });
  bar.addEventListener('pointerup', () => { if (!drag) return; drag = null; bar.classList.remove('drag'); setChartHeight($('#picks-chart-panel').getBoundingClientRect().height); });
  bar.addEventListener('dblclick', () => { $('#picks-main').style.removeProperty('--picks-chart-h'); try { localStorage.removeItem(CHART_KEY); } catch {} });
  bar.addEventListener('keydown', (e) => { if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); setChartHeight($('#picks-chart-panel').getBoundingClientRect().height + (e.key === 'ArrowUp' ? -24 : 24)); } });
  $('#picks-group').addEventListener('change', (e) => { const [backend, robot] = e.target.value.split('|'); Object.assign(state.picks, { backend, robot, since: '', until: '' }); loadPicks(); });
  for (const id of ['#picks-since', '#picks-until']) {
    $(id).addEventListener('change', () => { Object.assign(state.picks, { since: fromInput($('#picks-since').value), until: fromInput($('#picks-until').value) }); loadPicks(); });
  }
  const table = $('#picks-table');
  table.addEventListener('data-views-open', (e) => { try { table.closePeek(); } catch {} openPick(e.detail.row); });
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
  if (state.pickWindow && ids.join(',') !== state.pickWindow.run) state.pickWindow = null;
  if (!ids.length) { $('#viewer-status').textContent = ''; state.viewerKey = ''; return; }
  const key = `${ids.join(',')}|${state.layout}`;
  refreshLayouts();
  if (key === state.viewerKey && frame.src) { renderChips(state.viewerInfo); showViewerNotes(state.viewerInfo.notes); return; }
  $('#viewer-status').textContent = `building ${ids.length} run${ids.length > 1 ? 's' : ''}…`;
  const reply = await (await fetch(`/api/viewer?runs=${encodeURIComponent(ids.join(','))}&layout=${encodeURIComponent(state.layout)}`)).json();
  if (key !== `${state.selection.join(',')}|${state.layout}`) return; // the selection or layout moved on while this built
  if (!reply.ok) {
    $('#viewer-status').textContent = '';
    $('#viewer-notes').hidden = false;
    $('#viewer-notes').textContent = `Could not draw these runs with this layout: ${reply.error}`;
    frame.hidden = true;
    return;
  }
  state.viewerKey = key;
  state.viewerInfo = reply;
  frame.src = reply.viewer_url;
  renderChips(reply);
  $('#viewer-status').textContent = `${(reply.bytes / 1e6).toFixed(1)} MB · built in ${reply.build_s} s`;
  showViewerNotes(reply.notes);
}

function showViewerNotes(notes) {
  const all = [...(notes || [])];
  const w = state.pickWindow;
  // WHY a note, not a seek: the embedded Rerun web viewer opens a recording at its start and takes no time from its URL
  // here, so the pick's window is said on the run's own timeline (0 = its first chunk) for the time panel
  if (w) all.unshift(`Pick: ${w.label} · ${w.start.toFixed(1)}–${w.end.toFixed(1)} s on this run's timeline (t). The viewer opens at 0 s: drag the time panel to ${w.start.toFixed(1)} s.`);
  $('#viewer-notes').hidden = !all.length;
  $('#viewer-notes').textContent = all.join(' · ');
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
function toast(text, ms = 2600) {
  const el = $('#toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { el.hidden = true; }, ms);
}

async function openInRerun(ids) {
  if (!ids.length) return toast('Select a run first');
  const reply = await (await fetch(`/api/open-in-rerun?runs=${encodeURIComponent(ids.join(','))}&layout=${encodeURIComponent(state.layout)}`, { method: 'POST' })).json();
  toast(reply.ok ? `Opening ${ids.length} run${ids.length > 1 ? 's' : ''} in the Rerun viewer…` : `Could not open: ${reply.error}`);
}

async function openInFoxglove(ids) {
  if (ids.length !== 1) return toast('Foxglove opens one run at a time: select one');
  // WHY real Foxglove (Zach bought it, 2026-12-11: "we should stop using Lichtblick."): app.foxglove.dev opens the
  // run's chunks in a new tab; the desktop app takes the same source as foxglove://open?ds=remote-file (foxglove_link)
  const export_ = await (await fetch(`/api/foxglove?runs=${encodeURIComponent(ids[0])}&layout=${encodeURIComponent(state.layout)}`)).json();
  if (export_.ok && export_.foxglove_web_link) {
    window.open(export_.foxglove_web_link, '_blank', 'noopener');
    try { await navigator.clipboard.writeText(export_.layout); } catch {}
    return toast(`Opened ${export_.chunk_urls.length} chunk(s) in app.foxglove.dev (a new tab). Layout: Layouts ▸ Import from file… ${export_.layout} (path copied); once per robot.`, 9000);
  }
  const reply = await (await fetch(`/api/open-in-foxglove?runs=${encodeURIComponent(ids[0])}&layout=${encodeURIComponent(state.layout)}`, { method: 'POST' })).json();
  if (!reply.ok) return toast(`Could not open: ${reply.error}`);
  try { await navigator.clipboard.writeText(reply.layout); } catch {}
  // WHY say the import step: no Foxglove link or flag loads a layout from a file (3.6.1); after one import per robot,
  // the layout stays in Foxglove's Layouts menu under this name
  toast(`Opening ${reply.mcaps.length} chunk(s) in Foxglove. Layout: Layouts ▸ Import from file… ${reply.layout} (path copied); once per robot, then pick “${reply.layout_name}”.`, 9000);
}

// ── layouts (Foxglove's layout menu: Recent, Standard, Use case, Custom) ─────────────────────────────────────────
const GROUP_TITLES = { recent: 'Recent', standard: 'Standard', 'use-case': 'Use case', custom: 'Custom' };
function recentLayouts() { try { return JSON.parse(localStorage.getItem('robot-dashboard/recent-layouts') || '[]'); } catch { return []; } }
function rememberLayout(key) {
  const next = [key, ...recentLayouts().filter((k) => k !== key)].slice(0, 5);
  try { localStorage.setItem('robot-dashboard/recent-layouts', JSON.stringify(next)); } catch {}
}

async function refreshLayouts() {
  const runs = state.selection.join(',');
  if (state.layoutsFor === runs && state.layouts.length) return renderLayoutChip();
  const reply = await (await fetch(`/api/layouts?runs=${encodeURIComponent(runs)}`)).json();
  state.layouts = reply.layouts;
  state.layoutsFor = runs;
  renderLayoutChip();
}

function renderLayoutChip() {
  const current = state.layouts.find((l) => l.key === state.layout);
  $('#layout-label').textContent = current ? current.label : state.layout;
  const fox = $('#btn-foxglove');
  if (fox) {
    fox.disabled = !(current && current.foxglove && state.selection.length === 1);
    fox.title = state.selection.length !== 1 ? 'Foxglove opens one run at a time: select one'
      : (current && current.foxglove ? "This run's MCAP chunks in Foxglove desktop, with this layout" : 'This layout has no Foxglove version yet');
  }
}

function layoutItems(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const hit = (l) => words.every((w) => `${l.label} ${l.key} ${l.summary} ${l.group}`.toLowerCase().includes(w));
  const items = [];
  const recent = recentLayouts().map((k) => state.layouts.find((l) => l.key === k)).filter(Boolean).filter(hit);
  for (const l of recent) items.push({ group: 'recent', ...l });
  for (const group of ['standard', 'use-case', 'custom']) {
    // ready ones first; the rest stay listed with why (a view that cannot read run folders yet is never hidden)
    const list = state.layouts.filter((l) => l.group === group && hit(l)).sort((a, b) => Number(b.ready) - Number(a.ready));
    for (const l of list) items.push({ group, ...l });
  }
  return items;
}

function drawLayouts() {
  const items = layoutItems($('#layouts-input').value);
  state.layoutItems = items;
  state.layoutActive = Math.min(state.layoutActive || 0, Math.max(0, items.length - 1));
  while (items[state.layoutActive] && !items[state.layoutActive].ready && state.layoutActive < items.length - 1) state.layoutActive++;
  let group = '';
  $('#layouts-list').innerHTML = items.map((l, i) => {
    const head = l.group !== group ? `<li class="head">${esc(GROUP_TITLES[(group = l.group)])}</li>` : '';
    const why = l.ready ? l.summary : l.reason;
    return `${head}<li class="item${l.ready ? '' : ' off'}" role="option" data-i="${i}" aria-selected="${i === state.layoutActive}" aria-disabled="${!l.ready}" title="${esc(why)}">
      <span class="t"><span>${esc(l.label)}</span>${l.key === state.layout ? '<span class="cur">current</span>' : ''}</span><span class="d">${esc(why)}</span></li>`;
  }).join('') || '<li class="head">no layout matches</li>';
  const active = $('#layouts-list [aria-selected="true"]');
  if (active) active.scrollIntoView({ block: 'nearest' });
}

async function openLayouts() {
  await refreshLayouts();
  const chip = $('#layout-chip').getBoundingClientRect();
  const pop = $('#layouts .layouts-pop');
  pop.style.left = `${Math.max(8, Math.min(chip.left, innerWidth - 470))}px`;
  pop.style.top = `${chip.bottom + 6}px`;
  $('#layouts').hidden = false;
  $('#layouts-input').value = '';
  state.layoutActive = 0;
  drawLayouts();
  $('#layouts-input').focus();
}
function closeLayouts() { $('#layouts').hidden = true; }
function chooseLayout(key) {
  const layout = state.layouts.find((l) => l.key === key);
  if (!layout || !layout.ready) return;
  closeLayouts();
  state.layout = key;
  rememberLayout(key);
  if (state.page !== 'robot_viewer') go('robot_viewer'); else { renderLayoutChip(); writeHash(); loadViewer(); }
}
$('#layouts-input').addEventListener('input', () => { state.layoutActive = 0; drawLayouts(); });
$('#layouts-input').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown') { e.preventDefault(); state.layoutActive = Math.min(state.layoutItems.length - 1, state.layoutActive + 1); drawLayouts(); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); state.layoutActive = Math.max(0, state.layoutActive - 1); drawLayouts(); }
  else if (e.key === 'Enter') { e.preventDefault(); const it = state.layoutItems[state.layoutActive]; if (it) chooseLayout(it.key); }
  else if (e.key === 'Escape') { e.preventDefault(); closeLayouts(); }
});
$('#layouts-list').addEventListener('click', (e) => { const li = e.target.closest('li.item'); if (li) chooseLayout(state.layoutItems[Number(li.dataset.i)].key); });
$('#layouts').addEventListener('click', (e) => { if (e.target.id === 'layouts') closeLayouts(); });

// ── sources: local files and live connections, several at once ────────────────────────────────────────────────
async function openSources() {
  const reply = await (await fetch('/api/sources')).json();
  $('#sources-list').innerHTML = reply.sources.map((src) => {
    const where = src.path || src.url;
    const act = src.kind === 'rerun' ? `<button type="button" class="dv-btn" data-act="view-connection" data-url="${esc(src.url)}">View live</button>`
      : src.kind === 'foxglove' ? `<button type="button" class="dv-btn" data-act="foxglove-connection" data-url="${esc(src.url)}">Copy Foxglove link</button>` : '';
    return `<li><span class="k">${esc(src.kind)}</span><span class="p" title="${esc(where)}">${esc(where)}</span>${act}</li>`;
  }).join('');
  $('#sources').hidden = false;
}
async function addSource(body) {
  const reply = await (await fetch('/api/sources', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
  if (!reply.ok) return toast(`Could not open: ${reply.error}`, 6000);
  toast(`Opened ${reply.source.kind}: ${reply.source.label}`);
  await refresh();
  await openSources();
  return reply.source;
}
async function viewConnection(url) {
  const reply = await (await fetch(`/api/connection?url=${encodeURIComponent(url)}`)).json();
  $('#sources').hidden = true;
  go('robot_viewer');
  state.viewerKey = `connection|${url}`;
  $('#viewer-empty').hidden = true;
  $('#viewer').hidden = false;
  $('#viewer').src = reply.viewer_url;
  $('#viewer-chips').innerHTML = `<span class="chip"><i style="background:rgb(95,200,120)"></i><span>live · ${esc(url)}</span></span>`;
  $('#viewer-status').textContent = 'live connection';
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
  // a quiet chip (no picks in this window) opens that group's own last 24 h; a card keeps the window
  else if (act === 'picks-group') { Object.assign(state.picks, { backend: target.dataset.backend, robot: target.dataset.robot }, target.classList.contains('pick-chip') ? { since: '', until: '' } : {}); loadPicks(); }
  else if (act === 'picks-default') { Object.assign(state.picks, { since: '', until: '' }); loadPicks(); }
  else if (act === 'view-run') go(state.defaultRunView, { runs: [target.dataset.id] });
  else if (act === 'open-in-rerun') openInRerun(state.selection);
  else if (act === 'open-in-foxglove') openInFoxglove(state.selection);
  else if (act === 'layouts') openLayouts();
  else if (act === 'sources') openSources();
  else if (act === 'close-sources') $('#sources').hidden = true;
  else if (act === 'open-paths') { const paths = $('#open-paths').value.split('\n').map((x) => x.trim()).filter(Boolean); if (paths.length) addSource({ paths }); }
  else if (act === 'open-url') { const url = $('#open-url').value.trim(); if (url) addSource({ url }).then((src) => { if (src && src.kind === 'rerun') viewConnection(src.url); }); }
  else if (act === 'view-connection') viewConnection(target.dataset.url);
  else if (act === 'foxglove-connection') { const link = `foxglove://open?ds=foxglove-websocket&ds.url=${encodeURIComponent(target.dataset.url)}`; navigator.clipboard.writeText(link).catch(() => {}); toast(`Copied ${link}: paste it in a browser, or Foxglove ▸ Open connection`, 7000); }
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
  if (!fields.length) {
    for (const l of state.layouts.filter((x) => x.ready)) {
      if (matches([l.label, l.key, 'layout', l.group])) items.push({ group: 'Layouts', title: l.label, detail: `${l.group} layout`, run: () => chooseLayout(l.key) });
    }
    if (matches(['open file folder mcap source'])) items.push({ group: 'Actions', title: 'Open local file(s)…', detail: 'a run folder, a root, .mcap', run: () => openSources() });
    if (matches(['open connection live rerun foxglove'])) items.push({ group: 'Actions', title: 'Open connection…', detail: 'Rerun gRPC or Foxglove WebSocket', run: () => openSources() });
    if (state.selection.length === 1 && matches(['open in foxglove'])) items.push({ group: 'Actions', title: 'Open in Foxglove', detail: 'this run, this layout', run: () => openInFoxglove(state.selection) });
  }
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
  if (event.key === 'Escape' && !$('#sources').hidden) { $('#sources').hidden = true; return; }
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
  state.layouts = [];
  const hashLayout = readHash().layout;
  state.defaultLayout = (await (await fetch('/api/layouts')).json()).default;
  state.layout = hashLayout || state.defaultLayout;
  state.defaultRunView = info.default_run_view;
  state.roots = info.roots;
  fillRail();
  await loadRows();
  refreshLayouts();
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
  wirePicks();
  const { page, runs, params } = readHash();
  for (const k of ['backend', 'robot', 'since', 'until']) state.picks[k] = params.get(k) || '';
  const t = /^([\d.]+)-([\d.]+)$/.exec(params.get('t') || '');
  if (t && runs.length === 1) state.pickWindow = { run: runs[0], start: Number(t[1]), end: Number(t[2]), label: 'from the link' };
  list.addEventListener('data-views-render', () => {
    if (runs.length) setSelection(runs, { push: true });
    go(page);
  }, { once: true });
  window.addEventListener('hashchange', () => {
    const h = readHash();
    // WHY the layout too: a link that only changes layout= (an agent, a bookmark) must redraw, not keep the old page
    const layout = h.layout || state.defaultLayout;
    const layoutChanged = layout !== state.layout;
    state.layout = layout;
    if (h.page !== state.page) go(h.page, { runs: h.runs.length ? h.runs : undefined });
    else if (layoutChanged && state.page === 'robot_viewer') { renderLayoutChip(); loadViewer(); }
  });
}

start();

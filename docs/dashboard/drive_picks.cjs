#!/usr/bin/env node
// Drive the REAL Robot Dashboard's Picks view (`robot-dashboard serve`, started by the caller) in headless Chrome:
// the default window (the 24 h up to the last real pick), a busy day, the Tier tab, both splitters (drag, reload, kept),
// a click on a pick (the viewer with the pick's window), light theme. Measures the layout with getBoundingClientRect.
//
//   node drive_picks.cjs <url> <out_dir> [since] [until]
// Prints one JSON line: {shots, checks, errors}.

const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');

const [url, outDir, since = '2026-11-17T12:00', until = '2026-11-19T12:00'] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const W = 1440, H = 960;
const epoch = (text) => String(new Date(text).getTime() / 1000);

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const errors = [];
  const shots = [];
  const checks = {};
  const open = async (scheme) => {
    const context = await browser.newContext({ viewport: { width: W, height: H }, colorScheme: scheme });
    const page = await context.newPage();
    page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
    return page;
  };
  const shot = async (page, name) => { const file = path.join(outDir, `${name}.png`); await page.screenshot({ path: file }); shots.push(file); };
  const rect = (page, sel) => page.evaluate((s) => { const el = document.querySelector(s); if (!el) return null; const r = el.getBoundingClientRect(); return { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) }; }, sel);
  const ready = async (page) => {
    await page.waitForSelector('#picks-cards .card', { timeout: 60000 });
    await page.waitForFunction(() => /built in/.test(document.querySelector('#picks-status')?.textContent || ''), null, { timeout: 60000 });
    await page.waitForFunction(() => document.querySelectorAll('#picks-table tbody tr').length > 0, null, { timeout: 60000 }).catch(() => {});
    await page.waitForFunction(() => !!document.querySelector('#picks-chart canvas, #picks-chart svg'), null, { timeout: 60000 }).catch(() => {});
    await page.waitForTimeout(1500);
  };

  const page = await open('dark');
  // 1 · the default: the 24 h up to the last real pick
  await page.goto(`${url}#picks`, { waitUntil: 'networkidle' });
  await ready(page);
  await shot(page, '01-picks-default-dark');
  checks.default_window = await page.textContent('#picks-window');
  checks.default_status = await page.textContent('#picks-status');
  checks.default_cards = await page.$$eval('#picks-cards .card', (els) => els.map((e) => e.innerText.replace(/\s+/g, ' ').trim()));

  // 2 · a busy day of the real arm
  await page.goto(`${url}#picks?backend=real&robot=Robot3.FiveBar_CrabClaw&since=${epoch(since)}&until=${epoch(until)}`, { waitUntil: 'networkidle' });
  await page.reload({ waitUntil: 'networkidle' });
  await ready(page);
  await shot(page, '02-picks-busy-dark');
  checks.busy_cards = await page.$$eval('#picks-cards .card', (els) => els.slice(0, 2).map((e) => e.innerText.replace(/\s+/g, ' ').trim()));
  checks.busy_table_rows = await page.$$eval('#picks-table tbody tr', (els) => els.length);
  checks.busy_fail_rows = await page.$$eval('.fails tbody tr', (els) => els.map((e) => e.innerText.replace(/\s+/g, ' ').trim()));
  checks.layout = {
    head: await rect(page, '.picks-head'), cards: await rect(page, '#picks-cards'), chart: await rect(page, '#picks-chart-panel'),
    hsplit: await rect(page, '#picks-hsplit'), table: await rect(page, '.picks-table'), failures: await rect(page, '#picks-failures'),
    vsplit: await rect(page, '#picks-failures + .dv-splitter'), main: await rect(page, '#main'), runlist: await rect(page, '#runlist'),
  };
  checks.no_hscroll = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
  checks.chart_drawn = await page.evaluate(() => !!document.querySelector('#picks-chart canvas, #picks-chart svg'));

  // 3 · the Tier tab
  const tier = await page.$('#picks-chart [role="tab"]:has-text("By tier"), #picks-chart button:has-text("By tier")');
  if (tier) { await tier.click(); await page.waitForTimeout(1500); await shot(page, '03-picks-by-tier-dark'); }
  checks.tier_tab = !!tier;

  // 4 · both splitters: drag, reload, kept
  const vs = checks.layout.vsplit;
  if (vs) {
    await page.mouse.move(vs.x + vs.w / 2, vs.y + 40); await page.mouse.down(); await page.mouse.move(vs.x + vs.w / 2 - 140, vs.y + 40, { steps: 8 }); await page.mouse.up();
  }
  const hs = checks.layout.hsplit;
  await page.mouse.move(hs.x + hs.w / 2, hs.y + hs.h / 2); await page.mouse.down(); await page.mouse.move(hs.x + hs.w / 2, hs.y + hs.h / 2 + 90, { steps: 8 }); await page.mouse.up();
  await page.waitForTimeout(300);
  const dragged = { failures_w: (await rect(page, '#picks-failures')).w, chart_h: (await rect(page, '#picks-chart-panel')).h };
  await page.reload({ waitUntil: 'networkidle' });
  await ready(page);
  const kept = { failures_w: (await rect(page, '#picks-failures')).w, chart_h: (await rect(page, '#picks-chart-panel')).h };
  checks.splitters = { before: { failures_w: checks.layout.failures.w, chart_h: checks.layout.chart.h }, dragged, after_reload: kept };
  await shot(page, '04-picks-resized-dark');

  // 5 · a click on a failed pick: its run in the viewer, the pick's window said
  const failRow = await page.$('#picks-table tbody tr:has-text("fail")');
  await (failRow || await page.$('#picks-table tbody tr')).click();
  await page.waitForFunction(() => location.hash.startsWith('#robot_viewer'), null, { timeout: 15000 }).catch(() => {});
  await page.waitForFunction(() => /built in/.test(document.querySelector('#viewer-status')?.textContent || ''), null, { timeout: 120000 }).catch(() => {});
  await page.waitForTimeout(9000);
  checks.viewer_hash = await page.evaluate(() => location.hash);
  checks.viewer_note = await page.textContent('#viewer-notes');
  await shot(page, '05-pick-in-viewer-dark');
  await page.context().close();

  // 6 · light theme, the busy day
  const light = await open('light');
  await light.goto(`${url}#picks?backend=real&robot=Robot3.FiveBar_CrabClaw&since=${epoch(since)}&until=${epoch(until)}`, { waitUntil: 'networkidle' });
  await ready(light);
  await shot(light, '06-picks-busy-light');
  await light.setViewportSize({ width: 390, height: 900 });
  await light.waitForTimeout(800);
  checks.phone_no_hscroll = await light.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
  await shot(light, '07-picks-phone-light');
  await browser.close();
  console.log(JSON.stringify({ shots, checks, errors }));
})().catch((e) => { console.error(e); process.exit(1); });

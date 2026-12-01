#!/usr/bin/env node
// Drive the REAL Robot Dashboard (`robot-dashboard serve`, started by the caller) in headless Chrome: Home, Runs, the
// robot viewer with one and two runs, Ctrl+K, the run list's splitter (drag, reload, width kept), Open in Rerun (dry).
// Takes stills, measures the layout with getBoundingClientRect, and records the session as a video.
//
//   node drive.cjs <url> <out_dir> [video_dir]
// Prints one JSON line: {shots, checks, errors, video}.

const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');

const [url, outDir, videoDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const W = 1440, H = 900;

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const options = { viewport: { width: W, height: H }, colorScheme: 'dark' };
  if (videoDir) options.recordVideo = { dir: videoDir, size: { width: W, height: H } };
  const context = await browser.newContext(options);
  await context.route('**/api.github.com/**', (route) => route.abort());
  const page = await context.newPage();
  const errors = [];
  const shots = [];
  const checks = {};
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
  const shot = async (name) => { const file = path.join(outDir, `${name}.png`); await page.screenshot({ path: file }); shots.push(file); };
  const rect = (sel) => page.evaluate((s) => { const el = document.querySelector(s); if (!el) return null; const r = el.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; }, sel);
  const waitViewer = async () => {
    await page.waitForFunction(() => /built in/.test(document.querySelector('#viewer-status')?.textContent || ''), null, { timeout: 60000 });
    await page.waitForTimeout(9000); // the wasm viewer boots and loads the .rrd
  };

  // 1 · Home
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForSelector('#page-home .card');
  await page.waitForTimeout(800);
  await shot('01-home');
  checks.home_cards = await page.$$eval('#page-home .card', (els) => els.length);
  checks.rail = await rect('data-rail');
  checks.no_hscroll_home = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);

  // 2 · Runs (D2): the list full width
  await page.click('data-rail a[data-id="runs"], data-rail [data-id="runs"]');
  await page.waitForTimeout(900);
  await shot('02-runs');
  checks.runs_list = await rect('#runlist');
  checks.runs_rows = await page.$$eval('#runs tbody tr', (els) => els.length);

  // 3 · a fault filter from Home's card is the query bar
  await page.click('data-rail [data-id="home"]');
  await page.waitForTimeout(400);
  await page.click('#page-home .card:nth-child(2)');
  await page.waitForTimeout(900);
  await shot('03-runs-faults');
  checks.fault_rows = await page.$$eval('#runs tbody tr', (els) => els.length);

  // 4 · Ctrl+K: type, Enter opens the run in the robot viewer
  await page.keyboard.press('Control+k');
  await page.waitForTimeout(300);
  await page.keyboard.type('workspace dev 029 mujoco', { delay: 40 });
  await page.waitForTimeout(400);
  await shot('04-palette');
  checks.palette_items = await page.$$eval('#palette-list li.item', (els) => els.map((e) => e.textContent));
  await page.keyboard.press('Enter');
  await waitViewer();
  await shot('05-viewer-one-run');
  checks.hash_one = await page.evaluate(() => location.hash);

  // 5 · ctrl-click a second run in the side list: both overlaid
  const real = await page.$$('#runs tbody tr');
  let added = false;
  for (const tr of real) {
    const text = await tr.textContent();
    if (/workspace dev 029/.test(text) && /real/.test(text) && !/fast/.test(text)) {
      await tr.click({ modifiers: ['Control'], position: { x: 60, y: 10 } });
      added = true;
      break;
    }
  }
  checks.added_second = added;
  await page.waitForTimeout(500);
  await waitViewer();
  await shot('06-viewer-two-runs');
  checks.hash_two = await page.evaluate(() => location.hash);
  checks.chips = await page.$$eval('#viewer-chips .chip', (els) => els.map((e) => e.textContent));
  checks.viewer_frame = await rect('#viewer');
  checks.runlist_before = await rect('#runlist');

  // 6 · drag the run list's splitter 200 px right, reload: the width is kept
  const splitter = await page.$('#runlist ~ .dv-splitter');
  const s = await splitter.boundingBox();
  await page.mouse.move(s.x + s.width / 2, s.y + 200);
  await page.mouse.down();
  await page.mouse.move(s.x + s.width / 2 + 200, s.y + 200, { steps: 12 });
  await page.mouse.up();
  await page.waitForTimeout(400);
  checks.runlist_dragged = await rect('#runlist');
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForTimeout(1500);
  checks.runlist_after_reload = await rect('#runlist');
  checks.hash_after_reload = await page.evaluate(() => location.hash);
  await waitViewer();
  await shot('07-viewer-after-reload');

  // 7 · Open in Rerun, dry (no window in a headless check): the server builds and answers the argv it would run
  checks.open_in_rerun_dry = await page.evaluate(async () => {
    const ids = location.hash.split('runs=')[1];
    return (await fetch(`/api/open-in-rerun?runs=${ids}&dry=1`, { method: 'POST' })).json();
  });
  // 8 · the peek's buttons on the full Runs page
  await page.click('data-rail [data-id="runs"]');
  await page.waitForTimeout(600);
  await page.click('#runs tbody tr:first-child td:nth-child(2)');
  await page.waitForTimeout(800);
  await shot('08-runs-peek');
  checks.peek_buttons = await page.$$eval('.peek-actions button', (els) => els.map((e) => e.textContent.trim()));
  checks.bulk_actions = await page.$$eval('.dv-bulk button', (els) => els.map((e) => e.textContent.trim()).filter(Boolean));

  // 9 · phone width: no sideways scroll
  await page.keyboard.press('Escape');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('data-rail [data-id="home"]').catch(() => {});
  await page.waitForTimeout(600);
  checks.no_hscroll_390 = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1);
  checks.wider_than_390 = await page.evaluate(() => [...document.querySelectorAll('body *')].filter((e) => {
    const r = e.getBoundingClientRect(); return r.width && r.right > innerWidth + 1 && getComputedStyle(e).position !== 'fixed'; }).slice(0, 6)
    .map((e) => `${e.tagName.toLowerCase()}#${e.id}.${String(e.className).slice(0, 30)} ${Math.round(e.getBoundingClientRect().right)}`));
  await shot('09-home-390');

  const video = page.video ? await page.video()?.path() : null;
  await context.close();
  await browser.close();
  console.log(JSON.stringify({ shots, checks, errors, video }));
})().catch((e) => { console.error(e); process.exit(1); });

#!/usr/bin/env node
// Drive the layout switcher, Open in Foxglove (dry) and the Sources dialog in the REAL running dashboard.
//   node drive_layouts.cjs <url> <out_dir> <run_id> <mcap_path> [video_dir]
// Prints {shots, checks, errors}.
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [url, outDir, runId, mcap, videoDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const options = { viewport: { width: 1440, height: 900 }, colorScheme: 'dark' };
  if (videoDir) options.recordVideo = { dir: videoDir, size: { width: 1440, height: 900 } };
  const context = await browser.newContext(options);
  await context.route('**/api.github.com/**', (r) => r.abort());
  const page = await context.newPage();
  const errors = [], shots = [], checks = {};
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  const shot = async (n) => { const f = path.join(outDir, `${n}.png`); await page.screenshot({ path: f }); shots.push(f); };
  const built = async () => { await page.waitForFunction(() => /built in|Could not/.test((document.querySelector('#viewer-status')?.textContent || '') + (document.querySelector('#viewer-notes')?.textContent || '')), null, { timeout: 90000 }); await page.waitForTimeout(8000); };
  const pick = async (label) => {
    await page.click('#layout-chip'); await page.waitForTimeout(400);
    await page.fill('#layouts-input', label); await page.waitForTimeout(300);
    await page.keyboard.press('Enter'); await page.waitForTimeout(300); await built();
  };
  await page.goto(`${url}#robot_viewer?runs=${runId}`, { waitUntil: 'networkidle' });
  await built();
  await shot('20-composed');
  checks.layout_default = await page.textContent('#layout-label');
  await page.click('#layout-chip'); await page.waitForTimeout(600);
  await shot('21-layout-switcher');
  checks.switcher = await page.$$eval('#layouts-list li', (els) => els.map((e) => e.classList.contains('head') ? `## ${e.textContent.trim()}` : `${e.classList.contains('off') ? '[off] ' : ''}${e.querySelector('.t span')?.textContent}`));
  await page.keyboard.press('Escape');
  await pick('joint tracking'); await shot('22-joint-tracking');
  checks.hash_joint = await page.evaluate(() => location.hash);
  await pick('events'); await shot('23-events-timeline');
  await pick('trajectory comparison'); await shot('24-trajectory-comparison');
  await pick('robot state'); await shot('25-robot-state');
  checks.label_after = await page.textContent('#layout-label');
  checks.notes = await page.textContent('#viewer-notes');
  // Foxglove: dry (Zach's own Foxglove is running; a real press hands the files to his window)
  await pick('joint tracking');
  checks.foxglove_enabled = await page.$eval('#btn-foxglove', (b) => !b.disabled);
  checks.foxglove_dry = await page.evaluate(async (id) => (await fetch(`/api/open-in-foxglove?runs=${id}&layout=joint_tracking&dry=1`, { method: 'POST' })).json(), runId);
  // Sources: open a bare .mcap, then a connection (listed; not viewed: no live service is required for the check)
  await page.click('[data-act="sources"]'); await page.waitForTimeout(400);
  await page.fill('#open-paths', mcap);
  await page.click('[data-act="open-paths"]'); await page.waitForTimeout(1500);
  await page.fill('#open-url', 'ws://127.0.0.1:8765');
  await page.click('[data-act="open-url"]'); await page.waitForTimeout(1500);
  await shot('26-sources');
  checks.sources = await page.$$eval('#sources-list li', (els) => els.map((e) => e.textContent.trim().slice(0, 90)));
  await page.keyboard.press('Escape');
  checks.file_rows = await page.evaluate(async () => (await (await fetch('/api/runs.json')).json()).rows.filter((r) => r.kind === 'file').map((r) => r.name));
  // Ctrl+K reaches layouts
  await page.mouse.click(300, 880);
  await page.keyboard.press('Control+k'); await page.waitForTimeout(300);
  await page.keyboard.type('layout events', { delay: 30 }); await page.waitForTimeout(400);
  checks.palette_layouts = await page.$$eval('#palette-list li.item .t', (els) => els.map((e) => e.textContent));
  await shot('27-palette-layouts');
  await page.keyboard.press('Escape');
  const video = page.video ? await page.video()?.path() : null;
  await context.close(); await browser.close();
  console.log(JSON.stringify({ shots, checks, errors: errors.slice(0, 5), video }));
})().catch((e) => { console.error(e); process.exit(1); });

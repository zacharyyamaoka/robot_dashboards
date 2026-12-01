#!/usr/bin/env node
// Drive the REAL Rerun 0.44 web viewer on the catalog `robot-dashboard catalog` serves: the runs table of a robot's
// dataset, then one run opened by its segment URL (our composed_robot layout by default), then the layout dropdown.
//   node drive_catalog.cjs <web_viewer_base> <dataset_url> <segment_url> <out_dir> [video_dir]
// egui needs the pointer to hover before a click (trial, 2026-11-30); the viewer needs ~12-15 s to load a catalog.
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [base, datasetUrl, segmentUrl, outDir, videoDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const options = { viewport: { width: 1600, height: 950 }, colorScheme: 'dark' };
  if (videoDir) options.recordVideo = { dir: videoDir, size: { width: 1600, height: 950 } };
  const context = await browser.newContext(options);
  await context.route('**/api.github.com/**', (r) => r.abort());
  const page = await context.newPage();
  const errors = [], shots = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const shot = async (n) => { const f = path.join(outDir, `${n}.png`); await page.screenshot({ path: f }); shots.push(f); };
  const open = async (url, wait) => { await page.goto(`${base}?url=${encodeURIComponent(url)}`); await page.waitForTimeout(wait); };
  await open(datasetUrl, 16000);
  await shot('30-catalog-table');
  await open(segmentUrl, 16000);
  await shot('31-run-composed');
  // the layout dropdown (top bar, right): hover, then click (egui), then pick each registered layout by its label
  const clickAt = async (x, y) => { await page.mouse.move(x - 4, y); await page.waitForTimeout(250); await page.mouse.move(x, y); await page.waitForTimeout(300); await page.mouse.down(); await page.waitForTimeout(120); await page.mouse.up(); await page.waitForTimeout(1200); };
  const [dx, dy] = (process.env.DROPDOWN || '1350,18').split(',').map(Number);
  await clickAt(dx, dy);
  await shot('32-layout-dropdown');
  for (const [i, name] of (process.env.PICKS || '').split(';').filter(Boolean).entries()) {
    const [x, y] = name.split('@')[1].split(',').map(Number);
    await clickAt(x, y); await page.waitForTimeout(2500);
    await shot(`33-layout-${i}-${name.split('@')[0]}`);
    await clickAt(dx, dy);
  }
  const video = page.video ? await page.video()?.path() : null;
  await context.close(); await browser.close();
  console.log(JSON.stringify({ shots, errors: errors.slice(0, 5), video }));
})().catch((e) => { console.error(e); process.exit(1); });

#!/usr/bin/env node
// The Rerun 0.44 layout drop-down, driven for real: one run (the faulted UR5e run, opened at its fault), the drop-down
// listing every registered layout, then each layout picked from it in turn; then the multi-run datasets.
// egui opens a popup only after the pointer has moved onto the button in steps and rested (measured 2026-11-30).
//   node hero_dropdown.cjs <web_base> <segment_url> <multi_url_1> <multi_url_2> <out_dir> <video_dir>
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [base, segmentUrl, multi1, multi2, outDir, videoDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
// ITEMS="name@y;name@y" overrides the per-run list (the y of each item in the open drop-down)
const ITEMS = process.env.ITEMS ? process.env.ITEMS.split(';').map((s) => [s.split('@')[0], Number(s.split('@')[1])])
  : [['joint-tracking', 146], ['events', 178], ['trajectory-comparison', 210], ['robot-state', 242], ['composed-robot', 114]];
const PREFIX = process.env.PREFIX || '5';
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const context = await browser.newContext({ viewport: { width: 1600, height: 950 }, colorScheme: 'dark', recordVideo: { dir: videoDir, size: { width: 1600, height: 950 } } });
  await context.route('**/api.github.com/**', (r) => r.abort());
  const page = await context.newPage();
  const shots = [];
  const shot = async (n) => { const f = path.join(outDir, `${n}.png`); await page.screenshot({ path: f }); shots.push(f); };
  const press = async (x, y) => { await page.mouse.move(x, y, { steps: 6 }); await page.waitForTimeout(600); await page.mouse.click(x, y); };
  const open = async (url, wait) => { await page.goto(`${base}?url=${encodeURIComponent(url)}`); await page.waitForTimeout(wait); };
  await open(segmentUrl, 30000);
  await press(1330, 18); await page.waitForTimeout(1500);
  await shot(`${PREFIX}0-dropdown-every-layout`);
  await page.keyboard.press('Escape'); await page.waitForTimeout(600);
  for (const [name, y] of ITEMS) {
    await press(1330, 18); await page.waitForTimeout(1200);
    await press(1270, y); await page.waitForTimeout(name === 'trajectory-comparison' || name === 'robot-state' ? 9000 : 6000);
    await page.mouse.move(800, 600, { steps: 4 }); await page.waitForTimeout(500);
    await shot(`${PREFIX}1-layout-${name}`);
  }
  if (multi1) { await open(multi1, 30000); await shot(`${PREFIX}2-multi-run-pendulum-e001`); }
  if (multi2) { await open(multi2, 30000); await shot(`${PREFIX}3-multi-run-ur5e`); }
  const video = await page.video().path();
  await context.close(); await browser.close();
  console.log(JSON.stringify({ shots, video }));
})().catch((e) => { console.error(e); process.exit(1); });

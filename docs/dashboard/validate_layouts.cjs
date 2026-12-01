#!/usr/bin/env node
// Pick every layout from the REAL Rerun 0.44 drop-down on one segment and record what the viewer says about it:
// a layout that fails 0.44's blueprint validation silently falls back to "Heuristic" (found 2026-11-30), so a still
// alone is not proof. Prints {checks: [{item, label, warnings}], shots}.
//   ITEMS="name@y;..." node validate_layouts.cjs <web_base> <segment_url> <out_dir>
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [base, segmentUrl, outDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const ITEMS = (process.env.ITEMS || '').split(';').filter(Boolean).map((s) => [s.split('@')[0], Number(s.split('@')[1])]);
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const context = await browser.newContext({ viewport: { width: 1600, height: 950 }, colorScheme: 'dark' });
  await context.route('**/api.github.com/**', (r) => r.abort());
  const page = await context.newPage();
  let warnings = [];
  page.on('console', (m) => { const t = m.text(); if (/failed validation|unexpected encodings/i.test(t)) warnings.push(t.slice(0, 400)); });
  const press = async (x, y) => { await page.mouse.move(x, y, { steps: 6 }); await page.waitForTimeout(800); await page.mouse.click(x, y); };
  await page.goto(`${base}?url=${encodeURIComponent(segmentUrl)}`);
  await page.waitForTimeout(40000);
  const checks = [], shots = [];
  for (const [name, y] of ITEMS) {
    warnings = [];
    await press(1330, 18); await page.waitForTimeout(1500);
    await press(1270, y); await page.waitForTimeout(9000);
    await page.mouse.move(800, 700, { steps: 3 }); await page.waitForTimeout(500);
    const file = path.join(outDir, `v-${name}.png`);
    await page.screenshot({ path: file }); shots.push(file);
    checks.push({ item: name, warnings: [...warnings] });
  }
  await context.close(); await browser.close();
  console.log(JSON.stringify({ checks, shots }));
})().catch((e) => { console.error(e); process.exit(1); });

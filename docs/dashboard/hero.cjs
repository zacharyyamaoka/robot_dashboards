#!/usr/bin/env node
// Record the Robot Dashboard's primary flow from the real running app (headless Chrome): Home -> a latest run opens in
// the composed robot viewer -> Ctrl-click a second run in the list (overlaid) -> Ctrl+K "pendulum real" -> Runs.
//
//   node hero.cjs <url> <video_dir> <stills_dir>
// Prints {video, marks: [[label, seconds]], stills}.

const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');

const [url, videoDir, stillsDir] = process.argv.slice(2);
fs.mkdirSync(stillsDir, { recursive: true });
const W = 1440, H = 900;

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const context = await browser.newContext({ viewport: { width: W, height: H }, colorScheme: 'dark', recordVideo: { dir: videoDir, size: { width: W, height: H } } });
  await context.route('**/api.github.com/**', (route) => route.abort());
  const page = await context.newPage();
  const t0 = Date.now();
  const marks = [];
  const stills = [];
  const mark = (label) => marks.push([label, (Date.now() - t0) / 1000]);
  const still = async (name) => { const f = path.join(stillsDir, `${name}.png`); await page.screenshot({ path: f }); stills.push(f); };
  const built = async () => {
    await page.waitForFunction(() => /built in/.test(document.querySelector('#viewer-status')?.textContent || ''), null, { timeout: 60000 });
    await page.waitForTimeout(8000);
  };

  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForSelector('#page-home .card');
  mark('home'); await page.waitForTimeout(2200); await still('hero-1-home');
  // a latest run: workspace dev 029 (real)
  const buttons = await page.$$('.recent button');
  for (const b of buttons) { const t = await b.textContent(); if (/workspace dev 029/.test(t) && /· real/.test(t) && !/fast/.test(t)) { await b.hover(); await page.waitForTimeout(500); await b.click(); break; } }
  mark('robot viewer, one run'); await built(); await still('hero-2-one-run');
  // ctrl-click the mujoco run in the side list
  for (const tr of await page.$$('#runs tbody tr')) { const t = await tr.textContent(); if (/workspace dev 029/.test(t) && /mujoco/.test(t)) { await tr.hover(); await page.waitForTimeout(400); await tr.click({ modifiers: ['Control'], position: { x: 60, y: 10 } }); break; } }
  mark('real + mujoco overlaid'); await built(); await still('hero-3-two-runs');
  // Ctrl+K: the pendulum's real E001 run
  await page.mouse.click(300, 870);
  await page.keyboard.press('Control+k'); await page.waitForTimeout(500);
  await page.keyboard.type('pendulum backend:real', { delay: 70 }); await page.waitForTimeout(900);
  mark('Ctrl+K'); await still('hero-4-palette');
  await page.keyboard.press('Enter');
  mark('pendulum E001 real'); await built(); await still('hero-5-pendulum');
  await page.click('data-rail [data-id="runs"]'); await page.waitForTimeout(600);
  mark('Runs'); await page.waitForTimeout(2500); await still('hero-6-runs');
  const video = await page.video().path();
  await context.close();
  await browser.close();
  console.log(JSON.stringify({ video, marks, stills }));
})().catch((e) => { console.error(e); process.exit(1); });

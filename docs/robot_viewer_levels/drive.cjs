#!/usr/bin/env node
// Drive the REAL Rerun 0.40 web viewer that `robot_viewer.serve` started (headless Chrome), click through it, take
// stills and (optionally) record the whole session as a video. Grown from docs/proposals/robot-viewer-2026-11-29/drive.cjs;
// what differs: it starts no servers of its own (the launcher's `serve(..., browser=False, block=False)` did, so the
// clicks exercise the shipped launcher, not a copy), and it records video.
//
//   node drive.cjs <job.json>
//   job: {"url": "<viewer url>", "out_dir": "/abs", "video_dir": "/abs" | null, "width": 1440, "height": 900,
//         "wait_ms": 9000, "steps": [{"shot": "name"}, {"click": [x, y]}, {"wait": 800}, {"key": "Escape"},
//                                    {"move": [x, y]}, {"wheel": [x, y, dy]}, {"handle": "<js>"}, {"mark": "label"}]}
// Prints one JSON line: {shots, marks: [[label, seconds since the page opened]], video, errors, panicked}.

const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');

const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const width = job.width || 1440;
const height = job.height || 900;

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const options = { viewport: { width, height }, colorScheme: 'dark' };
  if (job.video_dir) options.recordVideo = { dir: job.video_dir, size: { width, height } };
  const context = await browser.newContext(options);
  // WHY: the viewer asks GitHub for a newer release on load and toasts over the first seconds
  await context.route('**/api.github.com/**', (route) => route.abort());
  const page = await context.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error' || /^\s*ERROR|panic/.test(m.text())) errors.push(m.text().slice(0, 300)); });
  page.on('pageerror', (e) => errors.push('pageerror ' + String(e).slice(0, 300)));
  const start = Date.now();
  const shots = [];
  const marks = [];
  const handles = [];
  let panicked = null;
  try {
    await page.goto(job.url, { timeout: 120000 });
    await page.waitForTimeout(job.wait_ms || 9000);
    await page.mouse.move(width / 2, 3);
    for (const step of job.steps) {
      if (step.shot) {
        const out = path.join(job.out_dir, `${step.shot}.png`);
        fs.mkdirSync(path.dirname(out), { recursive: true });
        await page.screenshot({ path: out });
        shots.push(out);
      } else if (step.mark) {
        marks.push([step.mark, (Date.now() - start) / 1000]);
      } else if (step.click) {
        await page.mouse.move(step.click[0], step.click[1], { steps: 8 });
        await page.waitForTimeout(250);
        await page.mouse.click(step.click[0], step.click[1]);
        await page.waitForTimeout(step.after_ms || 1500);
      } else if (step.move) {
        await page.mouse.move(step.move[0], step.move[1], { steps: 8 });
        await page.waitForTimeout(step.after_ms || 400);
      } else if (step.wheel) {
        await page.mouse.move(step.wheel[0], step.wheel[1]);
        await page.mouse.wheel(0, step.wheel[2]);
        await page.waitForTimeout(step.after_ms || 600);
      } else if (step.key) {
        await page.keyboard.press(step.key);
        await page.waitForTimeout(step.after_ms || 600);
      } else if (step.wait) {
        await page.waitForTimeout(step.wait);
      } else if (step.handle) {
        handles.push(await page.evaluate((code) => { try { return String(eval(code)); } catch (e) { return 'ERR ' + e; } }, step.handle));
      }
    }
    panicked = await page.evaluate(() => (window._handle ? window._handle.has_panicked() : null));
  } catch (e) {
    errors.push('drive ' + String(e).slice(0, 300));
  }
  const video = page.video();
  await page.close();
  await context.close();
  await browser.close();
  console.log(JSON.stringify({ shots, marks, handles, video: video ? await video.path() : null, errors, panicked }));
})().catch((e) => { console.error(e); process.exit(1); });

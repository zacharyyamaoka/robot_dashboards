#!/usr/bin/env node
// Drive the REAL Rerun 0.40 web viewer headlessly through a list of steps and screenshot along the way.
//
//   node drive.cjs <jobs.json>
//   jobs: [{"name": "v1-toc", "rrds": ["/abs/a.rrd", ...], "out_dir": "/abs/shots", "time": "end" | seconds | null,
//           "steps": [{"shot": "v1-toc-0"}, {"click": [x, y]}, {"dblclick": [x, y]}, {"wait": 800},
//                     {"key": "Escape"}, {"move": [x, y]}, {"wheel": [x, y, dy]}, {"handle": "<js on window._handle>"}]}]
//
// Grown from robot_msg_viz tools/shoot.cjs (its own `rerun --serve-web`, a CORS file server, one headless Chrome; all
// stopped at the end, nothing fronted). What it adds: several .rrd files per page (the viewer takes `url=` more than
// once: one recording each, listed in its Recordings panel) and clicks between stills, because this round's question is
// navigation, and a still of a page nobody can reach proves nothing. Coordinates are in the viewport (1440x900 default),
// read off the previous still. Prints one JSON line per job: {name, shots, panicked, errors, handle}.

const { spawn } = require('child_process');
const fs = require('fs');
const http = require('http');
const net = require('net');
const path = require('path');

const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const RERUN = process.env.RERUN_BIN || '/home/bam/robot_dashboards/.venv/bin/rerun';
const width = Number(process.env.SHOOT_WIDTH || 1440);
const height = Number(process.env.SHOOT_HEIGHT || 900);
const waitMs = Number(process.env.SHOOT_WAIT_MS || 7000);
const jobs = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

const freePorts = async (n) => {
  const held = [];
  for (let i = 0; i < n; i += 1) held.push(await new Promise((resolve) => { const s = net.createServer(); s.listen(0, '127.0.0.1', () => resolve(s)); }));
  const ports = held.map((s) => s.address().port);
  await Promise.all(held.map((s) => new Promise((resolve) => s.close(resolve))));
  return ports;
};

(async () => {
  const [web, grpc, freeFiles] = await freePorts(3);
  // FILES_PORT pins the file server, so a page can link to the other recordings it serves (rerun's "open this URL")
  const files = Number(process.env.FILES_PORT || freeFiles);
  const served = new Map();
  jobs.forEach((job, i) => job.rrds.forEach((rrd, j) => served.set(`/${i}/${j}/${path.basename(rrd)}`, rrd)));
  // job.serve_dir + job.serve_prefix: every file of a folder at <prefix><name>, the URLs its pages link to (v4)
  jobs.forEach((job) => { if (job.serve_dir) fs.readdirSync(job.serve_dir).forEach((f) => served.set(`${job.serve_prefix}${f}`, path.join(job.serve_dir, f))); });
  const server = http.createServer((req, res) => {
    const file = served.get(decodeURIComponent(req.url.split('?')[0]));
    if (!file || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Access-Control-Allow-Origin': '*', 'Content-Type': 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  }).listen(files, '127.0.0.1');
  const viewer = spawn(RERUN, ['--serve-web', '--web-viewer-port', String(web), '--port', String(grpc)], { stdio: 'ignore', detached: true });
  let browser;
  try {
    for (let i = 0; i < 80; i += 1) {
      const up = await new Promise((resolve) => http.get(`http://127.0.0.1:${web}/`, (r) => { r.resume(); resolve(r.statusCode === 200); }).on('error', () => resolve(false)));
      if (up) break;
      await new Promise((r) => setTimeout(r, 500));
    }
    browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
      args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
    for (let k = 0; k < jobs.length; k += 1) {
      const job = jobs[k];
      const page = await browser.newPage({ viewport: { width, height }, colorScheme: 'dark' });
      const errors = [];
      const ours = (url) => !String(url || '').includes('api.github.com');
      page.on('console', (m) => { if (!ours((m.location() || {}).url)) return; if (m.type() === 'error' || /^\s*ERROR|panic/.test(m.text())) errors.push(m.text().slice(0, 300)); });
      page.on('pageerror', (e) => errors.push('pageerror ' + String(e).slice(0, 300)));
      const urls = job.rrds.map((rrd, j) => `url=${encodeURIComponent(job.serve_dir
        ? `http://127.0.0.1:${files}${job.serve_prefix}${path.basename(rrd)}`
        : `http://127.0.0.1:${files}/${k}/${j}/${encodeURIComponent(path.basename(rrd))}`)}`);
      const shots = [];
      const handleOut = [];
      let panicked = null;
      try {
        await page.goto(`http://127.0.0.1:${web}/?renderer=webgl&hide_welcome_screen=true&${urls.join('&')}`, { timeout: 120000 });
        await page.waitForTimeout(job.wait_ms || waitMs);
        if (job.time !== null && job.time !== undefined) {
          await page.evaluate(([timeline, at]) => {
            const handle = window._handle;
            const recording = handle.get_active_recording_id();
            try {
              const range = handle.get_timeline_time_range(recording, timeline);
              if (range && range.max !== undefined && range.max !== null) handle.set_time_for_timeline(recording, timeline, at === 'end' ? range.max : Math.round(Number(at) * 1e9));
            } catch (e) { /* static only */ }
          }, [job.timeline || 't', String(job.time)]);
          await page.waitForTimeout(1500);
        }
        await page.mouse.move(width / 2, 3);
        for (const step of job.steps) {
          if (step.shot) {
            const out = path.join(job.out_dir, `${step.shot}.png`);
            fs.mkdirSync(path.dirname(out), { recursive: true });
            await page.screenshot({ path: out });
            shots.push(out);
          } else if (step.click) {
            await page.mouse.click(step.click[0], step.click[1]);
            await page.waitForTimeout(step.after_ms || 1200);
          } else if (step.dblclick) {
            await page.mouse.dblclick(step.dblclick[0], step.dblclick[1]);
            await page.waitForTimeout(step.after_ms || 1200);
          } else if (step.move) {
            await page.mouse.move(step.move[0], step.move[1]);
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
            handleOut.push(await page.evaluate((code) => { try { return String(eval(code)); } catch (e) { return 'ERR ' + e; } }, step.handle));
          }
        }
        panicked = await page.evaluate(() => (window._handle ? window._handle.has_panicked() : null));
      } catch (e) {
        errors.push('drive ' + String(e).slice(0, 300));
      }
      console.log(JSON.stringify({ name: job.name, shots, panicked, errors, handle: handleOut }));
      await page.close();
    }
  } finally {
    if (browser) await browser.close();
    server.close();
    try { process.kill(-viewer.pid, 'SIGTERM'); } catch (e) { /* already gone */ }
  }
})().catch((e) => { console.error(e); process.exit(1); });

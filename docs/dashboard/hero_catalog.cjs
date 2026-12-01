#!/usr/bin/env node
// Record the Rerun-0.44-catalog-as-dashboard flow from the REAL server `robot-dashboard catalog` started:
// the robot's runs table -> the faulted run opened at its fault (deep link, composed_robot by default) -> the same run
// in joint_tracking and events_timeline (switched as the dataset's default through the catalog API between loads,
// because egui's dropdown does not open under headless clicks) -> the 150 s soak (three 60 s chunks, one recording).
//   node hero_catalog.cjs <web_base> <dataset_url> <fault_url> <soak_url> <env_python> <catalog_url> <bp_dir> <out_dir> <video_dir>
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [base, datasetUrl, faultUrl, soakUrl, py, catalogUrl, bpDir, outDir, videoDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const setDefault = (name) => execFileSync(py, ['-c', `from rerun.catalog import CatalogClient; import pathlib
d = CatalogClient(${JSON.stringify(catalogUrl)}).get_dataset('ur5e_workspace')
d.register_blueprint(pathlib.Path(${JSON.stringify(bpDir)} + '/${name}.rbl').as_uri(), name='${name}', set_default=True)`]);
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true,
    args: ['--enable-webgl', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const context = await browser.newContext({ viewport: { width: 1600, height: 950 }, colorScheme: 'dark', recordVideo: { dir: videoDir, size: { width: 1600, height: 950 } } });
  await context.route('**/api.github.com/**', (r) => r.abort());
  const page = await context.newPage();
  const shots = [];
  const marks = [];
  const t0 = Date.now();
  const shot = async (n) => { const f = path.join(outDir, `${n}.png`); await page.screenshot({ path: f }); shots.push(f); marks.push([n, (Date.now() - t0) / 1000]); };
  const open = async (url, wait) => { await page.goto(`${base}?url=${encodeURIComponent(url)}`); await page.waitForTimeout(wait); };
  try {
    await open(datasetUrl, 16000); await shot('40-catalog-runs');
    await open(faultUrl, 18000); await shot('41-fault-run-composed');
    setDefault('joint_tracking'); await open(faultUrl, 18000); await shot('42-fault-run-joint-tracking');
    setDefault('events_timeline'); await open(faultUrl, 20000); await shot('43-fault-run-events');
    setDefault('composed_robot'); await open(soakUrl, 22000); await shot('44-soak-three-chunks');
  } finally { setDefault('composed_robot'); }
  const video = await page.video().path();
  await context.close(); await browser.close();
  console.log(JSON.stringify({ shots, marks, video }));
})().catch((e) => { console.error(e); process.exit(1); });

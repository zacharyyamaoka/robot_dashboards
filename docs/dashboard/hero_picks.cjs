#!/usr/bin/env node
// Hero video of the Picks view on the REAL archive: open Picks (real five-bar first), switch to By tier, a busy real day,
// click a failed pick -> the viewer with that pick's window. node hero_picks.cjs <url> <out_dir>
const fs = require('fs');
const { chromium } = require(process.env.PLAYWRIGHT || '/home/bam/aruco-studio/web/node_modules/playwright');
const [url, outDir] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark',
    recordVideo: { dir: outDir, size: { width: 1440, height: 900 } } });
  const page = await context.newPage();
  await page.goto(url + '/#picks', { waitUntil: 'networkidle' });
  await page.waitForTimeout(2500);
  await page.getByText('By tier', { exact: false }).first().click().catch(() => {});
  await page.waitForTimeout(2000);
  await page.getByText('By outcome', { exact: false }).first().click().catch(() => {});
  await page.waitForTimeout(1200);
  const from = page.locator('input[type="datetime-local"]').first();
  const to = page.locator('input[type="datetime-local"]').nth(1);
  await from.fill('2026-11-17T12:00').catch(() => {}); await to.fill('2026-11-19T12:00').catch(() => {});
  await to.dispatchEvent('change').catch(() => {});
  await page.waitForTimeout(3500);
  const fail = page.locator('text=/^fail$/').first();
  await fail.scrollIntoViewIfNeeded().catch(() => {});
  await page.waitForTimeout(1000);
  await fail.click().catch(() => {});
  await page.waitForTimeout(6000);
  const video = page.video();
  await context.close();
  console.log(JSON.stringify({ video: await video.path() }));
  await browser.close();
})();

// The demo card picture: the pipeline diagram of tab 1, dark theme, saved as a PNG to resize to 800 x 420.
// Usage: node code/papers/deepseek-r1/demo/make_thumb.mjs <base url> <out.png>   (PLAYWRIGHT_DIR as in check_browser.mjs)
// Then: sips -z 420 800 -s format jpeg -s formatOptions 82 out.png --out public/demos/deepseek-r1/thumb.jpg
import { createRequire } from 'node:module'
import path from 'node:path'
import os from 'node:os'
const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR ?? path.join(os.homedir(), '.venvs/shots'), 'x.js'))
const { chromium } = require('playwright')
const [base = 'http://localhost:4190', out = 'thumb.png'] = process.argv.slice(2)
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, deviceScaleFactor: 2 })
await page.addInitScript(() => { try { localStorage.setItem('theme', 'dark') } catch {} })
await page.goto(`${base}/papers/deepseek-r1/demo?view=pipeline`)
await page.waitForSelector('.r1-demo-lanes')
await page.click('.r1-demo-node >> text="2. Reasoning RL"')
await page.addStyleTag({ content: '.r1-demo-pipeline .demo-caption, .r1-demo-pipeline .r1-demo-bar, .site-header { visibility: hidden }' })
await page.waitForTimeout(400)
const fig = await page.$('.r1-demo-pipeline .demo-fig-body')
await fig.scrollIntoViewIfNeeded()
await page.evaluate(() => window.scrollBy(0, -120))
const b = await fig.boundingBox()
const w = b.width + 28
const h = Math.round((w * 420) / 800)
await page.screenshot({ path: out, clip: { x: b.x - 14, y: b.y - Math.max(14, (h - b.height) / 2), width: w, height: h } })
await browser.close()

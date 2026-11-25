// The demo card picture: the GPU memory map of the scheduler view in the middle of a run, dark theme, saved as a PNG
// to resize to 800 x 420 (sips -z 420 800, then to JPEG).
// Usage: node code/papers/vllm/demo/make_thumb.mjs <base url> <out.png>   (PLAYWRIGHT_DIR as in check_browser.mjs)
import { createRequire } from 'node:module'
import path from 'node:path'
import os from 'node:os'
const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR ?? path.join(os.homedir(), '.venvs/shots'), 'x.js'))
const { chromium } = require('playwright')
const [base = 'http://localhost:4190', out = 'thumb.png'] = process.argv.slice(2)
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, deviceScaleFactor: 2 })
await page.addInitScript(() => { try { localStorage.setItem('theme', 'dark') } catch {} })
await page.goto(`${base}/papers/vllm/demo?view=schedule`)
const P = '#vllm-panel-schedule '
await page.waitForSelector(P + '.vllm-demo-transport')
for (let i = 0; i < 9; i++) await page.click(P + '.vllm-demo-transport button:has-text("Step")')
await page.click(P + '.vllm-demo-queue li.is-running button:has-text("Fork")')
for (let i = 0; i < 2; i++) await page.click(P + '.vllm-demo-transport button:has-text("Step")')
await page.addStyleTag({ content: '.vllm-demo-panel.is-main .demo-caption, .vllm-demo-panel.is-main .vllm-demo-info, .vllm-demo-panel.is-main .vllm-demo-keys, .vllm-demo-mapacts, .vllm-demo-tablebox, .vllm-demo-transport, #vllm-panel-schedule .vllm-demo-bar, #vllm-panel-schedule .vllm-demo-lead, #vllm-panel-schedule h2, .demo-tabs, .demo-explorer-label, .vllm-demo-intro, .demo-head, .vllm-demo-stats { display: none !important } .vllm-demo-lab { grid-template-columns: minmax(0, 1fr) !important } .vllm-demo-lab > .vllm-demo-panel:not(.is-main) { display: none } .vllm-demo-gpublocks { grid-template-columns: repeat(8, 1fr) !important; gap: 8px !important } .vllm-demo-gblock { height: 150px !important }' })
await page.mouse.move(3, 3)
await page.waitForTimeout(500)
const fig = await page.$(P + '.vllm-demo-panel.is-main .demo-fig-body')
await fig.scrollIntoViewIfNeeded()
const b = await fig.boundingBox()
const w = b.width + 32
const h = Math.round((w * 420) / 800)
await page.screenshot({ path: out, clip: { x: b.x - 16, y: b.y - Math.max(16, (h - b.height) / 2), width: w, height: h } })
await browser.close()

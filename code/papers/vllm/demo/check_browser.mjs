// Checks the vLLM demo page against Python.
// The page runs a TypeScript copy of our minivllm package (src/demos/vllm/sim.ts) and exposes it as window.__vllmDemo.sim.
// This script opens the page in a real browser and runs that copy on the fixed cases of results/reference.json
// (made by make_reference.py with the Python minivllm):
//   1. PagedAttention, Eq. 4: 8 random cases; the browser's output against Python's Eq. 4 and against PyTorch's
//      scaled_dot_product_attention on a contiguous copy; plus the tiny example of the Background page.
//   2. Block manager: Figure 8 (4 samples) and Figure 9 (beam search) replayed; block tables, reference counts,
//      copy-on-write copies and block counts at every step.
//   3. Scheduler and engine loop: 3 workloads x 2 preemption policies; every field of every step.
//   4. The page itself: the Eq. 4 view shows the Background numbers, the scheduler view plays the Part 6 case to
//      138 steps and 7 preemptions, and no console error appears.
// Usage: node code/papers/vllm/demo/check_browser.mjs [http://localhost:4190]   (needs playwright; set PLAYWRIGHT_DIR
// to a folder whose node_modules has it). Writes results/browser_check.txt.
import { createRequire } from 'node:module'
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'

const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR ?? path.join(os.homedir(), '.venvs/shots'), 'x.js'))
const { chromium } = require('playwright')
const here = path.dirname(new URL(import.meta.url).pathname)
const base = process.argv[2] ?? 'http://localhost:4190'
const ref = JSON.parse(fs.readFileSync(path.join(here, 'results/reference.json'), 'utf8'))

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
await page.goto(base + '/papers/vllm/demo?view=paged')
await page.waitForFunction(() => window.__vllmDemo?.sim)
const lines = [`page ${base}/papers/vllm/demo: the browser's TypeScript engine (src/demos/vllm/sim.ts) against the Python minivllm (results/reference.json)`]
let fail = 0
const ok = (b) => { if (!b) fail++; return b ? 'yes' : 'NO' }

// ---- 1. Eq. 4
lines.push('', '1. PagedAttention, Eq. 4 (float64 in both)')
const eq = await page.evaluate((cases) => cases.map((c) => {
  const sim = window.__vllmDemo.sim
  const o = sim.pagedAttentionEq4(c.q, c.k, c.v, c.table, c.n).out
  const K = [], V = []
  for (let t = 0; t < c.n; t++) { K.push(c.k[c.table[Math.floor(t / c.B)]][t % c.B]); V.push(c.v[c.table[Math.floor(t / c.B)]][t % c.B]) }
  const plain = sim.plainAttention(c.q, K, V)
  const d = (a, b) => Math.max(...a.flatMap((row, h) => row.map((x, i) => Math.abs(x - b[h][i]))))
  return { py: d(o, c.out), lib: d(o, c.lib), own: d(o, plain) }
}), ref.eq4.cases)
let worst = 0
eq.forEach((r, i) => {
  const c = ref.eq4.cases[i]
  worst = Math.max(worst, r.py, r.lib, r.own)
  lines.push(`  case ${i}: ${c.H} head(s) of ${c.D}, block size ${c.B}, ${c.n} tokens in blocks [${c.table.join(', ')}]: max |browser - Python Eq. 4| ${r.py.toExponential(1)}, |browser - PyTorch SDPA| ${r.lib.toExponential(1)}, |browser Eq. 4 - browser plain attention| ${r.own.toExponential(1)}`)
})
lines.push(`  worst difference ${worst.toExponential(1)}; all below 1e-12: ${ok(worst < 1e-12)}`)
const tiny = await page.evaluate(() => {
  const sim = window.__vllmDemo.sim
  const k = [[[[1, 0]], [[0, 1]]], [[[1, 1]], [[0, 0]]]], v = k
  const r = sim.pagedAttentionEq4([[1, 0]], k, v, [0, 1], 3, false)
  return { out: r.out[0], den: r.total[0], sums: r.blocks.map((b) => b.sum[0]) }
})
const T = ref.eq4.tiny
const dt = Math.max(Math.abs(tiny.out[0] - T.out[0]), Math.abs(tiny.out[1] - T.out[1]), Math.abs(tiny.den - T.den), ...tiny.sums.map((x, i) => Math.abs(x - T.block_sums[i])))
lines.push(`  Background example (q = [1, 0], 3 tokens, blocks of 2): browser output (${tiny.out.map((x) => x.toFixed(6)).join(', ')}), denominator ${tiny.den.toFixed(6)}; Part 3 saved (${T.out.map((x) => x.toFixed(6)).join(', ')}), ${T.den.toFixed(6)}; max difference ${dt.toExponential(1)}: ${ok(dt < 1e-12)}`)

// ---- 2. block manager
lines.push('', '2. Block manager (block tables, reference counts, copy-on-write)')
const blk = await page.evaluate(({ f8, f9 }) => {
  const sim = window.__vllmDemo.sim
  const snap = (bm, ids) => ({ tables: ids.map((i) => [...bm.tables.get(i).blocks]), tokens: ids.map((i) => bm.tables.get(i).numTokens),
    ref: Object.fromEntries(ids.flatMap((i) => bm.tables.get(i).blocks.map((b) => [b, bm.allocator.refCount[b]]))), held: bm.blocksHeld(), unshared: bm.blocksWithoutSharing() })
  // Figure 8
  let bm = new sim.BlockManager(512, f8.B)
  bm.allocate('p', f8.prompt_len)
  const ids = Array.from({ length: f8.n }, (_, i) => `s${i}`)
  ids.forEach((s) => bm.fork('p', s))
  bm.free('p')
  const steps8 = [], snaps8 = [snap(bm, ids)]
  let cow8 = 0
  for (let t = 0; t < f8.T - 1; t++) {
    ids.forEach((s) => bm.appendSlot(s))
    cow8 += bm.copies.length
    snaps8.push({ ...snap(bm, ids), copies: bm.copies })
    bm.copies = []
    steps8.push([bm.blocksHeld(), bm.blocksWithoutSharing()])
  }
  // Figure 9
  bm = new sim.BlockManager(1024, f9.B)
  bm.allocate('b0', f9.prompt_len)
  let beams = ['b0'], nid = 0, cow9 = 0
  const steps9 = [], snaps9 = []
  f9.history.forEach((parents, t) => {
    const fresh = []
    for (const p of parents) { nid++; bm.fork(beams[p], `b${nid}`); fresh.push(`b${nid}`) }
    beams.forEach((b) => bm.free(b))
    beams = fresh
    if (t === f9.history.length - 1) return
    beams.forEach((b) => bm.appendSlot(b))
    cow9 += bm.copies.length
    snaps9.push({ ...snap(bm, beams), copies: bm.copies, parents })
    bm.copies = []
    steps9.push([bm.blocksHeld(), bm.blocksWithoutSharing()])
  })
  return { steps8, snaps8: snaps8.slice(0, 4), cow8, steps9, snaps9, cow9 }
}, { f8: ref.blocks.fig8, f9: ref.blocks.fig9 })
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
const norm = (s) => s.map((x) => ({ ...x, ref: Object.fromEntries(Object.entries(x.ref).sort()) }))
const f8 = ref.blocks.fig8, f9 = ref.blocks.fig9
lines.push(`  Figure 8 (4 samples, prompt ${f8.prompt_len}, blocks of ${f8.B}): block counts equal at all ${f8.steps.length} steps: ${ok(same(blk.steps8, f8.steps))}; tables, tokens and reference counts equal in the first ${f8.snaps.length} snapshots: ${ok(same(norm(blk.snaps8), norm(f8.snaps)))}; copies ${blk.cow8} (Python ${f8.cow}): ${ok(blk.cow8 === f8.cow)}`)
lines.push(`  Figure 9 (beam search, 4 beams, ${f9.history.length} steps of saved parents): block counts equal at all ${f9.steps.length} steps: ${ok(same(blk.steps9, f9.steps))}; tables, tokens, reference counts and copies equal in all ${f9.snaps.length} snapshots: ${ok(same(norm(blk.snaps9), norm(f9.snaps)))}; copies ${blk.cow9} (Python ${f9.cow}): ${ok(blk.cow9 === f9.cow)}`)

// ---- 3. scheduler
lines.push('', '3. Scheduler and engine loop (first come, first served; preemption by recomputation and by swapping)')
for (const [name, c] of Object.entries(ref.sched)) {
  const got = await page.evaluate(({ c }) => {
    const sim = window.__vllmDemo.sim
    const e = new sim.StubEngine(c.case.blocks, c.case.bs, c.case.reqs, c.policy)
    const res = e.run()
    return { res, trace: e.records.map((r) => ({ step: r.step, prefill: r.prefill, decode: r.decode, preempted: r.preempted, swapped_in: r.swappedIn, copies: r.copies,
      running: r.running, waiting: r.waiting, swapped: r.swapped, free: r.free, held: r.held, tokens: r.tokens, tables: r.tables })) }
  }, { c })
  let firstBad = -1
  for (let i = 0; i < Math.max(got.trace.length, c.trace.length) && firstBad < 0; i++) {
    const a = got.trace[i], b = c.trace[i]
    if (!a || !b || Object.keys(b).some((k) => !same(a[k], b[k]))) firstBad = i
  }
  const tot = got.res.steps === c.steps && got.res.preemptions === c.preemptions && got.res.swapOut === c.swap_out && got.res.swapIn === c.swap_in && got.res.cpuMax === c.cpu_max && same(got.res.finish, c.finish)
  lines.push(`  ${name.padEnd(19)}: browser ${got.res.steps} steps, ${got.res.preemptions} preemptions, ${got.res.swapOut} blocks swapped out, at most ${got.res.cpuMax} in CPU memory; Python ${c.steps}, ${c.preemptions}, ${c.swap_out}, ${c.cpu_max}; every field of every step equal: ${ok(firstBad < 0)}${firstBad >= 0 ? ` (first difference at step ${firstBad})` : ''}; totals and finish steps equal: ${ok(tot)}`)
}

const wl = await page.evaluate(() => window.__vllmDemo.workloads)
const wlSame = ['part6', 'arrivals', 'samples'].every((k) => { const c = ref.sched[`${k}/recompute`].case; return wl[k].blocks === c.blocks && wl[k].bs === c.bs && same(wl[k].reqs, c.reqs) })
lines.push(`  the three workloads the page offers are these same cases: ${ok(wlSame)}`)

// ---- 4. the page itself
lines.push('', '4. The page')
const outText = await page.innerText('#vllm-panel-paged .vllm-demo-eqcard.is-out b')
lines.push(`  Eq. 4 view at its start numbers shows "${outText}"; Part 3 saved (${T.out.map((x) => x.toFixed(3)).join(', ')}): ${ok(outText.includes(T.out[0].toFixed(3)) && outText.includes(T.out[1].toFixed(3)))}`)
await page.click('#vllm-tab-schedule')
const P = '#vllm-panel-schedule '
await page.click(P + '[role=radiogroup][aria-label="Workload"] >> text="Part 6 case"')
await page.click(P + '.vllm-demo-transport button:has-text("Run to the end")')
const ui = await page.evaluate(() => { const e = window.__vllmSched; return { steps: e.stepNo, pre: e.scheduler.numPreemptions, done: e.done() } })
const p6 = ref.sched['part6/recompute']
lines.push(`  Scheduler view, Part 6 case, "Run to the end": ${ui.steps} steps, ${ui.pre} preemptions (Python and Part 6: ${p6.steps}, ${p6.preemptions}): ${ok(ui.done && ui.steps === p6.steps && ui.pre === p6.preemptions)}`)
await page.click(P + '.vllm-demo-transport button:has-text("Reset")')
await page.click(P + '.vllm-demo-transport button:has-text("Fast")')
await page.click(P + '.vllm-demo-transport button:has-text("Play")')
await page.waitForFunction(() => window.__vllmSched.done(), null, { timeout: 60000 })
const played = await page.evaluate(() => window.__vllmSched.stepNo)
lines.push(`  The same case with Play at speed Fast reaches the end without a freeze: ${played} steps: ${ok(played === p6.steps)}`)
lines.push(`  console errors: ${errors.length ? errors.join(' | ') : 'none'}`)
if (errors.length) fail++
lines.push('', fail ? `FAILED: ${fail} check(s)` : 'All checks passed.')
await browser.close()
const out = lines.join('\n') + '\n'
fs.writeFileSync(path.join(here, 'results/browser_check.txt'), out)
process.stdout.write(out)
process.exit(fail ? 1 : 0)

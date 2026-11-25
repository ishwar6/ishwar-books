// Checks the demo page against Python (results/reference.json, made by make_reference.py).
// 1. The reward rules: types every case into the "Completion" and "Gold answer" boxes of tab 2 and compares what the
//    page shows (format reward, accuracy reward, total, the parsed value) with minir1/rewards.py. Also the prompt
//    of minir1/template.py.
// 2. One GRPO step: sets the group, G, the learning rate, epsilon, beta and the flipped rewards with the controls of
//    tab 3 and compares the advantages, the loss, the mean KL and the clipped share with minir1/grpo.py.
// 3. pass@k and cons@k: the page's functions against ../r1_part7_passk.py, and the sliders and votes of tab 6.
// Usage: node code/papers/deepseek-r1/demo/check_browser.mjs [http://localhost:4190]   (needs playwright; set
// PLAYWRIGHT_DIR to a folder whose node_modules has it). Writes results/browser_check.txt.
import { createRequire } from 'node:module'
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'

const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR ?? path.join(os.homedir(), '.venvs/shots'), 'x.js'))
const { chromium } = require('playwright')
const here = path.dirname(new URL(import.meta.url).pathname)
const base = process.argv[2] ?? 'http://localhost:4190'
const ref = JSON.parse(fs.readFileSync(path.join(here, 'results/reference.json'), 'utf8'))
const url = `${base}/papers/deepseek-r1/demo`

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
const lines = [`page ${url} (playwright, chromium)`]
let failed = 0
const bad = (msg) => { failed++; if (failed <= 12) lines.push('  MISMATCH ' + msg) }

// ---------------- 1. the reward rules, through the page ----------------
await page.goto(`${url}?view=rewards`)
await page.waitForSelector('#r1-completion')
let same = 0
for (const c of ref.cases) {
  await page.fill('#r1-completion', c.text)
  await page.fill('#r1-gold', c.gold)
  await page.waitForFunction(([t, g]) => window.__r1Demo?.rewards?.text === t && window.__r1Demo.rewards.gold === g, [c.text, c.gold])
  const got = await page.evaluate(() => ({ ...window.__r1Demo.rewards,
    shownFmt: document.querySelector('[data-testid=r1-fmt]').textContent, shownAcc: document.querySelector('[data-testid=r1-acc]').textContent,
    shownTotal: document.querySelector('[data-testid=r1-total]').textContent }))
  const err = typeof c.acc === 'string'                                  // Python raises (the gold answer is not a number, or 1e400)
  const okAcc = err ? got.acc === null && got.shownAcc === 'error' : got.acc === c.acc && got.shownAcc === String(c.acc)
  const okFmt = got.fmt === c.fmt && got.shownFmt === String(c.fmt)
  const okTotal = got.shownTotal === (err ? 'error' : String(c.acc + c.fmt))
  // the parsed value: Python prints a Fraction as '7' or '1/2'; an error inside to_number shows as an error on the page
  const okValue = typeof c.value === 'string' && c.value.startsWith('error') ? got.acc === null : (c.answer === null ? got.value === null : got.value === c.value)
  if (okAcc && okFmt && okTotal && okValue) same++
  else bad(`rewards ${JSON.stringify(c.text.slice(0, 60))} gold ${c.gold}: Python acc ${c.acc} fmt ${c.fmt} value ${c.value}; page acc ${got.shownAcc} fmt ${got.shownFmt} value ${got.value}`)
}
lines.push(`reward rules: ${ref.cases.length} completions typed into the page; format, accuracy, total and the parsed value equal Python's on ${same}/${ref.cases.length}`)
lines.push(`  (${ref.cases.filter((c) => c.acc === 1).length} with accuracy 1, ${ref.cases.filter((c) => c.fmt === 1).length} with format 1, ${ref.cases.filter((c) => typeof c.acc === 'string').length} where Python raises an error and the page shows "error")`)
const prompts = await page.evaluate((qs) => qs.map((q) => window.__r1Demo.math.makePrompt(q)), ref.prompts.map((p) => p.question))
const pSame = prompts.filter((p, i) => p === ref.prompts[i].prompt).length
if (pSame !== prompts.length) bad('makePrompt differs from template.py')
lines.push(`template: makePrompt equals minir1/template.py on ${pSame}/${prompts.length} questions`)

// ---------------- 2. one GRPO step, through the controls ----------------
await page.click('#r1-tab-grpo')
await page.waitForSelector('[data-testid=r1-grpo-bar]')
const bar = page.locator('[data-testid=r1-grpo-bar]')
const groups = await page.evaluate(() => fetch('/demos/deepseek-r1/grpo.json').then((r) => r.json()).then((d) => d.groups.map((g) => g.step)))
let dAdv = 0, dLoss = 0, dLossRel = 0, dKl = 0, dClip = 0, n = 0, big = 0, dLossSmall = 0
const rel = (a, b) => Math.abs(a - b) / Math.max(1e-6, Math.abs(b))
for (const st of ref.grpo) {
  await bar.locator('[role=radiogroup][aria-label="Group"] button').nth(st.group).click()          // also clears the flips
  await bar.locator(`[role=radiogroup][aria-label="Group size G"] >> text="${st.G}"`).click()
  await bar.locator('[role=radiogroup][aria-label="Learning rate"] button').nth(st.lr === '1e-07' ? 0 : 1).click()
  await page.fill('#r1-eps', String(st.eps))
  await page.fill('#r1-beta', String(st.beta))
  for (const i of st.flip) await page.click(`.r1-demo-advtab tbody tr:nth-child(${i + 1}) button.r1-demo-chip`)
  await page.waitForFunction(([s, lr, G, eps, beta, flip]) => { const g = window.__r1Demo?.grpo
    return g && g.step === s && g.lr === lr && g.G === G && g.eps === eps && g.beta === beta && JSON.stringify(g.flip) === flip },
  [groups[st.group], st.lr, st.G, st.eps, st.beta, JSON.stringify(st.flip)])
  const got = await page.evaluate(() => ({ ...window.__r1Demo.grpo, shown: document.querySelector('[data-testid=r1-loss]').textContent }))
  const a = Math.max(...st.adv.map((v, i) => Math.abs(v - got.adv[i])))
  dAdv = Math.max(dAdv, a); dLoss = Math.max(dLoss, Math.abs(got.loss - st.loss)); dLossRel = Math.max(dLossRel, rel(got.loss, st.loss))
  big = Math.max(big, Math.abs(st.loss)); if (Math.abs(st.loss) < 1) dLossSmall = Math.max(dLossSmall, Math.abs(got.loss - st.loss))
  dKl = Math.max(dKl, rel(got.kl, st.kl)); dClip = Math.max(dClip, Math.abs(got.clipped - st.clipped))
  if (a > 2e-4 || (rel(got.loss, st.loss) > 2e-3 && Math.abs(got.loss - st.loss) > 2e-6) || Math.abs(got.clipped - st.clipped) > 1e-9 || (rel(got.kl, st.kl) > 2e-3 && Math.abs(got.kl - st.kl) > 1e-7))
    bad(`GRPO ${JSON.stringify({ ...st, adv: undefined })}: page loss ${got.loss} kl ${got.kl} clipped ${got.clipped}`)
  n++
}
lines.push(`GRPO step: ${n} settings set with the page's controls (6 groups x 2 learning rates x G 2, 4, 8 x 2 epsilons x 3 betas, and 6 with flipped rewards), page (float64) vs minir1/grpo.py (PyTorch float32):`)
lines.push(`  max |advantage difference| ${dAdv.toExponential(2)}; loss: max relative difference ${dLossRel.toExponential(2)} (float32 rounding; the losses go up to ${big.toExponential(2)} at lr 3e-6, max |difference| ${dLoss.toExponential(2)}; where |loss| < 1 the max |difference| is ${dLossSmall.toExponential(2)}); mean KL: max relative ${dKl.toExponential(2)}; clipped share: max |difference| ${dClip.toExponential(2)} (the same tokens are counted)`)
const last = ref.grpo.at(-1)
lines.push(`  e.g. group of step ${groups[last.group]}, lr ${last.lr}, G ${last.G}, eps ${last.eps}, beta ${last.beta}, answers 1 and 4 flipped: Python loss ${last.loss.toFixed(6)}, the page shows ${await page.textContent('[data-testid=r1-loss]')}`)

// ---------------- 3. pass@k and cons@k ----------------
const pk = await page.evaluate((cs) => cs.map((c) => window.__r1Demo.math.passAtK(c.n, c.c, c.k)), ref.passk)
const dPk = Math.max(...pk.map((v, i) => Math.abs(v - ref.passk[i].v)))
if (dPk > 1e-12) bad(`pass@k differs by ${dPk}`)
const cons = await page.evaluate((cs) => cs.map((c) => [window.__r1Demo.math.consAtK(c.answers, c.gold, 'fraction'), window.__r1Demo.math.consAtK(c.answers, c.gold, 'first')]), ref.cons)
const cSame = cons.filter((v, i) => v[0] === ref.cons[i].fraction && v[1] === ref.cons[i].first).length
if (cSame !== cons.length) bad('cons@k differs')
lines.push(`pass@k: ${pk.length} values, max |page - Python (math.comb form)| ${dPk.toExponential(2)}; cons@k: both tie rules equal Python on ${cSame}/${cons.length} cases`)
await page.click('#r1-tab-results')
await page.waitForSelector('#r1-n')
await page.fill('#r1-n', '16'); await page.fill('#r1-c', '4'); await page.fill('#r1-k', '4')
await page.waitForFunction(() => { const p = window.__r1Demo?.passk; return p && p.n === 16 && p.c === 4 && p.k === 4 })
const shown = await page.textContent('[data-testid=r1-passk]')
const want = ref.passk.find((c) => c.n === 16 && c.c === 4 && c.k === 4).v
if (shown !== want.toFixed(4)) bad(`sliders n 16, c 4, k 4 show ${shown}, Python ${want}`)
lines.push(`  sliders n = 16, c = 4, k = 4: the page shows ${shown}, Python ${want.toFixed(4)}`)
for (const c of ref.cons.filter((x) => x.answers.length === 8)) {
  const pill = page.locator(`.r1-demo-results .r1-demo-pill >> text="${c.name}"`)
  if (!(await pill.count())) continue
  await pill.click()
  await page.waitForFunction((a) => JSON.stringify(window.__r1Demo?.votes?.answers) === a, JSON.stringify(c.answers))
  const v = await page.evaluate(() => window.__r1Demo.votes)
  if (v.cons !== c.fraction) bad(`votes "${c.name}": page ${v.cons}, Python ${c.fraction}`)
  lines.push(`  votes "${c.name}": pass@1 ${v.pass1.toFixed(3)}, cons@8 page ${v.cons}, Python ${c.fraction}`)
}

lines.push(errors.length ? `console errors: ${[...new Set(errors)].join(' | ')}` : 'no console errors')
lines.push(failed ? `FAILED: ${failed} mismatches` : 'all checks passed')
fs.writeFileSync(path.join(here, 'results/browser_check.txt'), lines.join('\n') + '\n')
console.log(lines.join('\n'))
await browser.close()
process.exit(failed || errors.length ? 1 : 0)

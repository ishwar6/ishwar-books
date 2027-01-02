// The two new drawings of the one-page summary. Every number is on that page and in paper_v1.txt.
// Usage: node code/papers/deepseek-r1/sketches_s.mjs   (writes results/sketches_s.json; the assembler reads it)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rks_system', 724, 'The whole paper as three roads from one base model. Left: DeepSeek-V3-Base gets RL with two rules and becomes R1-Zero, AIME 71.0. Right: cold start, reasoning RL, SFT of a fresh copy on 800k samples, and RL for all prompts give DeepSeek-R1, AIME 79.8. The 800k samples also teach six small models.', (s) => {
  const X = 236, B = 300, m = X + B / 2
  s.box(20, 16, 560, 56, 0, ['*DeepSeek-V3-Base: 671B, only pre-trained'])
  // Road 1
  s.arrow(105, 76, 105, 112, 1).box(20, 116, 170, 92, 1, ['*RL with GRPO', '~two rules pay'])
  s.arrow(105, 212, 105, 248, 1).box(20, 252, 170, 84, 3, ['*R1-Zero', 'AIME 71.0'])
  // Road 2
  s.arrow(m, 76, m, 112, 2).box(X, 116, B, 66, 2, ['*1  cold start: SFT', '~thousands of examples'])
  s.arrow(m, 186, m, 212, 1).box(X, 216, B, 66, 1, ['*2  reasoning RL', '~+ reward for one language'])
  s.arrow(m, 286, m, 322, 4, { dash: true }).text(m + 14, 311, 'writes answers', { anchor: 'start', c: 4 })
  s.box(X, 326, B, 66, 4, ['*800k samples', '~600k kept + 200k other'], { hatch: true })
  s.arrow(m, 396, m, 424, 2).box(X, 428, B, 66, 2, ['*3  SFT of a fresh copy', '~of DeepSeek-V3-Base'])
  s.line(562, 76, 562, 461, 2).arrow(562, 461, 541, 461, 2)
  s.arrow(m, 498, m, 526, 1).box(X, 530, B, 66, 1, ['*4  RL for all prompts', '~rules + reward models'])
  s.arrow(m, 600, m, 628, 3).box(X, 632, B, 76, 3, ['*DeepSeek-R1', 'AIME 79.8'])
  // Road 3
  s.line(232, 366, 105, 366, 4).arrow(105, 366, 105, 424, 4)
  s.box(20, 428, 170, 136, 3, ['*six small', '*models', 'SFT only', 'AIME up to 72.6'])
  s.box(20, 616, 26, 26, 2, [], { r: 4 }).text(56, 636, 'SFT: copy', { anchor: 'start' })
  s.box(20, 660, 26, 26, 1, [], { r: 4 }).text(56, 680, 'RL: try, score', { anchor: 'start' })
})

draw('rks_aime', 452, 'AIME 2024 pass@1 as bars from 0 to 100. DeepSeek-V3 39.2, R1-Zero 71.0, DeepSeek-R1 79.8, OpenAI o1-1217 79.2. The same 32B model: RL only 47.0, copies of R1 data 72.6.', (s) => {
  const x0 = 226, k = 2.9
  const row = (y, name, v, c, o = {}) => {
    s.text(x0 - 12, y + 25, name, { anchor: 'end', bold: o.hatch })
    s.box(x0, y, v * k, 36, c, [], { r: 4, ...o })
    s.text(x0 + v * k + 12, y + 25, v.toFixed(1), { anchor: 'start', bold: true, c })
  }
  s.text(20, 32, 'three from one base, and o1', { size: 21, bold: true, anchor: 'start' })
  row(48, 'DeepSeek-V3', 39.2, 0); row(96, 'R1-Zero (RL only)', 71.0, 1); row(144, 'DeepSeek-R1', 79.8, 3, { hatch: true }); row(192, 'OpenAI o1-1217', 79.2, 0)
  s.text(20, 282, 'one 32B model, taught two ways', { size: 21, bold: true, anchor: 'start' })
  row(298, 'RL only', 47.0, 1); row(346, 'copies R1’s data', 72.6, 2, { hatch: true })
  s.line(x0, 400, x0 + 100 * k, 400, 0)
  for (const t of [0, 50, 100]) s.line(x0 + t * k, 396, x0 + t * k, 405, 0).text(x0 + t * k, 428, String(t))
})
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

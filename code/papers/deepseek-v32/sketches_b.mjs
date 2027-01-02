// Whiteboard sketches of the background page. Usage: node code/papers/deepseek-v32/sketches_b.mjs   (writes results/sketches_b.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rkb_timeline', 590, 'A road from top to bottom. 26 December 2024: V3. 21 August 2025: V3.1, one model that can think or answer at once. 22 September: V3.1-Terminus, repairs. 29 September: V3.2-Exp, sparse attention, price cut. 1 December: V3.2 and Speciale, more practice; V3.2 also uses tools. 24 April 2026: V4, a million tokens.', (s) => {
  const stops = [['26 Dec 2024', 'V3', 'the body: 671B, 37B active', 0], ['21 Aug 2025', 'V3.1', 'one model, thinking on or off', 1], ['22 Sep 2025', 'V3.1-Terminus', 'repairs: fewer mixed languages', 1], ['29 Sep 2025', 'V3.2-Exp', 'sparse attention, lower prices', 2], ['1 Dec 2025', 'V3.2 and Speciale', 'more practice; V3.2 also uses tools', 3], ['24 Apr 2026', 'V4', 'one million tokens of context', 4]]
  s.line(176, 40, 176, 552, 0, { thick: true })
  stops.forEach(([d, n, t, c], i) => {
    const y = 42 + i * 100
    s.circle(176, y, 26, c)
    s.text(150, y + 7, d, { size: 20, anchor: 'end' })
    s.text(208, y + 1, n, { size: 24, bold: true, anchor: 'start', c }).text(208, y + 30, t, { size: 20, anchor: 'start' })
  })
})

draw('rkb_engine', 380, 'What an engine had to add for one new token. A second small cache with the indexer keys, a scorer, a top-k step that picks 2,048 places, and an attention that can jump to single places in the big cache.', (s) => {
  s.box(14, 24, 250, 72, 1, ['*small cache (new)', 'one key for each token'], { size: 20 }).box(14, 270, 250, 72, 0, ['*big cache (old)', 'what attention reads'], { size: 20 })
  s.box(330, 24, 256, 72, 2, ['*score every token', 'a new kernel'], { size: 20 }).box(330, 147, 256, 72, 4, ['*pick the best 2,048', 'a fast top-k'], { size: 20 }).box(330, 270, 256, 72, 3, ['*read only those', 'jump to single tokens'], { size: 20 })
  s.arrow(268, 60, 324, 60, 1, { thick: true }).arrow(458, 100, 458, 142, 2, { thick: true }).arrow(458, 223, 458, 265, 4, { thick: true }).arrow(268, 306, 324, 306, 0, { thick: true })
  s.text(139, 190, 'they move together', { size: 19.5 })
  s.arrow(70, 172, 70, 102, 0, { dash: true }).arrow(70, 202, 70, 264, 0, { dash: true })
})

draw('rkb_pairs', 310, 'Two ways to pair four numbers. The main attention pairs first with second and third with fourth. The indexer pairs first with third and second with fourth.', (s) => {
  const row = (y, c, t, pairs) => {
    s.text(14, y - 26, t, { size: 21, bold: true, anchor: 'start', c })
    const x = (i) => 60 + i * 130
    for (let i = 0; i < 4; i++) s.box(x(i), y, 84, 46, pairs.some((p) => p[0] === 0 && p.includes(i)) ? c : 0, [`*${i + 1}`], { r: 6 })
    pairs.forEach(([a, b], k) => s.arrow(x(a) + 42, y + 50, x(b) + 42, y + 50, c, { bend: k && b - a > 1 ? 34 : b - a > 1 ? 30 : 14 }))
  }
  row(52, 1, 'main attention: neighbours', [[0, 1], [2, 3]])
  row(194, 2, 'indexer: first half with second half', [[0, 2], [1, 3]])
})
fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

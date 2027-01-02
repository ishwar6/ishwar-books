// The hand-drawn figures of Part 5. Run: node sketches_5.mjs   (writes results/sketches_5.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{
  const s = new Sketch(380, 'Scores of a search run. Baseline 64.4. Iteration 1: 58.9. Iteration 2: 57.8. Iteration 3: 63.3. Iteration 7: best result, score not given. A grey band shows one standard error, 5.08 points.')
  const y = (v) => 300 - (v - 54) * 16
  s.box(74, y(69.48), 506, y(59.32) - y(69.48), 0, [], { r: 4 })
  s.line(74, y(64.4), 580, y(64.4), 1, { thick: true }).text(66, y(64.4) + 7, '64.4', { anchor: 'end', c: 1, bold: true })
  for (const [x, v, n] of [[150, 58.9, '1'], [246, 57.8, '2'], [342, 63.3, '3']]) { s.circle(x, y(v), 26, n === '3' ? 3 : 2); s.text(x, y(v) + 38, String(v), { bold: true }); s.text(x, 352, n) }
  s.circle(500, y(67), 30, 4, '?').text(464, y(67) + 7, 'best result', { anchor: 'end' }).text(500, 352, '7').text(300, 376, 'iteration')
  s.text(330, y(69.48) - 10, 'band: one standard error, 5.08 points', { c: 'q', size: 19.5 })
  F.rk5_log = s.svg()
}
{
  const s = new Sketch(450, 'The search loop: the proposer writes an edit, a gate decides, an evaluation scores it, a store keeps it. AHE adds a prediction to the edit. Self-Harness adds a gate. RHI compares with one harness only. Rethinking uses unseen tasks. Harness-Zero moves the harness into the weights.')
  s.box(20, 24, 160, 74, 1, ['*proposer', 'writes an edit']).box(220, 24, 160, 74, 2, ['*evaluation', 'on tasks']).box(420, 24, 160, 74, 3, ['*keep it?'])
  s.arrow(184, 61, 216, 61).arrow(384, 61, 416, 61).curve([[500, 102], [470, 140], [300, 146], [130, 140], [100, 102]], 0, { dash: true }).head(100, 102, -1.9)
  const rows = [['AHE', 'every edit carries a prediction', 1], ['Self-Harness', 'no split may get worse', 3], ['RHI', 'compare with the last one only', 2], ['Rethinking', 'score on unseen tasks', 2], ['Harness-Zero', 'teach the gains to the weights', 4]]
  rows.forEach(([a, b, c], i) => { const y = 168 + i * 55; s.box(20, y, 176, 46, c, [`*${a}`], { r: 8 }).text(214, y + 30, b, { anchor: 'start' }) })
  F.rk5_five = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F))

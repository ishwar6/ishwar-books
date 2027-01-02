// Whiteboard sketches of Part 9. Usage: node code/papers/deepseek-v41/sketches_9.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk9_turns', 330, 'A table with a strong first row. First all rows get the same length. Then all columns. Then the rows once more.', (s) => {
  const grid = (x, w, t) => { s.text(x + 60, 34, t, { size: 21, bold: true }); w.forEach((r, i) => r.forEach((v, j) => { const q = 14 + v * 34; s.box(x + 30 + j * 62 - q / 2, 88 + i * 66 - q / 2, q, q, [2, 1, 3][i], [], { r: 3 }) })) }
  grid(14, [[1, 1.3], [.1, 0], [0, 0]], 'update'); grid(226, [[.55, .75], [.9, .3], [.3, .9]], 'rows even'); grid(440, [[.6, .72], [.92, .28], [.33, .9]], 'columns even')
  s.arrow(160, 150, 220, 150, 0).arrow(374, 150, 434, 150, 0); s.text(300, 290, 'and then the rows again, a few times', { size: 21 }).text(300, 320, 'one row is one token, one column is one feature', { size: 20 })
})
draw('rk9_memory', 290, 'What must be stored for each weight while training. Adam: the weight, an average and the average of the squares. Sinkhorn: the weight and an average.', (s) => {
  const row = (y, t, n) => { s.text(90, y + 36, t, { size: 23, bold: true }); ['weight', 'average', 'squares'].slice(0, n).forEach((v, i) => s.box(180 + i * 136, y, 126, 58, [0, 1, 2][i], [v])) }
  row(30, 'Adam', 3); row(128, 'Sinkhorn', 2); s.text(515, 164, 'not needed', { size: 20 }); s.text(300, 240, 'for 196 billion weights, each box', { size: 21 }).text(300, 270, 'is another 196 billion numbers', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_9.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// The picture at the top of /optimizers and in its box on the home page: one road, and the branches after Adam.
// run: node code/optimizers/section.mjs   (writes src/data/optimizers-sketch.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'

const s = new Sketch(420, 'A road of four steps: SGD takes a step downhill, momentum remembers, RMSProp gives each weight its own step, and AdamW joins them. Below it four branches for larger batches, less memory, curvature and flat places.')
s.text(4, 26, 'each one repairs the last', { bold: true, size: 21, anchor: 'start' })
s.text(596, 26, 'Parts 1 to 9', { c: 'q', size: 20, anchor: 'end' })
;[['*SGD', '~step down', 1], ['*Momentum', '~remember', 2], ['*RMSProp', '~own step', 4], ['*AdamW', '~all of it', 3]].forEach(([a, b, c], i) => {
  s.box(4 + i * 152, 44, 136, 84, c, [a, b], { hatch: i === 3 })
  if (i < 3) s.arrow(142 + i * 152, 86, 154 + i * 152, 86, 0)
})
s.text(300, 164, 'which way, how far, and for which weight?', { c: 'q', size: 20 })
s.line(4, 192, 596, 192, 'q')
s.text(4, 226, 'when AdamW is not enough', { bold: true, size: 21, anchor: 'start' })
s.text(596, 226, 'Parts 10 to 14', { c: 'q', size: 20, anchor: 'end' })
;[['*LAMB', '~huge batch', 1], ['*Lion', '~less memory', 2], ['*Sophia', '~curvature', 4], ['*SAM', '~flat places', 3]].forEach(([a, b, c], i) => s.box(4 + i * 152, 244, 136, 84, c, [a, b]))
s.text(300, 372, 'then Muon: a step for a whole matrix', { size: 20, c: 'q' })
fs.writeFileSync('src/data/optimizers-sketch.json', JSON.stringify({ svg: s.svg() }))

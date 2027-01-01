// The picture at the top of /deepseek: the main line of models, and the part that explains each step.
// run: node code/deepseek/section.mjs   (writes src/data/deepseek-sketch.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'

const s = new Sketch(486, 'The main line of DeepSeek models, from V3 to R1, V3.2 and V4, and under it the parts on training, running and serving them, the side models, and the page for the maths.')
s.text(4, 26, 'the main line of models', { bold: true, size: 21, anchor: 'start' })
s.text(596, 26, 'Parts 1 to 3', { c: 'q', size: 20, anchor: 'end' })
const main = [['*V3', '~many experts', 1], ['*R1', '~reasons', 2], ['*V3.2', '~reads less', 4], ['*V4', '~1M tokens', 3]]
main.forEach(([a, b, c], i) => {
  s.box(4 + i * 152, 44, 136, 80, c, [a, b], { hatch: i === 3 })
  if (i < 3) s.arrow(142 + i * 152, 84, 154 + i * 152, 84, 0)
})
;['4 to 11', '12 to 15', '16 to 19', '20 to 22'].forEach((t, i) => s.text(72 + i * 152, 152, t, { c: 'q', size: 20 }))
s.line(4, 180, 596, 180, 'q')
s.text(4, 214, 'make it and run it', { bold: true, size: 21, anchor: 'start' })
s.text(596, 214, 'Parts 8 to 11, 23 to 26, 30, 31', { c: 'q', size: 20, anchor: 'end' })
s.box(4, 230, 188, 52, 1, ['train it'])
s.box(206, 230, 188, 52, 1, ['run it at home'])
s.box(408, 230, 188, 52, 1, ['serve millions'])
s.line(4, 308, 596, 308, 'q')
s.text(4, 342, 'the rest', { bold: true, size: 21, anchor: 'start' })
s.text(596, 342, 'Parts 27 to 29, 32 to 40', { c: 'q', size: 20, anchor: 'end' })
s.box(4, 358, 188, 52, 3, ['side models'])
s.box(206, 358, 188, 52, 4, ['late 2026'])
s.box(408, 358, 188, 52, 2, ['*maths from zero'])
s.text(300, 452, 'every number has its source beside it', { size: 20, c: 'q' })
fs.writeFileSync('src/data/deepseek-sketch.json', JSON.stringify({ svg: s.svg() }))

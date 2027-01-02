// Whiteboard sketches of Part 4. Usage: node code/papers/deepseek-v41/sketches_4.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk4_block', 340, 'The memory as a block with three sides: how many layers keep a list, how many entries each list has, and how large an entry is. Each side can be cut.', (s) => {
  for (let i = 2; i >= 0; i--) s.box(176 + i * 26, 60 + (2 - i) * 0 + i * -18 + 36, 230, 150, [1, 1, 1][i], [], { r: 6, hatch: i === 0 })
  s.text(305, 284, 'along the text: one entry for m tokens', { size: 21, c: 2 }).text(305, 316, 'V4 cut here', { size: 20 })
  s.text(88, 150, 'size of', { size: 21, c: 3 }).text(88, 178, 'an entry', { size: 21, c: 3 }).text(88, 210, '4 bits a number', { size: 20 })
  s.text(534, 180, 'layers with', { size: 21, c: 4 }).text(534, 208, 'a list', { size: 21, c: 4 }).text(534, 240, '4 of 40', { size: 20 })
})
draw('rk4_modes', 330, 'Three kinds of layers. Full: makes a list and chooses. Reindex: uses an old list and chooses again. Reuse: uses an old list and an old choice.', (s) => {
  const col = (x, t, a, ca, b, cb) => { s.text(x + 82, 34, t, { size: 23, bold: true }); s.box(x, 60, 165, 70, ca, a).box(x, 150, 165, 70, cb, b) }
  col(20, 'Full', ['makes', 'the list'], 3, ['chooses', 'entries'], 3); col(217, 'Reindex', ['old list'], 1, ['chooses', 'again'], 3); col(415, 'Reuse', ['old list'], 1, ['old choice'], 1)
  s.text(102, 262, '4 layers', { size: 21 }).text(300, 262, '4 layers', { size: 21 }).text(497, 262, '30 layers', { size: 21 }).text(300, 308, 'green: new work. blue: taken from below', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// Whiteboard sketches of the Background page. Usage: node code/papers/deepseek-v41/sketches_b.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rkb_places', 360, 'Three places for the memory. On the GPU: small and very fast, for the text that is being worked on. In the main memory of the machine: larger and slower. On disk: very large and slowest, for a text that may come back.', (s) => {
  s.box(190, 20, 220, 74, 1, ['*on the GPU', 'small, very fast']).box(120, 134, 360, 74, 3, ['*main memory of the machine', 'larger, slower']).box(40, 248, 520, 74, 2, ['*disk', 'very large, slowest'])
  s.arrow(280, 132, 280, 98, 0).arrow(320, 98, 320, 132, 0).arrow(280, 246, 280, 212, 0).arrow(320, 212, 320, 246, 0)
  s.text(510, 62, 'in use now', { size: 20 }).text(300, 348, 'for a text that may come back', { size: 20 })
})
draw('rkb_house', 380, 'A house of 40 floors. In the old house nearly every floor has its own cabinet. In the new house only four floors have one, and the other floors use the nearest cabinet below.', (s) => {
  s.text(150, 32, 'V4-Flash', { size: 23, bold: true }).text(450, 32, 'V4.1-Flash', { size: 23, bold: true }).line(300, 14, 300, 366, 0, { dash: true })
  for (let i = 0; i < 8; i++) { const y = 54 + i * 34; s.box(50, y, 130, 28, 0, [], { r: 4 }); if (i < 7) s.box(188, y, 50, 28, 2, [], { r: 4 }) }
  for (let i = 0; i < 8; i++) { const y = 54 + i * 34; s.box(350, y, 130, 28, 0, [], { r: 4 }) }
  for (const i of [3, 7]) s.box(492, 54 + i * 34, 50, 28, 3, [], { r: 4, hatch: true })
  s.text(150, 356, '41 of 43 store', { size: 21, c: 2 }).text(450, 356, '4 of 40 store', { size: 21, c: 3 })
})
fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

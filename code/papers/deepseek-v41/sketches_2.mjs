// Whiteboard sketches of Part 2. Usage: node code/papers/deepseek-v41/sketches_2.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk2_photo', 330, 'A photo of 840 by 420 points. One square of 42 by 42 points becomes one token. 20 squares wide and 10 high give 200 tokens. They take their place in the sentence.', (s) => {
  s.box(20, 30, 220, 130, 1, [], { r: 4 })
  for (let i = 1; i < 10; i++) s.line(20 + i * 22, 30, 20 + i * 22, 160, 1, { w: 1 })
  for (let i = 1; i < 5; i++) s.line(20, 30 + i * 26, 240, 30 + i * 26, 1, { w: 1 })
  s.box(20, 30, 22, 26, 2, [], { r: 2, hatch: true }).text(130, 188, '840 × 420 points', { size: 21 })
  s.arrow(252, 70, 336, 70, 2).box(342, 36, 238, 66, 2, ['*42 × 42 points', 'one token'])
  s.text(460, 140, '20 × 10 = 200 tokens', { size: 22, bold: true })
  s.box(20, 232, 130, 56, 0, ['Which city']).box(160, 232, 280, 56, 1, ['200 picture tokens']).box(450, 232, 130, 56, 0, ['is this?'])
  s.text(300, 318, 'one row of tokens for the model', { size: 20 })
})
draw('rk2_desks', 300, 'Two rows of waiting people at the same experts. Counted together, all experts look equally busy. Counted by kind, one expert has all the pictures.', (s) => {
  for (let i = 0; i < 4; i++) { const x = 40 + i * 140; s.box(x, 190, 100, 50, 0, [`expert ${i + 1}`], { size: 20 }) ; const p = [3, 0, 0, 0][i], t = 4 - p
    for (let k = 0; k < 4; k++) s.box(x + 32, 150 - k * 36, 36, 30, k < t ? 2 : 1, [], { r: 4, hatch: k >= t }) }
  s.text(300, 276, 'in total, each has four. Is that fair?', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

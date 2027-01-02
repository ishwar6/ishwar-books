// Whiteboard sketches of Part 8. Usage: node code/papers/deepseek-v41/sketches_8.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk8_lookup', 330, 'The last three tokens, Alexander the Great, are turned into row numbers in eight tables. The rows are read, and a gate decides how much of them is used.', (s) => {
  s.box(20, 30, 150, 54, 2, ['Alexander']).box(180, 30, 80, 54, 2, ['the']).box(270, 30, 110, 54, 2, ['Great'])
  s.arrow(200, 90, 200, 136, 0).text(300, 120, 'multiply and divide', { size: 20 })
  s.box(40, 142, 320, 54, 4, ['row 7,310,442, row 52,907, ...'], { size: 20 }); s.arrow(364, 169, 420, 169, 0)
  s.box(426, 136, 150, 66, 1, ['*8 tables'], { size: 21 })
  s.arrow(500, 208, 404, 262, 1); s.box(194, 246, 204, 54, 3, ['*gate: how much?'], { size: 21 }); s.arrow(188, 273, 146, 273, 3).text(80, 280, 'token state', { size: 20 })
})
draw('rk8_chain', 250, 'Five guesses in a row. The third is wrong. The fourth and fifth are thrown away, even if they were good.', (s) => {
  ;['the', 'ship', 'left', 'the', 'port'].forEach((t, i) => s.box(20 + i * 114, 50, 100, 56, i < 2 ? 3 : 'bad', [t], { hatch: i > 2 }))
  s.text(127, 142, 'kept', { size: 22, c: 3 }).text(298, 142, 'wrong', { size: 22, c: 'bad' }).text(470, 142, 'thrown away', { size: 22 }).text(300, 214, 'a guess counts only if all before it are right', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

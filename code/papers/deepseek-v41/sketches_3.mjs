// Whiteboard sketches of Part 3. Usage: node code/papers/deepseek-v41/sketches_3.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk3_who', 350, 'In the upper half, the question comes from the layer itself, but the memory comes from the end of the lower half.', (s) => {
  s.box(30, 240, 220, 80, 3, ['*lower half', '20 layers']).box(30, 40, 220, 80, 2, ['*an upper layer'])
  s.arrow(140, 234, 140, 126, 0, { dash: true }).text(216, 186, 'its own state', { size: 20 })
  s.box(390, 240, 190, 80, 1, ['*memory', 'for the upper half'], { size: 20 }).arrow(256, 280, 384, 280, 3).text(320, 262, 'Eq. 1', { size: 20, c: 3 })
  s.arrow(480, 234, 256, 84, 1, { bend: 40 }).text(500, 120, 'is looked up here', { size: 20 }).text(440, 50, 'asks the question', { size: 20 }).arrow(350, 50, 258, 58, 2)
})
draw('rk3_tail', 300, 'To rebuild the newest window of the top layer exactly, each layer below needs 128 more tokens. With three layers this is a staircase of 384 tokens.', (s) => {
  for (let r = 0; r < 3; r++) { const n = r + 1; s.box(560 - n * 150, 40 + r * 62, n * 150, 46, [2, 4, 1][r], [`*${n * 128}`], { size: 22 }); s.text(100 - (r === 2 ? 46 : 0), 70 + r * 62, r === 2 ? 'low' : r === 0 ? 'top layer' : 'middle', { size: 20 }) }
  s.text(330, 262, '128 more tokens for each layer further down', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

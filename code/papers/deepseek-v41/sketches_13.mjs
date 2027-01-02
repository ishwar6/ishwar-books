// Whiteboard sketches of Part 13. Usage: node code/papers/deepseek-v41/sketches_13.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk13_tail', 320, 'Eight answers to one question. Seven are done early. Everybody waits for the long one.', (s) => {
  const v = [1, 1, 1, 2, 2, 3, 4, 18]; v.forEach((n, i) => s.box(70, 24 + i * 28, n * 24, 22, i === 7 ? 2 : 3, []))
  s.line(502, 16, 502, 252, 0, { dash: true }).text(330, 130, 'seven places stand empty', { size: 21 }).text(300, 290, '32 of 144 parts are work', { size: 21 })
})
draw('rk13_ages', 270, 'One long answer, written by three versions of the model. The oldest piece is not used for learning.', (s) => {
  s.box(20, 60, 180, 64, 0, ['6 steps old']).box(206, 60, 180, 64, 1, ['2 steps old']).box(392, 60, 180, 64, 1, ['new'])
  s.text(110, 166, 'too old', { size: 21, c: 2 }).text(110, 194, 'not counted', { size: 20, c: 2 }).text(390, 166, 'used for learning', { size: 21, c: 3 }); s.text(300, 240, 'one answer, three versions of the model', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_13.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

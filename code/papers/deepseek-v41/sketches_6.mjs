// Whiteboard sketches of Part 6. Usage: node code/papers/deepseek-v41/sketches_6.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk6_bits', 300, 'One number of 4 bits: one bit for the sign, two for the size step, one for the fine step. Below: 16 such numbers share one scale of 8 bits.', (s) => {
  s.box(70, 30, 90, 66, 2, ['*sign'], { size: 21 }).box(170, 30, 180, 66, 1, ['*rough size']).box(360, 30, 110, 66, 3, ['*fine step'], { size: 20 })
  s.text(115, 122, '1 bit', { size: 20 }).text(260, 122, '2 bits', { size: 20 }).text(415, 122, '1 bit', { size: 20 }).text(530, 70, 'E2M1', { size: 24, bold: true })
  s.box(20, 170, 90, 56, 4, ['*scale'], { size: 21 }); for (let i = 0; i < 16; i++) s.box(122 + i * 28.6, 170, 24, 56, 1, [], { r: 4 })
  s.text(65, 254, '8 bits', { size: 20 }).text(350, 254, '16 numbers of 4 bits', { size: 20 }).text(300, 286, 'together 72 bits, so 4.5 for each number', { size: 21 })
})
draw('rk6_outlier', 320, 'One very large number in a group. With a scale for 8 numbers, only its own group suffers. With one scale for all, the small numbers everywhere become zero.', (s) => {
  const v = [10, 14, 8, 12, 11, 9, 90, 13]
  const row = (y, t, cut) => { s.text(300, y - 108, t, { size: 21 }); v.forEach((h, i) => { const dead = cut ? i < 8 && h < 90 : i > 3 && h < 90; s.box(40 + i * 66, y - h, 50, h, h === 90 ? 2 : dead ? 'bad' : 3, [], { r: 3, hatch: dead }) }) }
  row(136, 'one scale for each four: one group suffers', false); s.line(298, 40, 298, 146, 0, { dash: true }); row(282, 'one scale for all: everybody suffers', true)
  s.text(300, 312, 'red: becomes zero (not drawn to scale)', { size: 20, c: 'bad' })
})
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

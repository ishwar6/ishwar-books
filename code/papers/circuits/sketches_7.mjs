// The hand-drawn pictures of Part 7. Writes results/sketches_7.json. Usage: node sketches_7.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // a sparse autoencoder: a small vector, a wide middle layer with few units on, the vector rebuilt
  const s = new Sketch(400, 'A sparse autoencoder. On the left a column of four numbers, the activation x. The encoder leads to a wide middle layer of sixteen units, of which only two are on. The decoder leads to four numbers on the right, the rebuilt copy.')
  const y0 = 128
  for (let i = 0; i < 4; i++) { s.box(30, y0 + i * 42, 58, 34, 1, [], { r: 5 }); s.box(512, y0 + i * 42, 58, 34, 1, [], { r: 5, dash: true }) }
  for (let r = 0; r < 8; r++) for (let c = 0; c < 2; c++) {
    const on = (r === 2 && c === 1) || (r === 5 && c === 0)
    s.circle(276 + c * 48, 68 + r * 38, 28, on ? 2 : 0)
  }
  s.arrow(98, 212, 246, 212, 0, { thick: true }).arrow(354, 212, 502, 212, 0, { thick: true })
  s.text(172, 194, 'encoder').text(428, 194, 'decoder')
  s.text(59, 108, 'x', { bold: true, size: 23 }).text(541, 108, 'copy', { bold: true, size: 23 })
  s.text(300, 32, 'wide, but almost all off', { bold: true, size: 22 })
  s.text(300, 388, 'orange: the two features that are on', { c: 2 })
  F.rk7_sae = s.svg()
}

{ // the two-step path and the shortcut of the Dallas prompt
  const s = new Sketch(356, 'Two routes from Dallas to Austin. The long route: Dallas turns on Texas features, and together with the word capital they push Austin. The short route: one arrow straight from Dallas to Austin.')
  s.box(14, 190, 140, 62, 1, ['*Dallas']).box(14, 40, 140, 62, 1, ['*capital'])
  s.box(226, 190, 148, 62, 2, ['*Texas'], { dash: true }).box(446, 120, 140, 62, 3, ['*Austin'])
  s.arrow(158, 221, 220, 221, 2, { thick: true }).arrow(378, 212, 442, 176, 2, { thick: true })
  s.arrow(158, 72, 442, 136, 1)
  s.curve([[84, 256], [290, 312], [470, 262], [512, 192]], 0, { dash: true }).head(513, 188, -1.35)
  s.text(300, 170, 'never written', { c: 'q' }).text(290, 344, 'the shortcut', { c: 'q' })
  F.rk7_dallas = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_7.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

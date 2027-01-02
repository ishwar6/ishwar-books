// The hand-drawn picture of Part 1, page "Fill in the blanks". Writes results/sketches_1.json. Usage: node sketches_1.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // the same blank, read from one side and from both sides
  const s = new Sketch(392, 'The same blank twice. Top: only the left side "i went to the" is visible, and shop, park, bank or doctor could all fit. Bottom: both sides are visible, "i went to the" and "to deposit my paycheck", and BERT says bank with 0.901.')
  const row = (y, c, both) => {
    s.box(10, y, 170, 58, 1, ['i went to the']).box(214, y, 96, 58, c, ['*?'])
    if (both) s.box(344, y, 246, 58, 1, ['to deposit my paycheck'])
    else s.box(344, y, 246, 58, 0, ['~hidden'], { hatch: true, dash: true })
    s.arrow(182, y + 29, 210, y + 29, 1, { thick: true })
    if (both) s.arrow(342, y + 29, 314, y + 29, 1, { thick: true })
  }
  s.text(10, 32, 'From one side', { anchor: 'start', bold: true, size: 22 }); row(50, 2, false)
  s.text(262, 148, 'shop? park? bank? doctor?', { c: 2 })
  s.line(10, 182, 590, 182, 0, { dash: true })
  s.text(10, 222, 'From both sides', { anchor: 'start', bold: true, size: 22 }); row(240, 3, true)
  s.arrow(262, 302, 262, 334, 3, { thick: true }).text(262, 366, 'bank: 0.901', { c: 3, bold: true, size: 23 })
  F.rk1_blank = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_1.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

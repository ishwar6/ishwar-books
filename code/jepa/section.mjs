// The picture at the top of /jepa: the architecture, and the stages around it.
// run: node code/jepa/section.mjs   (writes src/data/jepa-sketch.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const s = new Sketch(452, 'The JEPA architecture. What you see goes through an encoder and a predictor. What is hidden goes through a second encoder. The two meanings are compared. No picture is drawn again.')
s.box(4, 300, 200, 64, 1, ['what you see']).box(396, 300, 200, 64, 3, ['what is hidden'])
s.arrow(104, 294, 104, 250, 1, { thick: true }).arrow(496, 294, 496, 250, 3, { thick: true })
s.box(4, 182, 200, 64, 1, ['*encoder']).box(396, 182, 200, 64, 3, ['*encoder'])
s.arrow(104, 176, 104, 132, 1, { thick: true }).arrow(496, 176, 496, 104, 3, { thick: true })
s.box(4, 64, 200, 64, 2, ['*predictor'])
s.arrow(208, 92, 262, 78, 2, { thick: true }).arrow(440, 78, 380, 78, 3, { thick: true })
s.box(266, 46, 110, 64, 4, ['*same', 'meaning?'])
s.text(496, 84, 'its meaning', { c: 3, bold: true }).text(104, 42, 'a guess of the meaning', { c: 2, bold: true })
s.text(300, 406, 'nobody draws the hidden part again', { bold: true, size: 21 })
s.text(300, 438, 'the guess is made in the space of meaning', { c: 'q' })
fs.writeFileSync('src/data/jepa-sketch.json', JSON.stringify({ svg: s.svg() }))

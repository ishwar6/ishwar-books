// Whiteboard sketches of Part 5. Usage: node code/papers/deepseek-v41/sketches_5.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk5_life', 300, 'Two kinds of memory and how long they are useful. Global memory for three days. A window only for minutes.', (s) => {
  s.arrow(30, 236, 575, 236, 0).text(90, 270, 'minutes', { size: 20 }).text(520, 270, '72 hours', { size: 20 })
  s.box(40, 40, 520, 60, 1, ['*global memory: useful for days']).box(40, 138, 96, 60, 2, ['*window'], { hatch: false })
  s.text(372, 166, 'then nobody asks for it again', { size: 21 }).arrow(210, 168, 144, 168, 0)
})
draw('rk5_replay', 340, 'The old text on the left, new text on the right. The last 128 old tokens are read again. They only rebuild the windows. The new text makes both kinds of memory.', (s) => {
  s.box(20, 40, 250, 64, 1, ['*old text', 'global memory is saved'], { size: 20 }).box(276, 40, 110, 64, 2, ['*last 128'], { hatch: true }).box(392, 40, 188, 64, 3, ['*new text'])
  s.arrow(331, 108, 331, 168, 2).arrow(486, 108, 486, 168, 3)
  s.box(236, 174, 150, 74, 2, ['only', 'windows']).box(404, 174, 176, 74, 3, ['windows and', 'global memory']).text(118, 206, 'stays on disk,', { size: 20 }).text(118, 234, 'never written again', { size: 20 })
  s.text(300, 310, 'read again: 128 tokens, not 5,120', { size: 23, bold: true })
})
draw('rk5_cut', 280, 'A question at place 105 normally looks at four places. Close to the start of the replay it sees fewer, because nothing before the start exists.', (s) => {
  for (let i = 0; i < 8; i++) s.box(30 + i * 68, 90, 60, 56, i < 2 ? 0 : i === 3 || i === 2 ? 2 : 0, [`${98 + i}`], { size: 21, hatch: i < 2 })
  s.line(162, 60, 162, 190, 'bad').text(162, 42, 'replay starts', { size: 20 })
  s.arrow(264, 196, 200, 156, 2).text(300, 222, '101 sees only 100 and 101', { size: 21, c: 2 }).text(96, 182, 'not there', { size: 20 })
  s.text(300, 262, 'a full window would also have 98 and 99', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

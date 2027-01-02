// Whiteboard sketches of Part 1. Usage: node code/papers/deepseek-v41/sketches_1.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk1_steps', 300, 'Three stairs going down. 3,514 bytes in V4-Flash. 1,630 bytes with the new plan of lists. 890 bytes when the numbers also have 4 bits.', (s) => {
  s.box(20, 40, 170, 220, 2, ['*3,514', 'bytes', '~V4-Flash']).box(215, 148, 170, 112, 4, ['*1,630', 'bytes'], {}).box(410, 200, 170, 60, 3, ['*890 bytes'], { hatch: false })
  s.arrow(196, 70, 300, 140, 0, { bend: -18 }).text(330, 66, 'a new plan', { size: 21 }).text(330, 94, '2.2 times less', { size: 20, c: 4 })
  s.arrow(392, 160, 490, 194, 0, { bend: -12 }).text(494, 132, '4-bit numbers', { size: 21 }).text(494, 160, '1.8 times less', { size: 20, c: 3 })
  s.text(300, 290, 'for each token of the text', { size: 20 })
})
draw('rk1_disk', 290, 'What lies on disk. In V4: half global memory, half windows. In V4.1: the windows are gone and the global memory is a quarter. One eighth is left.', (s) => {
  s.text(130, 74, 'V4', { size: 23, bold: true }).box(170, 36, 200, 66, 2, ['global']).box(374, 36, 200, 66, 4, ['windows'])
  s.text(110, 194, 'V4.1', { size: 23, bold: true }).box(170, 156, 50, 66, 3, [], { hatch: true }).text(245, 196, '1/8', { size: 24, bold: true, c: 3 })
  s.arrow(270, 108, 198, 150, 3).text(330, 140, 'to a quarter', { size: 20 }).arrow(474, 108, 474, 168, 'bad').text(474, 198, 'not stored', { size: 20 })
  s.text(300, 268, '1/2 × 1/4 = 1/8', { size: 23, bold: true })
})
fs.writeFileSync(new URL('./results/sketches_1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

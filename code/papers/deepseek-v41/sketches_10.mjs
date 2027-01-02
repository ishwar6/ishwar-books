// Whiteboard sketches of Part 10. Usage: node code/papers/deepseek-v41/sketches_10.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk10_epd', 320, 'Three groups of machines. One turns pictures into tokens, one reads, one writes. Each group can grow alone.', (s) => {
  s.box(20, 96, 160, 90, 2, ['*pictures', 'to tokens']).box(220, 60, 160, 160, 1, ['*reading', 'lower half,', 'many tokens']).box(420, 96, 160, 90, 3, ['*writing', 'one by one'])
  s.arrow(184, 140, 216, 140, 0).arrow(384, 140, 416, 140, 0).text(400, 46, 'the memory moves', { size: 20 }).arrow(400, 56, 400, 126, 0, { dash: true })
  s.text(300, 264, 'many long files today? add machines to the middle', { size: 21 }).text(300, 298, 'the others stay as they are', { size: 20 })
})
draw('rk10_race', 270, 'Two conveyor belts for one token. Loading takes a third of a microsecond, training 96. Loading is always finished first.', (s) => {
  s.text(90, 74, 'load', { size: 22, bold: true }).box(160, 48, 24, 40, 3, []).text(300, 76, '0.34 microseconds', { size: 21, c: 3 })
  s.text(90, 164, 'train', { size: 22, bold: true }).box(160, 138, 420, 40, 2, ['96 microseconds'], { size: 21 })
  s.text(300, 232, 'twice as many tokens? both total times double', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_10.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

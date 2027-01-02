// The pictures of the one-page summary: one new sketch of the whole system, and sketches of the parts that it shows again.
// Usage: node code/papers/deepseek-v41/sketches_s.mjs   (run the sketches of the parts first)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const here = (p) => new URL(p, import.meta.url), F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rks_whole', 760, 'The whole system. New text enters at the bottom and climbs the lower half of 20 layers, helped by the phone book. The lower half fills three lists and the one list of the upper half. Only the last 128 tokens go on to the upper half, which writes the answer, with a helper that guesses. The four lists are saved on disk, the windows only in main memory for minutes.', (s) => {
  s.box(20, 690, 250, 54, 0, ['1,000 new tokens']).arrow(145, 686, 145, 644, 0)
  s.box(20, 450, 250, 190, 3, ['*lower half', '20 layers', 'reads every token'], { size: 21 })
  s.box(20, 150, 250, 190, 2, ['*upper half', '20 layers', 'only for writing and', 'the last 128 tokens'], { size: 20 })
  s.arrow(70, 446, 70, 346, 0, { dash: true }).text(88, 404, 'the last 128', { size: 20, anchor: 'start' })
  s.arrow(145, 146, 145, 82, 0).box(20, 22, 250, 56, 0, ['*the answer'])
  s.box(350, 22, 230, 56, 4, ['helper: 5 guesses']).arrow(346, 50, 276, 50, 4)
  s.box(350, 150, 230, 76, 1, ['*1 list', 'for the upper half'], { size: 20 }).arrow(346, 188, 276, 188, 1).text(311, 172, 'look', { size: 19.5 })
  s.arrow(274, 462, 440, 232, 3, { bend: 24 }).text(330, 330, 'Idea 1', { size: 20, c: 3, bold: true })
  s.box(350, 450, 230, 76, 1, ['*3 lists', 'for the lower half'], { size: 20 }).arrow(276, 490, 346, 490, 1).text(311, 474, 'fill', { size: 19.5 })
  s.box(350, 582, 230, 56, 4, ['phone book']).arrow(346, 610, 276, 610, 4)
  s.box(440, 272, 140, 130, 0, ['*disk', '4 lists', '4-bit', 'numbers'], { size: 20 }).arrow(530, 230, 530, 268, 1).arrow(530, 446, 530, 406, 1)
  s.text(440, 690, 'windows: main memory,', { size: 20 }).text(440, 716, 'a few minutes, then', { size: 20 }).text(440, 742, 'made again', { size: 20 })
})
for (const [file, key] of [['3', 'rk3_who'], ['1', 'rk1_disk'], ['6', 'rk6_bits'], ['7', 'rk7_wait'], ['13', 'rk13_tail']]) F[key] = JSON.parse(fs.readFileSync(here(`./results/sketches_${file}.json`), 'utf8'))[key]
fs.writeFileSync(here('./results/sketches_s.json'), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

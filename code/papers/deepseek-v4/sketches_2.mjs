// Whiteboard sketches of Part 2. Usage: node code/papers/deepseek-v4/sketches_2.mjs   (writes results/sketches_2.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk2_floor', 400, 'One floor of the building. A token enters at the bottom. First it visits the archive, attention, and looks back at earlier tokens. Then it visits six of 384 advisers and one adviser whom everybody visits. Then it goes up to the next floor.', (s) => {
  s.line(66, 384, 66, 26, 0, { thick: true }).head(66, 26, -Math.PI / 2, 0)
  s.text(84, 34, 'up to the next floor', { size: 20, anchor: 'start' })
  s.circle(66, 340, 34, 2).text(96, 347, 'one token', { size: 20, anchor: 'start', c: 2 })
  s.box(150, 232, 420, 72, 1, ['*the archive (attention)', 'what did the earlier tokens say?'], { size: 20 })
  s.arrow(70, 278, 144, 278, 1, { thick: true }).arrow(146, 252, 72, 252, 1, { thick: true })
  s.box(150, 72, 420, 126, 3, [], {})
  s.text(360, 102, 'the advisers (experts)', { size: 20, bold: true })
  for (let i = 0; i < 14; i++) { const on = [1, 3, 6, 7, 10, 12].includes(i); s.circle(176 + i * 28, 132, 20, on ? 3 : 0) }
  s.text(360, 180, 'visit 6 of 384, and 1 for everybody', { size: 20 })
  s.arrow(70, 148, 144, 148, 3, { thick: true }).arrow(146, 120, 72, 120, 3, { thick: true })
})
draw('rk2_hash', 360, 'Two ways to choose experts. V4-Flash. In layer 0 a fixed table maps token 3077 to the experts 5, 35, 55, 133, 173 and 233. Layers 0, 1 and 2 each have their own table. In the later layers, 256 scores depend on the text. A small correction is added, and the six highest are chosen.', (s) => {
  s.text(150, 34, 'V4-Flash, layer 0', { size: 22, bold: true, c: 4 }).text(450, 34, 'layers 3 to 42', { size: 22, bold: true, c: 3 }).line(300, 14, 300, 318, 0, { dash: true })
  s.box(70, 58, 160, 50, 0, ['token 3077']).arrow(150, 112, 150, 142, 4, { thick: true }).box(70, 148, 160, 50, 4, ['fixed table']).arrow(150, 202, 150, 232, 4, { thick: true })
  s.text(150, 258, '5, 35, 55, 133, 173, 233', { size: 20 }).text(150, 300, 'always the same six', { size: 20, c: 4 })
  s.box(350, 58, 200, 50, 0, ['token in its text']).arrow(450, 112, 450, 142, 3, { thick: true }).box(370, 148, 160, 50, 3, ['256 scores']).arrow(450, 202, 450, 232, 3, { thick: true })
  s.text(450, 258, 'six highest, after a correction', { size: 20 }).text(450, 300, 'depends on the text', { size: 20, c: 3 })
  s.text(300, 346, 'Layers 0, 1 and 2 each have their own fixed table.', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

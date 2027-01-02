// Whiteboard sketches of Part 5. Usage: node code/papers/deepseek-v4/sketches_5.mjs   (writes results/sketches_5.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk5_month', 330, 'An illustration. Left: a green card, one for every 4 pages, still has the line about the key. Right: a violet card, one for every 128 pages, has lost it.', (s) => {
  s.text(150, 34, 'one card per 4 pages', { size: 22, bold: true, c: 3 }).text(450, 34, 'one card per 128 pages', { size: 22, bold: true, c: 4 }).line(300, 14, 300, 316, 0, { dash: true })
  s.box(36, 60, 228, 150, 3, [], { r: 8 }); ['met Tom at the lake', 'rain in the evening', 'lent Tom the key', 'soup for dinner'].forEach((t, i) => s.text(150, 92 + i * 33, t, { size: 20 }))
  s.box(336, 60, 228, 150, 4, [], { r: 8 }); ['the summer', 'at the lake,', 'often with Tom'].forEach((t, i) => s.text(450, 104 + i * 36, t, { size: 22 }))
  s.text(150, 252, 'where is the key?', { size: 20 }).tick(150, 284, 26, 3).text(450, 252, 'where is the key?', { size: 20 }).cross(450, 284, 22)
})
draw('rk5_sink', 330, 'A head with two cards that do not fit. Without a sink each card gets 0.5. With a sink of 2 each card gets 0.11, and the sink gets 0.79.', (s) => {
  s.text(150, 34, 'without a sink', { size: 22, bold: true }).text(450, 34, 'with a sink', { size: 22, bold: true, c: 3 }).line(300, 14, 300, 316, 0, { dash: true })
  s.box(90, 56, 120, 46, 0, ['a question']).box(390, 56, 120, 46, 0, ['a question'])
  s.arrow(130, 108, 84, 186, 'bad', { thick: true }).arrow(170, 108, 216, 186, 'bad', { thick: true })
  s.box(30, 192, 104, 50, 0, ['card 1']).box(166, 192, 104, 50, 0, ['card 2'])
  s.text(82, 270, '0.5', { size: 22, bold: true }).text(218, 270, '0.5', { size: 22, bold: true }).text(150, 304, 'noise gets in', { size: 20, c: 'bad' })
  s.arrow(420, 108, 360, 186, 0).arrow(450, 108, 450, 186, 0).arrow(480, 108, 542, 186, 3, { thick: true })
  s.box(318, 192, 80, 50, 0, ['card 1'], { size: 20 }).box(410, 192, 80, 50, 0, ['card 2'], { size: 20 }).box(504, 192, 80, 50, 3, ['sink'])
  s.text(358, 270, '0.11', { size: 22, bold: true }).text(450, 270, '0.11', { size: 22, bold: true }).text(544, 270, '0.79', { size: 22, bold: true, c: 3 }).text(450, 304, 'the head stays quiet', { size: 20, c: 3 })
})
fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

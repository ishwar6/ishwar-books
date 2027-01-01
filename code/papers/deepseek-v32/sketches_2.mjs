// Whiteboard sketches of Part 2. Usage: node code/papers/deepseek-v32/sketches_2.mjs   (writes results/sketches_2.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk2_price', 300, 'The price for one earlier token. A full read is a long row of 17 blocks, 139,264 multiply-adds. A score is one block, 8,192 multiply-adds.', (s) => {
  s.text(16, 36, 'read one token in full', { size: 22, bold: true, anchor: 'start', c: 2 })
  for (let i = 0; i < 17; i++) s.box(16 + i * 33.4, 54, 29, 52, 2, [], { r: 3, hatch: true })
  s.text(584, 138, '139,264 multiply-adds', { size: 20, anchor: 'end' })
  s.text(16, 188, 'give it a score', { size: 22, bold: true, anchor: 'start', c: 1 })
  s.box(16, 206, 29, 52, 1, [], { r: 3, hatch: true })
  s.text(62, 239, '8,192 multiply-adds', { size: 20, anchor: 'start' })
  s.text(584, 239, '17 times less', { size: 23, bold: true, anchor: 'end', c: 1 })
})
draw('rk2_votes', 420, 'Two judges score three words. The judge who asks can it hold things gives teapot 3, silver and the word and nothing. The judge who asks does it describe the key gives silver 2 and the others nothing. With trust 2 and 1, teapot gets 6, silver 2, and gets 0.', (s) => {
  s.box(14, 60, 190, 92, 1, ['*head 1', 'can it hold things?'], { size: 19.5 }).box(14, 226, 190, 92, 4, ['*head 2', 'does it describe', 'the key?'], { size: 19.5 })
  s.text(109, 182, 'trust: 2', { size: 21, bold: true, c: 1 }).text(109, 348, 'trust: 1', { size: 21, bold: true, c: 4 })
  const w = [['teapot', 40, 6], ['silver', 160, 2], ['and', 280, 0]]
  w.forEach(([t, y, v]) => { s.box(360, y, 110, 64, 0, [`*${t}`]); s.text(534, y + 41, String(v), { size: 32, bold: true, c: v ? 3 : 'bad' }) })
  s.text(534, 26, 'score', { size: 20, bold: true })
  s.arrow(208, 100, 354, 72, 1, { thick: true }).text(280, 70, '+3', { size: 21, bold: true, c: 1 })
  s.arrow(208, 268, 354, 200, 4, { thick: true }).text(268, 214, '+2', { size: 21, bold: true, c: 4 })
  s.text(110, 396, '2 × 3 = 6', { size: 21, c: 1 }).text(300, 396, '1 × 2 = 2', { size: 21, c: 4 }).text(490, 396, 'no votes: 0', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

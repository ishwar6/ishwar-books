// Whiteboard sketches of Part 4. Usage: node code/papers/deepseek-v4/sketches_4.mjs   (writes results/sketches_4.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk4_overlap', 330, 'Twelve tokens in three blocks of four. Card 1 is made from its own block only. Each later card is made from its own block and from the block before it.', (s) => {
  const c = [1, 2, 3]
  for (let b = 0; b < 3; b++) for (let i = 0; i < 4; i++) s.box(22 + b * 190 + i * 42, 48, 36, 46, c[b], [String(b * 4 + i + 1)], { r: 4, size: 20 })
  s.text(300, 28, 'tokens', { size: 21, bold: true })
  for (let b = 0; b < 3; b++) {
    s.box(40 + b * 190, 214, 126, 56, c[b], [`card ${b + 1}`], { r: 6 })
    s.arrow(103 + b * 190, 100, 103 + b * 190, 208, c[b], { thick: true })
    if (b) s.arrow(126 + (b - 1) * 190, 100, 66 + b * 190, 208, c[b - 1])
  }
  s.text(300, 306, 'own block (thick) and the block before (thin)', { size: 20 })
})
draw('rk4_perslot', 320, 'A card has several lines. For each line, the weights of the four pages are different. One line takes the place from page 1, another takes the name from page 3.', (s) => {
  const what = ['place', 'weather', 'name', 'meal']
  for (let i = 0; i < 4; i++) s.box(20, 44 + i * 66, 130, 50, [2, 0, 4, 0][i], [`page ${i + 1}`], { r: 4 })
  s.box(380, 44, 200, 248, 3, [], { r: 8 }); s.text(480, 74, 'the card', { size: 22, bold: true, c: 3 })
  for (let i = 0; i < 4; i++) s.text(480, 120 + i * 46, `line ${i + 1}: ${what[i]}`, { size: 20 }).line(400, 132 + i * 46, 560, 132 + i * 46, 0)
  s.arrow(154, 69, 394, 114, 2, { thick: true }).arrow(154, 201, 394, 208, 4, { thick: true })
  s.text(262, 72, 'mostly page 1', { size: 20, c: 2 }).text(262, 186, 'mostly page 3', { size: 20, c: 4 })
})
draw('rk4_see', 384, 'Token 10 asks. It sees two finished cards: card 1 from the tokens 1 to 4, and card 2 from the tokens 1 to 8. Through the window, it also sees the tokens 1 to 10 directly, itself included. Tokens 9 and 10 have no card yet.', (s) => {
  s.text(300, 30, 'finished cards', { size: 21, bold: true, c: 3 })
  s.box(50, 46, 200, 62, 3, ['card 1', 'tokens 1 to 4'], { size: 20 }).box(350, 46, 200, 62, 3, ['card 2', 'tokens 1 to 8'], { size: 20 })
  s.box(205, 158, 190, 50, 2, ['token 10 asks'])
  s.arrow(240, 154, 168, 114, 3).arrow(360, 154, 432, 114, 3).arrow(300, 212, 300, 250, 1, { thick: true })
  s.box(14, 256, 572, 66, 1, [], { r: 8, dash: true })
  for (let i = 0; i < 10; i++) s.box(24 + i * 56, 266, 48, 46, i === 9 ? 2 : i === 8 ? 1 : 0, [String(i + 1)], { r: 4 })
  s.text(200, 352, 'the window: tokens 1 to 10, in full', { size: 20, c: 1 }).text(520, 352, 'no card yet', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

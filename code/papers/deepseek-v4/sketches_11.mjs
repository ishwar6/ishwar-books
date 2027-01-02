// Whiteboard sketches of Part 11. Usage: node code/papers/deepseek-v4/sketches_11.mjs   (writes results/sketches_11.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk11_school', 290, 'One student in the middle writes its own homework. A maths teacher, a coding teacher and a writing teacher each correct the pages of their own subject.', (s) => {
  const t = [['maths teacher', 20, 2], ['coding teacher', 110, 3], ['writing teacher', 200, 4]]
  s.box(20, 100, 190, 74, 1, ['one student,', 'own homework'], { size: 21 })
  for (const [n, y, c] of t) { s.box(380, y, 200, 52, c, [n], { size: 21 }); s.arrow(376, y + 26, 216, 120 + (y - 20) / 6, c) }
  s.text(115, 210, 'each page goes to', { size: 20 }).text(115, 236, 'the right teacher', { size: 20 })
})
draw('rk11_mark', 290, 'Two ways to correct. One teacher marks only the word that was written. The other writes a score next to every possible word.', (s) => {
  s.text(150, 34, 'one word', { size: 22, bold: true, c: 'bad' }).text(450, 34, 'the whole list', { size: 22, bold: true, c: 3 })
  s.box(60, 110, 180, 52, 'bad', ['"cat": too rare']); s.text(150, 200, 'and the others?', { size: 20, c: 'bad' })
  for (const [i, t] of ['"cat": too rare', '"dog": too often', '"bird": too often'].entries()) s.box(345, 60 + i * 62, 210, 48, 3, [t], { size: 20 })
  s.text(450, 268, 'every token is compared', { size: 20, c: 3 })
})
fs.writeFileSync(new URL('./results/sketches_11.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

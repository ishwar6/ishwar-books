// Whiteboard sketches of Part 8. Usage: node code/papers/deepseek-v32/sketches_8.mjs   (writes results/sketches_8.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk8_call', 380, 'A tool call in four steps. The model writes a request, read the diary for Monday. A normal program runs it. The result goes back into the text. The model reads the text and goes on.', (s) => {
  s.box(20, 40, 210, 96, 1, ['*the model', 'only writes text'], { size: 20 })
  s.box(370, 40, 210, 96, 2, ['*a program', 'does the work'], { size: 20 })
  s.arrow(236, 70, 364, 70, 1, { thick: true }).text(300, 54, '1. read_diary', { size: 20, bold: true, c: 1 })
  s.box(120, 214, 360, 76, 3, ['"Hid the key in the blue teapot."'], { size: 20, hatch: false })
  s.arrow(474, 142, 430, 208, 2, { thick: true }).text(520, 186, '2. result', { size: 20, bold: true, c: 2 })
  s.arrow(170, 208, 126, 142, 3, { thick: true }).text(76, 186, '3. reads', { size: 20, bold: true, c: 3 })
  s.text(300, 324, 'The result is added to the text. The model', { size: 20 }).text(300, 352, 'reads it all, and asks again or answers.', { size: 20 })
})
draw('rk8_desk', 400, 'Two detectives with a notebook. The first tears the page out after every phone call and must think from the start again. The second keeps the notes until the case is closed, and then keeps only the facts.', (s) => {
  s.text(150, 34, 'the R1 rule', { size: 23, bold: true, c: 'bad' }).text(450, 34, 'the V3.2 rule', { size: 23, bold: true, c: 3 })
  s.line(300, 14, 300, 386, 0, { dash: true })
  const page = (x, y, l, c, o) => s.box(x, y, 210, 50, c, l, { size: 20, r: 6, ...o })
  page(45, 60, ['my plan'], 0, { dash: true }); s.line(50, 104, 250, 66, 'bad', { thick: true })
  page(45, 130, ['call 1: the diary'], 1); page(45, 200, ['*my plan, again'], 2, { hatch: true }); page(45, 270, ['call 2: the teapot'], 1)
  page(345, 60, ['my plan'], 3); page(345, 130, ['call 1: the diary'], 1); page(345, 200, ['one new thought'], 3); page(345, 270, ['call 2: the teapot'], 1)
  s.text(150, 356, 'thinks it all again', { size: 20, c: 'bad' }).text(450, 356, 'goes on from the notes', { size: 20, c: 3 })
})
draw('rk8_mix', 380, 'The model knows two habits from two kinds of data: think and then answer, and call tools and then answer. A new instruction asks for both at once: think, call, think, call, answer. It works only sometimes.', (s) => {
  s.box(16, 30, 250, 84, 1, ['*Table 6', 'think, then answer'], { size: 20 }).box(334, 30, 250, 84, 2, ['*Table 7', 'call tools, then answer'], { size: 20 })
  s.arrow(150, 120, 230, 168, 1, { thick: true }).arrow(450, 120, 370, 168, 2, { thick: true })
  s.box(60, 176, 480, 92, 3, ['*Table 8: one new instruction', 'think, call, think, call, answer'], { size: 20.5, hatch: true })
  s.arrow(300, 274, 300, 312, 0, { thick: true })
  s.text(300, 342, 'Works now and then. Practice with a', { size: 20 }).text(300, 368, 'score makes it a habit.', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

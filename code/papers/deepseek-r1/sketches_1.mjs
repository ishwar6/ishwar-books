// New whiteboard sketches of the pages of Part 1. Every number is on the page of its sketch.
// Usage: node code/papers/deepseek-r1/sketches_1.mjs   (writes results/sketches_1.json; the assembler reads it)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk1_votes', 420, 'Six bars for zero to five right samples out of five, each right with probability 0.6. The bars for 3, 4 and 5 right samples are 0.3456, 0.2592 and 0.0778. They win the vote and add up to 0.683.', (s) => {
  const p = [0.0102, 0.0768, 0.2304, 0.3456, 0.2592, 0.0778], base = 312, k = 620
  s.text(16, 34, 'the vote is lost', { size: 21, bold: true, anchor: 'start', c: 'bad' }).text(584, 34, 'the vote is won', { size: 21, bold: true, anchor: 'end', c: 3 })
  s.line(300, 16, 300, 356, 0, { dash: true })
  p.forEach((v, j) => {
    const x = 24 + j * 94
    s.box(x, base - v * k, 72, v * k, j > 2 ? 3 : 'bad', [], { r: 3 })
    if (j > 2) s.text(x + 36, base - v * k - 12, String(v), { size: 20, bold: true, c: 3 })
    s.text(x + 36, base + 32, String(j), { size: 21, bold: true })
  })
  s.line(14, base, 586, base, 0, { thick: true })
  s.text(300, 380, 'right samples out of 5', { size: 20 }).text(300, 408, 'the three green bars add up to 0.683', { size: 21, bold: true })
})

draw('rk1_cut', 330, 'One long bar made of four pieces: 0.783 for the token 18, 0.148 for 9, 0.064 for 16 and 0.005 for 2. A cut at 0.95 falls inside the third piece. That piece stays and the last one goes.', (s) => {
  const p = [0.783, 0.148, 0.064, 0.005], names = ['18', '9', '16', '2'], c = [1, 4, 3, 'bad'], x0 = 20, W = 560
  let x = x0
  s.text(20, 34, 'four tokens, end to end', { size: 21, bold: true, anchor: 'start' })
  p.forEach((v, i) => {
    const w = v * W
    s.box(x, 120, w, 74, c[i], i < 2 ? [`*${names[i]}`] : [], { r: 2, hatch: i === 2 })
    if (i < 2) s.text(x + w / 2, 224, String(v), { size: 20 })
    x += w
  })
  const cut = x0 + 0.95 * W
  s.line(cut, 78, cut, 206, 2, { thick: true }).text(cut + 6, 66, 'cut at 0.95', { size: 21, bold: true, c: 2, anchor: 'end' })
  s.arrow(500, 262, x0 + 0.965 * W, 200, 3).text(494, 278, '16 crosses the line: it stays', { size: 20, bold: true, c: 3, anchor: 'end' })
  s.arrow(576, 290, x0 + 0.9975 * W, 200, 'bad').text(560, 314, '2 comes after it: it goes', { size: 20, bold: true, c: 'bad', anchor: 'end' })
})

fs.writeFileSync(new URL('./results/sketches_1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

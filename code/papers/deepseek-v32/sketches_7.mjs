// Whiteboard sketches of Part 7. Usage: node code/papers/deepseek-v32/sketches_7.mjs   (writes results/sketches_7.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk7_stale', 380, 'Two reasons why the writer and the learner differ. One: answers are written once, then the model takes several update steps, so the later steps learn from an older self. Two: the answers are written by a fast inference program and read by a training program, and their numbers differ a little.', (s) => {
  s.text(16, 32, '1. The answers get old', { size: 22, bold: true, anchor: 'start', c: 2 })
  s.box(16, 58, 138, 66, 2, ['*answers', 'written once'])
  ;['step 1', 'step 2', 'step 3', 'step 4'].forEach((t, i) => {
    const x = 196 + i * 102
    s.box(x, 58 + i * 5, 84, 54, 1, [`*${t}`]); if (i < 3) s.arrow(x + 86, 86 + i * 5, x + 100, 88 + i * 5, 1)
  })
  s.arrow(156, 90, 192, 86, 2)
  s.text(584, 160, 'a changed model', { size: 20, c: 'bad', anchor: 'end' }).text(238, 144, 'same model', { size: 20, c: 3 })
  s.text(16, 222, '2. Two programs do the sums', { size: 22, bold: true, anchor: 'start', c: 4 })
  s.box(16, 244, 250, 66, 4, ['*inference program', 'writes: chance 0.301']).box(334, 244, 250, 66, 1, ['*training program', 'reads: chance 0.298'])
  s.text(300, 286, '≠', { size: 34, bold: true, c: 'bad' })
  s.text(300, 356, 'same words, same weights, other numbers', { size: 20 })
})
draw('rk7_flip', 416, 'A router with four experts uses the best two. While sampling, expert 2 scores 1.3000 and expert 3 scores 1.2999, so experts 1 and 2 work. They say 1 and 3, and the output is +1.66. In training, expert 3 gets 0.0002 more, so experts 1 and 3 work and the output is 0.00.', (s) => {
  const half = (x0, title, scores, on, out, c) => {
    s.text(x0 + 168, 58, 'score', { size: 19.5 }).text(x0 + 242, 58, 'says', { size: 19.5 })
    s.text(x0 + 138, 30, title, { size: 22, bold: true })
    scores.forEach((v, i) => {
      const y = 70 + i * 62, use = on.includes(i)
      s.box(x0, y, 116, 48, use ? 3 : 0, [`*expert ${i + 1}`], { hatch: use })
      s.text(x0 + 242, y + 32, ['1', '3', '-2', '0.5'][i], { size: 21, bold: use, c: use ? 3 : undefined })
      s.text(x0 + 130, y + 32, v, { size: 21, anchor: 'start', bold: i === 1 || i === 2, c: i === 1 || i === 2 ? 2 : undefined })
    })
    s.text(x0 + 138, 354, `output ${out}`, { size: 24, bold: true, c })
  }
  half(8, 'while writing', ['2.0000', '1.3000', '1.2999', '0.5000'], [0, 1], '+1.66', 3)
  half(324, 'in training', ['2.0000', '1.3000', '1.3001', '0.5000'], [0, 2], '0.00', 'bad')
  s.line(300, 44, 300, 362, 0, { dash: true })
  s.text(300, 398, 'a nudge of 0.0002, and another expert works', { size: 20.5 })
})
draw('rk7_cut', 400, 'Top-p 0.8 keeps teapot, 0.50, and cup, 0.30, and cuts box, 0.12, and the French word theiere, 0.08. The sampler stretches the two that stay to 0.625 and 0.375. If the training side forgets the cut it compares 0.50 with 0.625 and gets 0.8, although nothing changed.', (s) => {
  s.text(16, 30, 'the model says', { size: 21, bold: true, anchor: 'start' })
  const bar = (x, y, w, c, lines, o) => s.box(x, y, w, 62, c, lines, { r: 6, ...o })
  bar(16, 46, 284, 1, ['*teapot', '0.50']); bar(300, 46, 170, 2, ['*cup', '0.30']); bar(470, 46, 68, 0, ['box', '0.12'], { size: 19.5 }); bar(538, 46, 46, 0, [])
  s.line(470, 36, 470, 122, 'bad', { thick: true }).text(462, 140, 'cut at top-p 0.8', { size: 20, bold: true, c: 'bad', anchor: 'end' })
  s.arrow(561, 158, 561, 112, 0).text(584, 180, 'théière 0.08', { size: 19.5, anchor: 'end' })
  s.text(16, 196, 'the sampler draws from', { size: 21, bold: true, anchor: 'start' })
  bar(16, 212, 355, 1, ['*teapot', '0.625'], { hatch: true }); bar(371, 212, 213, 2, ['*cup', '0.375'], { hatch: true })
  s.text(16, 322, 'forget the cut:  0.50 / 0.625 = 0.8', { size: 21, anchor: 'start', c: 'bad', bold: true }).cross(566, 316)
  s.text(16, 366, 'keep the cut:  0.625 / 0.625 = 1', { size: 21, anchor: 'start', c: 3, bold: true }).tick(562, 360)
})
fs.writeFileSync(new URL('./results/sketches_7.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

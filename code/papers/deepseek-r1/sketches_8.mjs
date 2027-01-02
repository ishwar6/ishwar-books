// The newer whiteboard sketches of Part 8 (three pages). Every number is on the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches_8.mjs   (writes results/sketches_8.json, read by assemble.py)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// a path
draw('rk8_path', 400, 'A winding path with three stops. Stop 1: prompt, samples, rewards, you are here. Stop 2: the loss and its tests. Stop 3: training on a laptop.', (s) => {
  s.curve([[96, 82], [250, 58], [400, 84], [478, 152]], 0, { dash: true, thick: true }).curve([[480, 200], [400, 252], [180, 256], [96, 300], [200, 348], [394, 341]], 0, { dash: true, thick: true })
  s.circle(70, 86, 46, 3, '1', 24).circle(494, 176, 46, 1, '2', 24).circle(420, 340, 46, 2, '3', 24)
  s.text(104, 118, 'a question becomes', { anchor: 'start', size: 21, bold: true }).text(104, 146, '8 answers with a score', { anchor: 'start', size: 21, bold: true })
  s.text(70, 34, 'you are here', { size: 20, c: 3, bold: true })
  s.text(450, 176, 'the scores', { anchor: 'end', size: 21, bold: true }).text(450, 204, 'become a loss', { anchor: 'end', size: 21, bold: true })
  s.text(452, 326, 'a laptop', { anchor: 'start', size: 21, bold: true }).text(452, 354, 'trains it', { anchor: 'start', size: 21, bold: true })
})

// a fan-out, twice
draw('rk8_groups', 400, 'Two questions, each with eight answers. On the left all eight fail the format check and there is no push. On the right three pass and five fail, so good and bad answers can be compared.', (s) => {
  const fan = (x, pass, c, title, a, b) => {
    s.box(x + 60, 14, 150, 48, 0, [title])
    for (let i = 0; i < 8; i++) {
      const cx = x + 18 + i * 33.5, ok = pass.includes(i)
      s.line(x + 135, 66, cx, 140, 0)
      s.circle(cx, 160, 29, ok ? 3 : 'bad')
      if (ok) s.tick(cx, 160, 6); else s.cross(cx, 160, 5)
    }
    s.box(x + 10, 226, 250, 88, c, [`*${a}`, b], { hatch: c === 3 })
    s.arrow(x + 135, 184, x + 135, 220, 0)
  }
  fan(8, [], 0, 'question A', 'all equal', 'nothing to push')
  fan(322, [1, 4, 6], 3, 'question B', '3 pass, 5 fail', 'good goes up')
  s.line(300, 14, 300, 316, 0, { dash: true })
  s.text(300, 356, 'the reward signal comes from differences', { size: 21, bold: true }).text(300, 384, 'inside one group', { size: 21, bold: true })
})

// a table with marked cells
draw('rk8_mask', 360, 'A table with three rows and seven columns. Row one has 5 written tokens and 2 padding places, row two 3 and 4, row three 7 and 0. Written tokens hold a 1, padding holds a 0.', (s) => {
  const rows = [['answer 1', 5], ['answer 2', 3], ['answer 3', 7]]
  s.text(340, 30, 'the mask', { size: 23, bold: true })
  rows.forEach(([name, n], i) => {
    const y = 50 + i * 72
    s.text(16, y + 36, name, { anchor: 'start', size: 21, bold: true })
    for (let t = 0; t < 7; t++) s.box(116 + t * 56, y, 48, 54, t < n ? 3 : 0, [t < n ? '*1' : '0'], { r: 6, dash: t >= n })
    s.text(514, y + 36, `sum ${n}`, { anchor: 'start', size: 21 })
  })
  s.box(80, 288, 26, 26, 3, [], { r: 5 }).text(116, 308, 'the model wrote it', { anchor: 'start', size: 20 })
  s.box(330, 288, 26, 26, 0, [], { r: 5, dash: true }).text(366, 308, 'padding, never counts', { anchor: 'start', size: 20 })
  s.text(300, 346, 'the sum of a row is the length of the answer', { size: 19.5, c: 'q' })
})

// two forces on one block
draw('rk8_tug', 360, 'A block, one token, on a line. A thick arrow to the right, the reward, 1.4359. A tiny arrow to the left, the KL term, 0.0036. A note: a clipped token loses the big arrow.', (s) => {
  s.text(300, 32, 'one token, two forces', { size: 23, bold: true })
  s.line(24, 178, 576, 178, 0, { thick: true })
  s.box(170, 104, 110, 70, 1, ['*token'], { size: 22 })
  s.arrow(286, 126, 560, 126, 3, { thick: true }).arrow(286, 132, 560, 132, 3, { thick: true }).arrow(286, 138, 560, 138, 3, { thick: true })
  s.text(424, 78, 'reward: 1.4359', { size: 22, bold: true, c: 3 }).text(424, 106, 'more likely', { size: 20 })
  s.arrow(164, 138, 138, 138, 2)
  s.text(84, 78, 'KL: 0.0036', { size: 22, bold: true, c: 2 }).text(84, 106, 'pulls back', { size: 20 })
  s.text(40, 208, 'the reference', { anchor: 'start', size: 19.5, c: 'q' })
  s.box(60, 238, 480, 90, 0, ['*clipped token:', 'the big arrow is gone, the small one stays'], { dash: true })
})

// a time line with heights
draw('rk8_dip', 430, 'Three moments. When the token was written its probability was 0.325. After step 1 it was about 0.00001. After step 2 it was 0.198. A bracket marks the last two: the ratio is about 23,000.', (s) => {
  const X = [110, 300, 490], base = 286, H = [0.325, 0.00000856, 0.198].map((p) => p * 640)
  s.text(300, 32, 'how likely is the word "First"?', { size: 23, bold: true })
  s.line(30, base, 570, base, 0, { thick: true })
  s.box(X[0] - 38, base - H[0], 76, H[0], 1, [], { r: 4 }).box(X[2] - 38, base - H[2], 76, H[2], 1, [], { r: 4 })
  s.line(X[1] - 38, base - 3, X[1] + 38, base - 3, 'bad', { thick: true })
  s.text(X[0], base - H[0] - 12, '0.325', { size: 22, bold: true }).text(X[1], base - 18, 'about 0.00001', { size: 21, bold: true, c: 'bad' }).text(X[2], base - H[2] - 12, '0.198', { size: 22, bold: true })
  s.text(X[0], base + 30, 'written', { size: 20 }).text(X[1], base + 30, 'after step 1', { size: 20 }).text(X[2], base + 30, 'after step 2', { size: 20 })
  s.line(X[1], base + 46, X[1], base + 62, 2).line(X[1], base + 62, X[2], base + 62, 2, { thick: true }).line(X[2], base + 62, X[2], base + 46, 2)
  s.text((X[1] + X[2]) / 2, base + 94, 'this ratio is about 23,000', { size: 21, bold: true, c: 2 })
  s.text(300, base + 130, 'the clip does not limit it, because the advantage is negative', { size: 19.5, c: 'q' })
})

// pairs of bars, each pair to scale
draw('rk8_scale', 462, 'Four pairs of bars, R1-Zero and our run. Rollouts 650 and 122. Optimiser steps 10,400 and 244. Answers in one rollout 8,192 and 32. Token limit for one answer 32,768 before step 8,200 and 300; R1-Zero then allowed 65,536.', (s) => {
  s.box(150, 10, 24, 24, 1, [], { r: 5 }).text(184, 30, 'R1-Zero', { anchor: 'start', size: 20, bold: true }).box(340, 10, 24, 24, 2, [], { r: 5 }).text(374, 30, 'ours', { anchor: 'start', size: 20, bold: true })
  const rows = [['rollouts', 650, 122], ['optimiser steps', 10400, 244], ['answers in one rollout', 8192, 32], ['token limit before step 8,200', 32768, 300]]
  rows.forEach(([name, a, b], i) => {
    const y = 72 + i * 90, w = Math.max(4, 440 * b / a)
    s.text(20, y, name, { anchor: 'start', size: 20, bold: true })
    s.box(20, y + 10, 440, 22, 1, [], { r: 3 }).text(474, y + 28, a.toLocaleString('en-US'), { anchor: 'start', size: 20 })
    s.box(20, y + 38, w, 18, 2, [], { r: 2 }).text(34 + w, y + 54, String(b), { anchor: 'start', size: 20 })
  })
  s.text(20, 440, 'R1-Zero then allowed 65,536 tokens for each answer', { anchor: 'start', size: 20, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_8.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches written')

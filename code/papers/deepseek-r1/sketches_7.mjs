// The newer whiteboard sketches of the source part7.md. Every number is in the text of the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches_7.mjs   (writes results/sketches_7.json; then run assemble.py 7)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk7_fork', 372, 'One path of greedy decoding forks at an early token. The old checkpoint goes one way and ends right. A new checkpoint flips one token, goes the other way and ends wrong.', (s) => {
  s.text(14, 34, 'greedy: one path for each model', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 150, 118, 64, 0, ['question'])
  s.arrow(136, 182, 198, 182, 0, { thick: true }).circle(224, 182, 44, 2)
  s.text(224, 246, 'one early', { size: 20 }).text(224, 272, 'token flips', { size: 20 })
  s.curve([[246, 172], [300, 110], [380, 92], [440, 92]], 3, { thick: true }).head(446, 92, 0, 3)
  s.curve([[246, 192], [300, 262], [380, 282], [440, 282]], 'bad', { thick: true, dash: true }).head(446, 282, 0, 'bad')
  s.text(344, 78, 'checkpoint 1', { size: 20 }).text(356, 318, 'checkpoint 2', { size: 20 })
  s.box(454, 60, 132, 64, 3, ['*right: 1']).box(454, 250, 132, 64, 'bad', ['*wrong: 0'])
  s.text(300, 360, 'two equal models, two very different scores', { size: 20, bold: true })
})

draw('rk7_two', 420, 'Two grids of 30 questions. Model A has a chance of 0.8 on every question: its error is 0.9 points. Model B always solves 24 questions and never solves 6: its error is 7.3 points.', (s) => {
  ;[[14, 'model A', 0], [320, 'model B', 1]].forEach(([x, t, b]) => {
    s.text(x + 132, 32, t, { size: 23, bold: true })
    for (let i = 0; i < 30; i++) {
      const cx = x + 22 + (i % 6) * 44, cy = 72 + Math.floor(i / 6) * 42, bad = b && [3, 8, 13, 16, 22, 29].includes(i)
      s.circle(cx, cy, 32, b ? (bad ? 'bad' : 3) : 1)
    }
  })
  s.text(146, 290, '0.8 on each one', { size: 20 }).text(452, 290, '24 always, 6 never', { size: 20 })
  s.box(24, 312, 244, 52, 1, ['*error: 0.9 points']).box(330, 312, 244, 52, 'bad', ['*error: 7.3 points'], { hatch: true })
  s.text(300, 404, 'both score 0.8, with 64 answers to each question', { size: 20 })
})

draw('rk7_vote', 400, 'Two curves of the chance that a vote is right against the number of votes. Both start at 0.4. With three equally common mistakes, 0.2 each, the curve climbs to 0.957 at 64 votes. With one mistake at 0.6 it falls to 0.054.', (s) => {
  const X = (k) => 70 + Math.log2(k) * 62, Y = (p) => 320 - p * 270
  s.line(60, Y(0), 470, Y(0), 0).line(60, Y(0), 60, Y(1), 0)
  ;[0, 0.5, 1].forEach((p) => s.text(50, Y(p) + 7, String(p), { size: 19.5, c: 'q', anchor: 'end' }))
  ;[1, 8, 64].forEach((k) => s.line(X(k), Y(0) - 6, X(k), Y(0) + 6, 0).text(X(k), Y(0) + 30, String(k), { size: 19.5, c: 'q' }))
  s.curve([[X(1), Y(0.4)], [X(5), Y(0.509)], [X(8), Y(0.58)], [X(16), Y(0.708)], [X(64), Y(0.957)]], 3, { thick: true })
  s.curve([[X(1), Y(0.4)], [X(5), Y(0.317)], [X(8), Y(0.29)], [X(16), Y(0.213)], [X(64), Y(0.054)]], 'bad', { thick: true, dash: true })
  s.circle(X(64), Y(0.957), 16, 3).circle(X(64), Y(0.054), 16, 'bad').circle(X(1), Y(0.4), 16, 0)
  s.text(X(1) + 14, Y(0.4) - 30, '0.4', { size: 20, bold: true })
  s.text(464, Y(0.957) + 7, '0.957', { size: 22, bold: true, c: 3, anchor: 'start' }).text(464, Y(0.957) + 36, '3 mistakes', { size: 20, anchor: 'start' }).text(464, Y(0.957) + 62, 'at 0.2 each', { size: 20, anchor: 'start' })
  s.text(464, Y(0.054) - 52, '1 mistake', { size: 20, anchor: 'start' }).text(464, Y(0.054) - 26, 'at 0.6', { size: 20, anchor: 'start' }).text(464, Y(0.054) + 6, '0.054', { size: 22, bold: true, c: 'bad', anchor: 'start' })
  s.text(256, 388, 'number of votes', { size: 20 })
})

draw('rk7_chain', 372, 'Three chains of steps. Ten steps at 0.95 give a score of 0.599. Nine steps at 0.95 and one at 0.1 give 0.063. Three hundred steps at 0.99 give 0.049.', (s) => {
  const row = (y, title, n, bad, small, score, c) => {
    s.text(14, y, title, { size: 20, bold: true, anchor: 'start' })
    for (let i = 0; i < n; i++) { const w = small ? 11 : 34, g = small ? 14.6 : 43; s.box(14 + i * g, y + 14, w, 36, i === bad ? 'bad' : small ? 1 : 3, i === bad ? ['*!'] : [], { r: 4 }) }
    s.arrow(446, y + 32, 478, y + 32, 0).text(534, y + 41, score, { size: 25, bold: true, c })
  }
  row(32, '10 steps, 0.95 each', 10, -1, false, '0.599', 3)
  row(138, 'one of them is bad: 0.1', 10, 6, false, '0.063', 'bad')
  row(244, '300 steps, 0.99 each', 29, -1, true, '0.049', 'bad')
  s.text(300, 350, 'multiply the steps: length alone lowers the score', { size: 20, bold: true })
})

draw('rk7_puct', 372, 'Three stacked bars drawn to scale. Branch 1: 0.2 found and a bonus of 0.224, together 0.424. Branch 2: 0.8 found and a bonus of 0.335, together 1.135. Branch 3: nothing found and a bonus of 0.447.', (s) => {
  const base = 288, k = 190
  s.text(14, 34, 'which branch next?', { size: 22, bold: true, anchor: 'start' })
  s.line(20, base, 420, base, 0, { thick: true })
  ;[['4 visits', 0.2, 0.224, '0.424'], ['1 visit', 0.8, 0.335, '1.135'], ['0 visits', 0, 0.447, '0.447']].forEach(([n, q, u, t], i) => {
    const x = 40 + i * 132, w = 92
    if (q) s.box(x, base - q * k, w, q * k, 1, ['*Q'], { r: 4 })
    s.box(x, base - (q + u) * k, w, u * k, 2, ['*U'], { r: 4, hatch: i === 1 })
    s.text(x + w / 2, base - (q + u) * k - 12, t, { size: 21, bold: true })
    s.text(x + w / 2, base + 28, `branch ${i + 1}`, { size: 20, bold: true }).text(x + w / 2, base + 54, n, { size: 19.5, c: 'q' })
  })
  s.box(436, 84, 34, 30, 2, [], { r: 4 }).text(480, 106, 'bonus', { size: 20, anchor: 'start' })
  s.box(436, 138, 34, 30, 1, [], { r: 4 }).text(480, 160, 'found', { size: 20, anchor: 'start' })
  s.text(512, 224, 'branch 2', { size: 21, bold: true }).text(512, 250, 'is next', { size: 21, bold: true })
})
fs.writeFileSync(new URL('./results/sketches_7.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

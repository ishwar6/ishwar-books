// The newer whiteboard sketches of Part 2 (GRPO). The older three (sk2_...) are in sketches.mjs: a cut-up equation, bars, a balance.
// These four: a staircase, steps along an answer, a zoom-in, a curve with its tangent. Every number is on the page of the sketch.
// Usage: node code/papers/deepseek-r1/sketches_2.mjs   (writes results/sketches_2.json; then run assemble.py 2)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a staircase: from the sum over all answers to a few samples
draw('rk2_moves', 440, 'Three steps down. Step one: the average reward, a sum over all answers of chance times reward. Step two: the reward is fixed, so the gradient acts on the chance, and the chance in front is gone. Step three: the log brings the chance back in front, so a few sampled answers are enough.', (s) => {
  const rows = [
    ['*chance × reward', '~summed over all answers', 0, 10],
    ['*reward × gradient of chance', '~the chance in front is gone', 'bad', 60],
    ['*chance × reward × gradient of log', '~the chance is back in front', 3, 110],
  ]
  rows.forEach(([a, b, c, x], i) => s.box(x, 12 + i * 122, i === 2 ? 480 : 440, 78, c, [a, b], { size: 22, hatch: i === 2 }))
  s.arrow(100, 94, 100, 130, 0).text(118, 119, 'move 1: the reward is a fixed number', { size: 19.5, anchor: 'start' })
  s.arrow(150, 216, 150, 252, 0).text(168, 241, 'move 2: the slope of a log', { size: 19.5, anchor: 'start' })
  s.arrow(350, 338, 350, 374, 3).text(350, 404, 'now a few sampled answers', { size: 21, bold: true }).text(350, 430, 'can stand for all of them', { size: 20 })
})

// 2. steps along one answer: the critic's guesses and their jumps
draw('rk2_critic', 430, 'The guesses of the critic along an answer of three tokens: 0.5, 0.6 and 0.3, then the final reward 1. The jumps are plus 0.1, minus 0.3 and plus 0.7. Together they go from 0.5 to 1, a rise of 0.5.', (s) => {
  const X = [50, 180, 310, 440], w = 100, Y = (v) => 330 - v * 250, v = [0.5, 0.6, 0.3, 1]
  s.line(30, 330, 580, 330, 0)
  v.forEach((g, i) => {
    s.line(X[i], Y(g), X[i] + w, Y(g), i === 3 ? 3 : 1, { thick: true })
    s.text(X[i] + w / 2, Y(g) + (i === 2 ? 28 : -12), g.toFixed(1), { bold: true, size: 22, c: i === 3 ? 3 : 1 })
    s.text(X[i] + w / 2, 358, ['token 1', 'token 2', 'token 3', 'reward'][i], { size: 19.5, c: 'q' })
  })
  ;[['+0.1', 3, 236, -8], ['−0.3', 'bad', 306, 0], ['+0.7', 3, 414, 0]].forEach(([t, c, x], i) => {
    s.arrow(X[i + 1] - 14, Y(v[i]), X[i + 1] - 14, Y(v[i + 1]) + (v[i + 1] > v[i] ? 3 : -3), c)
    s.text(X[i + 1] - 24, i === 0 ? Y(0.6) - 18 : (Y(v[i]) + Y(v[i + 1])) / 2 + 8, t, { c, bold: true, anchor: 'end', size: 21 })
  })
  s.text(20, 30, 'the critic guesses the final reward', { size: 21, bold: true, anchor: 'start' })
  s.text(300, 410, '+0.1 − 0.3 + 0.7 = 0.5 = 1 − 0.5', { size: 23, bold: true })
})

// 3. a zoom-in: the whole answer and one of its tokens
draw('rk2_zoom', 430, 'A whole answer of 300 tokens, with one token enlarged. The one token has ratio 1.01, well inside the clip at 1.2. The whole answer has ratio 1.01 to the power 300, which is 19.79, far outside.', (s) => {
  s.text(300, 30, 'the whole answer: 300 tokens', { size: 22, bold: true })
  for (let i = 0; i < 14; i++) s.box(20 + i * 40, 48, 34, 40, i === 9 ? 3 : 0, [], { r: 5 })
  s.line(380, 90, 330, 196, 3, { dash: true }).line(414, 90, 570, 196, 3, { dash: true })
  s.box(330, 198, 240, 96, 3, ['*one token', '1.01'], { size: 23 })
  s.box(24, 198, 240, 96, 'bad', ['*all 300 together', '1.01³⁰⁰ = 19.79'], { size: 22 })
  s.arrow(140, 94, 140, 192, 'bad')
  s.line(24, 322, 576, 322, 0, { dash: true })
  s.text(300, 352, 'the clip stops at 1.2', { size: 21, bold: true })
  s.text(144, 390, 'stopped', { size: 22, c: 'bad', bold: true }).cross(60, 383)
  s.text(450, 390, 'passes', { size: 22, c: 3, bold: true }).tick(374, 383)
})

// 4. a curve and its tangent: the gap is Equation 2
draw('rk2_tangent', 430, 'The curve log x and the straight line x minus 1. They touch at x equals 1. Everywhere else the line is above the curve. At x equals 2 the line is at 1 and the curve at 0.693, so the gap is 0.307.', (s) => {
  const X = (x) => 60 + x * 190, Y = (y) => 210 - y * 112
  s.line(40, Y(0), 580, Y(0), 0).text(578, Y(0) + 26, 'x', { anchor: 'end' })
  s.line(X(0.1), Y(-0.9), X(2.55), Y(1.55), 2, { thick: true })
  const pts = []
  for (let x = 0.2; x <= 2.66; x += 0.1) pts.push([X(x), Y(Math.log(x))])
  s.curve(pts, 1, { thick: true })
  s.circle(X(1), Y(0), 16, 3)
  s.text(X(1) + 6, Y(0) + 32, 'touch at x = 1', { c: 3, bold: true, anchor: 'start' })
  s.line(X(2), Y(1) + 3, X(2), Y(Math.log(2)) - 3, 'bad', { thick: true })
  s.arrow(X(2) + 62, Y(0.36), X(2) + 8, Y(0.8), 'bad').text(X(2) + 60, Y(0.36) + 24, 'gap 0.307', { c: 'bad', bold: true, size: 21 })
  s.text(X(2.1), Y(1.55) + 4, 'x − 1', { c: 2, bold: true, size: 22, anchor: 'end' })
  s.text(X(0.42), Y(-1.4), 'log x', { c: 1, bold: true, size: 22, anchor: 'start' })
  s.text(300, 416, 'Equation 2 is the height of the gap', { size: 22, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

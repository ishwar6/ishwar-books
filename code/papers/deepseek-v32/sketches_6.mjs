// Whiteboard sketches of Part 6. Usage: node code/papers/deepseek-v32/sketches_6.mjs   (writes results/sketches_6.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk6_group', 372, 'Four answers to one question: where is the silver key? In the blue teapot gets reward 1, the other three get 0. The mean is 0.25. The first answer is 0.75 above it and is made more likely. The others are 0.25 below it and are made less likely.', (s) => {
  s.text(300, 30, '"Where is the silver key?"', { size: 23, bold: true })
  const y = (r) => 290 - r * 210
  s.line(20, y(0.25), 580, y(0.25), 4, { dash: true, thick: true }).text(584, y(0.25) - 12, 'mean 0.25', { size: 20, bold: true, c: 4, anchor: 'end' })
  const w = [['teapot', 1], ['cup', 0], ['cup', 0], ['drawer', 0]]
  w.forEach(([t, r], i) => {
    const x = 76 + i * 122
    s.circle(x, y(r), 40, r ? 3 : 'bad', String(r))
    s.text(x, 340, t, { size: 21, bold: true })
    if (r) s.arrow(x + 40, y(0.25) - 6, x + 40, y(1), 3, { thick: true }).text(x + 52, y(0.62), '+0.75', { size: 23, bold: true, c: 3, anchor: 'start' })
    else s.arrow(x + 32, y(0.25) + 6, x + 32, y(0), 'bad', { thick: true }).text(x + 38, y(0.1), '-0.25', { size: 20, c: 'bad', anchor: 'start' })
  })
})
draw('rk6_gap', 400, 'The curve log x and its tangent line x minus 1 touch at x = 1. Elsewhere the line lies above the curve. The height of the gap between them is the k3 estimate, so it is never negative. At x = 2 the line is at 1 and the curve at 0.69: the gap is 0.31. At x = 4 the line is at 3 and the curve at 1.39: the gap is 1.61.', (s) => {
  const X = (x) => 60 + x * 118, Y = (v) => 262 - v * 72
  s.line(40, Y(0), 580, Y(0), 0)
  s.line(X(0.1), Y(-0.9), X(4.15), Y(3.15), 2, { thick: true }).text(X(3.1), Y(3.0), 'line: x - 1', { size: 21, bold: true, c: 2, anchor: 'end' })
  const pts = []; for (let x = 0.2; x <= 4.3; x += 0.16) pts.push([X(x), Y(Math.log(x))])
  s.curve(pts, 1, { thick: true }).text(X(2.75), Y(0.5), 'curve: log x', { size: 21, bold: true, c: 1, anchor: 'start' })
  s.line(X(2), Y(1), X(2), Y(0.69), 3, { thick: true }).text(X(1.9), Y(1.28), 'x = 2: gap 0.31', { size: 20, bold: true, c: 3, anchor: 'end' })
  s.line(X(4), Y(3), X(4), Y(1.39), 3, { thick: true }).text(X(3.92), Y(1.72), 'gap 1.61', { size: 20, bold: true, c: 3, anchor: 'end' })
  s.circle(X(1), Y(0), 14, 3).text(X(1) + 14, Y(0) + 28, 'x = 1: no gap', { size: 20, c: 3, anchor: 'start' })
  s.text(X(4), Y(0) + 28, 'x = 4', { size: 19.5 })
  s.text(300, 386, 'the gap is k3: never below zero', { size: 22, bold: true })
})
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

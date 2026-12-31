// The whiteboard sketches of Part 10 (the three maths pages). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p10.mjs   (writes results/sketches_p10.json; build.sh runs it before the assembler)
// Colours: blue = what goes in, orange = the thing in focus, green = the answer, violet = a second input, red = an error.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// one stair of three steps, with the step of the current page marked
const STEPS = [
  ['the tools', 'rungs 1 to 5', ['dot product, matrix, softmax,', 'logarithm and loss, slope']],
  ['the model', 'rungs 6 to 11', ['attention, low rank, the gate,', 'a second loss, rounding, top-k']],
  ['reasoning', 'rungs 12 to 15', ['policy gradient, advantage,', 'ratio, clip and KL, voting']],
]
const stair = (key, here) => draw(key, 430, `A stair of three steps. Step one, the tools, rungs 1 to 5. Step two, the model, rungs 6 to 11. Step three, reasoning, rungs 12 to 15. You are on step ${here + 1}: ${STEPS[here][2].join(' ')}.`, (s) => {
  STEPS.forEach(([a, b], k) => {
    const x = 14 + k * 196, y = 232 - k * 76
    s.box(x, y, 180, 82, k === here ? 3 : 0, [`*${a}`, `~${b}`], { hatch: k === here })
    if (k < 2) s.arrow(x + 120, y - 8, x + 188, y - 36, 0, { bend: -16 })
  })
  const x = 14 + here * 196 + 90, y = 232 - here * 76
  s.text(x, y - 44, 'you are here', { size: 21, bold: true, c: 2 }).arrow(x, y - 36, x, y - 6, 2)
  s.line(14, 338, 586, 338, 0, { dash: true })
  s.text(300, 374, STEPS[here][2][0], { size: 20 }).text(300, 402, STEPS[here][2][1], { size: 20 })
})
stair('d10_map', 0); stair('d10_map2', 1); stair('d10_map3', 2)

draw('d10_dot', 400, 'The dot product of (1, 2) and (3, 1). The first numbers give 1 times 3 = 3, the second numbers give 2 times 1 = 2, and the sum is 5.', (s) => {
  s.text(40, 62, 'q', { size: 24, bold: true, c: 2 }).text(40, 172, 'k', { size: 24, bold: true, c: 1 })
  ;[[1, 3], [2, 1]].forEach(([a, b], j) => {
    const x = 110 + j * 190
    s.box(x, 28, 110, 54, 2, [`*${a}`]).text(x + 55, 120, '\u00d7', { size: 26, bold: true }).box(x, 138, 110, 54, 1, [`*${b}`])
    s.arrow(x + 55, 198, x + 55, 236, 0).box(x - 20, 242, 150, 54, 0, [`${a} \u00d7 ${b} = ${a * b}`])
  })
  s.text(260, 278, '+', { size: 28, bold: true })
  s.arrow(434, 269, 478, 269, 0, { thick: true }).box(484, 236, 100, 66, 3, ['*5'], { hatch: true, size: 26 })
  s.text(300, 350, 'multiply place by place, then add', { size: 21, bold: true })
  s.text(300, 380, 'one number says how much two lists agree', { size: 19.5, c: 'q' })
})

draw('d10_loss', 400, 'A curve of the loss against the share of the right token. It is high on the left and falls to zero at a share of 1. Three points are marked: a share of 0.090 costs 2.408, a share of 0.245 costs 1.408 and a share of 0.665 costs 0.408.', (s) => {
  const X = (p) => 60 + 500 * p, Y = (l) => 330 - 92 * l
  s.arrow(60, 330, 584, 330, 0).arrow(60, 330, 60, 24, 0)
  s.text(70, 36, 'loss', { size: 21, bold: true, anchor: 'start' }).text(320, 386, 'share of the right token', { size: 21, bold: true })
  s.text(60, 356, '0', { size: 20 }).text(560, 356, '1', { size: 20 })
  const pts = []
  for (let p = 0.045; p <= 1.0001; p += 0.035) pts.push([X(p), Y(-Math.log(p))])
  s.curve(pts, 1, { thick: true })
  ;[[0.09, 2.408, 'bad', 26, 6], [0.245, 1.408, 2, 24, 4], [0.665, 0.408, 3, -16, 28]].forEach(([p, l, c, dx, dy]) => {
    s.circle(X(p), Y(l), 16, c)
    s.text(X(p) + dx, Y(l) + dy, `${p.toFixed(3)} costs ${l.toFixed(3)}`, { size: 20, bold: true, c, anchor: dx > 0 ? 'start' : 'end' })
  })
  s.text(552, 312, 'no cost', { size: 19.5, c: 'q', anchor: 'end' })
})

draw('d10_funnel', 430, 'A funnel. At the top, 256 experts each get a score. The funnel keeps the 8 best. Below it, the 8 scores are divided by their sum, which gives 8 gates that add up to 1.', (s) => {
  s.box(14, 14, 572, 54, 1, ['*256 experts, each with a score'])
  s.shape([[50, 82], [550, 82], [390, 176], [210, 176]], 0).text(300, 138, 'keep the 8 best', { size: 21, bold: true })
  for (let k = 0; k < 8; k++) s.box(140 + k * 41, 192, 33, 40, 2, [], { r: 5 })
  s.text(486, 220, '8 scores', { size: 20, anchor: 'start' })
  s.arrow(300, 238, 300, 268, 0).box(150, 274, 300, 50, 0, ['divide by their sum'])
  s.arrow(300, 330, 300, 356, 0).box(110, 362, 380, 54, 3, ['*8 gates that add up to 1'], { hatch: true })
})

draw('d10_line', 400, 'Two number lines. On the first, from 1 to 2, FP8 has nine points 0.125 apart, and the number 1.1 moves to 1.125. On the second, from 256 to 448, the points are 32 apart, and the number 300 moves to 288.', (s) => {
  const line = (y, a, b, n, labels, x, to, name) => {
    const X = (v) => 40 + ((v - a) / (b - a)) * 520
    s.line(40, y, 560, y, 0, { thick: true })
    for (let k = 0; k <= n; k++) { const v = a + ((b - a) * k) / n; s.line(X(v), y - 9, X(v), y + 9, 0) }
    labels.forEach((v) => s.text(X(v), y + 36, String(v), { size: 19.5, c: v === to ? 3 : undefined, bold: v === to }))
    s.circle(X(x), y - 46, 14, 'bad').text(X(x) + 14, y - 40, name, { size: 20, bold: true, c: 'bad', anchor: 'start' })
    s.circle(X(to), y, 18, 3)
    s.arrow(X(x), y - 36, X(to) + (to > x ? -3 : 3), y - 12, 3)
  }
  s.text(14, 30, 'FP8 between 1 and 2: steps of 0.125', { size: 21, bold: true, anchor: 'start' })
  line(120, 1, 2, 8, [1, 1.125, 1.5, 2], 1.1, 1.125, '1.1 is stored as 1.125')
  s.line(14, 190, 586, 190, 0, { dash: true })
  s.text(14, 228, 'from 256 to 448: steps of 32', { size: 21, bold: true, anchor: 'start' })
  line(318, 256, 448, 6, [256, 288, 352, 448], 300, 288, '300 is stored as 288')
  s.text(300, 388, 'larger numbers, larger steps', { size: 20, bold: true })
})

draw('d10_pairs', 400, 'Two grids of 8 by 8. Left: every token reads every earlier token, a filled triangle of 36 pairs. Right: every token reads at most 2 tokens, 15 pairs in all.', (s) => {
  const C = 27
  const grid = (x0, cells, c) => {
    s.box(x0 - 4, 70 - 4, 8 * C + 8, 8 * C + 8, 0, [], { r: 6, dash: true })
    cells.forEach(([r, k]) => s.box(x0 + k * C + 2, 70 + r * C + 2, C - 4, C - 4, c, [], { r: 4 }))
  }
  const dense = []
  for (let r = 0; r < 8; r++) for (let k = 0; k <= r; k++) dense.push([r, k])
  const pick = [[0], [0, 1], [0, 2], [1, 3], [0, 4], [2, 5], [4, 6], [1, 7]]
  s.text(152, 30, 'read every earlier token', { size: 20, bold: true }).text(448, 30, 'read the best 2 only', { size: 20, bold: true })
  grid(44, dense, 1)
  grid(340, pick.flatMap((ks, r) => ks.map((k) => [r, k])), 3)
  s.arrow(272, 178, 326, 178, 0, { thick: true })
  s.text(152, 326, '36 pairs', { size: 22, bold: true, c: 1 }).text(448, 326, '15 pairs', { size: 22, bold: true, c: 3 })
  s.text(300, 364, 'each row is one token that reads', { size: 19.5, c: 'q' }).text(300, 390, '8 tokens, k = 2', { size: 19.5, c: 'q' })
})

draw('d10_seesaw', 400, 'A beam with four answers on it, placed by reward. Answer 4 sits at reward 0, answers 2 and 3 at reward 1, answer 1 at reward 2. The beam balances at the mean, 1. Answer 1 has the advantage +1.414, answer 4 has -1.414, and the two in the middle have 0.', (s) => {
  const X = (r) => 100 + r * 200
  s.line(40, 236, 560, 236, 0, { thick: true })
  s.shape([[300, 240], [264, 296], [336, 296]], 2).text(300, 326, 'mean = 1', { size: 21, bold: true, c: 2 })
  s.box(X(0) - 62, 184, 124, 48, 'bad', ['answer 4']).box(X(2) - 62, 184, 124, 48, 3, ['answer 1'])
  s.box(X(1) - 62, 184, 124, 48, 0, ['answer 3']).box(X(1) - 62, 130, 124, 48, 0, ['answer 2'])
  ;[0, 2].forEach((r) => s.text(X(r), 268, `reward ${r}`, { size: 20 }))
  s.text(X(0), 126, '\u22121.414', { size: 24, bold: true, c: 'bad' }).text(X(2), 126, '+1.414', { size: 24, bold: true, c: 3 }).text(X(1), 106, '0', { size: 24, bold: true })
  s.text(300, 40, 'advantage', { size: 21, bold: true })
  s.arrow(244, 52, X(0) + 30, 98, 0, { bend: 10 }).arrow(356, 52, X(2) - 30, 98, 0, { bend: -10 })
  s.text(300, 370, 'distance from the mean, divided by the spread 0.707', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p10.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

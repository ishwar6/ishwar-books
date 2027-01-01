// Whiteboard sketches of source part 4. Usage: node code/history/sketches_h4.mjs   (writes results/sketches_p4.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('h4_springs', 350, 'Four dots hang from a stiff ruler by springs. The ruler settles where the total of the squared stretches is smallest.', (s) => {
  const y = (x) => 262 - 0.34 * x, xs = [110, 230, 350, 480], raw = [-66, 58, -74, 62]   // take the trend out of the distances, so the ruler IS the least-squares line
  const mx = xs.reduce((a, b) => a + b) / 4, md = raw.reduce((a, b) => a + b) / 4, k = xs.reduce((a, x, i) => a + (x - mx) * (raw[i] - md), 0) / xs.reduce((a, x) => a + (x - mx) ** 2, 0), ds = raw.map((d, i) => d - md - k * (xs[i] - mx))
  if (Math.abs(ds.reduce((a, d, i) => a + d * xs[i], 0)) > 1e-6) throw new Error('not the best line')
  s.line(40, y(40), 560, y(560), 1, { thick: true })
  for (const [x, d] of xs.map((x, i) => [x, ds[i]])) {
    const y0 = y(x), y1 = y0 + d, p = [[x, y0]]
    for (let i = 1; i < 8; i++) p.push([x + (i % 2 ? 9 : -9), y0 + (d * i) / 8])
    p.push([x, y1]); s.curve(p, 2).circle(x, y1, 22, 3)
  }
  s.text(560, y(560) - 20, 'the ruler', { c: 1, bold: true, anchor: 'end' }).text(136, 148, 'an example', { c: 3, bold: true, anchor: 'start' })
  s.text(256, 222, 'the error', { c: 2, bold: true, anchor: 'start' })
  s.text(300, 322, 'smallest total of (error × error) = the best line', { size: 21, bold: true })
})

draw('h4_dimmer', 330, 'An S-shaped curve. Far to the left the output is near 0, in the middle it is one half, far to the right it is near 1. At a sum of 2 it is 0.88.', (s) => {
  const X = (z) => 300 + z * 44, Y = (p) => 262 - p * 200
  s.line(40, Y(0), 566, Y(0), 0).line(40, Y(1), 566, Y(1), 0, { dash: true })
  const p = []; for (let z = -5.6; z <= 5.7; z += 0.4) p.push([X(z), Y(1 / (1 + Math.exp(-z)))]); s.curve(p, 1)
  s.circle(X(0), Y(0.5), 20, 3).circle(X(2), Y(0.88), 20, 2)
  s.text(X(0) + 20, Y(0.5) + 22, 'sum 0: 0.5', { c: 3, bold: true, anchor: 'start' }).text(X(2) + 20, Y(0.88) + 30, 'sum 2: 0.88', { c: 2, bold: true, anchor: 'start' })
  s.text(44, Y(0) - 22, 'almost surely no', { anchor: 'start' }).text(566, Y(1) - 16, 'almost surely yes', { anchor: 'end' })
  s.text(300, 308, 'the weighted sum: any number, from low to high', { size: 21, bold: true })
})

draw('h4_tree', 372, 'A decision tree with one question. Ten e-mails, five of them spam, impurity 0.5. Does it contain free? Yes: four, all spam, impurity 0. No: six, one spam and five not, impurity 0.28.', (s) => {
  s.box(140, 16, 320, 74, 3, ['*10 e-mails: 5 spam, 5 not', 'impurity 0.5']).text(300, 132, 'does it contain "free"?', { bold: true, size: 22 })
  s.arrow(236, 146, 150, 206, 2, { thick: true }).arrow(364, 146, 450, 206, 1, { thick: true }).text(150, 172, 'yes', { c: 2, bold: true }).text(452, 172, 'no', { c: 1, bold: true })
  s.box(28, 214, 240, 76, 2, ['*4 spam, 0 not', 'impurity 0']).box(332, 214, 240, 76, 1, ['*1 spam, 5 not', 'impurity 0.28'])
  s.text(148, 334, 'say: spam', { c: 2, bold: true, size: 22 }).text(452, 334, 'say: not spam', { c: 1, bold: true, size: 22 })
})

draw('h4_vote', 330, 'A new flower marked with a question mark. Two of its three nearest neighbours are versicolor and one is virginica, so it is called versicolor.', (s) => {
  s.circle(170, 160, 210, 0)
  for (const [x, y] of [[120, 120], [214, 110], [56, 250], [40, 70]]) s.circle(x, y, 30, 1)
  for (const [x, y] of [[210, 222], [320, 90], [350, 190], [306, 262]]) s.circle(x, y, 30, 2)
  s.circle(170, 160, 42, 3, '?', 24)
  s.arrow(170, 138, 130, 130, 3).arrow(184, 142, 205, 124, 3).arrow(184, 178, 202, 206, 3)
  s.box(392, 44, 194, 60, 1, ['*versicolor: 2']).box(392, 122, 194, 60, 2, ['*virginica: 1']).arrow(488, 188, 488, 226, 3, { thick: true }).box(392, 232, 194, 60, 3, ['*say: versicolor'])
})

draw('h4_street', 380, 'Two groups of points. A wide empty street runs between them. Its edges touch three points, the support vectors. The border is the middle of the street.', (s) => {
  s.line(150, 340, 380, 55, 3, { thick: true }).line(92, 300, 330, 6, 3, { dash: true }).line(212, 370, 462, 60, 3, { dash: true })
  for (const [x, y] of [[70, 90], [130, 150], [60, 190], [150, 60], [220, 40]]) s.circle(x, y, 26, 1)
  for (const [x, y] of [[420, 250], [500, 200], [360, 330], [480, 310], [540, 130]]) s.circle(x, y, 26, 2)
  s.circle(190, 179, 26, 1).circle(190, 179, 44, 3).circle(300, 261, 26, 2).circle(300, 261, 44, 3).circle(412, 122, 26, 2).circle(412, 122, 44, 3)
  s.text(8, 366, 'the border', { c: 3, bold: true, anchor: 'start' }).arrow(112, 356, 138, 346, 3)
  s.text(586, 30, 'circled: support vectors', { anchor: 'end', size: 20 }).text(586, 366, 'the widest street wins', { anchor: 'end', bold: true, size: 21 })
})

draw('h4_teams', 400, 'Two ways to build a team of trees. In a forest all trees work at the same time and vote. In boosting the trees work one after the other, and each gets the errors that are left.', (s) => {
  s.text(14, 30, 'a forest: all at once, then a vote', { anchor: 'start', bold: true, c: 1, size: 22 })
  for (let i = 0; i < 4; i++) { s.box(14 + i * 102, 50, 84, 54, 1, ['tree']); s.arrow(56 + i * 102, 108, 480, 138 - i * 6 + 8, 0) }
  s.box(486, 104, 100, 62, 3, ['*vote'])
  s.text(14, 226, 'boosting: one after the other', { anchor: 'start', bold: true, c: 2, size: 22 })
  for (let i = 0; i < 4; i++) { s.box(14 + i * 128, 250, 74, 54, 2, ['tree']); if (i < 3) s.arrow(92 + i * 128, 277, 136 + i * 128, 277, 'bad', { thick: true }) }
  s.arrow(476, 277, 498, 277, 0).box(502, 246, 84, 62, 3, ['*sum'])
  s.text(242, 346, 'each red arrow carries what is still wrong', { size: 20, c: 'bad' })
})
fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

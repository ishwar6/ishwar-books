// Whiteboard sketches of JEPA page group 9. Usage: node code/jepa/sketches_g9.mjs   (writes results/sketches_g9.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ---------- 37: the maths of learning
draw('g9_chain', 520, 'Five steps of the page. Score the fit, formulas 1 to 4. Price a bad cloud, 5 to 8. Or block one side, 9 and 10. Name the best shape, 11 to 13. Put it together, 14 and 15. Beside each step stands the question that it leaves open.', (s) => {
  const R = [['1 to 4', '*score, share, search', 1, 'must I have opponents?'], ['5 to 8', '*price a bad cloud', 'bad', 'must I have a price?'], ['9, 10', '*block one side', 2, 'is there no guarantee?'], ['11 to 13', '*name the best shape', 3, 'how do I train on it?'], ['14, 15', '*the full losses', 4, 'and now: act']]
  R.forEach(([n, t, c, q], i) => {
    const y = 16 + i * 100
    s.text(92, y + 37, n, { anchor: 'end', bold: true, c }).box(106, y, 244, 58, c, [t])
    s.text(372, y + 37, q, { anchor: 'start', size: 19.5 })
    if (i < 4) s.arrow(228, y + 62, 228, y + 96, 0)
  })
})

draw('g9_batch', 396, 'The batch in the plane. Guesses in orange: A at 1, 1, B at 1, 0, C at minus 1, 0, D at minus 1, minus 1. Targets in green, each half a unit above or below its guess. The two looks agree left to right and differ up and down.', (s) => {
  const X = (x) => 210 + x * 130, Y = (y) => 178 - y * 118
  s.line(30, Y(0), 392, Y(0), 0).line(X(0), 22, X(0), 334, 0)
  for (const [n, g, t] of [['A', [1, 1], [1, 0.5]], ['B', [1, 0], [1, -0.5]], ['C', [-1, 0], [-1, 0.5]], ['D', [-1, -1], [-1, -0.5]]]) {
    s.line(X(g[0]), Y(g[1]), X(t[0]), Y(t[1]), 'bad', { thick: true }).circle(X(g[0]), Y(g[1]), 22, 2).circle(X(t[0]), Y(t[1]), 22, 3)
    s.text(X(g[0]) + (g[0] > 0 ? 24 : -24), (Y(g[1]) + Y(t[1])) / 2 + 7, n, { bold: true })
  }
  s.circle(440, 84, 22, 2).text(462, 91, 'guess', { anchor: 'start', c: 2, bold: true })
  s.circle(440, 130, 22, 3).text(462, 137, 'target', { anchor: 'start', c: 3, bold: true })
  s.line(428, 176, 452, 176, 'bad', { thick: true }).text(462, 183, 'dust', { anchor: 'start', c: 'bad', bold: true })
  s.text(210, 364, 'number 1: both looks agree', { size: 20 }).text(226, 42, 'number 2', { size: 20, anchor: 'start' })
  s.text(210, 390, 'number 2: always off by a half', { size: 20 })
})
// ---------- 38: the maths of acting
draw('g9_act_chain', 420, 'Three rows. Making the model: a loss, formula 1, the action, 2, two losses, 3, the growing error, 4. Using it: the cost of a plan, 5, the search, 6 to 8, look again, 9. Trusting the distance: learn the space, 10, bent space, 11, two levels, 12.', (s) => {
  const row = (y, title, c, boxes) => {
    const gap = 26, w = (584 - gap * (boxes.length - 1)) / boxes.length
    s.text(8, y, title, { anchor: 'start', bold: true, c })
    boxes.forEach((b, i) => { const x = 8 + i * (w + gap); s.box(x, y + 16, w, 78, c, b, { size: 20 }); if (i) s.arrow(x - gap + 3, y + 55, x - 3, y + 55, 0) })
  }
  row(26, 'make the model', 1, [['*1', 'loss'], ['*2', 'action'], ['*3', 'rollout'], ['*4', 'growth']])
  row(166, 'use it', 2, [['*5', 'cost of a plan'], ['*6 to 8', 'search'], ['*9', 'look again']])
  row(306, 'trust the distance', 3, [['*10', 'learn the space'], ['*11', 'a bent space'], ['*12', 'two levels']])
})

draw('g9_rail', 426, 'Above, a straight rail with the places minus 1 to 5 in one line. Below, the same rail bent to an arc of radius 1. The places minus 1 and 5 now lie side by side, 0.28 apart, while the way along the rail is 6. The places 0 and 5 are 1.2 apart.', (s) => {
  s.text(300, 28, 'straight: the ruler is right', { c: 3, bold: true })
  s.line(60, 84, 540, 84, 1, { thick: true })
  const name = (i) => String(i).replace('-', '−')
  for (let i = -1; i < 6; i++) { s.circle(140 + i * 80, 84, 20, i === 5 ? 3 : 1); s.text(140 + i * 80, 120, name(i), { size: 20 }) }
  const X = (x) => 300 + 112 * Math.cos(x), Y = (x) => 272 - 112 * Math.sin(x), pts = []
  for (let k = -8; k <= 40; k++) pts.push([X(k / 8), Y(k / 8)])
  s.curve(pts, 1, { thick: true })
  for (let i = -1; i < 6; i++) { s.circle(X(i), Y(i), 20, i === 5 ? 3 : 1); s.text(300 + 84 * Math.cos(i), 279 - 84 * Math.sin(i), name(i), { size: 20 }) }
  s.line(X(5) + 3, Y(5) + 20, X(-1) + 6, Y(-1) + 18, 'bad', { thick: true })
  s.text(82, 190, 'bent: the', { c: 'bad', bold: true }).text(82, 216, 'ruler lies', { c: 'bad', bold: true })
  s.text(392, 400, 'ruler 0.28', { c: 'bad', anchor: 'start', bold: true }).text(440, 250, 'way 6', { c: 1, anchor: 'start', bold: true })
})
fs.writeFileSync(new URL('./results/sketches_g9.json', import.meta.url), JSON.stringify(F, null, 1)); console.log(Object.keys(F).join(' '))

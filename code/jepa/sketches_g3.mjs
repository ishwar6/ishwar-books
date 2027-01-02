// Whiteboard sketches of JEPA page group 3. Usage: node code/jepa/sketches_g3.mjs   (writes results/sketches_g3.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
let seed = 3
const u = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
const g = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u())

// ---------- 11: why a Gaussian
draw('g3_clouds', 356, 'Two clouds with the same total variance. The round one spreads as much up as sideways. The stretched one is long and thin. The unknown task points up, where the thin cloud has little room.', (s) => {
  s.text(150, 30, 'round: 1 and 1', { bold: true }).text(450, 30, 'stretched: 1.9 and 0.1', { bold: true }).line(300, 20, 300, 290, 0, { dash: true })
  for (const [cx, a, b] of [[150, 1, 1], [450, 1.38, 0.316]]) {
    s.line(cx - 125, 166, cx + 125, 166, 0).line(cx, 56, cx, 276, 0)
    for (let i = 0; i < 34; i++) { const x = g() * a, y = g() * b; if (Math.abs(x) < 2.6 && Math.abs(y) < 2.3) s.circle(cx + x * 45, 166 - y * 45, 9, 1) }
    s.arrow(cx, 166, cx, 62, 3, { thick: true }).text(cx + 12, 76, 'the task', { c: 3, anchor: 'start', bold: true })
  }
  s.text(300, 318, 'same total variance, 2', { bold: true, size: 21 }).text(300, 346, 'the thin direction is where the trouble starts')
})

draw('g3_pull', 330, 'A question in the slope of a bell curve. Inside the neighbourhood more neighbours stand on the side of the crowd, so their average is pulled towards the crowd.', (s) => {
  const X = (x) => 300 + x * 105, Y = (x) => 232 - 168 * Math.exp(-x * x / 2), pts = []
  for (let x = -2.6; x <= 2.61; x += 0.1) pts.push([X(x), Y(x)])
  s.curve(pts, 1, { thick: true }).line(24, 232, 576, 232, 0)
  for (const x of [0.42, 0.52, 0.6, 0.7, 0.78, 0.9, 1.04, 1.2, 1.42]) s.circle(X(x), 232, 13, 1)
  s.line(X(0.35), 120, X(0.35), 244, 0, { dash: true }).line(X(1.65), 176, X(1.65), 244, 0, { dash: true })
  s.arrow(X(1), 292, X(1), 242, 3, { thick: true }).text(X(1) + 12, 290, 'the question', { c: 3, anchor: 'start', bold: true })
  s.arrow(X(0.84), 292, X(0.84), 242, 'bad', { thick: true }).text(X(0.84) - 12, 290, 'average of the neighbours', { c: 'bad', anchor: 'end', bold: true })
  s.text(104, 92, 'the crowd of', { c: 1 }).text(104, 116, 'embeddings', { c: 1 })
  s.text(300, 322, 'more neighbours on the crowded side', { size: 20 })
})

// ---------- 12: SIGReg
draw('g3_slices', 360, 'An X-shaped cloud and its shadows from three directions. From the side and from above the shadow is a bell. Along the diagonal it has a spike in the middle.', (s) => {
  const cx = 170, cy = 180
  for (let i = 0; i < 64; i++) { const t = g(), v = (i % 2 ? t : -t) + 0.08 * g(); if (Math.abs(t) < 2.4) s.circle(cx + t * 48, cy - v * 48, 9, 1) }
  const d = [[0, 2, '0°', 74], [45, 'bad', '45°', 180], [90, 2, '90°', 286]]
  for (const [deg, c, name, y] of d) {
    const r = deg * Math.PI / 180, L = 142
    s.arrow(cx - L * Math.cos(r), cy + L * Math.sin(r), cx + L * Math.cos(r), cy - L * Math.sin(r), c, { thick: true })
    const f = deg === 45 ? (x) => 22 * Math.exp(-x * x / 4) + 62 * Math.exp(-x * x / 0.03) : (x) => 52 * Math.exp(-x * x / 2), p = []
    for (let x = -3; x <= 3.01; x += deg === 45 ? 0.05 : 0.15) p.push([466 + x * 34, y + 22 - f(x)])
    s.curve(p, c, { thick: true }).line(360, y + 22, 572, y + 22, 0).text(350, y + 20, name, { anchor: 'end', c, bold: true })
  }
  s.text(300, 350, 'two bells lie, the third shadow tells', { bold: true, size: 21 })
})

draw('g3_arrows', 372, 'Three points, minus 1, 0 and 1, become three arrows on a circle, turned by minus 1, 0 and 1 radian. Their average arrow has the length 0.69 and lies on the axis. The Gaussian one has the length 0.61.', (s) => {
  const cx = 176, cy = 180, R = 130
  s.circle(cx, cy, 2 * R, 0).line(cx - R - 14, cy, cx + R + 20, cy, 0, { dash: true })
  for (const [x, name] of [[-1, '−1'], [0, '0'], [1, '1']]) {
    const ex = cx + R * Math.cos(x), ey = cy - R * Math.sin(x)
    s.arrow(cx, cy, ex, ey, 1).text(ex + (x ? 14 : 26), ey + (x > 0 ? -8 : x < 0 ? 24 : 7), name, { c: 1, bold: true })
  }
  s.arrow(cx, cy + 5, cx + 0.6935 * R, cy + 5, 2, { thick: true }).text(cx + 20, cy + 32, '0.69', { c: 2, bold: true, anchor: 'start' })
  s.box(366, 40, 214, 62, 1, ['three points', '~turned by t × x, t = 1'])
  s.box(366, 142, 214, 62, 2, ['*average: 0.69', '~(0.54 + 1 + 0.54) / 3'])
  s.box(366, 244, 214, 62, 3, ['*the bell: 0.61', '~e to the power −1/2'])
  s.arrow(473, 104, 473, 138, 0).text(473, 230, 'compare', { c: 'bad', bold: true })
  s.text(300, 360, 'gap 0.087, squared 0.0076', { bold: true, size: 21 })
})

// ---------- 13: LeJEPA
draw('g3_loss', 400, 'LeJEPA. Two large and eight small views of one image go through one encoder and one projector. The prediction loss pulls all views to the centre of the large ones. SIGReg pushes the whole batch to a round Gaussian cloud.', (s) => {
  s.box(12, 40, 130, 62, 3, ['*2 large', '~views']).box(12, 168, 130, 62, 1, ['*8 small', '~views'])
  s.box(186, 84, 120, 100, 0, ['*encoder', '~one only']).box(340, 98, 110, 72, 0, ['*projector'])
  s.arrow(144, 72, 182, 112, 3).arrow(144, 198, 182, 160, 1).arrow(308, 134, 336, 134, 0)
  const q = [524, 134]
  for (const [dx, dy] of [[-44, -30], [36, -42], [50, 16], [-34, 36], [8, 50], [-54, 6], [20, -16], [-8, 24]]) { s.circle(q[0] + dx, q[1] + dy, 14, 1) }
  s.circle(...q, 20, 3).arrow(452, 134, 466, 134, 0)
  s.text(520, 52, 'one image', { bold: true }).text(524, 216, 'centre', { c: 3, bold: true })
  s.box(30, 276, 252, 66, 2, ['*prediction loss', '~all views to the centre']).box(318, 276, 252, 66, 'bad', ['*SIGReg', '~the batch to a round cloud'])
  s.text(156, 264, '1 − λ', { c: 2, bold: true }).text(444, 264, 'λ', { c: 'bad', bold: true }).text(300, 318, '+', { bold: true, size: 26 })
  s.text(300, 384, 'no slow copy, no stop-gradient, no predictor', { bold: true, size: 21 })
})

draw('g3_wall', 372, 'Each picture has a wall and an object. The wall stays the same in 95 of 100 pairs, the object in 80 of 100. An embedding with one number keeps the wall, because it is easier to predict.', (s) => {
  for (const [x, name] of [[24, 'now'], [324, 'next']]) {
    s.box(x, 44, 252, 150, 4, [], { hatch: true }).box(x + 84, 92, 84, 62, 3, ['*object']).text(x + 126, 32, name, { bold: true })
  }
  s.arrow(280, 74, 320, 74, 4, { thick: true }).arrow(280, 150, 320, 150, 3, { thick: true })
  s.text(150, 226, 'wall stays: 95 of 100', { c: 4, bold: true }).text(450, 226, 'object stays: 80 of 100', { c: 3, bold: true })
  s.box(24, 250, 252, 66, 4, ['*keep the wall', '~disagree 0.05']).box(324, 250, 252, 66, 3, ['*keep the object', '~disagree 0.20'])
  s.text(300, 292, 'or', { bold: true }).text(300, 356, 'agreement alone picks the wall', { bold: true, size: 21 })
})

// ---------- 36: start here
draw('g3_month', 392, 'Four projects in four weeks. Week 1: a toy that collapses. Week 2: train on small pictures. Week 3: probe a released model. Week 4: plan with a small world model.', (s) => {
  const W = [['week 1', '*break a toy', '~a laptop CPU', 1], ['week 2', '*train a small one', '~one GPU, hours', 2], ['week 3', '*probe a big one', '~weights, 1.3 GB', 3], ['week 4', '*plan with one', '~weights, 72 MB', 2]]
  W.forEach(([w, a, b, c], i) => {
    const y = 20 + i * 84
    s.text(24, y + 38, w, { anchor: 'start', bold: true }).box(112, y, 232, 62, c, [a, b])
    if (i < 3) s.arrow(228, y + 64, 228, y + 82, 0)
  })
  ;['see collapse and stop it', 'move λ, watch the rank', 'what did it learn?', 'act, and see it fail'].forEach((t, i) => s.text(366, 58 + i * 84, t, { anchor: 'start', size: 19.5 }))
  s.text(300, 380, 'each week ends with one table of your own', { bold: true, size: 21 })
})

draw('g3_checks', 420, 'Five questions in order: is the spread far from zero, is the rank high, does it beat an untrained network, does it beat raw pixels, and do three seeds agree. A no at any step shows where to look.', (s) => {
  const Q = ['Is the spread far from zero?', 'Are many directions in use?', 'Better than an untrained net?', 'Better than raw pixels?', 'The same with three seeds?']
  Q.forEach((t, i) => {
    const y = 18 + i * 68
    s.box(20, y, 400, 46, i < 2 ? 1 : 3, [t]).arrow(424, y + 23, 470, y + 23, 'bad').text(478, y + 30, 'no: look', { c: 'bad', anchor: 'start', bold: true })
    s.arrow(220, y + 48, 220, y + 66, 0)
  })
  s.box(20, 360, 400, 48, 3, ['*worth a real test'], { hatch: true })
})
fs.writeFileSync(new URL('./results/sketches_g3.json', import.meta.url), JSON.stringify(F, null, 1)); console.log(Object.keys(F).join(' '))

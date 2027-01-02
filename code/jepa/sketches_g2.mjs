// Whiteboard sketches of JEPA page group 2. Usage: node code/jepa/sketches_g2.mjs   (writes results/sketches_g2.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const range = (a, b, d) => { const r = []; for (let x = a; x <= b + 1e-9; x += d) r.push(x); return r }

// ---------- 5: energy
draw('g2_peg', 322, 'Seen from above: a ball rolls behind a box. Under the box stands a peg. The ball comes out on the left side or on the right side. The average of the two answers is the place of the peg.', (s) => {
  s.circle(50, 150, 40, 1).arrow(78, 150, 196, 150, 1, { thick: true }).text(110, 120, 'speed x', { c: 1, bold: true })
  s.box(206, 44, 156, 212, 0, [], { dash: true }).text(284, 32, 'the box', { bold: true })
  s.circle(296, 150, 34, 4).text(296, 198, 'peg', { c: 4, bold: true })
  s.arrow(272, 138, 430, 62, 3, { bend: -12 }).arrow(272, 162, 430, 238, 3, { bend: 12 })
  s.circle(458, 56, 40, 3).circle(458, 244, 40, 3)
  s.text(486, 62, 'y = +1', { c: 3, anchor: 'start', bold: true }).text(486, 250, 'y = −1', { c: 3, anchor: 'start', bold: true })
  s.line(318, 150, 430, 150, 'bad', { dash: true }).cross(450, 150, 12).text(474, 146, 'average:', { c: 'bad', anchor: 'start', bold: true }).text(474, 170, 'y = 0', { c: 'bad', anchor: 'start', bold: true })
  s.text(300, 306, 'two right answers, and a wrong one in the middle', { bold: true, size: 21 })
})

draw('g2_valleys', 372, 'The energy for speed 1 as a curve over y. It has two valleys at minus 1 and plus 1 with the energy 0. Between them is a hill with the energy 1, exactly at the average answer.', (s) => {
  const X = (y) => 300 + y * 142, Y = (e) => 290 - e * 92, p = range(-1.84, 1.84, 0.08).map((y) => [X(y), Y(Math.min(2.8, (y * y - 1) ** 2))]).filter((q) => q[1] > 42)
  s.line(40, 290, 560, 290, 0).curve(p, 1, { thick: true })
  for (const y of [-1, 1]) s.circle(X(y), 276, 24, 3).text(X(y), 322, y < 0 ? 'y = −1, energy 0' : 'y = +1, energy 0', { c: 3, bold: true })
  s.circle(X(0), Y(1) - 14, 24, 'bad').text(300, 322, 'y = 0', { c: 'bad', bold: true })
  s.text(300, 142, 'the average answer', { c: 'bad', bold: true }).text(300, 166, 'energy 1', { c: 'bad' })
  s.text(300, 360, 'E(1, y): two valleys, a hill between them', { bold: true, size: 21 })
})

draw('g2_roles', 356, 'Two jobs. Inference: the weights and x are fixed, and y moves down the energy. Training: the examples x and y are fixed, and the weights change so that the landscape gets its shape.', (s) => {
  s.text(150, 32, 'inference', { bold: true, size: 23 }).text(450, 32, 'training', { bold: true, size: 23 }).line(300, 16, 300, 300, 0, { dash: true })
  const hill = (dx, deep) => range(0, 220, 11).map((t) => [dx + t, 170 - 40 * Math.cos(t / 220 * 4 * Math.PI) * deep + 16])
  s.curve(hill(40, 1), 0, { thick: true }).circle(73, 160, 24, 2).arrow(82, 176, 93, 212, 2, { bend: 4 })
  s.text(150, 250, 'the landscape stays', { c: 'q' }).text(150, 278, 'y moves', { c: 2, bold: true })
  s.curve(hill(340, 0.25), 0, { dash: true }).curve(hill(340, 1), 0, { thick: true })
  s.circle(395, 176, 24, 3).circle(505, 176, 24, 3)
  s.arrow(395, 196, 395, 224, 2, { thick: true }).arrow(505, 196, 505, 224, 2, { thick: true })
  s.text(450, 250, 'the examples stay', { c: 'q' }).text(450, 278, 'the landscape moves', { c: 2, bold: true })
  s.text(300, 340, 'energy finds answers, a loss makes the energy', { bold: true, size: 21 })
})

// ---------- 6: energy and probability
draw('g2_gibbs', 372, 'Five answers. Above, their energies: 9, 0, 1, 0, 9. Below, the probabilities that the Gibbs formula gives: almost 0, 0.42, 0.16, 0.42, almost 0.', (s) => {
  const E = [9, 0, 1, 0, 9], P = [0, 0.4223, 0.1553, 0.4223, 0], X = (i) => 168 + i * 92
  s.text(20, 88, 'energy', { anchor: 'start', bold: true }).text(20, 268, 'probability', { anchor: 'start', bold: true })
  E.forEach((e, i) => { const h = 6 + e * 10; s.box(X(i) - 26, 142 - h, 52, h, e ? 'bad' : 3, [], { r: 3 }).text(X(i), 168, `y = ${['−2', '−1', '0', '1', '2'][i]}`).text(X(i), 134 - h, String(e), { bold: true }) })
  P.forEach((p, i) => { const h = 4 + p * 190; s.box(X(i) - 26, 312 - h, 52, h, 1, [], { r: 3 }).text(X(i), 304 - h, p ? p.toFixed(2) : '0.00', { bold: true }) })
  s.line(130, 142, 572, 142, 0).line(130, 312, 572, 312, 0)
  s.text(300, 356, 'low energy, high probability', { bold: true, size: 21 })
})

draw('g2_push', 344, 'Three answers with the energies 1, 2 and 3. Training pushes the energy of the true answer down with force 0.335. It pulls the two others up with forces 0.245 and 0.090. The three forces add up to zero.', (s) => {
  const X = [130, 300, 470], E = [1, 2, 3], f = ['0.335', '0.245', '0.090'], n = ['the true answer', 'wrong, close', 'wrong, far']
  const Y = (e) => 262 - e * 46
  s.line(40, 262, 560, 262, 0)
  X.forEach((x, i) => {
    const c = i ? 'bad' : 3, L = [72, 53, 24][i]
    s.circle(x, Y(E[i]), 34, c, String(E[i]))
    if (i) s.arrow(x, Y(E[i]) - 22, x, Y(E[i]) - 22 - L, 2, { thick: true })
    else s.arrow(x, Y(E[i]) - 22 - L, x, Y(E[i]) - 22, 2, { thick: true })
    s.text(x + 14, Y(E[i]) - 20 - L / 2 + 5, f[i], { c: 2, anchor: 'start', bold: true }).text(x, 290, n[i], { c, bold: true })
  })
  s.text(300, 330, 'the slopes cancel: 0.335 = 0.245 + 0.090', { bold: true, size: 21 })
})

draw('g2_envelope', 356, 'Each value of the latent variable z gives its own valley over y. The free energy is the lower edge of all valleys together. With only three values of z there are three valleys and hills between them. With any z allowed the lower edge is flat at zero.', (s) => {
  const row = (y0, zs, c, name, note) => {
    for (const z of zs) s.curve(range(-34, 34, 4).map((t) => [z + t, y0 - t * t / 13]), 4, { dash: true })
    s.line(30, y0 + 4, 400, y0 + 4, 0).text(420, y0 - 44, name, { anchor: 'start', c, bold: true }).text(420, y0 - 18, note[0], { anchor: 'start' }).text(420, y0 + 7, note[1], { anchor: 'start' })
  }
  row(138, [90, 215, 340], 3, 'three z', ['three answers', 'are allowed'])
  s.text(30, 38, 'energy for each z', { c: 4, anchor: 'start', bold: true })
  row(282, range(66, 366, 20), 'bad', 'any z', ['every answer', 'is allowed'])
  s.line(60, 283, 372, 283, 'bad', { thick: true }).text(300, 340, 'the lower edge is the free energy F', { bold: true, size: 21 })
})

// ---------- 7: collapse
draw('g2_cheat', 330, 'A ball on a table, a cat and a tree go through the same encoder. All three come out as the same embedding, zero and zero. All distances are zero, so the loss is perfect.', (s) => {
  const y = [62, 146, 230], n = ['a ball', 'a cat', 'a tree']
  n.forEach((t, i) => s.box(20, y[i] - 27, 120, 54, 1, [t]).arrow(144, y[i], 212, 146 + (y[i] - 146) * 0.45, 1))
  s.box(218, 86, 130, 120, 2, ['*encoder', '~says the', '~same thing'])
  n.forEach((t, i) => s.arrow(352, 146 + (y[i] - 146) * 0.45, 418, y[i], 'bad').box(424, y[i] - 27, 130, 54, 'bad', ['(0, 0)']))
  s.text(300, 312, 'every distance is 0, so the loss is perfect', { bold: true, size: 21 })
})

draw('g2_batches', 376, 'Three batches of four points. Square: spread 1.15, rank 2. Line: spread 1.15, rank 1. Speck: spread 0.001, rank 2. Spread cannot tell the square from the line, and rank cannot tell the square from the speck.', (s) => {
  const P = [[[1, 1], [1, -1], [-1, 1], [-1, -1]], [[1, 1], [-1, -1]], [[0.05, 0.05], [0.05, -0.05], [-0.05, 0.05], [-0.05, -0.05]]]
  const T = [['square', '1.15', 3, '2', 3], ['line', '1.15', 3, '1', 'bad'], ['speck', '0.001', 'bad', '2', 3]]
  P.forEach((p, k) => {
    const x = 128 + k * 190, y = 132
    s.text(x, 32, T[k][0], { bold: true, size: 23 }).line(x - 74, y, x + 74, y, 0).line(x, y - 74, x, y + 74, 0)
    for (const [a, b] of p) { s.circle(x + a * 46, y - b * 46, k === 2 ? 7 : 17, 1); if (k === 1) s.text(x + a * 46 + (a > 0 ? -16 : 16), y - b * 46 + 6, '2×', { c: 1, bold: true, anchor: a > 0 ? 'end' : 'start' }) }
    s.text(x, 246, `spread ${T[k][1]}`, { c: T[k][2], bold: true }).text(x, 276, `rank ${T[k][3]}`, { c: T[k][4], bold: true })
  })
  s.text(300, 328, 'spread misses the line, rank misses the speck', { bold: true, size: 21 }).text(300, 358, 'read both', { size: 21 })
})

// ---------- 8: push apart or balance
draw('g2_pull', 358, 'A query x on a circle. The other look at the same image lies next to it. Two negatives are pushed away. The softmax gives the positive a share of 0.58 and each negative 0.21.', (s) => {
  const cx = 176, cy = 168, R = 122, at = (d) => [cx + R * Math.cos(d * Math.PI / 180), cy - R * Math.sin(d * Math.PI / 180)]
  s.circle(cx, cy, 2 * R, 0)
  const q = at(90), p = at(76), n1 = at(0), n2 = at(180)
  s.circle(...q, 30, 1).circle(...p, 30, 3).circle(...n1, 30, 'bad').circle(...n2, 30, 'bad')
  s.line(cx, cy, ...q, 1, { dash: true }).line(cx, cy, ...n1, 'bad', { dash: true }).line(cx, cy, ...n2, 'bad', { dash: true })
  s.text(q[0] - 22, q[1] - 8, 'x', { c: 1, bold: true, anchor: 'end' })
  s.text(390, 54, 'softmax share', { anchor: 'start', bold: true, size: 20 })
  const B = [['the other look', 0.576, 3], ['negative', 0.212, 'bad'], ['negative', 0.212, 'bad']]
  B.forEach(([t, v, c], i) => { const y = 82 + i * 66; s.text(390, y + 10, t, { anchor: 'start', c }).box(390, y + 18, v * 210, 24, c, [], { r: 4 }).text(398 + v * 210, y + 37, v.toFixed(2), { anchor: 'start', bold: true }) })
  s.text(300, 342, 'loss = −ln 0.576 = 0.55. If all are equal: ln 3 = 1.10', { bold: true, size: 20 })
})

draw('g2_balance', 372, 'Two looks with the scores 4 and 0, and 6 and 0. Sharpening alone gives both to the first output. Centering alone leaves soft answers. Together: the first image gets output 2, and the second gets output 1.', (s) => {
  const cols = [['sharp only', [[1, 0], [1, 0]], 'bad'], ['centre only', [[0.27, 0.73], [0.73, 0.27]], 2], ['both', [[0, 1], [1, 0]], 3]]
  s.text(18, 104, 'image 1', { anchor: 'start', c: 1, bold: true }).text(18, 130, '(4, 0)', { anchor: 'start', c: 1 }).text(18, 224, 'image 2', { anchor: 'start', c: 1, bold: true }).text(18, 250, '(6, 0)', { anchor: 'start', c: 1 })
  cols.forEach(([t, rows, c], k) => {
    const x = 128 + k * 160
    s.text(x + 62, 34, t, { bold: true, c })
    rows.forEach((r, i) => { const y = 152 + i * 120; s.line(x, y, x + 124, y, 0); r.forEach((v, j) => { const h = 4 + v * 72; s.box(x + 10 + j * 56, y - h, 46, h, c, [], { r: 3 }) }) })
    s.text(x + 33, 300, 'out 1').text(x + 91, 300, 'out 2')
  })
  s.text(300, 350, 'centering spreads, sharpening decides', { bold: true, size: 21 })
})

draw('g2_families', 404, 'Three families against collapse. Push apart: SimCLR and MoCo, need other samples. Steer the training: BYOL, SimSiam, and in part DINO and SwAV, whose targets are balanced. Put a price on bad statistics: Barlow Twins, VICReg, SIGReg.', (s) => {
  const R = [[1, 'push apart', 'SimCLR, MoCo', 'cost: many other samples'], [2, 'steer the targets', 'BYOL, SimSiam, DINO, SwAV', 'cost: hard to explain'], [3, 'a price for a bad cloud', 'Barlow Twins, VICReg, SIGReg', 'cost: a weight to tune']]
  R.forEach(([c, a, b, d], i) => {
    const y = 20 + i * 112, x = 76, m = y + 46
    s.box(146, y, 436, 92, c, [`*${a}`, b, `~${d}`])
    if (i === 0) s.circle(x - 30, m, 22, 1).circle(x + 30, m, 22, 1).arrow(x - 14, m, x - 54, m, 'bad').arrow(x + 14, m, x + 54, m, 'bad')
    if (i === 1) s.circle(x - 34, m, 26, 1).circle(x + 34, m, 26, 3).arrow(x - 18, m, x + 18, m, 2, { thick: true })
    if (i === 2) { for (const [u, v] of [[0, 0], [24, 10], [-22, 14], [8, -24], [-14, -18], [30, -14], [-34, -4], [2, 28]]) s.circle(x + u, m + v, 11, 1); s.circle(x, m, 84, 3) }
  })
  s.text(300, 386, 'all three keep the loss from being fooled', { bold: true, size: 21 })
})

// ---------- 9: VICReg
draw('g2_terms', 348, 'The three terms of VICReg as three pictures. Invariance pulls the two looks of each ball together. Variance pushes the cloud out to a spread of 1. Covariance turns a tilted line into a round cloud.', (s) => {
  const T = [['invariance', 'pairs meet'], ['variance', 'spread at least 1'], ['covariance', 'no copies']]
  T.forEach(([a, b], k) => {
    const x = 104 + k * 196, y = 142
    s.text(x, 32, a, { bold: true, size: 22 }).box(x - 86, 52, 172, 180, 0, []).text(x, 264, b)
    if (k === 0) for (const [u, v, w, z] of [[-60, -50, -14, -62], [20, 20, 62, 40], [-56, 50, -12, 64]]) { s.circle(x + u, y + v, 18, 1).circle(x + w, y + z, 18, 3); const m = [(u + w) / 2, (v + z) / 2]; s.arrow(x + u + 10, y + v, x + m[0] - 1, y + m[1], 2).arrow(x + w - 10, y + z, x + m[0] + 2, y + m[1], 2) }
    if (k === 1) { for (const [u, v] of [[-9, -9], [9, -7], [-7, 9], [10, 9]]) s.circle(x + u, y + v, 13, 1); for (const [u, v] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) s.arrow(x + u * 22, y + v * 22, x + u * 60, y + v * 60, 2, { thick: true }) }
    if (k === 2) { for (const t of [-56, -34, -12, 12, 34, 56]) s.circle(x + t, y - t, 14, 1); s.arrow(x - 16, y - 16, x - 56, y - 56, 2, { thick: true }).arrow(x + 16, y + 16, x + 56, y + 56, 2, { thick: true }) }
  })
  s.text(300, 318, 'weights 25, 25 and 1', { bold: true, size: 21 })
})

draw('g2_blind', 344, 'Left: a tilted line of points, covariance above 0: found. Right: points on a U-shaped curve, where one number is fully decided by the other, covariance 0: not found.', (s) => {
  s.text(150, 32, 'a line', { bold: true, size: 23 }).text(450, 32, 'a curve', { bold: true, size: 23 }).line(300, 16, 300, 300, 0, { dash: true })
  for (const x of [150, 450]) s.line(x - 104, 152, x + 104, 152, 0).line(x, 54, x, 246, 0)
  for (const t of [-1, -0.6, -0.2, 0.2, 0.6, 1]) s.circle(150 + t * 74, 152 - t * 74, 16, 1)
  for (const t of range(-1, 1, 0.25)) s.circle(450 + t * 84, 214 - t * t * 126, 16, 1)
  s.text(150, 282, 'covariance above 0', { c: 3, bold: true }).text(450, 282, 'covariance 0', { c: 'bad', bold: true })
  s.text(300, 330, 'the second copy is a copy too, and nobody sees it', { bold: true, size: 20 })
})

// ---------- 10: the slow teacher
draw('g2_loop', 402, 'The student reads look one and the predictor guesses. The teacher reads look two. The loss compares both. The gradient goes back through the predictor and the student only. The teacher is a slow moving average of the student.', (s) => {
  s.box(18, 76, 92, 58, 1, ['look 1']).arrow(112, 105, 148, 105, 1).box(152, 72, 126, 66, 1, ['*student', '~learns']).arrow(280, 105, 316, 105, 1).box(320, 72, 126, 66, 2, ['*predictor', '~learns']).arrow(448, 108, 512, 156, 2)
  s.box(18, 266, 92, 58, 3, ['look 2']).arrow(112, 295, 148, 295, 3).box(152, 258, 126, 74, 3, ['*teacher', '~slow copy']).arrow(280, 295, 512, 206, 3)
  s.circle(536, 180, 58, 0, 'loss').cross(398, 250, 15).text(400, 306, 'stop-gradient', { c: 'bad', bold: true })
  s.arrow(206, 142, 206, 254, 0, { thick: true }).text(218, 192, '0.4% new,', { anchor: 'start', bold: true }).text(218, 216, '99.6% old', { anchor: 'start', bold: true })
  s.curve([[540, 148], [530, 92], [490, 52], [400, 42], [290, 42], [232, 50]], 2, { dash: true }).head(222, 64, 2.3, 2).text(370, 28, 'gradient', { c: 2, bold: true })
  s.text(300, 382, 'only one side learns, the other one follows', { bold: true, size: 21 })
})

draw('g2_cliff', 322, 'The size p of one mode as a number line. With weight decay 0.10 there is a border at 0.117. A start below the border shrinks to zero. A start above it grows or shrinks to 0.683.', (s) => {
  const X = (p) => 50 + p * 560
  s.line(40, 150, 570, 150, 0, { thick: true })
  s.arrow(X(0.1), 110, X(0.015), 110, 'bad', { thick: true }).arrow(X(0.15), 110, X(0.64), 110, 3, { thick: true }).arrow(X(0.92), 110, X(0.72), 110, 3, { thick: true })
  s.circle(X(0), 150, 28, 'bad').circle(X(0.117), 150, 28, 0).circle(X(0.683), 150, 28, 3)
  s.text(X(0), 196, '0', { c: 'bad', bold: true }).text(X(0.117) + 6, 196, '0.117', { bold: true }).text(X(0.683), 196, '0.683', { c: 3, bold: true })
  s.text(44, 74, 'dies', { c: 'bad', bold: true, anchor: 'start' }).text(X(0.42), 74, 'grows', { c: 3, bold: true })
  s.text(X(0), 228, 'collapse', { c: 'bad', anchor: 'start' , size: 20 }).text(X(0.117) + 50, 196, 'the border', { anchor: 'start' }).text(X(0.683), 228, 'the mode lives', { c: 3 })
  s.text(300, 290, 'weight decay 0.10: a start below 0.117 is lost', { bold: true, size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_g2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).join(' '))

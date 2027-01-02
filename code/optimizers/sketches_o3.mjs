// Whiteboard sketches of source part 3. Usage: node code/optimizers/sketches_o3.mjs   (writes results/sketches_p3.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// LARS and LAMB
draw('o3_stride', 380, 'Two layers with the same learning rate of 0.1. Layer A has length 5 and a gradient of length 0.5, so it moves 0.05, which is 1 percent of its length. Layer B has length 0.1 and a gradient of length 10, so it moves 1, which is ten times its length.', (s) => {
  s.text(20, 34, 'one learning rate, 0.1, for both layers', { anchor: 'start', bold: true, size: 22 })
  s.text(20, 88, 'layer A', { anchor: 'start', bold: true, c: 1 }).box(110, 66, 300, 34, 1, ['length 5'], { r: 4 })
  s.line(110, 124, 114, 124, 2, { thick: true }).text(128, 131, 'step 0.05', { anchor: 'start', c: 2 }).text(430, 90, '1% of it', { anchor: 'start', c: 3, bold: true }).text(430, 118, 'too timid', { anchor: 'start' })
  s.line(20, 156, 580, 156, 0, { dash: true })
  s.text(20, 212, 'layer B', { anchor: 'start', bold: true, c: 1 }).box(110, 190, 14, 34, 1, [], { r: 3 }).text(138, 213, 'length 0.1', { anchor: 'start' })
  s.arrow(110, 250, 290, 250, 2, { thick: true }).text(128, 284, 'step 1', { anchor: 'start', c: 2 }).text(330, 232, 'ten times its length', { anchor: 'start', c: 'bad', bold: true }).text(330, 262, 'the layer is gone', { anchor: 'start' })
  s.text(20, 318, '(B is drawn larger than it is)', { anchor: 'start', size: 19.5 })
  s.text(300, 360, 'LARS: step 1% of each layer’s own length', { bold: true, size: 21 })
})
draw('o3_recipe', 300, 'The recipe of LAMB in four boxes: take the step that Adam wants, divide it by its own length, multiply by the length of the layer, multiply by the learning rate.', (s) => {
  const b = [[10, 1, ['*Adam’s', 'step u']], [160, 4, ['divide by', 'its length']], [310, 2, ['times length', 'of the layer']], [460, 3, ['times the', 'rate, 1%']]]
  for (const [x, c, t] of b) s.box(x, 70, 130, 84, c, t)
  for (const x of [141, 291, 441]) s.arrow(x, 112, x + 17, 112)
  s.text(75, 44, 'direction', { c: 1 }).text(225, 44, 'length is now 1', { c: 4 }).text(375, 190, 'in proportion', { c: 2 }).text(525, 190, 'your choice', { c: 3 })
  s.text(300, 244, 'put the gradient in the first box,', { size: 21 }).text(300, 274, 'add momentum, and you have LARS', { bold: true, size: 21 })
})

// Adafactor and 8-bit Adam
draw('o3_seats', 400, 'A table of four squared gradients, 4 and 8 in the first row, 1 and 3 in the second. The row sums are 12 and 4, the column sums 5 and 11, the total 16. Row times column divided by the total gives back 3.75, 8.25, 1.25 and 2.75.', (s) => {
  s.text(130, 34, 'the truth', { bold: true, size: 22 }).text(446, 34, 'rebuilt from the sums', { bold: true, size: 22, c: 3 })
  const V = [[4, 8], [1, 3]], R = [['3.75', '8.25'], ['1.25', '2.75']]
  for (const i of [0, 1]) for (const j of [0, 1]) { s.box(30 + j * 76, 56 + i * 76, 68, 68, 1, [`*${V[i][j]}`], { r: 6, size: 24 }); s.box(370 + j * 92, 56 + i * 76, 84, 68, 3, [`*${R[i][j]}`], { r: 6, size: 22 }) }
  s.circle(222, 90, 54, 2, '12', 22).circle(222, 166, 54, 2, '4', 22).circle(64, 246, 54, 2, '5', 22).circle(140, 246, 54, 2, '11', 22).text(222, 253, '16', { bold: true, size: 22 })
  s.arrow(264, 128, 352, 128, 3, { thick: true })
  s.text(300, 322, '12 × 5 ÷ 16 = 3.75', { bold: true, size: 24, c: 2 }).text(300, 364, 'keep only the orange numbers, never the blue ones', { size: 21 })
})
draw('o3_bytes', 390, 'Bytes that each optimizer keeps for one weight, drawn as rows of small boxes. AdamW keeps eight: four for m and four for v. 8-bit Adam keeps two. Adafactor keeps almost nothing in a large matrix.', (s) => {
  s.text(20, 34, 'kept for one weight, one box is one byte', { anchor: 'start', bold: true, size: 21 })
  const row = (y, n, m, v) => { s.text(20, y + 30, n, { anchor: 'start', bold: true }); for (let i = 0; i < m + v; i++) s.box(180 + i * 42, y, 36, 44, i < m ? 1 : 2, [i < m ? '*m' : '*v'], { r: 5 }) }
  row(60, 'AdamW', 4, 4); s.text(524, 90, '8 bytes', { anchor: 'start' })
  row(134, '8-bit Adam', 1, 1); s.text(276, 164, '2 bytes (+ a scale a block)', { anchor: 'start' })
  s.text(20, 238, 'Adafactor', { anchor: 'start', bold: true }).box(180, 224, 6, 20, 2, [], { r: 1 }).text(202, 238, 'one for each row and column', { anchor: 'start' })
  s.line(20, 274, 580, 274, 0, { dash: true })
  s.text(300, 314, 'a model of 7 billion weights:', { size: 21 }).text(300, 352, '56 GB,  14 GB,  or far below 1 GB', { bold: true, size: 24, c: 3 })
})

// Lion
draw('o3_arrows', 380, 'Three weights with slopes 10, minus 0.2 and 0.001. Gradient descent moves them by bars of very different lengths. The sign moves each of them by the same length, only the direction differs.', (s) => {
  s.text(90, 36, 'slope', { bold: true, size: 22 }).text(280, 36, 'gradient descent', { bold: true, size: 22, c: 2 }).text(490, 36, 'sign', { bold: true, size: 22, c: 1 })
  s.line(280, 56, 280, 290, 0, { dash: true }).line(490, 56, 490, 290, 0, { dash: true })
  for (const [i, [t, len, d]] of [['10', 110, -1], ['−0.2', 14, 1], ['0.001', 0, -1]].entries()) {
    const y = 94 + i * 76
    s.text(90, y + 7, t, { size: 24 })
    if (len) s.arrow(280, y, 280 + d * len, y, 2, { thick: true }); else s.circle(280, y, 9, 2)
    s.arrow(490, y, 490 + d * 62, y, 1, { thick: true })
  }
  s.text(300, 330, 'down the slope, always the same stride', { bold: true, size: 22 }).text(300, 362, 'no slope is too small to count, and none is too large', { size: 20 })
})
draw('o3_two', 390, 'Lion as a flow. The new gradient goes two ways. Ten percent of it is mixed with the memory for the step of today, and then only the sign is kept. One percent of it goes into the memory for later.', (s) => {
  s.box(20, 150, 130, 74, 2, ['*new', '*gradient']).box(232, 40, 160, 80, 1, ['*mix for today', '90% memory', '10% new'], { size: 19.5 }).box(458, 44, 124, 72, 3, ['*sign', '+1 or −1'])
  s.box(232, 256, 160, 80, 4, ['*memory m', '99% old', '1% new'], { size: 19.5 })
  s.arrow(152, 170, 228, 92, 2).arrow(152, 206, 228, 290, 2).arrow(394, 80, 454, 80, 1, { thick: true }).arrow(312, 252, 312, 124, 4, { dash: true })
  s.text(330, 196, 'used first', { anchor: 'start', c: 4 }).text(520, 152, 'the step', { bold: true, c: 3 }).text(408, 292, 'then refreshed,', { anchor: 'start' }).text(408, 320, 'for tomorrow', { anchor: 'start' })
  s.text(300, 374, 'one memory, used with two speeds', { bold: true, size: 22 })
})

// Sophia
draw('o3_bowls', 350, 'Two bowls. A wide bowl bends slowly and a narrow bowl bends fast. At the marked points both have the same slope, but the bottom is far away in the wide bowl and near in the narrow one.', (s) => {
  const bowl = (cx, a, w, c) => s.curve([-1, -.75, -.5, -.25, 0, .25, .5, .75, 1].map((k) => [cx + k * w, 250 - a * (k * w) ** 2]), c, { thick: true })
  bowl(160, 0.0085, 138, 1); bowl(450, 0.034, 72, 2)
  // slope 2 a d is equal: d = 88 and 22
  s.circle(248, 250 - 0.0085 * 88 * 88, 20, 3).circle(472, 250 - 0.034 * 22 * 22, 20, 3)
  s.line(206, 250 - 65.8 + 62.8, 284, 250 - 65.8 - 53.9, 3, { dash: true }).line(446, 250 - 16.5 + 38.9, 504, 250 - 16.5 - 47.9, 3, { dash: true })
  s.arrow(248, 282, 164, 282, 1, { thick: true }).arrow(478, 282, 450, 282, 2, { thick: true })
  s.text(160, 40, 'bends slowly', { bold: true, c: 1, size: 22 }).text(450, 40, 'bends fast', { bold: true, c: 2, size: 22 }).text(206, 312, 'far to go').text(464, 312, 'near')
  s.text(300, 342, 'both dots have the same slope', { bold: true, size: 20 })
})
draw('o3_clip', 400, 'The step of Sophia against the ratio of average gradient to gamma times curvature. Between minus 1 and 1 the step grows in proportion, which is the Newton part. Outside it is flat, which is the sign part.', (s) => {
  s.line(40, 190, 560, 190).line(300, 40, 300, 320)
  s.line(60, 280, 210, 280, 2, { thick: true }).line(210, 280, 390, 100, 3, { thick: true }).line(390, 100, 540, 100, 2, { thick: true })
  s.text(470, 80, 'only the sign', { c: 2, bold: true }).text(130, 312, 'only the sign', { c: 2, bold: true }).text(236, 138, 'Newton’s step', { c: 3, bold: true, anchor: 'end' }).arrow(238, 142, 322, 160, 3)
  s.line(390, 182, 390, 198).line(210, 182, 210, 198).text(390, 222, '1').text(206, 176, '−1').text(312, 56, 'step', { anchor: 'start' }).text(556, 222, 'm / (γ h)', { anchor: 'end' })
  s.text(300, 352, 'trust the curvature while the step is small,', { size: 21 }).text(300, 382, 'and never go further than the learning rate', { bold: true, size: 21 })
})

// SAM
draw('o3_shift', 370, 'A narrow and a wide valley. The solid curve is the loss on the training data. The dashed curve is the loss on new data, moved a little to the side. At the bottom of the narrow valley the new loss is high, at the bottom of the wide valley it is still low.', (s) => {
  const land = (dx) => [[30, 90], [84, 110], [120, 180], [140, 272], [156, 272], [176, 180], [214, 104], [262, 92], [310, 130], [360, 206], [412, 256], [460, 256], [510, 206], [556, 120]].map(([x, y]) => [x + dx, y])
  s.curve(land(0), 1, { thick: true }).curve(land(22), 2, { dash: true })
  s.circle(148, 274, 18, 3).circle(436, 260, 18, 3)
  s.line(148, 264, 148, 222, 'bad', { thick: true }).text(20, 322, 'narrow: a small shift', { anchor: 'start', bold: true }).text(20, 350, 'costs a lot', { anchor: 'start', c: 'bad', bold: true })
  s.text(340, 322, 'wide: a small shift', { anchor: 'start', bold: true }).text(340, 350, 'costs almost nothing', { anchor: 'start', c: 3, bold: true })
  s.text(250, 32, 'training loss', { c: 1, bold: true }).text(440, 32, 'loss on new data', { c: 2, bold: true })
})
draw('o3_moves', 400, 'One step of SAM as four small pictures: measure the slope here, climb a short way up, measure the slope there, go back and step with the second slope.', (s) => {
  const P = [[10, 10, '1  slope here'], [306, 10, '2  climb by ρ'], [10, 204, '3  slope up there'], [306, 204, '4  go back, then step']]
  P.forEach(([x, y, t], i) => {
    s.box(x, y, 284, 184, 0, []); s.text(x + 16, y + 32, t, { anchor: 'start', bold: true, size: 21, c: [1, 2, 2, 3][i] })
    const g = (k) => [x + 142 + k * 120, y + 160 - 92 * k * k]
    s.curve([-1, -.7, -.4, 0, .4, .7, 1].map(g), 0)
    const a = g(0.5), b = g(0.82), c = g(-0.04), [, A] = a
    s.circle(a[0], a[1] - 9, 18, 1)
    if (i === 0) s.line(a[0] - 38, A + 20, a[0] + 42, A - 38, 1, { thick: true })
    if (i === 1) s.circle(b[0], b[1] - 9, 18, 2).arrow(a[0] + 2, A - 24, b[0] - 12, b[1] - 16, 2)
    if (i === 2) s.circle(b[0], b[1] - 9, 18, 2).line(b[0] - 24, b[1] + 26, b[0] + 30, b[1] - 42, 2, { thick: true })
    if (i === 3) s.circle(c[0], c[1] - 9, 18, 3).arrow(a[0] - 12, A - 8, c[0] + 14, c[1] - 16, 3, { thick: true })
  })
})
fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F)); console.log(Object.keys(F).length, 'sketches')

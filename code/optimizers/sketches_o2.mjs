// Sketches of part2.md. Usage: node code/optimizers/sketches_o2.mjs   (writes results/sketches_p2.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const split = (s, h) => s.line(300, 20, 300, h, 0, { dash: true })

draw('o2_words', 360, 'Ten examples in a row. The common word is in all ten and gives ten slopes. The rare word is in only one and gives one slope.', (s) => {
  s.text(300, 36, '10 examples', { size: 22 })
  for (let i = 0; i < 10; i++) { s.box(40 + i * 53, 62, 44, 44, 1, ['the'], { size: 19.5, r: 5 }); i === 7 ? s.box(40 + i * 53, 190, 44, 44, 2, [], { r: 5 }) : s.box(40 + i * 53, 190, 44, 44, 0, [], { r: 5, dash: true }) }
  s.text(40, 144, '10 slopes: this weight learns fast', { c: 1, anchor: 'start' })
  s.text(40, 272, '1 slope: “glacier” has hardly moved', { c: 2, anchor: 'start' })
  s.text(300, 334, 'AdaGrad: the rare one gets a longer step', { size: 22, bold: true, c: 3 })
})
draw('o2_fade', 330, 'A notebook that gets thicker from left to right, and below it arrows that get shorter: 1, 0.5, 0.25, 0.1.', (s) => {
  const v = [[1, 1], [4, .5], [16, .25], [100, .1]]
  v.forEach(([n, a], i) => {
    const x = 84 + i * 144, hh = 26 + i * 34
    s.box(x - 46, 172 - hh, 92, hh, 4, [], { hatch: i === 3, r: 4 }); for (let y = 172 - hh + 12; y < 168; y += 12) s.line(x - 34, y, x + 34, y, 0)
    s.text(x, 202, `G = ${n}`); s.arrow(x - 50, 240, x - 50 + 100 * a + 4, 240, 2, { thick: true }); s.text(x, 280, `step ${a}`, { c: 2 })
  })
  s.text(300, 318, 'The notebook only grows, so the steps only shrink.', { size: 21 })
})
draw('o2_window', 360, 'Two rows of bars for old and new slopes. In the upper row every bar is equally dark. In the lower row old bars are short and new ones tall.', (s) => {
  s.text(30, 40, 'AdaGrad: every slope counts fully', { anchor: 'start', c: 4, bold: true, size: 21 })
  s.text(30, 196, 'RMSProp: old slopes fade', { anchor: 'start', c: 3, bold: true, size: 21 })
  for (let i = 0; i < 12; i++) { s.box(40 + i * 44, 60, 32, 80, 4, [], { r: 3 }); const h = 84 * .78 ** (11 - i); s.box(40 + i * 44, 300 - h, 32, h, 3, [], { r: 3 }) }
  s.text(40, 166, 'first step', { anchor: 'start' }).text(560, 166, 'now', { anchor: 'end' }).text(40, 334, 'first step', { anchor: 'start' }).text(560, 334, 'now', { anchor: 'end' })
})
draw('o2_vote', 340, 'Nine small arrows to the left and one long arrow to the right, which are equally long in total. Below, with only the sign, nine equal arrows against one.', (s) => {
  s.text(300, 36, 'ten batches, ten slopes', { size: 22 })
  for (let i = 0; i < 9; i++) s.arrow(292 - i * 27, 84, 270 - i * 27, 84, 1, { thick: true })
  s.arrow(310, 84, 552, 84, 2, { thick: true })
  s.text(170, 118, '9 times 0.1', { c: 1 }).text(430, 118, 'once 0.9', { c: 2 }).text(300, 152, 'equal: the weight stays', { c: 3, bold: true })
  s.line(30, 176, 570, 176, 0, { dash: true })
  for (let i = 0; i < 9; i++) s.arrow(292 - i * 27, 224, 270 - i * 27, 224, 1, { thick: true })
  s.arrow(310, 224, 336, 224, 2, { thick: true })
  s.text(170, 258, '9 votes', { c: 1 }).text(400, 258, '1 vote', { c: 2 }).text(300, 302, 'only the sign: the weight runs away', { c: 'bad', bold: true })
})
draw('o2_flow', 440, 'The slope goes into two boxes, the average of slopes and the average of squares. Each is divided by a number that corrects its start at 0. The first is divided by the root of the second, times the rate, and that is the step.', (s) => {
  s.box(220, 16, 160, 54, 0, ['*slope g'])
  s.arrow(250, 74, 160, 108, 1, { thick: true }).arrow(350, 74, 440, 108, 3, { thick: true })
  s.box(40, 112, 220, 76, 1, ['*m: which way', 'average of g']).box(340, 112, 220, 76, 3, ['*v: how large', 'average of g × g'])
  s.arrow(150, 192, 150, 222, 1, { thick: true }).arrow(450, 192, 450, 222, 3, { thick: true })
  s.box(40, 226, 220, 54, 2, ['m / (1 − β₁ᵗ)']).box(340, 226, 220, 54, 2, ['v / (1 − β₂ᵗ)'])
  s.arrow(160, 284, 240, 326, 1, { thick: true }).arrow(440, 284, 360, 326, 3, { thick: true })
  s.box(150, 330, 300, 76, 4, ['*corrected m / root of v', 'times the learning rate']).text(300, 432, 'the step for this weight', { size: 21 })
})
draw('o2_pull', 380, 'Two weights, one loud and one quiet. With L2 inside Adam the pull arrow on the loud weight is tiny and on the quiet one huge. With AdamW both arrows are equal.', (s) => {
  split(s, 340); s.text(150, 38, 'L2 inside Adam', { size: 23, bold: true, c: 'bad' }).text(450, 38, 'AdamW', { size: 23, bold: true, c: 3 })
  for (const x of [0, 300]) { s.box(x + 46, 70, 84, 190, 1, [], { r: 4 }).box(x + 172, 70, 84, 190, 4, [], { r: 4 }); s.text(x + 88, 292, 'loud').text(x + 214, 292, 'quiet') }
  s.arrow(88, 74, 88, 92, 2, { thick: true }).arrow(214, 74, 214, 246, 2, { thick: true }).arrow(388, 74, 388, 128, 2, { thick: true }).arrow(514, 74, 514, 128, 2, { thick: true })
  s.text(150, 330, 'unfair').text(450, 330, 'the same share').text(300, 368, 'orange: the pull toward zero', { c: 2 })
})
draw('o2_where', 400, 'Two flows. In the upper one the pull joins the slope and goes through the memories and the division. In the lower one the pull goes straight to the weight.', (s) => {
  const row = (y, name, c) => { s.text(24, y - 46, name, { anchor: 'start', size: 22, bold: true, c }); s.box(24, y - 26, 100, 54, 0, ['slope']).box(222, y - 26, 180, 54, 1, ['m, v, divide']).box(476, y - 26, 104, 54, 0, ['weight']); s.arrow(128, y, 218, y, 0, { thick: true }).arrow(406, y, 472, y, 0, { thick: true }) }
  row(82, 'Adam with L2', 'bad'); s.box(118, 138, 110, 46, 2, ['pull']).arrow(173, 134, 173, 92, 2, { thick: true }).text(250, 168, 'it gets divided too', { anchor: 'start', c: 'bad' })
  s.line(20, 208, 580, 208, 0, { dash: true })
  row(286, 'AdamW', 3); s.box(384, 342, 110, 46, 2, ['pull']).arrow(439, 338, 439, 296, 2, { thick: true }).text(366, 372, 'it arrives unchanged', { anchor: 'end', c: 3 })
})
draw('o2_tree', 430, 'Adam in the middle. AMSGrad, AdaMax and AdaBelief change the size. NAdam and Adan change the direction. RAdam changes the start.', (s) => {
  s.box(225, 176, 150, 70, 4, ['*Adam'], { size: 26 })
  s.text(110, 34, 'the size, v', { c: 3, bold: true, size: 22 }).text(490, 34, 'the direction, m', { c: 1, bold: true, size: 22 }).text(500, 298, 'the start', { c: 2, bold: true, size: 22 })
  ;[['AMSGrad', 50], ['AdaMax', 126], ['AdaBelief', 306]].forEach(([n, y]) => s.box(24, y, 150, 54, 3, [n]))
  ;[['NAdam', 50], ['Adan', 126]].forEach(([n, y]) => s.box(426, y, 150, 54, 1, [n])); s.box(386, 314, 150, 54, 2, ['RAdam'])
  s.arrow(224, 184, 178, 92, 3).arrow(220, 198, 178, 162, 3).arrow(224, 236, 178, 318, 3).arrow(376, 184, 422, 92, 1).arrow(380, 198, 422, 162, 1).arrow(350, 250, 420, 310, 2)
  s.text(300, 410, 'Each repair changes one part.', { size: 21 })
})
draw('o2_max', 350, 'Five slopes, 1, 1, 10, 1, 1, as bars. A line for the average jumps to 5.8 and sinks. A line for the maximum jumps to 10 and stays near 10.', (s) => {
  const g = [1, 1, 10, 1, 1], u = [1, 1, 10, 9.99, 9.98], r = [1, 1, 5.83, 5.08, 4.56], X = (i) => 80 + i * 96, Y = (v) => 286 - v * 21
  s.line(36, 286, 540, 286); g.forEach((v, i) => s.box(X(i) - 22, Y(v), 44, v * 21, 0, [], { r: 3 }).text(X(i), 314, String(v)))
  for (let i = 1; i < 5; i++) { s.line(X(i - 1), Y(u[i - 1]) - 4, X(i), Y(u[i]) - 4, 2, { thick: true }); s.line(X(i - 1), Y(r[i - 1]), X(i), Y(r[i]), 1, { thick: true }) }
  s.text(590, Y(10) + 4, 'max', { c: 2, anchor: 'end', bold: true }).text(590, Y(4.56) + 6, 'average', { c: 1, anchor: 'end', bold: true }).text(300, 342, 'the slopes', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F)); console.log(Object.keys(F).length, 'sketches')

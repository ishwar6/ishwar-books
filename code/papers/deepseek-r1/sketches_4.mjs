// The newer whiteboard sketches of the source part4.md. Every number is in the text of the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches_4.mjs   (writes results/sketches_4.json; then run assemble.py 4)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// Ballots: every tile is one of 64 answers.
draw('rk4_votes', 476, 'Two rows of 64 ballots. In both, 26 are right. Above, the 38 wrong ones scatter over 20 values and the right value wins. Below, 29 wrong ones agree on one value and that value wins.', (s) => {
  const pile = (x, y, n, c, cols) => { for (let i = 0; i < n; i++) s.box(x + (i % cols) * 17, y - Math.floor(i / cols) * 17, 14, 14, c, [], { r: 3 }) }
  s.text(14, 30, 'wrong answers scatter', { size: 22, bold: true, anchor: 'start' })
  pile(24, 146, 26, 3, 7)
  for (let i = 0; i < 20; i++) pile(178 + i * 20.4, 146, i < 18 ? 2 : 1, 'bad', 1)
  s.line(14, 166, 590, 166)
  s.text(84, 194, '26 right', { size: 20, bold: true, c: 3 }).text(382, 194, '38 wrong, on 20 values', { size: 20 })
  s.text(382, 92, 'the right value wins', { size: 21, bold: true, c: 3 })
  s.text(14, 262, 'wrong answers agree', { size: 22, bold: true, anchor: 'start' })
  pile(24, 390, 26, 3, 7)
  pile(220, 390, 29, 'bad', 7)
  for (let i = 0; i < 5; i++) pile(420 + i * 34, 390, i < 4 ? 2 : 1, 'bad', 1)
  s.line(14, 410, 590, 410)
  s.text(84, 438, '26 right', { size: 20, bold: true, c: 3 }).text(280, 438, '29 agree', { size: 20, bold: true, c: 'bad' }).text(495, 438, '9 others', { size: 20 })
  s.text(470, 336, 'the wrong value wins', { size: 21, bold: true, c: 'bad' })
})

// Two bell shapes to one scale: 1 point is 9.1 units wide.
draw('rk4_noise', 392, 'Two bell curves on one scale. With one answer for each of 30 problems, the standard error is at most 9.1 points. With 16 answers each, it is at most 2.3 points.', (s) => {
  const bell = (cx, base, sd, h, c) => { const p = []; for (let i = -24; i <= 24; i++) { const z = i / 10; p.push([cx + z * sd, base - h * Math.exp(-z * z / 2)]) } s.curve(p, c, { thick: true }) }
  const U = 9.1   // units for one point
  s.text(300, 30, 'the standard error of one score, at most', { size: 22, bold: true })
  s.line(14, 186, 590, 186).line(14, 340, 590, 340)
  bell(210, 186, 9.1 * U, 96, 2)
  bell(210, 340, 2.3 * U, 104, 3)
  s.line(210, 84, 210, 192, 'q', { dash: true }).line(210, 232, 210, 346, 'q', { dash: true })
  s.text(480, 106, '1 answer each', { size: 20 }).text(480, 138, '9.1 points', { size: 23, bold: true, c: 2 })
  s.text(480, 262, '16 answers each', { size: 20 }).text(480, 294, '2.3 points', { size: 23, bold: true, c: 3 })
  s.text(210, 376, 'the true score', { size: 20, c: 'q' })
})

// The same penalty poured over 100 and over 1,000 tokens. The two blocks have the same area.
draw('rk4_spread', 372, 'The same penalty is spread over 100 tokens and over 1,000 tokens. Each token of the long answer gets ten times less.', (s) => {
  s.text(300, 30, 'one penalty, spread over the tokens', { size: 22, bold: true })
  s.line(20, 226, 594, 226, 0, { thick: true })
  s.shape([[40, 66], [86, 66], [86, 226], [40, 226]], 'bad')
  s.shape([[126, 210], [586, 210], [586, 226], [126, 226]], 'bad')
  s.arrow(65, 270, 65, 236, 0).text(78, 294, '100 tokens', { size: 20, bold: true }).text(78, 322, '1/100 each', { size: 20, c: 'bad' })
  s.arrow(350, 270, 350, 236, 0).text(350, 294, '1,000 tokens', { size: 20, bold: true }).text(350, 322, '1/1,000 each', { size: 20, c: 'bad' })
  s.text(350, 120, 'Each token of the long answer', { size: 20 }).text(350, 148, 'is pushed ten times more gently.', { size: 20 })
})

draw('rk4_time', 452, 'A timeline of the R1-Zero run. Step 200: 15.6 percent. Steps 4,000 to 7,000: the word wait shows up. Step 8,200: the length limit doubles. Step 8,400: the v1 curve ends at 71.0 percent. Step 10,400: training ends, 77.9 percent.', (s) => {
  // The line runs down the page, so every step has room for its label.
  const Y = (step) => 60 + (step / 10400) * 350
  s.text(300, 30, 'one run, 10,400 steps', { size: 22, bold: true })
  s.line(170, Y(0), 170, Y(10400), 0, { thick: true })
  s.box(162, Y(4000), 16, Y(7000) - Y(4000), 4, [], { r: 5 })
  const at = (step, y, c, a, b) => { s.circle(170, Y(step), 16, c).line(182, Y(step), 214, y - 6, c); s.text(150, Y(step) + 7, step.toLocaleString('en-US'), { size: 20, anchor: 'end' }).text(222, y, a, { size: 20, bold: true, anchor: 'start', c: c || undefined }); if (b) s.text(222, y + 25, b, { size: 19.5, anchor: 'start' }) }
  at(200, 72, 1, '15.6% pass@1', 'the first point of the curve')
  s.text(150, Y(4000) + 9, '4,000', { size: 20, anchor: 'end' }).text(150, Y(7000) + 4, '7,000', { size: 20, anchor: 'end' })
  s.text(222, Y(5500) - 4, '"wait" shows up', { size: 20, bold: true, anchor: 'start', c: 4 }).text(222, Y(5500) + 21, 'now and then', { size: 19.5, anchor: 'start' })
  at(8200, Y(8200) - 14, 2, 'the length limit doubles', '32,768 to 65,536 tokens')
  s.line(178, Y(8400) + 4, 214, Y(8400) + 36, 0).text(222, Y(8400) + 46, 'step 8,400: v1 ends, 71.0%', { size: 20, anchor: 'start' })
  at(10400, Y(10400) + 16, 3, '77.9% pass@1, the end')
})

draw('rk4_loop', 430, 'A loop of four boxes: the step with a wrong sign, the doubt, the rejection and the repaired product. The repair leads out to the answer 6 plus 9i.', (s) => {
  s.text(300, 30, 'write, doubt, reject, repair', { size: 22, bold: true })
  s.box(24, 56, 236, 86, 'bad', ['*(6 - 12i) - 3i', '~the sign is wrong'])
  s.box(340, 56, 236, 86, 2, ['*"Wait, hold on"', '~a doubt'])
  s.box(340, 214, 236, 86, 2, ['*"that\'s not right"', '~the step is rejected'])
  s.box(24, 214, 236, 86, 3, ['*6 + 12i - 3i', '~the product again'], { hatch: true })
  s.arrow(266, 99, 334, 99, 0, { thick: true }).arrow(458, 148, 458, 208, 0, { thick: true }).arrow(334, 257, 266, 257, 0, { thick: true })
  s.arrow(142, 306, 142, 344, 3, { thick: true })
  s.box(24, 350, 236, 58, 3, ['*6 + 9i'], { size: 24 })
  s.text(458, 374, '1,579 tokens for', { size: 20 }).text(458, 400, 'a one-line sum', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_4.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

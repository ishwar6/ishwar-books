// The newer whiteboard sketches of the source part5.md. Every number is in the text of the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches_5.mjs   (writes results/sketches_5.json; then run assemble.py 5)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// Arrows to scale: 1 unit of advantage is 44 units of height.
draw('rk5_lone', 400, 'Sixteen answers in a row. Fifteen are wrong and get a small push down of 0.258 each. One is right and gets a push up of 3.873.', (s) => {
  const base = 236, X = (i) => 36 + i * 35
  for (let i = 0; i < 16; i++) {
    const right = i === 5
    s.box(X(i) - 14, base - 14, 28, 28, right ? 3 : 'bad', [], { r: 6 })
    if (right) s.arrow(X(i), base - 20, X(i), base - 20 - 3.873 * 44, 3, { thick: true })
    else s.line(X(i), base + 20, X(i), base + 20 + 0.258 * 44, 'bad', { thick: true })
  }
  s.text(X(5) + 20, 74, 'one right answer', { size: 21, bold: true, anchor: 'start', c: 3 }).text(X(5) + 20, 104, '+3.873', { size: 23, bold: true, anchor: 'start', c: 3 })
  s.text(X(5) + 20, 134, 'with all its odd habits', { size: 20, anchor: 'start' })
  s.text(300, 298, 'fifteen wrong answers: -0.258 each', { size: 21, bold: true, c: 'bad' })
  s.text(300, 342, 'All sixteen pushes add up to 0.', { size: 20 }).text(300, 370, 'The whole push up goes to one lucky answer.', { size: 20 })
})

// Ten points: four inside, six outside.
draw('rk5_box', 372, 'A box with ten points thrown into it. An odd shape in the box holds four of them. Those four are kept, the other six are rejected.', (s) => {
  s.box(20, 20, 340, 270, 0, [], { r: 4 })
  s.shape([[112, 90], [206, 60], [292, 112], [268, 196], [196, 178], [128, 226], [80, 160]], 3)
  for (const [x, y] of [[140, 122], [208, 100], [240, 150], [122, 186]]) s.circle(x, y, 15, 3)
  for (const [x, y] of [[54, 62], [318, 58], [326, 178], [58, 252], [214, 246], [312, 254]]) s.cross(x, y, 8)
  s.text(190, 322, 'the box: easy to sample', { size: 20 })
  s.circle(400, 84, 15, 3).text(420, 91, '4 inside: keep', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.cross(400, 130, 8).text(420, 137, '6 outside: drop', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.text(392, 196, 'For a model:', { size: 20, anchor: 'start', bold: true })
  s.text(392, 224, 'points = answers', { size: 20, anchor: 'start' }).text(392, 252, 'shape = right ones', { size: 20, anchor: 'start' })
})

draw('rk5_scale', 372, 'A balance with answer A, score 2, on the heavy side and answer B, score 1, on the light side. The gap of 1 means that A is preferred 73 times in 100.', (s) => {
  s.line(110, 176, 490, 96, 0, { thick: true })
  s.shape([[300, 140], [330, 250], [270, 250]], 0)
  s.line(110, 176, 60, 226, 0).line(110, 176, 160, 226, 0).line(490, 96, 440, 146, 0).line(490, 96, 540, 146, 0)
  s.box(36, 228, 148, 62, 3, ['*A: score 2'], { hatch: true }).box(416, 148, 148, 62, 1, ['*B: score 1'])
  s.text(300, 36, 'a gap of 1 between two scores', { size: 22, bold: true })
  s.text(110, 324, '73 in 100', { size: 23, bold: true, c: 3 }).text(490, 324, '27 in 100', { size: 23, bold: true, c: 1 })
  s.text(300, 324, 'preferred', { size: 20 })
  s.text(300, 356, 'Only the gap counts, not the two scores.', { size: 20 })
})

// The bar is to scale: 1,700 steps on 560 units.
draw('rk5_steps', 290, 'A bar of 1,700 training steps to scale. Rules alone give the reward for the first 1,300 steps. Reward models join for the last 400.', (s) => {
  const X = (n) => 20 + (n / 1700) * 560
  s.text(300, 30, 'the last RL stage: 1,700 steps', { size: 22, bold: true })
  s.box(X(0), 92, X(1300) - X(0), 74, 1, ['*rules only', '~1,300 steps'], { r: 6 })
  s.box(X(1300), 92, X(1700) - X(1300), 74, 2, ['*+ judges', '~400 steps'], { r: 6, hatch: true })
  s.text(X(1300), 80, '1,300', { size: 20 }).text(X(1700), 80, '1,700', { size: 20, anchor: 'end' }).text(X(0), 80, '0', { size: 20, anchor: 'start' })
  s.arrow(X(1500), 214, X(1500), 174, 2)
  s.text(580, 238, 'letters, stories, advice', { size: 20, anchor: 'end' })
  s.text(580, 266, 'the last 23.5% of the stage', { size: 20, anchor: 'end', bold: true, c: 2 })
  s.text(20, 206, 'maths, code, logic', { size: 20, anchor: 'start' })
})
fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

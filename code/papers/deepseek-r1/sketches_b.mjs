// New whiteboard sketches of the two Background pages. Every number is on the page of its sketch.
// Usage: node code/papers/deepseek-r1/sketches_b.mjs   (writes results/sketches_b.json; the assembler reads it)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rkb_cards', 420, 'Three hidden words of a text. The model gives the right word a share of 0.5, 0.25 and 0.9. The costs are bars drawn to scale: 0.693, 1.386 and 0.105. Their mean is 0.728.', (s) => {
  const x = [150, 300, 450], p = ['0.5', '0.25', '0.9'], cost = [0.693, 1.386, 0.105], base = 344, k = 105
  s.box(14, 20, 106, 58, 0, ['a word'])
  p.forEach((v, i) => {
    s.box(x[i], 20, 126, 58, i === 1 ? 2 : 1, ['?'], { hatch: true, size: 24 })
    s.text(x[i] + 63, 112, `share ${v}`, { size: 20 })
    s.box(x[i] + 28, base - cost[i] * k, 70, cost[i] * k, i === 1 ? 2 : 1, [], { r: 3 })
    s.text(x[i] + 63, base - cost[i] * k - 12, String(cost[i]), { size: 21, bold: true, c: i === 1 ? 2 : 1 })
  })
  s.line(120, base, 584, base, 0, { thick: true }).text(62, base - 60, 'the cost', { size: 21, bold: true }).text(62, base - 34, 'of each', { size: 20 }).text(62, base - 8, 'guess', { size: 20 })
  s.text(300, 394, 'the loss is the mean cost: 0.728', { size: 21, bold: true })
})

draw('rkb_curve', 420, 'An S-shaped curve. Along the bottom, the lead of one score over the other, from minus 3 to 3. The height is the chance to win. A lead of 0 gives one half, a lead of 0.8 gives 0.690, a lead of 3 gives 0.953.', (s) => {
  const X = (d) => 300 + d * 76, Y = (p) => 320 - 250 * p, f = (d) => 1 / (1 + Math.exp(-d))
  s.arrow(60, 320, 586, 320, 0).line(300, 320, 300, 50, 0, { dash: true })
  s.line(60, Y(1), 560, Y(1), 0, { dash: true }).text(66, Y(1) - 12, 'always wins: 1', { size: 19.5, anchor: 'start', c: 'q' })
  const pts = []; for (let d = -3.1; d <= 3.31; d += 0.4) pts.push([X(d), Y(f(d))])
  s.curve(pts, 1, { thick: true })
  s.circle(X(0), Y(0.5), 16, 0).text(X(0) - 18, Y(0.5) - 6, 'equal: one half', { size: 20, anchor: 'end' })
  s.circle(X(0.8), Y(f(0.8)), 18, 2).text(X(0.8) + 20, Y(f(0.8)) + 24, '0.8 ahead: 0.690', { size: 21, bold: true, c: 2, anchor: 'start' })
  s.circle(X(3), Y(f(3)), 18, 3).text(X(3) + 40, Y(1) - 14, '3 ahead: 0.953', { size: 21, bold: true, c: 3 , anchor: 'end' })
  ;[-3, 0, 3].forEach((d) => s.text(X(d), 350, d < 0 ? '\u22123' : String(d), { size: 20 }))
  s.text(300, 392, 'winner\u2019s score minus loser\u2019s score', { size: 21, bold: true })
})

draw('rkb_mem', 350, 'Four bars drawn to scale for a 7B policy. Policy 112 gigabytes, trained. Critic 112 gigabytes, trained. Reference 14 gigabytes, frozen. Reward model 14 gigabytes, frozen. The critic is the one that GRPO removes.', (s) => {
  const k = 3, rows = [['policy', 112, 1, 'trained'], ['critic', 112, 2, 'trained'], ['reference', 14, 0, 'frozen'], ['reward', 14, 0, 'frozen']]
  rows.forEach(([n, gb, c, how], i) => {
    const y = 20 + i * 66
    s.text(118, y + 31, n, { size: 21, bold: true, anchor: 'end' })
    s.box(130, y, gb * k, 46, c, gb > 50 ? [`${gb} GB, ${how}`] : [], { hatch: i === 1, r: 6 })
    if (gb < 50) s.text(130 + gb * k + 14, y + 31, `${gb} GB, ${how}`, { size: 20, anchor: 'start' })
    if (i === 1) s.text(482, y + 21, 'GRPO', { size: 20, bold: true, c: 2, anchor: 'start' }).text(482, y + 45, 'drops it', { size: 20, bold: true, c: 2, anchor: 'start' })
  })
  s.text(300, 326, '252 GB in all, and 44% of it is the critic', { size: 21, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// The newer whiteboard sketches of the source part6.md. Every number is in the text of the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches_6.mjs   (writes results/sketches_6.json; then run assemble.py 6)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk6_temp', 390, 'Before and after a higher temperature. At T = 1 the bars of dog, wolf and cat are 0.867, 0.117 and 0.016. At T = 2 they are 0.665, 0.245 and 0.090.', (s) => {
  const base = 320, k = 230
  ;[[14, 'T = 1', [0.867, 0.117, 0.016], 0], [330, 'T = 2', [0.665, 0.245, 0.09], 3]].forEach(([x, t, p, c]) => {
    s.text(x + 128, 34, t, { size: 23, bold: true })
    s.line(x, base, x + 256, base, 0, { thick: true })
    p.forEach((v, i) => {
      const w = 64, bx = x + 10 + i * 86, h = Math.max(4, v * k)
      s.box(bx, base - h, w, h, i === 2 ? 2 : c, [], { r: Math.min(6, h / 2), hatch: i === 2 && h > 15 })
      s.text(bx + w / 2, base - h - 12, v.toFixed(3), { size: 20, bold: i === 2 }).text(bx + w / 2, base + 28, ['dog', 'wolf', 'cat'][i], { size: 20 })
    })
  })
  s.arrow(276, 190, 322, 190, 0, { thick: true })
  s.text(300, 380, 'same scores: 5, 3 and 1', { size: 20, c: 'q' })
})

draw('rk6_split', 390, 'One stacked bar drawn to scale. The lower part is the doubt of the teacher, 0.802. The thin upper part is the distance to the teacher, 0.085. Together they are the loss, 0.887.', (s) => {
  const base = 356, k = 340, a = 0.802 * k, b = 0.085 * k
  s.box(196, base - a, 150, a, 0, ["*0.802"], { r: 4, size: 24 })
  s.box(196, base - a - b, 150, b, 3, [], { r: 4, hatch: true })
  s.text(366, base - a - b + 6, 'the distance: 0.085', { size: 20, bold: true, anchor: 'start', c: 3 }).text(366, base - a - b + 32, 'training removes this', { size: 19.5, anchor: 'start' })
  s.text(366, 226, "the teacher's doubt", { size: 20, bold: true, anchor: 'start' }).text(366, 252, 'this part stays', { size: 19.5, anchor: 'start' })
  s.line(160, base - a - b, 160, base, 0).line(150, base - a - b, 170, base - a - b, 0).line(150, base, 170, base, 0)
  s.text(84, 200, 'the loss', { size: 21, bold: true }).text(84, 230, '0.887', { size: 24, bold: true })
})

draw('rk6_bars', 330, 'Three scores on AIME 2024 with one estimated standard error on each side. The RL model at 47.0 and QwQ-32B-Preview at 50.0 overlap. The distilled model at 72.6 does not touch them.', (s) => {
  const X = (v) => 210 + (v - 30) * 7.2
  ;[['RL alone', 47.0, 9.1, 2], ['QwQ', 50.0, 9.1, 0], ['copies R1', 72.6, 8.1, 3]].forEach(([n, v, e, c], i) => {
    const y = 62 + i * 74
    s.text(14, y + 8, n, { size: 21, bold: true, anchor: 'start', c: c || undefined })
    s.line(X(v - e), y, X(v + e), y, c, { thick: true }).line(X(v - e), y - 10, X(v - e), y + 10, c).line(X(v + e), y - 10, X(v + e), y + 10, c)
    s.circle(X(v), y, 18, c).text(X(v), y - 22, v.toFixed(1), { size: 20, bold: true })
  })
  s.line(X(30), 262, X(82), 262, 0)
  ;[30, 40, 50, 60, 70, 80].forEach((v) => s.line(X(v), 255, X(v), 269, 0).text(X(v), 294, String(v), { size: 19.5, c: 'q' }))
  s.text(396, 322, 'AIME 2024 points, bar = estimated error', { size: 19.5, c: 'q' })
})
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

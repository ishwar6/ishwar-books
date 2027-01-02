// The newer whiteboard sketches of Part 3 (rewards). The older three (sk3_...) are in sketches.mjs: a grid, a curve, a funnel.
// These two: a row of characters with a running count, and rows of dots. Every number is on the page of the sketch.
// Usage: node code/papers/deepseek-r1/sketches_3.mjs   (writes results/sketches_3.json; then run assemble.py 3)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a strip with a running count of the open braces
draw('rk3_braces', 380, 'The text box, open brace, frac, open brace, 3, close brace, open brace, 4, close brace, close brace. Under each piece the count of open braces: 1, 1, 2, 2, 1, 2, 2, 1, 0. A naive pattern stops at the first closing brace. The counter stops where the count is 0.', (s) => {
  const t = ['{', '\\frac', '{', '3', '}', '{', '4', '}', '}'], n = [1, 1, 2, 2, 1, 2, 2, 1, 0], W = [44, 88, 44, 44, 44, 44, 44, 44, 44]
  s.text(16, 34, 'inside \\boxed', { size: 22, bold: true, anchor: 'start' })
  let x = 78; const mid = []
  t.forEach((c, i) => { s.box(x, 116, W[i], 54, i === 4 ? 'bad' : i === 8 ? 3 : '{}'.includes(c) ? 1 : 0, [`*${c}`], { r: 6, size: 23, hatch: i === 8 }); mid.push(x + W[i] / 2); x += W[i] + 8 })
  s.text(64, 212, 'open:', { size: 19.5, anchor: 'end', c: 'q' })
  n.forEach((v, i) => s.text(mid[i], 212, String(v), { size: 23, bold: true, c: v ? undefined : 3 }))
  s.text(mid[4], 72, 'a simple pattern stops here', { size: 20, c: 'bad' }).arrow(mid[4], 82, mid[4], 112, 'bad')
  s.arrow(mid[8], 258, mid[8], 224, 3).text(584, 286, 'the count is 0: the box ends here', { size: 20, c: 3, bold: true, anchor: 'end' })
  s.text(300, 350, 'cut too early, a right answer earns 0', { size: 21, bold: true })
})

// 2. rows of dots: three groups of sixteen answers
draw('rk3_groups', 400, 'With the accuracy reward alone: three groups of 16 answers as dots. First group: all wrong, no push. Second group: 4 right and 12 wrong, it teaches. Third group: all right, no push.', (s) => {
  const rows = [['all wrong', 0, 'no push', 0], ['some of each', 4, 'it teaches', 3], ['all right', 16, 'no push', 0]]
  s.text(300, 30, 'accuracy reward alone, 16 answers each', { size: 22, bold: true })
  rows.forEach(([name, k, say, c], r) => {
    const y = 54 + r * 104
    s.box(10, y, 580, 88, c, [], { dash: !c })
    s.text(26, y + 51, name, { size: 20, bold: true, anchor: 'start' })
    for (let i = 0; i < 16; i++) s.circle(186 + (i % 8) * 34, y + 28 + Math.floor(i / 8) * 34, 22, [1, 6, 11, 12].includes(i) && k === 4 || k === 16 ? 3 : 'bad')
    s.text(574, y + 51, say, { size: 20, bold: true, anchor: 'end', c: c || 'q' })
  })
  s.text(300, 390, 'GRPO learns from differences', { size: 21, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

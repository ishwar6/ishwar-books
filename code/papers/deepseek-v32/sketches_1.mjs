// Whiteboard sketches of Part 1. Usage: node code/papers/deepseek-v32/sketches_1.mjs   (writes results/sketches_1.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk1_library', 400, 'Two students answer a question in a library. The first reads every book again for each question. The second looks at small cards, picks a few books, and reads only those.', (s) => {
  const shelf = (x, on) => { for (let i = 0; i < 9; i++) s.box(x + i * 28, 84, 24, 92, on(i) ? 1 : 0, [], { r: 2, hatch: on(i) }) }
  s.text(150, 36, 'full attention', { size: 23, bold: true }).text(450, 36, 'sparse attention', { size: 23, bold: true, c: 1 })
  s.line(300, 16, 300, 384, 0, { dash: true })
  shelf(24, () => true); shelf(324, (i) => i === 1 || i === 6)
  s.arrow(150, 264, 150, 186, 0, { thick: true }).text(150, 292, 'read every book,', { size: 20 }).text(150, 318, 'for every question', { size: 20 })
  s.box(374, 212, 152, 48, 4, ['small cards'], { dash: true })
  s.arrow(410, 208, 368, 182, 1, { thick: true }).arrow(484, 208, 504, 182, 1, { thick: true })
  s.text(450, 292, 'scan the cards,', { size: 20 }).text(450, 318, 'open only a few books', { size: 20 })
  s.text(150, 368, 'slow, misses nothing', { size: 20, c: 'bad' }).text(450, 368, 'fast, if the cards are good', { size: 20, c: 3 })
})
draw('rk1_double', 400, 'Every token reads itself and the tokens before it. Four tokens make 10 pairs, drawn as a small staircase. Eight tokens make 36 pairs, drawn as a staircase twice as wide and twice as tall.', (s) => {
  const stairs = (x, y, n, c) => { for (let r = 0; r < n; r++) for (let k = 0; k <= r; k++) s.box(x + k * 31, y + r * 31, 27, 27, c, [], { r: 2 }) }
  s.text(92, 36, '4 tokens', { size: 23, bold: true }).text(424, 36, '8 tokens', { size: 23, bold: true })
  stairs(30, 190, 4, 1); stairs(300, 66, 8, 2)
  s.text(92, 354, '1+2+3+4 = 10', { size: 21, bold: true, c: 1 }).text(424, 354, '1+2+...+8 = 36', { size: 21, bold: true, c: 2 })
  s.arrow(176, 250, 276, 250, 0, { thick: true }).text(222, 232, 'double', { size: 20 })
  s.text(300, 388, 'Twice the text, almost four times the work.', { size: 21 })
})
draw('rk1_limit', 372, 'The same staircase of 8 tokens, but each row has at most two coloured squares. The grey squares are skipped. That leaves 15 pairs of 36.', (s) => {
  const pick = [[0], [0, 1], [0, 2], [1, 3], [0, 4], [2, 5], [1, 6], [4, 7]]
  for (let r = 0; r < 8; r++) for (let k = 0; k <= r; k++) { const on = pick[r].includes(k); s.box(40 + k * 36, 24 + r * 36, 31, 31, on ? 3 : 0, [], { r: 2, hatch: on, dash: !on }) }
  s.text(466, 96, 'at most 2 in each row', { size: 21, bold: true, c: 3 })
  s.text(466, 164, '1+2+2+2+2+2+2+2', { size: 21 }).text(466, 200, '= 15 pairs', { size: 24, bold: true, c: 3 }).text(466, 236, 'not 36', { size: 21 })
  s.text(300, 352, 'The dashed squares are never read.', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

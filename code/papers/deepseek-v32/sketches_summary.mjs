// The drawing of the whole system for the one-page summary. Usage: node code/papers/deepseek-v32/sketches_summary.mjs   (writes results/sketches_summary.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rks_system', 900, 'The whole of V3.2 from top to bottom. The old model, V3.1-Terminus, reads every token. It gets a cheap scorer and reads up to 2,048 tokens in full. Specialists in six fields teach one student. Then it practises with marks: on reasoning, 85,267 tool tasks and general questions, kept steady by the leash, by ignoring old mistakes, and by the same experts and words. Out come V3.2, and Speciale, which practised reasoning only. In use, V3.2 keeps its thoughts between tool calls and cleans its window at 80 percent.', (s) => {
  const down = (x, y1, y2, c) => s.arrow(x, y1, x, y2, c, { thick: true })
  s.box(150, 14, 300, 70, 0, ['*the old model', 'reads every token'], { size: 20 })
  down(300, 88, 116, 0)
  s.box(40, 120, 520, 82, 1, ['*1  read less', 'score all tokens, read up to 2,048 in full'], { size: 21 })
  down(140, 206, 234, 1)
  s.box(14, 238, 252, 82, 2, ['*specialists', 'in six fields'], { size: 21 })
  s.arrow(270, 279, 328, 279, 2, { thick: true })
  s.box(334, 238, 252, 82, 2, ['*one student', 'copies their work'], { size: 21 })
  down(460, 324, 352, 2)
  s.box(14, 356, 572, 236, 2, []).text(300, 390, '2  practise with marks', { size: 23, bold: true, c: 2 })
  s.box(30, 408, 260, 168, 4, ['*what it practises', 'reasoning', '85,267 tool tasks', 'general questions'], { size: 20 })
  s.box(310, 408, 260, 168, 3, ['*what keeps it steady', 'a leash that pulls right', 'old mistakes ignored', 'same experts, same words'], { size: 19.5 })
  down(160, 596, 640, 3)
  s.arrow(470, 596, 470, 640, 0, { dash: true }).text(458, 626, 'reasoning only', { size: 19.5, anchor: 'end' })
  s.box(14, 644, 300, 82, 3, ['*DeepSeek-V3.2', 'thinks and uses tools'], { size: 22 })
  s.box(360, 644, 226, 82, 0, ['*Speciale', 'thinks longer, no tools'], { size: 20 })
  down(160, 730, 774, 3)
  s.text(184, 760, 'in use', { size: 20, anchor: 'start' })
  s.box(14, 778, 276, 100, 4, ['*keeps its thoughts', 'until the user asks', 'something new'], { size: 20 })
  s.box(310, 778, 276, 100, 1, ['*cleans its window', 'when 80% is full,', 'and searches on'], { size: 20 })
  s.arrow(270, 728, 350, 764, 3, { thick: true })
})
fs.writeFileSync(new URL('./results/sketches_summary.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

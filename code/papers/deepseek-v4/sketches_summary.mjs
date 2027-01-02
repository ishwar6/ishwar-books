// The drawing of the whole system for the one-page summary. Usage: node code/papers/deepseek-v4/sketches_summary.mjs   (writes results/sketches_summary.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rks_v4', 1010, 'The whole of V4 from top to bottom. A text of a million tokens becomes three kinds of notes: cards for 4 tokens, of which the best are read, cards for 128 tokens, of which all are read, and the newest 128 tokens in full. A token climbs 61 layers. In each layer it visits attention and then 7 of 385 experts, and four copies go past on safe shortcuts. Muon trains the weights, and waves keep the chips busy. Then more than ten specialists teach one student. Out comes V4, which thinks as long as you allow and keeps its thoughts in work with tools.', (s) => {
  const down = (x, y1, y2, c) => s.arrow(x, y1, x, y2, c, { thick: true })
  s.box(100, 14, 400, 50, 0, ['*a text of a million tokens'], { size: 21 })
  for (const [x, c] of [[104, 3], [300, 4], [496, 1]]) down(x, 68, 98, c)
  s.box(14, 102, 180, 112, 3, ['*card for 4', 'the best', 'are read'], { size: 21 })
  s.box(210, 102, 180, 112, 4, ['*card for 128', 'all', 'are read'], { size: 21 })
  s.box(406, 102, 180, 112, 1, ['*newest 128', 'kept', 'in full'], { size: 21 })
  for (const [x, c] of [[104, 3], [300, 4], [496, 1]]) down(x, 218, 248, c)
  s.box(14, 252, 572, 236, 2, []).text(300, 286, 'the tower: 61 layers', { size: 23, bold: true, c: 2 })
  s.box(34, 306, 236, 74, 1, ['*attention', 'looks at the notes'], { size: 20 })
  s.arrow(274, 343, 324, 343, 0, { thick: true })
  s.box(330, 306, 236, 74, 4, ['*experts', '7 of 385 work'], { size: 20 })
  s.box(34, 398, 532, 74, 3, ['*safe shortcuts', 'four copies go past, and mixing only shares out'], { size: 20 })
  down(300, 492, 522, 2)
  s.box(14, 526, 278, 104, 2, ['*Muon', 'every direction', 'learns'], { size: 21 })
  s.box(308, 526, 278, 104, 1, ['*waves on the chips', 'less waiting,', 'sums that repeat'], { size: 21 })
  down(300, 634, 664, 2)
  s.box(14, 668, 262, 104, 4, ['*specialists', 'more than ten', 'teachers'], { size: 21 })
  s.arrow(280, 720, 332, 720, 4, { thick: true })
  s.box(338, 668, 248, 104, 4, ['*one student', 'writes, and is', 'corrected'], { size: 21 })
  down(462, 776, 806, 3)
  s.box(14, 810, 572, 186, 3, []).text(300, 844, 'V4 at work', { size: 23, bold: true, c: 3 })
  s.box(34, 864, 256, 112, 0, ['*thinks', 'not at all, High', 'or Max'], { size: 21 })
  s.box(310, 864, 256, 112, 0, ['*remembers', 'keeps its thoughts', 'in work with tools'], { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_summary.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

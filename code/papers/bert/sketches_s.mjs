// The hand-drawn figures of the summary page. Run: node sketches_s.mjs   (writes results/sketches_s.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // the whole system, from the text to the two trainings
  const s = new Sketch(850, 'The whole system. The tokens CLS, i, went, to, the, MASK, and so on go in. For each one, a token vector, a segment vector and a position vector are added. Twelve equal layers follow, and in each one every token sees both sides. In the long training, the output at MASK names the hidden word, bank, and the output C at CLS says whether text B follows text A. Then the network is copied. A small new layer on top learns a real task from a few thousand examples.')
  const w = [['[CLS]', 78, 2], ['went', 70, 1], ['to', 46, 1], ['the', 54, 1], ['[MASK]', 92, 4], ['to', 46, 1], ['deposit', 92, 1]]
  let x = 20; const at = []
  for (const [t, d, c] of w) { s.box(x, 20, d, 44, c, [t], { r: 6, size: 19.5 }); at.push(x + d / 2); x += d + 10 }
  for (const a of at) s.arrow(a, 68, a, 92)
  s.box(20, 96, 560, 62, 0, ['token + segment + position', '~three vectors for each token, added'])
  s.arrow(300, 162, 300, 190)
  s.box(20, 194, 560, 196, 0, [], { r: 14 }).text(300, 224, 'one layer, 12 times', { bold: true })
  s.box(50, 244, 250, 122, 2, ['*attention', 'every token reads', 'left and right']).box(324, 244, 226, 122, 3, ['*small network', 'each token', 'alone']).arrow(302, 305, 322, 305)
  s.text(150, 426, 'C, at [CLS]', { c: 2, bold: true }).text(420, 426, 'T, one for each token', { c: 1, bold: true })
  s.arrow(150, 394, 150, 408).arrow(420, 394, 420, 408)
  s.line(20, 446, 580, 446, 0, { dash: true })
  s.text(300, 480, 'First: the long training, done once', { bold: true })
  s.box(20, 496, 270, 104, 2, ['*Does B follow A?', 'read C', 'yes or no']).box(310, 496, 270, 104, 4, ['*Which word was hidden?', 'read T at [MASK]', '“bank”'])
  s.arrow(300, 606, 300, 650, 0, { thick: true }).text(316, 636, 'copy the whole network', { anchor: 'start' })
  s.text(300, 680, 'Then: the short training, for each task', { bold: true })
  s.box(20, 698, 176, 130, 3, ['*sort a text', 'read C', 'new: matrix W']).box(212, 698, 176, 130, 3, ['*tag words', 'read every T', 'new: one layer']).box(404, 698, 176, 130, 3, ['*find an answer', 'read every T', 'new: S and E'])
  F.rks_system = s.svg()
}
{ // Table 5, SQuAD column
  const R = [['full BERT', 88.5, 3], ['without the sentence task', 87.9, 1], ['also left to right only, with a two-way layer on top', 84.9, 4], ['also left to right only', 77.8, 'bad']]
  const s = new Sketch(346, 'Bars for F1 on SQuAD. Full BERT 88.5. Without next sentence prediction 87.9. Left to right only, with a small two-way layer on top, 84.9. Left to right only 77.8.')
  const X = (v) => 20 + (v - 70) * 25
  R.forEach(([t, v, c], i) => { const y = 14 + i * 76; s.text(20, y + 18, t, { anchor: 'start', bold: i === 0 }); s.box(20, y + 28, X(v) - 20, 32, c, [], { r: 4, hatch: true }).text(X(v) + 12, y + 51, v.toFixed(1), { anchor: 'start', bold: true }) })
  s.text(20, 338, 'F1 on SQuAD; the bars start at 70', { anchor: 'start' })
  F.rks_result = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

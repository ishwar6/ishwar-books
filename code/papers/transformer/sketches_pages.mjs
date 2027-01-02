// Hand-drawn figures for the pages that had none of their own. Usage: node code/papers/transformer/sketches_pages.mjs
// Writes results/sketches_pages.json; then run assemble.py. A key starts with sk<part>_, as in sketches.mjs.
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, height, label, f) => { const s = new Sketch(height, label); f(s); F[key] = s.svg() }
draw('skb_s2s', 330, 'The encoder reads the, black, cat and leaves one note of a fixed size. The decoder writes le, chat, noir from that note alone.', (s) => {
  s.text(130, 28, 'the encoder reads', { size: 20, bold: true, c: 1 }).text(470, 28, 'the decoder writes', { size: 20, bold: true, c: 2 })
  ;['the', 'black', 'cat'].forEach((w, i) => s.box(14, 48 + i * 84, 104, 58, 1, [`*${w}`]).arrow(122, 77 + i * 84, 222, 150 + (i - 1) * 16, 1))
  s.box(228, 92, 144, 116, 'bad', ['*one note', '~always the', '~same size'], { hatch: true })
  ;['le', 'chat', 'noir'].forEach((w, i) => s.box(482, 48 + i * 84, 104, 58, 2, [`*${w}`]).arrow(376, 150 + (i - 1) * 16, 478, 77 + i * 84, 2))
  s.text(300, 318, '3 words or 50: the note does not grow.', { size: 20 })
})
draw('sk2_residual', 300, 'The vector x goes into the block and also around it. The block gives a change. The two are added, then the layer norm resets the scale.', (s) => {
  s.box(14, 150, 84, 76, 1, ['*x', '~2, 0']).arrow(102, 188, 158, 188, 1)
  s.box(164, 142, 142, 92, 2, ['*the block', '~writes a', '~change']).arrow(310, 188, 358, 188, 2)
  s.circle(386, 188, 48, 3, '+', 26).arrow(414, 188, 456, 188, 3)
  s.box(462, 142, 124, 92, 4, ['*layer', '*norm', '~same scale'], {})
  s.arrow(56, 144, 384, 158, 1, { bend: -96, thick: true })
  s.text(228, 40, 'the direct path keeps the old vector', { size: 20, bold: true, c: 1 })
  s.text(300, 276, '(2, 0) + (0.5, −1) = (2.5, −1)', { size: 20 })
})
draw('sk2_bugs', 330, 'Mean cosine with the right encoder output. Our encoder: 1. Wrong order of the waves: 0.776. No positions: 0.641. No scale on the words: 0.113.', (s) => {
  s.text(300, 28, 'how close to the right output?', { size: 22, bold: true })
  ;[['our encoder', 1, '1', 3], ['waves in the wrong order', 0.776, '0.776', 2], ['no positions', 0.641, '0.641', 2], ['no scale on the words', 0.113, '0.113', 'bad']].forEach(([n, v, t, c], i) => {
    const y = 50 + i * 70
    s.text(246, y + 30, n, { anchor: 'end', size: 20 }).box(258, y, 262 * v, 44, c, [], { r: 6, hatch: true }).text(270 + 262 * v, y + 30, t, { anchor: 'start', bold: true })
  })
})
draw('sk3_scale', 300, 'Weight of the best of ten keys for random vectors of 512 numbers. Without the scale it is 1.00, and the slope is 0. With the scale it is 0.52, and the slope is 0.25.', (s) => {
  s.text(300, 28, 'the weight of the best key', { size: 22, bold: true })
  ;[['no scale', 1, '1.00', 'slope 0.00: stuck', 'bad'], ['÷ √512', 0.52, '0.52', 'slope 0.25: it can learn', 3]].forEach(([n, v, t, u, c], i) => {
    const y = 56 + i * 118
    s.text(14, y + 38, n, { anchor: 'start', size: 21, bold: true }).box(130, y, 380 * v, 60, c, [], { r: 6, hatch: true }).text(524 - 380 * (1 - v), y + 38, t, { anchor: 'start', bold: true })
    s.text(130, y + 88, u, { anchor: 'start', size: 20, c })
  })
})
draw('sk3_split', 400, 'Twelve rows that head 1 receives. Right split: one row from each of the 12 tokens. Wrong split: 8 rows of token 1 and 4 rows of token 2.', (s) => {
  s.text(150, 28, 'right split', { size: 22, bold: true, c: 3 }).text(450, 28, 'no transpose', { size: 22, bold: true, c: 'bad' })
  for (let i = 0; i < 12; i++) s.box(60, 46 + i * 25, 180, 20, 1 + (i % 4), [], { r: 4 }).box(360, 46 + i * 25, 180, 20, i < 8 ? 1 : 2, [], { r: 4, hatch: true })
  s.text(150, 372, 'a piece of every token', { size: 20 }).text(450, 372, 'token 1, half of token 2', { size: 20 })
})
draw('sk6_rows', 470, 'BLEU on the development set. Base 25.8, big 26.4, learned positions 25.7, 32 heads 25.4, 1 head 24.9, no dropout 24.6, 2 layers 23.7.', (s) => {
  s.text(300, 28, 'change one thing, train again', { size: 22, bold: true })
  ;[['the base model', 25.8, 1], ['the big model', 26.4, 3], ['learned positions', 25.7, 1], ['32 heads', 25.4, 2], ['1 head', 24.9, 2], ['no dropout', 24.6, 2], ['2 layers', 23.7, 'bad']].forEach(([n, v, c], i) => {
    const y = 46 + i * 58, w = (v - 23) * 82
    s.text(190, y + 29, n, { anchor: 'end', size: 20 }).box(202, y, w, 42, c, [], { r: 6, hatch: true }).text(214 + w, y + 29, v.toFixed(1), { anchor: 'start', bold: true })
  })
})
fs.writeFileSync(new URL('./results/sketches_pages.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

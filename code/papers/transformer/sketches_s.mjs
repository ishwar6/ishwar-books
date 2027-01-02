// The two new drawings of the one-page summary. Every number is on that page and in the paper.
// Usage: node code/papers/transformer/sketches_s.mjs   (writes results/sketches_s.json; the assembler reads it)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('trs_system', 800, 'The whole model, from the bottom up. Left, the encoder: 12 English tokens become vectors, the waves of their places are added, and six layers of self-attention and feed-forward network follow. Right, the decoder: the German so far, the waves, and six layers of masked self-attention, attention to the English side, and feed-forward network. At the top, a softmax gives the chances of the next token.', (s) => {
  const L = 14, R = 318, W = 268, l = L + W / 2, r = R + W / 2
  s.text(l, 268, 'encoder: reads', { size: 22, bold: true, c: 1 }).text(r, 22, 'decoder: writes', { size: 22, bold: true, c: 2 })
  // encoder
  s.box(L, 722, W, 64, 0, ['*The dog sat on the mat', '~because it was tired.']).arrow(l, 718, l, 694, 0)
  s.box(L, 626, W, 64, 4, ['*a vector for each token', '~+ the waves of its place']).arrow(l, 622, l, 588, 1)
  s.box(L - 6, 284, W + 12, 300, 0, [], { dash: true })
  s.box(L + 10, 486, W - 20, 84, 1, ['*self-attention', '~English looks at', '~English'])
  s.arrow(l, 482, l, 452, 1).box(L + 10, 388, W - 20, 60, 3, ['*feed-forward', '~each word alone'])
  s.text(l, 348, '6 times, each block', { size: 20 }).text(l, 374, 'with + x and norm', { size: 20 })
  // decoder
  s.box(R, 722, W, 64, 0, ['*Der Hund', '~the German so far']).arrow(r, 718, r, 694, 0)
  s.box(R, 626, W, 64, 4, ['*a vector for each token', '~+ the waves of its place']).arrow(r, 622, r, 588, 2)
  s.box(R - 6, 190, W + 12, 394, 0, [], { dash: true })
  s.box(R + 10, 486, W - 20, 84, 2, ['*masked attention', '~German looks back', '~at German'])
  s.arrow(r, 482, r, 452, 2).box(R + 10, 364, W - 20, 84, 2, ['*cross-attention', '~German looks at', '~English'], { hatch: true })
  s.arrow(r, 360, r, 334, 2).box(R + 10, 270, W - 20, 60, 3, ['*feed-forward', '~each word alone'])
  s.text(r, 226, '6 times, each block', { size: 20 }).text(r, 252, 'with + x and norm', { size: 20 })
  s.arrow(r, 186, r, 154, 2).box(R, 88, W, 62, 4, ['*compare with all tokens', '~softmax: chances']).arrow(r, 84, r, 66, 0)
  s.text(r, 56, 'next token: “saß”', { size: 21, bold: true })
  // the bridge
  s.arrow(L + W - 8, 406, R + 6, 406, 2, { thick: true })
})

draw('trs_bleu', 400, 'English to German, BLEU and training cost. GNMT 24.6 at 23, ConvS2S 25.16 at 9.6, group of ConvS2S models 26.36 at 77, Transformer base 27.3 at 3.3, Transformer big 28.4 at 23, all in units of ten to the power 18 operations.', (s) => {
  s.text(172, 30, 'BLEU', { size: 20, bold: true, anchor: 'start' }).text(586, 30, 'cost, in 10¹⁸', { size: 20, bold: true, anchor: 'end' })
  ;[['GNMT', 24.6, '24.6', '23', 0], ['ConvS2S', 25.16, '25.16', '9.6', 0], ['its group', 26.36, '26.36', '77', 'bad'], ['base', 27.3, '27.3', '3.3', 3], ['big', 28.4, '28.4', '23', 1]].forEach(([n, v, t, k, c], i) => {
    const y = 48 + i * 66, w = (v - 22) * 42
    s.text(158, y + 32, n, { anchor: 'end', size: 21, bold: i > 2 }).box(172, y, w, 48, c, [], { r: 6, hatch: i > 2 }).text(184 + w, y + 32, t, { anchor: 'start', bold: true }).text(586, y + 32, k, { anchor: 'end', size: 21, c: c === 0 ? undefined : c })
  })
  s.text(300, 394, 'base and big are the Transformers', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

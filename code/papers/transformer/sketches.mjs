// The whiteboard sketches of the Transformer series: three for each part. Every number is on the page the sketch is in.
// Usage: node code/papers/transformer/sketches.mjs   (writes results/figs_sketch.json; then run assemble.py)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ------------------------------------------------------------------ background
draw('skb_rnn', 330, 'A recurrent network reads three words. Each word updates one note, and each note waits for the note before it.', (s) => {
  const x = [20, 225, 430], words = ['the', 'cat', 'sat']
  s.text(300, 28, 'one note, updated word by word', { size: 22, bold: true })
  x.forEach((a, i) => {
    s.box(a, 66, 150, 92, 1, [`*note ${i + 1}`, `~${words.slice(0, i + 1).join(' + ')}`])
    s.box(a + 30, 222, 90, 50, 2, [words[i]])
    s.arrow(a + 75, 218, a + 75, 164, 2)
    if (i) { s.arrow(x[i - 1] + 154, 112, a - 5, 112, 'bad', { thick: true }); s.text((x[i - 1] + 150 + a) / 2, 96, 'wait', { size: 19.5, c: 'bad' }) }
  })
  s.text(300, 314, 'Note 3 cannot start before note 2 is done.', { size: 20 })
})
draw('skb_lstm', 400, 'An LSTM has a memory line. A forget gate erases, an input gate writes, and an output gate shows a part of the memory.', (s) => {
  s.text(64, 48, 'old', { bold: true }).text(64, 72, 'memory', { bold: true }).text(540, 48, 'new', { bold: true }).text(540, 72, 'memory', { bold: true })
  s.line(20, 104, 572, 104, 1, { thick: true }).line(20, 120, 572, 120, 1, { thick: true }).head(584, 112, 0, 1)
  s.circle(110, 112, 46, 'bad', '×', 26).circle(300, 112, 46, 3, '+', 26).circle(470, 112, 22, 4)
  s.box(20, 208, 180, 96, 'bad', ['*forget gate', '~keep it or', '~erase it?'])
  s.box(210, 208, 180, 96, 3, ['*input gate', '~write the', '~new word?'])
  s.box(400, 208, 180, 96, 4, ['*output gate', '~show how much', '~of it now?'])
  s.arrow(110, 204, 110, 140, 'bad').arrow(300, 204, 300, 140, 3).arrow(470, 126, 482, 204, 4)
  s.arrow(490, 308, 490, 342, 4).text(490, 368, 'hidden state', { bold: true })
  s.text(200, 356, 'Each gate is a number', { size: 20 }).text(200, 381, 'from 0 to 1.', { size: 20 })
})
draw('skb_keep', 400, 'What the Transformer keeps from older models, what it drops, and what takes its place.', (s) => {
  s.box(14, 14, 278, 262, 3).box(308, 14, 278, 262, 'bad')
  s.text(153, 50, 'keeps', { size: 24, bold: true, c: 3 }).text(447, 50, 'drops', { size: 24, bold: true, c: 'bad' })
  ;[['an encoder', 'and a decoder'], ['attention:', 'score, weigh, mix'], ['all positions at', 'once in training']].forEach((t, i) => { s.tick(42, 98 + i * 66); s.text(66, 94 + i * 66, t[0], { anchor: 'start' }).text(66, 118 + i * 66, t[1], { anchor: 'start' }) })
  ;[['reading word', 'after word'], ['the note that goes', 'from step to step'], ['waiting for the', 'step before']].forEach((t, i) => { s.cross(336, 98 + i * 66, 8); s.text(360, 94 + i * 66, t[0], { anchor: 'start' }).text(360, 118 + i * 66, t[1], { anchor: 'start' }) })
  s.box(14, 296, 572, 88, 1, ['*in its place: self-attention', 'the words of one sentence look at each other'], { hatch: true })
})
// ------------------------------------------------------------------ part 1
draw('sk1_idea', 400, 'Before: two recurrent networks with attention as a bridge between them. The Transformer: attention is the material of both halves.', (s) => {
  s.text(16, 32, 'before', { size: 23, bold: true, anchor: 'start' })
  s.box(16, 52, 190, 96, 0, ['*reader', 'a loop']).box(394, 52, 190, 96, 0, ['*writer', 'a loop'])
  s.arrow(210, 100, 388, 100, 1, { thick: true }).text(300, 84, 'attention', { c: 1, bold: true }).text(300, 128, 'only a bridge', { size: 19.5, c: 'q' })
  s.line(16, 188, 584, 188, 0, { dash: true })
  s.text(16, 230, 'the Transformer', { size: 23, bold: true, anchor: 'start' })
  s.box(16, 250, 190, 96, 1, ['*reader', 'attention'], { hatch: true }).box(394, 250, 190, 96, 1, ['*writer', 'attention'], { hatch: true })
  s.arrow(210, 298, 388, 298, 1, { thick: true }).text(300, 282, 'attention', { c: 1, bold: true })
  s.text(300, 384, 'No loop. Attention is the whole building.')
})
draw('sk1_train', 470, 'In training, the correct sentence is known, so one call predicts every word. In writing, each word needs its own call.', (s) => {
  const w = ['Die', 'Katze', 'saß'], x = [40, 230, 420]
  s.text(16, 30, 'training: one call', { size: 23, bold: true, anchor: 'start', c: 3 })
  s.text(584, 30, 'the answer is known', { size: 19.5, anchor: 'end', c: 'q' })
  s.box(16, 104, 568, 48, 3, ['*decoder'], { hatch: true })
  ;['start', 'Die', 'Katze'].forEach((t, i) => { s.box(x[i], 184, 140, 40, 0, [t]); s.arrow(x[i] + 70, 180, x[i] + 70, 157, 0) })
  w.forEach((t, i) => { s.arrow(x[i] + 70, 100, x[i] + 70, 78, 3); s.text(x[i] + 70, 70, t, { bold: true }) })
  s.line(16, 252, 584, 252, 0, { dash: true })
  s.text(16, 292, 'writing: one call per word', { size: 23, bold: true, anchor: 'start', c: 2 })
  w.forEach((t, i) => {
    s.box(x[i], 316, 140, 52, 2, [`*call ${i + 1}`]); s.arrow(x[i] + 70, 372, x[i] + 70, 396, 2); s.text(x[i] + 70, 420, t, { bold: true })
    if (i < 2) s.arrow(x[i] + 106, 412, x[i + 1] - 4, 352, 2)
  })
  s.text(300, 458, 'Each new word goes back in as input.')
})
draw('sk1_reach', 330, 'Steps to link two words that are 200 positions apart: recurrent 200, ConvS2S 100, ByteNet 8, self-attention 1.', (s) => {
  s.text(16, 32, 'linking two words that are 200 apart', { size: 22, bold: true, anchor: 'start' })
  ;[['recurrent', 200, 'bad', '200 steps'], ['ConvS2S', 100, 2, '100 layers'], ['ByteNet', 8, 4, '8 layers'], ['self-attention', 1, 3, '1 step']].forEach(([n, v, c, t], i) => {
    const y = 60 + i * 66, w = Math.max(5, v * 1.95)
    s.text(152, y + 30, n, { anchor: 'end', bold: i === 3, size: 19.5 })
    s.box(164, y, w, 44, c, [], { hatch: v > 50, r: Math.min(8, w / 2) })
    if (v === 200) s.text(164 + w / 2, y + 30, t, { bold: true }); else s.text(164 + w + 12, y + 30, t, { anchor: 'start', bold: true })
  })
})
// ------------------------------------------------------------------ part 2
draw('sk2_map', 610, 'The whole model. The encoder listens: words plus positions go through six layers of self-attention and feed-forward. The decoder speaks: its six layers also read the encoder output, and it gives the next word.', (s) => {
  s.text(145, 30, 'listens', { size: 24, bold: true, c: 1 }).text(445, 30, 'speaks', { size: 24, bold: true, c: 2 })
  // encoder
  s.box(20, 176, 250, 250, 1).text(236, 206, '× 6', { bold: true, size: 22 })
  s.box(36, 222, 218, 72, 0, ['*feed-forward', '~think alone']).box(36, 330, 218, 72, 0, ['*self-attention', '~meet the other words'])
  s.arrow(145, 326, 145, 299).arrow(145, 474, 145, 432)
  s.box(36, 478, 218, 44, 0, ['+ positions']).arrow(145, 556, 145, 527).text(145, 584, 'English words', { bold: true })
  s.arrow(145, 172, 145, 134, 1).text(145, 106, 'one vector', { size: 20 }).text(145, 128, 'for each word', { size: 20 })
  // decoder
  s.box(320, 122, 262, 304, 2).text(548, 150, '× 6', { bold: true, size: 22 })
  s.box(336, 160, 230, 62, 0, ['*feed-forward', '~think alone']).box(336, 250, 230, 62, 1, ['*cross-attention', '~ask the English side']).box(336, 340, 230, 62, 0, ['*masked attention', '~only earlier words'])
  s.arrow(451, 338, 451, 317).arrow(451, 248, 451, 227).arrow(451, 474, 451, 432)
  s.box(336, 478, 230, 44, 0, ['+ positions']).arrow(451, 556, 451, 527).text(451, 584, 'German words so far', { bold: true })
  s.arrow(451, 118, 451, 84, 2).text(451, 70, 'the next word', { bold: true })
  s.curve([[210, 112], [276, 122], [294, 200], [300, 262], [330, 281]], 1, { thick: true }).head(332, 282, 0.35, 1)
})
draw('sk2_ffn', 350, 'The feed-forward network runs on each word alone. It makes 512 numbers into 2048, sets the negative ones to zero, and goes back to 512.', (s) => {
  ;['cat', 'sat', 'mat'].forEach((w, i) => {
    const y = 78 + i * 92, c = [1, 3, 4][i]
    s.box(14, y - 26, 76, 52, c, [`*${w}`]).arrow(94, y, 122, y, c)
    s.shape([[128, y - 14], [290, y - 38], [290, y + 38], [128, y + 14]], c).shape([[302, y - 38], [464, y - 14], [464, y + 14], [302, y + 38]], c)
    s.arrow(470, y, 498, y, c).box(504, y - 26, 82, 52, c, [`*${w}`, ])
  })
  s.text(128, 26, '512', { bold: true }).text(296, 26, '2048', { bold: true }).text(464, 26, '512', { bold: true })
  s.text(300, 336, 'The same small network for every word.', { size: 20 })
})
draw('sk2_input', 380, 'Each word vector gets a position vector added, so dog bites man and man bites dog become different inputs.', (s) => {
  const x = [180, 320, 460]
  s.text(16, 58, 'what', { size: 23, bold: true, anchor: 'start', c: 1 }).text(16, 82, 'word vector', { size: 19.5, anchor: 'start', c: 'q' })
  s.text(16, 172, 'where', { size: 23, bold: true, anchor: 'start', c: 2 }).text(16, 196, 'position vector', { size: 19.5, anchor: 'start', c: 'q' })
  s.text(16, 286, 'input', { size: 23, bold: true, anchor: 'start', c: 3 }).text(16, 310, 'to layer 1', { size: 19.5, anchor: 'start', c: 'q' })
  ;['dog', 'bites', 'man'].forEach((w, i) => {
    s.box(x[i], 34, 122, 56, 1, [`*${w}`]).text(x[i] + 61, 122, '+', { size: 28, bold: true })
    s.box(x[i], 142, 122, 66, 2, [])
    const p = []; for (let k = 0; k <= 10; k++) p.push([x[i] + 14 + k * 9.4, 184 + 9 * Math.sin(k * (0.5 + i * 0.35) + i)])
    s.curve(p, 2).text(x[i] + 61, 164, `place ${i + 1}`, { size: 19.5 })
    s.arrow(x[i] + 61, 214, x[i] + 61, 250, 3).box(x[i], 256, 122, 60, 3, [`*${w}`, `~at ${i + 1}`], { hatch: true })
  })
  s.text(300, 360, '"man bites dog" now gives a different input.')
})
// ------------------------------------------------------------------ part 3
draw('sk3_library', 420, 'Attention as a library. The query is compared with the key on each book. A close match takes a lot of that value, and the output is the mix.', (s) => {
  s.text(300, 26, 'compare the question with every label', { size: 20, bold: true })
  s.box(14, 150, 122, 96, 2, ['*query', '~what do I', '~look for?'])
  ;[['a lot', 3, true], ['a little', 0, false], ['some', 3, false]].forEach(([much, c, thick], i) => {
    const y = 50 + i * 118
    s.arrow(140, 198, 184, y + 38, 2).box(190, y, 94, 76, 1, ['*key', `~label ${i + 1}`]).box(292, y, 94, 76, 4, ['*value', '~content'])
    s.arrow(391, y + 38, 484, 198 + (i - 1) * 22, c, { thick }).text([452, 434, 452][i], [92, 198, 322][i], much, { size: 19.5, bold: thick, c: c || 'q' })
  })
  s.box(490, 150, 98, 96, 3, ['*output', '~the mix'], { hatch: true })
  s.text(300, 406, 'A little from every book, a lot from the best match.', { size: 20 })
})
draw('sk3_steps', 470, 'Equation 1 in four steps for the first query: scores 2, 0 and 1; divided by the square root of 2; weights 0.58, 0.14 and 0.28; output 7.18 and 2.82.', (s) => {
  ;[['1  score', 'query · each key', '2,  0,  1', 1], ['2  shrink', 'divide by √2', '1.41,  0,  0.71', 2], ['3  weigh', 'softmax: adds up to 1', '0.58,  0.14,  0.28', 4], ['4  mix', 'weights × values', '(7.18, 2.82)', 3]].forEach(([a, b, n, c], i) => {
    const y = 14 + i * 114
    s.box(14, y, 318, 84, c, [`*${a}`, b], { size: 21, hatch: i === 3 })
    s.arrow(338, y + 42, 372, y + 42, c).box(378, y + 8, 208, 68, 0, [`*${n}`], { dash: i < 3 })
    if (i < 3) s.arrow(173, y + 88, 173, y + 110, 0)
  })
})
draw('sk3_uses', 440, 'The three uses of attention: English asks English in the encoder, German asks the earlier German words in the decoder, and German asks English in the bridge.', (s) => {
  s.text(120, 28, 'who asks?', { size: 20, bold: true }).text(474, 28, 'who answers?', { size: 20, bold: true })
  ;[['encoder', 'English', 'English', 'all words', 1, 1], ['decoder', 'German', 'German', 'only earlier words', 2, 2], ['the bridge', 'German', 'English', 'all words', 2, 1]].forEach(([t, q, k, n, a, b], i) => {
    const y = 48 + i * 130
    s.box(14, y, 210, 92, a, [`*${q}`, '~queries']).box(368, y, 218, 92, b, [`*${k}`, `~${n}`], { hatch: i === 2 })
    s.arrow(230, y + 56, 362, y + 56, a, { thick: true }).text(296, y + 38, t, { bold: true, size: 20 })
  })
})
// ------------------------------------------------------------------ part 4
draw('sk4_ask', 330, 'The three questions of Section 4: how much work, how much waiting, and how far apart two words are.', (s) => {
  const x = [14, 210, 406]
  ;[['work', 'How many', 'multiplications?', 1], ['waiting', 'How many steps', 'must wait?', 2], ['distance', 'How many hops', 'between words?', 3]].forEach(([t, a, b, c], i) => {
    s.box(x[i], 56, 180, 258, c).text(x[i] + 90, 92, t, { size: 23, bold: true, c })
    s.text(x[i] + 90, 268, a, { size: 19.5 }).text(x[i] + 90, 292, b, { size: 19.5 })
  })
  for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) s.box(50 + k * 28, 122 + r * 28, 22, 22, 1, [], { r: 3 })
  for (let k = 0; k < 3; k++) { s.box(230 + k * 50, 200 - k * 32, 38, 38, 2, [`*${k + 1}`], { r: 6 }) }
  s.circle(436, 208, 24, 3).circle(556, 208, 24, 3).arrow(440, 192, 550, 190, 3, { bend: -52, thick: true })
  s.text(300, 32, 'three questions for every kind of layer', { size: 22, bold: true })
})
draw('sk4_cross', 330, 'Attention does less work while the sentence is shorter than the vector size of 512. At 27 tokens it needs 19 times less, at 8,192 tokens 16 times more.', (s) => {
  s.box(14, 52, 280, 128, 3, ['*attention is cheaper', '27 tokens:', '19 times less work'], { hatch: true }).box(306, 52, 280, 128, 'bad', ['*the loop is cheaper', '8,192 tokens:', '16 times more work'])
  s.line(20, 232, 570, 232, 0, { thick: true }).head(582, 232, 0)
  s.line(300, 196, 300, 252, 2, { thick: true })
  s.text(150, 266, 'n < d').text(300, 280, 'n = d = 512', { bold: true, c: 2 }).text(462, 266, 'n > d')
  s.text(300, 316, 'length of the sentence, n (in tokens)', { size: 19.5, c: 'q' }).text(300, 30, 'work: n² · d against n · d²', { size: 22, bold: true })
})
draw('sk4_score', 370, 'Scores for a sentence of 27 tokens. Attention: 0.37 million multiplications, 1 step, 1 hop. Recurrent: 7.1 million, 27 steps, 26 hops. Convolution: 21 million, 1 step, 3 to 13 layers.', (s) => {
  s.text(300, 28, 'one sentence of 27 tokens', { size: 22, bold: true })
  ;['work', 'waiting', 'distance'].forEach((t, i) => s.text(238 + i * 144, 68, t, { size: 20, c: 'q' }))
  ;[['attention', ['0.37 M', '1 step', '1 hop'], 3], ['recurrent', ['7.1 M', '27 steps', '26 hops'], 'bad'], ['convolution', ['21 M', '1 step', '3 to 13'], 2]].forEach(([n, v, c], i) => {
    const y = 84 + i * 94
    s.box(14, y, 572, 80, c, [], { hatch: !i }).text(30, y + 47, n, { bold: true, anchor: 'start', size: 21 })
    v.forEach((t, k) => s.text(238 + k * 144, y + 47, t, { bold: !i, size: 21 }))
  })
})
// ------------------------------------------------------------------ part 5
draw('sk5_adam', 370, 'Adam keeps two running means of the gradient: its direction and its size. The step is the first divided by the root of the second.', (s) => {
  s.box(14, 122, 128, 84, 0, ['*gradient', '~now'])
  s.box(196, 32, 214, 108, 1, ['*mean m', '~which way', '~was it lately?']).box(196, 190, 214, 108, 2, ['*mean v', '~how large', '~was it lately?'])
  s.arrow(146, 150, 190, 100, 1).arrow(146, 178, 190, 232, 2)
  s.box(462, 110, 124, 108, 3, ['*step', 'm ÷ √v'], { hatch: true })
  s.arrow(414, 92, 458, 142, 1).arrow(414, 242, 458, 188, 2)
  s.text(300, 350, 'A weight with large gradients does not get a huge step.', { size: 20 })
})
draw('sk5_guard', 380, 'Two guards against learning by heart. Residual dropout sets 10 percent of the numbers to zero. Label smoothing gives the correct word 90 percent and spreads the other 10 percent.', (s) => {
  s.text(300, 30, 'two guards against learning by heart', { size: 22, bold: true })
  s.box(14, 52, 278, 312, 1).box(308, 52, 278, 312, 4)
  s.text(153, 88, 'residual dropout', { size: 21, bold: true, c: 1 }).text(447, 88, 'label smoothing', { size: 21, bold: true, c: 4 })
  for (let r = 0; r < 2; r++) for (let k = 0; k < 5; k++) { const x = 40 + k * 46, y = 122 + r * 50; if (r === 1 && k === 2) { s.box(x, y, 38, 38, 'bad', [], { r: 5, dash: true }); s.cross(x + 19, y + 19, 9) } else s.box(x, y, 38, 38, 1, [], { r: 5, hatch: true }) }
  s.text(153, 270, '10% of the numbers', {}).text(153, 296, 'become 0 in training,', {}).text(153, 322, 'at random', {})
  s.line(332, 236, 562, 236).box(344, 116, 44, 118, 4, [], { r: 4, hatch: true })
  for (let k = 0; k < 4; k++) s.box(402 + k * 40, 224, 28, 10, 4, [], { r: 2 })
  s.text(396, 140, '90%', { bold: true, anchor: 'start' }).text(484, 212, '10% for the rest', { size: 19.5 })
  s.text(447, 282, 'the target is never', {}).text(447, 308, '100% sure', {})
})
draw('sk5_step', 470, 'One training step in seven moves: forward, loss, clear the gradients, backward, clip, Adam, schedule. Then the next batch.', (s) => {
  const P = [[14, 60], [210, 60], [406, 60], [406, 190], [406, 320], [210, 320], [14, 320]]
  const T = [['1 forward', 'predict'], ['2 loss', 'how wrong?'], ['3 clear', 'old gradients'], ['4 backward', 'who is to blame?'], ['5 clip', 'no huge jump'], ['6 Adam', 'move the weights'], ['7 schedule', 'next step size']]
  P.forEach(([x, y], i) => s.box(x, y, 180, 86, [1, 2, 0, 2, 0, 3, 4][i], [`*${T[i][0]}`, `~${T[i][1]}`], { hatch: i === 5 }))
  s.arrow(197, 103, 207, 103).arrow(393, 103, 403, 103).arrow(496, 150, 496, 186).arrow(496, 280, 496, 316).arrow(403, 363, 393, 363).arrow(207, 363, 197, 363)
  s.arrow(104, 314, 104, 154, 1, { thick: true }).text(124, 226, 'the next batch', { anchor: 'start', bold: true, c: 1 }).text(124, 252, 'and again', { anchor: 'start', size: 19.5, c: 'q' })
  s.text(300, 32, 'one training step', { size: 22, bold: true }).text(300, 448, 'Our tiny Transformer learned with this loop.', { size: 20 })
})
// ------------------------------------------------------------------ part 6
draw('sk6_score', 390, 'English to German. The best older ensemble scored 26.36 BLEU, the base Transformer 27.3 and the big Transformer 28.4, at a lower training cost.', (s) => {
  s.text(192, 30, 'score (BLEU)', { size: 20, bold: true, c: 3 }).text(446, 30, 'training cost', { size: 20, bold: true, c: 2 })
  ;[['best before', 'ConvS2S ensemble', '26.36', 77, 0], ['base Transformer', '12 hours', '27.3', 3.3, 1], ['big Transformer', '3.5 days', '28.4', 23, 1]].forEach(([n, d, b, cost, t], i) => {
    const y = 46 + i * 108
    s.box(14, y, 294, 92, t ? 3 : 0, [], { hatch: i === 2 }).text(30, y + 40, n, { anchor: 'start', bold: true, size: 20 }).text(30, y + 68, d, { anchor: 'start', size: 19.5, c: 'q' })
    s.text(292, y + 56, b, { anchor: 'end', bold: true, size: 25 })
    const w = cost * 2.05; s.box(326, y + 24, w, 44, 2, [], { hatch: w > 30, r: Math.min(8, w / 2.2) })
    s.text(326 + w + 10, y + 54, String(cost), { anchor: 'start', bold: true })
  })
  s.text(584, 380, 'cost in 10¹⁸ operations', { size: 19.5, c: 'q', anchor: 'end' })
})
draw('sk6_beam', 420, 'Greedy decoding keeps one sentence and cannot go back. Beam search keeps several open sentences, so a better ending can still win.', (s) => {
  s.text(16, 30, 'greedy: keep 1', { size: 22, bold: true, anchor: 'start', c: 2 })
  s.box(14, 48, 210, 56, 0, ['... die Ensembles']).arrow(230, 76, 296, 76, 2).box(302, 48, 120, 56, 2, ['*noch']).text(440, 83, 'no way back', { anchor: 'start', size: 20 })
  s.line(16, 136, 584, 136, 0, { dash: true })
  s.text(16, 176, 'beam search: keep the best few', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 252, 210, 56, 0, ['... die Ensembles'])
  s.arrow(230, 268, 296, 226, 3).arrow(230, 280, 296, 280, 3).arrow(230, 292, 296, 340, 0, { dash: true })
  s.box(302, 196, 120, 52, 3, ['noch']).box(302, 256, 120, 52, 3, ['immer']).box(302, 318, 120, 46, 0, ['~others'], { dash: true })
  s.arrow(428, 282, 464, 282, 3, { thick: true }).box(470, 252, 116, 60, 3, ['*immer', '*noch'], { hatch: true, size: 20 }).tick(528, 226)
  s.cross(446, 340, 9)
  s.text(300, 402, 'The best whole sentence wins, not the best next word.', { size: 20 })
})
draw('sk6_family', 420, 'What came after. BERT kept the encoder and reads text. GPT kept the decoder and writes text. The Vision Transformer treats patches of an image as words.', (s) => {
  s.box(150, 14, 300, 92, 1, ['*the Transformer', '~2017: encoder + decoder'], { hatch: true, size: 22 })
  const x = [14, 210, 406]
  ;[['encoder only', 'BERT', '2018', 'fills in', 'hidden words', 3], ['decoder only', 'GPT', '2018', 'predicts the', 'next word', 2], ['image patches', 'ViT', '2020', 'reads a picture', 'as words', 4]].forEach(([k, n, y, a, b, c], i) => {
    s.arrow([210, 300, 390][i], 112, x[i] + 90, 188, c, { thick: true })
    s.box(x[i], 194, 180, 208, c).text(x[i] + 90, 228, k, { size: 20, bold: true }).text(x[i] + 90, 278, n, { size: 32, bold: true, c }).text(x[i] + 90, 306, y, { size: 19.5, c: 'q' })
    s.text(x[i] + 90, 350, a, { size: 20 }).text(x[i] + 90, 376, b, { size: 20 })
  })
})
// ------------------------------------------------------------------ part 7
draw('sk7_proof', 330, 'Three proofs that the code is right: each block matches PyTorch, released weights give the same translations, and a small model learns.', (s) => {
  const x = [14, 210, 406]
  s.text(300, 30, 'is our code right? three checks', { size: 22, bold: true })
  ;[['1', 'each block', 'our block =', 'PyTorch\'s block', 1], ['2', 'the whole', 'real weights in,', 'same German out', 2], ['3', 'learning', 'a small model', 'learns dates', 3]].forEach(([n, t, a, b, c], i) => {
    s.box(x[i], 56, 180, 256, c).circle(x[i] + 90, 104, 56, c, n, 26)
    s.text(x[i] + 90, 172, t, { size: 22, bold: true }).text(x[i] + 90, 214, a, { size: 20 }).text(x[i] + 90, 240, b, { size: 20 }).tick(x[i] + 88, 280, 11)
  })
})
draw('sk7_loop', 420, 'Writing a sentence: encode once, then the decoder picks the next token, the token joins the input, and it repeats until the end token.', (s) => {
  s.box(14, 48, 236, 84, 1, ['*encoder', '~runs once'], { hatch: true }).text(132, 28, 'English sentence').arrow(256, 90, 330, 90, 1, { thick: true })
  s.box(336, 48, 250, 84, 2, ['*decoder', '~runs once per token'])
  s.arrow(461, 138, 461, 186, 2).box(336, 192, 250, 70, 2, ['*most likely token'])
  s.arrow(330, 227, 256, 227, 2).box(14, 192, 236, 70, 0, ['is it the end?'])
  s.arrow(80, 268, 80, 322, 3).text(94, 302, 'yes', { anchor: 'start', bold: true, c: 3 }).box(14, 328, 160, 66, 3, ['*done'])
  s.arrow(200, 268, 262, 322, 2).text(248, 294, 'no', { anchor: 'start', bold: true, c: 2 }).box(210, 328, 250, 66, 0, ['add it to the input'])
  s.line(464, 361, 594, 361, 2).line(594, 361, 594, 90, 2).arrow(596, 90, 590, 90, 2)
})
draw('sk7_date', 330, 'The date task: 1965, 05 and 10 must change places to become 10 May 1965.', (s) => {
  const x = [14, 210, 406], c = [1, 2, 3]
  s.text(300, 28, 'the small task: every part changes its place', { size: 21, bold: true })
  ;['1965', '05', '10'].forEach((t, i) => s.box(x[i], 50, 180, 64, c[i], [`*${t}`], { size: 25 }))
  ;['10', 'May', '1965'].forEach((t, i) => s.box(x[i], 216, 180, 64, [3, 2, 1][i], [`*${t}`], { size: 25, hatch: true }))
  s.arrow(120, 120, 480, 210, 1, { thick: true }).arrow(480, 120, 120, 210, 3, { thick: true }).arrow(300, 120, 300, 210, 2, { thick: true })
  s.text(300, 314, 'Attention must find the right place in the input.', { size: 20 })
})

fs.writeFileSync(new URL('./results/figs_sketch.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB; largest', Math.round(Math.max(...Object.values(F).map((v) => v.length)) / 1024), 'KB')

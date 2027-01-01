// The whiteboard sketches of part1.md (six pages, self-attention to where it came from). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p1.mjs   (writes results/sketches_p1.json; build.sh runs it before the assembler)
// Colours: orange = the word that asks (query), blue = keys, violet = values, green = the share or the answer, red = a problem.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a1_map', 500, 'Six pages. One: one word asks and the others answer. Two: all words at once. Three: many heads. Four: what real heads learn. Five: what it costs. Six: where it came from.', (s) => {
  const row = (i, title, sub) => {
    const y = 8 + i * 82
    s.circle(28, y + 32, 40, i ? 0 : 3, String(i + 1)).text(196, y + 27, title, { size: 22, bold: true, anchor: 'start', c: i ? undefined : 3 }).text(196, y + 54, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 5) s.arrow(28, y + 56, 28, y + 90, 0)
    return y
  }
  let y = row(0, 'One word asks', 'you are here: score, share, mix')
  s.circle(76, y + 32, 20, 2)
  for (let k = 0; k < 3; k++) s.arrow(90, y + 32, 140, y + 14 + k * 18, 2, { thick: k === 0 }).circle(156, y + 14 + k * 18, 14, 1)
  y = row(1, 'All words at once', 'nobody may see the future')
  for (let r = 0; r < 4; r++) for (let k = 0; k <= r; k++) s.box(92 + k * 15, y + 2 + r * 15, 12, 12, 1, [], { r: 3 })
  y = row(2, 'Many heads', 'each asks something else')
  for (let k = 0; k < 3; k++) s.box(80 + k * 16, y + 8 + k * 10, 46, 32, [1, 2, 3][k], [], { r: 5 })
  y = row(3, 'What real heads learn', 'copy, rest, find the noun')
  s.arrow(160, y + 50, 84, y + 50, 3, { bend: 26, thick: true }).circle(74, y + 52, 14, 3)
  y = row(4, 'What it costs', 'and how to compute it in blocks')
  for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) s.box(92 + k * 15, y + 2 + r * 15, 12, 12, r < 2 && k < 2 ? 1 : 0, [], { r: 3 })
  y = row(5, 'Where it came from', 'translation, 2014 to 2017')
  s.line(70, y + 34, 166, y + 34, 0); for (const x of [78, 104, 128, 158]) s.circle(x, y + 34, 12, x === 158 ? 3 : 2)
})

draw('a1_squeeze', 430, 'Before attention, a reader squeezed the whole sentence into one summary and the writer saw only that. With attention, the writer looks back at every word and decides how much each one matters.', (s) => {
  const words = ['Le', 'chat', 'est', 'noir']
  s.text(14, 30, 'before: one summary', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  words.forEach((w, k) => s.box(14 + k * 68, 48, 62, 44, 0, [w]))
  s.arrow(290, 70, 320, 70, 0).box(326, 40, 120, 60, 'bad', ['*summary']).arrow(452, 70, 480, 70, 0).box(486, 48, 100, 44, 3, ['The cat'])
  s.text(300, 134, 'fifty words must fit in the same small box', { size: 20, c: 'q' })
  s.line(14, 164, 586, 164, 0, { dash: true })
  s.text(14, 206, 'with attention: look back', { size: 22, bold: true, anchor: 'start', c: 3 })
  words.forEach((w, k) => { s.box(60 + k * 124, 228, 108, 46, k === 1 ? 3 : 0, [(k === 1 ? '*' : '') + w], { hatch: k === 1 }) })
  s.box(236, 366, 128, 48, 3, ['*cat'])
  words.forEach((w, k) => s.arrow(300 + (k - 1.5) * 18, 362, 114 + k * 124, 280, k === 1 ? 3 : 0, { thick: k === 1, dash: k !== 1 }))
  s.text(226, 398, 'to write', { size: 20, anchor: 'end' }).text(376, 398, 'look at \u201cchat\u201d', { size: 20, anchor: 'start', c: 3 })
})

draw('a1_library', 390, 'A library. The question you bring is the query. The title on the back of each book is the key. What is inside the book is the value. The best matching title gives most of the answer.', (s) => {
  s.box(12, 116, 160, 104, 2, ['*query', '~my question']).text(92, 90, 'the word \u201cit\u201d', { size: 20, bold: true, c: 2 })
  s.text(292, 34, 'key', { size: 22, bold: true, c: 1 }).text(478, 34, 'value', { size: 22, bold: true, c: 4 })
  s.text(292, 60, 'the title', { size: 19.5, c: 'q' }).text(478, 60, 'the pages inside', { size: 19.5, c: 'q' })
  ;['cat', 'sat', 'mat'].forEach((w, k) => {
    const y = 78 + k * 76
    s.box(232, y, 120, 56, 1, [`*${w}`]).box(366, y, 222, 56, 4, [['a living thing', 'nothing to add', 'a flat thing'][k]], { hatch: k === 0 })
    s.arrow(176, 168, 226, y + 28, 2, { thick: k === 0, dash: k !== 0 })
  })
  s.text(300, 340, 'Compare the question with every title.', { size: 20 }).text(300, 370, 'Then read mostly from the best match.', { size: 20, bold: true })
})

draw('a1_steps', 470, 'The worked example in four steps. Scores 4, 0, 2, 0. Divided by 2: 2, 0, 1, 0. Shares: 0.61, 0.08, 0.22, 0.08. It receives 6.1 of living and 2.2 of flat.', (s) => {
  const X = [214, 312, 410, 508], w = ['cat', 'sat', 'mat', 'it']
  w.forEach((t, k) => s.text(X[k] + 40, 32, t, { size: 21, bold: true, c: k === 0 ? 3 : undefined }))
  const row = (y, a, b, v, c, hot) => { s.text(12, y + 22, a, { size: 21, bold: true, anchor: 'start' }).text(12, y + 48, b, { size: 19.5, anchor: 'start', c: 'q' }); v.forEach((t, k) => s.box(X[k], y, 80, 56, c, [`*${t}`], { hatch: hot && k === 0 })) }
  row(50, '1  score', 'query \u00b7 key', ['4', '0', '2', '0'], 1)
  row(130, '2  shrink', 'divide by \u221a4', ['2', '0', '1', '0'], 1)
  row(210, '3  share', 'softmax', ['0.61', '0.08', '0.22', '0.08'], 3, true)
  s.text(12, 322, '4  mix', { size: 21, bold: true, anchor: 'start' }).text(12, 348, 'the values', { size: 19.5, anchor: 'start', c: 'q' })
  s.box(214, 296, 180, 62, 4, ['*living  6.1']).box(408, 296, 180, 62, 4, ['flat  2.2'])
  s.arrow(400, 366, 400, 394, 0, { thick: true }).text(400, 428, '\u201cit\u201d now leans to the cat', { size: 22, bold: true, c: 3 })
  s.text(300, 460, 'numbers made up, so you can check them', { size: 19.5, c: 'q' })
})

draw('a1_mask', 400, 'A staircase. The first word sees only itself, the second sees two words, and the last sees all four. The cells above the diagonal are the future and is hidden.', (s) => {
  const w = ['The', 'cat', 'sat', 'down']
  w.forEach((t, r) => {
    s.text(100, 92 + r * 66, t, { size: 21, bold: true, anchor: 'end' }).text(152 + r * 72, 40, t, { size: 20 })
    for (let k = 0; k < 4; k++) if (k <= r) s.box(120 + k * 72, 56 + r * 66, 64, 58, 1, []); else s.box(120 + k * 72, 56 + r * 66, 64, 58, 0, [], { dash: true })
  })
  s.text(424, 96, 'sees 1 word', { size: 20, anchor: 'start' }).text(424, 162, 'sees 2', { size: 20, anchor: 'start' }).text(424, 228, 'sees 3', { size: 20, anchor: 'start' }).text(424, 294, 'sees all 4', { size: 20, anchor: 'start' })
  s.text(300, 356, 'Dashed boxes are the future: weight 0.', { size: 20, c: 'q' }).text(300, 386, 'Every row still adds up to 1.', { size: 20, bold: true })
})

draw('a1_heads', 440, 'One sentence and three heads. One looks at the first word, one at the word just before, and one finds what it refers to, with 83 percent on cat.', (s) => {
  const w = ['The', 'cat', 'sat', '\u2026', 'because', 'it'], X = [44, 126, 208, 284, 384, 500]
  const line = (y, title, c, to, note) => {
    s.text(12, y, title, { size: 21, bold: true, anchor: 'start', c })
    w.forEach((t, k) => s.text(X[k], y + 84, t, { size: 21, bold: k === 5 || k === to, c: k === to ? c : undefined }))
    s.arrow(500, y + 58, X[to] + (to === 4 ? 14 : 8), y + 58, c, { bend: to === 4 ? 14 : 24, thick: true })
    s.text(588, y, note, { size: 20, anchor: 'end', c: 'q' })
  }
  line(30, 'the first word', 1, 0, 'a place to rest')
  s.line(12, 136, 588, 136, 0, { dash: true })
  line(172, 'the word before', 2, 4, '98% on \u201cbecause\u201d')
  s.line(12, 278, 588, 278, 0, { dash: true })
  line(314, 'who is \u201cit\u201d?', 3, 1, '83% on \u201ccat\u201d')
  s.text(300, 432, 'one sentence, three different questions', { size: 20, c: 'q' })
})

draw('a1_cost', 370, 'With 4 words there are 16 cells in the grid. With 8 words there are 64. Twice the text means four times the cells.', (s) => {
  const grid = (x, y, n, c, z) => { for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) s.box(x + k * z, y + r * z, z - 4, z - 4, c, [], { r: 4 }) }
  s.text(98, 34, '4 words', { size: 22, bold: true }).text(424, 34, '8 words', { size: 22, bold: true })
  grid(42, 118, 4, 1, 28); grid(312, 54, 8, 'bad', 28)
  s.arrow(180, 172, 290, 172, 0, { thick: true }).text(234, 152, 'twice', { size: 20 })
  s.text(98, 262, '16 pairs', { size: 21, c: 1, bold: true }).text(424, 306, '64 pairs', { size: 21, c: 'bad', bold: true })
  s.text(300, 352, 'Twice the text, four times the cells.', { size: 21, bold: true })
})

// ---- all words at once
draw('a1_shapes', 372, 'Queries, 4 rows of 4, times keys turned on their side, 4 rows of 4, give a table of 4 by 4 shares. The shares times the values, 4 rows of 2, give 4 answers of 2 numbers.', (s) => {
  const grid = (x, y, r, k, c, z = 24, hot = -1) => { for (let i = 0; i < r; i++) for (let j = 0; j < k; j++) s.box(x + j * z, y + i * z, z - 3, z - 3, i === hot ? 2 : c, [], { r: 4 }) }
  s.text(66, 30, 'questions', { size: 20, bold: true, c: 2 }).text(224, 30, 'labels', { size: 20, bold: true, c: 1 }).text(440, 30, 'scores', { size: 20, bold: true })
  grid(18, 46, 4, 4, 2); grid(176, 46, 4, 4, 1); grid(392, 46, 4, 4, 0)
  s.text(144, 102, '\u00d7', { size: 26, bold: true }).arrow(290, 94, 376, 94, 0, { thick: true })
  s.text(66, 168, '4 \u00d7 4', { size: 19.5, c: 'q' }).text(224, 168, '4 \u00d7 4', { size: 19.5, c: 'q' }).text(440, 168, '4 \u00d7 4', { size: 19.5, c: 'q' })
  s.line(14, 186, 586, 186, 0, { dash: true })
  s.text(66, 218, 'shares', { size: 20, bold: true }).text(200, 218, 'contents', { size: 20, bold: true, c: 4 }).text(416, 218, 'answers', { size: 20, bold: true, c: 3 })
  grid(18, 232, 4, 4, 0); grid(176, 232, 4, 2, 4); grid(392, 232, 4, 2, 3)
  s.text(144, 288, '\u00d7', { size: 26, bold: true }).arrow(290, 280, 376, 280, 0, { thick: true })
  s.text(66, 354, '4 \u00d7 4', { size: 19.5, c: 'q' }).text(200, 354, '4 \u00d7 2', { size: 19.5, c: 'q' }).text(416, 354, '4 \u00d7 2', { size: 19.5, c: 'q' }).text(456, 272, 'one row', { size: 19.5, anchor: 'start' }).text(456, 298, 'for each word', { size: 19.5, anchor: 'start' })
})

draw('a1_masks', 560, 'Four masks for six words. No mask: 36 pairs. Causal: 21 pairs, a staircase. Two documents in one row: 12 pairs, two small staircases. Prefix: 24 pairs, the first three words see each other.', (s) => {
  const allow = { none: () => true, causal: (r, k) => k <= r, packed: (r, k) => k <= r && (r < 3) === (k < 3), prefix: (r, k) => k <= r || k < 3 }
  const grid = (x, y, f, c) => { for (let r = 0; r < 6; r++) for (let k = 0; k < 6; k++) f(r, k) ? s.box(x + k * 27, y + r * 27, 23, 23, c, [], { r: 4 }) : s.box(x + k * 27, y + r * 27, 23, 23, 0, [], { r: 4, dash: true }) }
  const cell = (x, y, t, sub, f, c) => { s.text(x + 80, y, t, { size: 21, bold: true, c }); grid(x, y + 14, f, c); s.text(x + 80, y + 202, sub, { size: 19.5, c: 'q' }) }
  cell(66, 28, 'no mask', 'all 36 pairs', allow.none, 1); cell(374, 28, 'causal', '21 pairs', allow.causal, 1)
  cell(66, 288, 'two documents', '12 pairs', allow.packed, 3); cell(374, 288, 'prefix', '24 pairs', allow.prefix, 2)
  s.text(300, 542, 'A row looks at the filled cells only.', { size: 20, bold: true })
})

draw('a1_shuffle', 404, 'Without a mask: the words cat, sat, mat become mat, cat, sat. Each answer moves with its word and does not change.', (s) => {
  const A = [['cat', '0.80, 0.60', 3], ['sat', '0.60, 0.80', 2], ['mat', '0.75, 0.75', 4]], X = [110, 300, 490], to = [1, 2, 0]
  s.text(300, 28, 'the words, in order', { size: 20, c: 'q' })
  A.forEach(([w, a, c], i) => s.box(X[i] - 80, 42, 160, 76, c, [`*${w}`, a]))
  A.forEach(([, , c], i) => s.arrow(X[i], 124, X[to[i]], 242, c, { thick: true }))
  A.forEach(([w, a, c], i) => s.box(X[to[i]] - 80, 250, 160, 76, c, [`*${w}`, a]))
  s.text(300, 356, 'shuffled: the same answers, in new places', { size: 21, bold: true }).text(300, 388, 'so attention cannot see the order', { size: 20, c: 'q' })
})

draw('a1_onepass', 372, 'One pass over the sentence gives a guess at every place. The sees The and guesses cat. Cat sees two words and guesses sat. Ten guesses for eleven tokens, all trained together.', (s) => {
  const w = ['The', 'cat', 'sat', 'on'], g = ['cat', 'sat', 'on', 'the'], l = ['10.2', '5.0', '0.2', '0.6'], X = [84, 228, 372, 516]
  s.text(300, 30, 'the sentence goes in once', { size: 21, bold: true })
  w.forEach((t, k) => { s.box(X[k] - 54, 48, 108, 46, 1, [`*${t}`]).arrow(X[k], 100, X[k], 150, 1, { thick: true }); for (let j = 0; j < k; j++) s.line(X[j] + 8, 98, X[k] - 10, 148, 0, { dash: true }) })
  g.forEach((t, k) => s.box(X[k] - 54, 158, 108, 72, 2, [`*${t}?`, '~guess']))
  l.forEach((t, k) => s.arrow(X[k], 236, X[k], 262, 0).text(X[k], 288, t, { size: 22, bold: true, c: k < 2 ? 'bad' : 3 }))
  s.text(300, 322, 'the loss of each guess: small is good', { size: 20, c: 'q' }).text(300, 356, 'many lessons from one pass', { size: 21, bold: true })
})

// ---- many heads
draw('a1_blur', 396, 'One head must split its shares between the cat and the word before, and the answer is a blur of both. Two heads bring each answer back whole.', (s) => {
  s.text(14, 30, 'one head: half and half', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.box(14, 46, 130, 52, 1, ['*cat']).box(14, 112, 130, 52, 4, ['*because'])
  s.arrow(150, 72, 246, 98, 0).arrow(150, 138, 246, 112, 0).text(198, 66, '0.5', { size: 20 }).text(198, 158, '0.5', { size: 20 })
  s.box(252, 76, 130, 58, 'bad', ['*a blur']).text(398, 98, 'half a cat,', { size: 20, anchor: 'start' }).text(398, 124, 'half a \u201cbecause\u201d', { size: 20, anchor: 'start' })
  s.line(14, 186, 586, 186, 0, { dash: true })
  s.text(14, 222, 'two heads: each asks one thing', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 240, 130, 52, 1, ['*cat']).box(14, 308, 130, 52, 4, ['*because'])
  s.arrow(150, 266, 246, 266, 1, { thick: true }).arrow(150, 334, 246, 334, 4, { thick: true })
  s.box(252, 240, 130, 52, 1, ['*the cat']).box(252, 308, 130, 52, 4, ['*because']).arrow(388, 266, 434, 294, 0).arrow(388, 334, 434, 308, 0)
  s.box(440, 272, 148, 56, 3, ['*both, whole'], { hatch: true })
  s.text(300, 388, 'then one matrix puts them together', { size: 20, c: 'q' })
})

draw('a1_width', 356, 'One wide head of 512 numbers, or eight narrow heads of 64. Both use matrices of 512 by 512, so the weights are the same: about one million.', (s) => {
  s.text(14, 30, 'one wide head', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 44, 572, 54, 1, ['*512 numbers'])
  s.text(300, 124, '1 pattern of attention', { size: 20, c: 'q' })
  s.text(14, 168, 'eight narrow heads', { size: 22, bold: true, anchor: 'start', c: 3 })
  for (let k = 0; k < 8; k++) s.box(14 + k * 72, 182, 66, 54, [1, 2, 3, 4][k % 4], ['*64'])
  s.text(300, 262, '8 patterns of attention', { size: 20, c: 'q' })
  s.text(300, 308, 'the same 1,048,576 weights', { size: 22, bold: true }).text(300, 340, 'the cut adds questions, not weights', { size: 20, c: 'q' })
})

draw('a1_lopsided', 370, 'With shares 0.5 and 0.5 a small push of a score moves the share by 0.0025. With shares 0.999 and 0.001 the same push moves it by 0.00001. The head stops learning.', (s) => {
  s.text(150, 32, 'balanced', { size: 22, bold: true, c: 3 }).text(450, 32, 'one-sided', { size: 22, bold: true, c: 'bad' })
  s.line(300, 14, 300, 300, 0, { dash: true })
  s.box(70, 116, 66, 94, 3, ['*0.5']).box(160, 116, 66, 94, 0, ['*0.5'])
  s.box(366, 50, 70, 160, 'bad', ['*0.999']).box(460, 204, 70, 6, 0, [], { r: 2 }).text(496, 192, '0.001', { size: 20 })
  s.line(50, 214, 250, 214, 0).line(350, 214, 550, 214, 0)
  s.text(150, 246, 'push a score by 0.01:', { size: 19.5, c: 'q' }).text(450, 246, 'the same push:', { size: 19.5, c: 'q' })
  s.text(150, 280, 'share moves 0.0025', { size: 21, bold: true }).text(450, 280, 'moves 0.00001', { size: 21, bold: true })
  s.text(300, 342, 'No movement, no lesson.', { size: 22, bold: true })
})

draw('a1_qknorm', 340, 'QK normalisation. A query of 3, 4 and a query of 30, 40 point the same way but have different lengths. After the normalisation both are 0.85, 1.13. Only the direction is left.', (s) => {
  s.text(142, 30, 'before', { size: 22, bold: true }).text(460, 30, 'after', { size: 22, bold: true, c: 3 })
  s.arrow(30, 260, 62, 217, 1, { thick: true }).text(74, 232, '[3, 4]', { size: 20, anchor: 'start', c: 1 })
  s.arrow(110, 260, 254, 68, 'bad', { thick: true }).text(150, 92, '[30, 40]', { size: 20, c: 'bad', bold: true })
  s.arrow(276, 160, 348, 160, 0, { thick: true }).text(312, 142, 'same', { size: 19.5, c: 'q' }).text(312, 192, 'length', { size: 19.5, c: 'q' })
  s.arrow(400, 260, 454, 188, 1, { thick: true }).arrow(490, 260, 544, 188, 3, { thick: true })
  s.text(470, 168, 'both [0.85, 1.13]', { size: 20, bold: true })
  s.text(300, 318, 'Only the direction of the question is left.', { size: 21, bold: true })
})

// ---- what real heads learn
draw('a1_induction', 404, 'An induction head. The text says The cat sat, and later The cat again. The head looks for an earlier cat, steps one place to the right, finds sat, and the model writes sat.', (s) => {
  const X = [62, 170, 278], Y = 110
  s.text(62, 190, 'earlier', { size: 20, c: 'q' }).text(586, 190, 'now', { size: 20, anchor: 'end', c: 'q' })
  ;['The', 'cat', 'sat'].forEach((w, k) => s.box(X[k] - 48, Y, 96, 50, k === 1 ? 1 : k === 2 ? 3 : 0, [`*${w}`], { hatch: k === 2 }))
  s.text(366, Y + 32, '\u2026', { size: 26 })
  s.box(400, Y, 84, 50, 0, ['*The']).box(496, Y, 92, 50, 2, ['*cat'])
  s.arrow(540, Y - 6, 176, Y - 8, 2, { bend: 50, dash: true }).text(356, 32, '1  was it here before?', { size: 20, c: 2, bold: true })
  s.arrow(190, Y + 62, 276, Y + 62, 1, { thick: true }).text(232, 208, '2  what came next?', { size: 20, c: 1, bold: true })
  s.arrow(300, 240, 420, 286, 3, { thick: true }).box(430, 262, 156, 58, 3, ['*write \u201csat\u201d'])
  s.text(300, 356, 'seen once, copied the second time', { size: 21, bold: true }).text(300, 390, 'the order of any text can be repeated this way', { size: 20, c: 'q' })
})

draw('a1_prune', 380, 'Loss on repeated random words in Qwen2.5-0.5B. Nothing removed 0.37. Without the 4 best induction heads 0.76. Without the best 8 heads 5.82. Without 8 random other heads 0.71.', (s) => {
  const R = [['nothing removed', 0.37, 3], ['best 4 removed', 0.76, 2], ['best 8 removed', 5.82, 'bad'], ['8 random ones', 0.71, 0]]
  s.text(14, 30, 'how badly does it repeat a list?', { size: 22, bold: true, anchor: 'start' })
  R.forEach(([t, v, c], k) => { const y = 54 + k * 62; s.text(190, y + 30, t, { size: 20, anchor: 'end' }).box(202, y, Math.max(20, v * 52), 44, c, [], { r: 5, hatch: c === 'bad' }).text(214 + Math.max(20, v * 52), y + 30, v.toFixed(2), { size: 21, bold: true, anchor: 'start' }) })
  s.text(300, 330, 'Lose four, and others step in.', { size: 21, bold: true }).text(300, 362, 'Lose eight, and it breaks down.', { size: 21, bold: true, c: 'bad' })
})

draw('a1_same', 372, 'Three words with the contents 1, 2 and 3. Shares of 0.45, 0.10, 0.45 give 2. Shares of 0.05, 0.90, 0.05 also give 2. Two maps of attention, one answer.', (s) => {
  const row = (y, sh, c, note) => {
    s.text(14, y + 32, note, { size: 21, bold: true, anchor: 'start', c })
    ;[1, 2, 3].forEach((v, k) => s.box(112 + k * 106, y, 94, 52, +sh[k] > 0.2 ? c : 0, [`*${sh[k]}`]).text(159 + k * 106, y + 78, `holds ${v}`, { size: 19.5, c: 'q' }))
    s.arrow(430, y + 26, 486, y + 26, 0, { thick: true }).box(494, y, 92, 52, 3, ['*2'])
  }
  row(24, ['0.45', '0.10', '0.45'], 1, 'map A'); row(146, ['0.05', '0.90', '0.05'], 2, 'map B')
  s.text(300, 274, 'Two very different maps,', { size: 21 }).text(300, 306, 'and exactly the same answer.', { size: 21, bold: true }).text(300, 350, 'So a map is a clue, not a proof.', { size: 20, c: 'q' })
})

draw('a1_diff', 396, 'Differential attention. Map one: 0.5 on the answer and 0.25 on each of two other words. Map two: 0.2, 0.4 and 0.4. Map one minus half of map two: 0.4, 0.05 and 0.05. The noise is almost gone.', (s) => {
  const row = (y, t, v, c) => { s.text(14, y + 30, t, { size: 21, bold: true, anchor: 'start', c }); v.forEach((n, k) => s.box(214 + k * 126, y, 112, 46, c, [`*${n}`], { hatch: c === 3 && !k })) }
  ;['answer', 'noise', 'noise'].forEach((t, k) => s.text(270 + k * 126, 32, t, { size: 20, c: k ? 'q' : 3, bold: !k }))
  row(48, 'map 1', ['0.5', '0.25', '0.25'], 1)
  s.text(100, 124, 'minus half of', { size: 20, c: 'q' })
  row(138, 'map 2', ['0.2', '0.4', '0.4'], 2)
  s.line(14, 208, 586, 208, 0)
  row(226, 'what is left', ['0.40', '0.05', '0.05'], 3)
  s.text(300, 314, 'answer to noise: from 2 to 1', { size: 21 }).text(300, 346, 'up to 8 to 1', { size: 22, bold: true, c: 3 }).text(300, 384, 'numbers made up', { size: 19.5, c: 'q' })
})

// ---- the cost and FlashAttention
draw('a1_twomem', 372, 'A GPU has a large slow memory and a small fast one. The usual way writes the whole table of scores to the slow memory and reads it back. In blocks, only a small piece is made in the fast memory and never leaves it.', (s) => {
  s.box(14, 48, 250, 196, 0, []).text(139, 34, 'large and slow', { size: 21, bold: true }).text(139, 268, '40 GB, 1.5 TB/s', { size: 20, c: 'q' })
  s.box(400, 96, 186, 130, 3, []).text(493, 80, 'small and fast', { size: 21, bold: true, c: 3 }).text(493, 268, '20 MB, 19 TB/s', { size: 20, c: 'q' })
  ;['Q', 'K', 'V'].forEach((t, k) => s.box(30, 62 + k * 58, 54, 48, [2, 1, 4][k], [`*${t}`]))
  for (let r = 0; r < 6; r++) for (let k = 0; k < 6; k++) s.box(104 + k * 25, 70 + r * 25, 21, 21, 'bad', [], { r: 3, dash: true })
  s.cross(178, 144, 44)
  s.arrow(272, 120, 392, 120, 0, { thick: true }).text(332, 106, 'a block in', { size: 19.5 }).arrow(392, 200, 272, 200, 3, { thick: true }).text(332, 228, 'sums out', { size: 19.5 })
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) s.box(456 + k * 27, 120 + r * 27, 23, 23, 1, [], { r: 3 })
  s.text(300, 316, 'The full table is never written down.', { size: 21, bold: true }).text(300, 350, 'Only the answers and two numbers per row are.', { size: 20, c: 'q' })
})

draw('a1_running', 512, 'The softmax of the worked example in two blocks. Block one, cat and sat: largest score 2, sum 1.14, mix 10 and 0. Block two, mat and it: adds 0.50 to the sum and 0, 3.68 to the mix. Divide at the end: 6.1 and 2.2.', (s) => {
  s.text(150, 30, 'block 1: cat, sat', { size: 21, bold: true, c: 1 }).text(450, 30, 'block 2: mat, it', { size: 21, bold: true, c: 2 })
  const B = (x, c, a, b) => s.box(x, 46, 120, 50, c, [`*${a}`]).box(x + 130, 46, 120, 50, c, [`*${b}`])
  B(25, 1, '2', '0'); B(325, 2, '1', '0')
  s.arrow(150, 102, 150, 140, 1, { thick: true }).arrow(450, 102, 450, 140, 2, { thick: true })
  s.text(300, 128, 'compare with the largest: 2', { size: 19.5, c: 'q' })
  s.box(25, 148, 250, 88, 1, ['sum  1.14', 'mix  [10, 0]'], { size: 21 }).box(325, 148, 250, 88, 2, ['sum  0.50', 'mix  [0, 3.68]'], { size: 21 })
  s.arrow(170, 242, 250, 290, 1, { thick: true }).arrow(430, 242, 350, 290, 2, { thick: true }).text(300, 274, 'add', { size: 21, bold: true })
  s.box(150, 298, 300, 62, 0, ['sum 1.64, mix [10, 3.68]'], { size: 21 })
  s.arrow(300, 366, 300, 400, 0, { thick: true }).text(316, 390, 'divide once, at the end', { size: 20, anchor: 'start', c: 'q' })
  s.box(190, 408, 220, 56, 3, ['*[6.1, 2.2]'], { size: 23, hatch: true }).text(300, 496, 'the same answer, with no table', { size: 21, bold: true })
})

draw('a1_recompute', 356, 'Training needs the shares twice. The usual way keeps the whole table, 8 heads of 8,192 by 8,192 shares. FlashAttention keeps only the largest score and the sum of each row and makes the shares again, block by block.', (s) => {
  s.text(14, 32, 'the usual way: keep them', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.box(14, 50, 130, 56, 1, ['*forward']).arrow(150, 78, 216, 78, 0).box(222, 44, 160, 68, 'bad', ['*all shares', '~n \u00d7 n'], { hatch: true }).arrow(388, 78, 448, 78, 0).box(454, 50, 132, 56, 4, ['*backward'])
  s.line(14, 140, 586, 140, 0, { dash: true })
  s.text(14, 178, 'in blocks: make them again', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 196, 130, 56, 1, ['*forward']).arrow(150, 224, 216, 224, 0).box(222, 190, 160, 68, 3, ['*max and sum', '~2 \u00d7 n']).arrow(388, 224, 448, 224, 0).box(454, 196, 132, 56, 4, ['*backward'])
  s.text(300, 300, 'More arithmetic, much less carrying.', { size: 21, bold: true }).text(300, 334, 'Carrying was the slow part.', { size: 20, c: 'q' })
})

// ---- where it came from
draw('a1_timeline', 470, 'A timeline. September 2014: Bahdanau, look back while you translate. 2015: Show, Attend and Tell for pictures, and Luong, a plain dot product. 2016: a text looks at itself. June 2017: the Transformer, attention alone.', (s) => {
  const row = (y, d, t, sub, c, hot) => { s.circle(150, y, 20, c).text(126, y + 7, d, { size: 21, bold: true, anchor: 'end', c }).text(182, y - 2, t, { size: 21, bold: true, anchor: 'start' }).text(182, y + 26, sub, { size: 19.5, anchor: 'start', c: 'q' }); if (hot) s.tick(560, y + 4, 12) }
  const Y = [40, 128, 216, 304, 392]
  for (let k = 0; k < 4; k++) s.line(150, Y[k] + 14, 150, Y[k + 1] - 14, 0)
  row(Y[0], '2014', 'Bahdanau: look back', 'a small network gives the score', 2)
  row(Y[1], '2015', 'Show, Attend and Tell', 'words look at places in a picture', 1)
  row(Y[2], '2015', 'Luong: a plain dot product', 'and a window for long texts', 1)
  row(Y[3], '2016', 'A text looks at itself', 'inside readers that go word by word', 4)
  row(Y[4], '2017', 'The Transformer', 'attention replaces the reader', 3, true)
  s.text(300, 456, 'helper first, whole model three years later', { size: 20, bold: true })
})

draw('a1_cross', 420, 'Cross-attention. The questions come from the German words, the labels and contents from the English words. Two questions and three labels give a table of 2 by 3.', (s) => {
  s.text(14, 34, 'German, being written', { size: 21, bold: true, anchor: 'start', c: 2 })
  s.box(14, 50, 150, 48, 2, ['*Katze']).box(14, 108, 150, 48, 2, ['*m\u00fcde']).text(180, 110, 'ask (Q)', { size: 20, anchor: 'start', c: 2 })
  s.text(586, 34, 'English, already read', { size: 21, bold: true, anchor: 'end', c: 1 })
  ;['The', 'cat', 'tired'].forEach((w, k) => s.box(466, 50 + k * 54, 120, 44, 1, [`*${w}`])); s.text(450, 130, 'answer (K, V)', { size: 20, anchor: 'end', c: 1 })
  ;['The', 'cat', 'tired'].forEach((w, k) => s.text(250 + k * 104, 244, w, { size: 20, c: 1 }))
  ;[['Katze', '0.16', '0.67', '0.16'], ['m\u00fcde', '0.16', '0.16', '0.67']].forEach((r, i) => { s.text(186, 288 + i * 58, r[0], { size: 20, anchor: 'end', c: 2, bold: true }); r.slice(1).forEach((v, k) => s.box(202 + k * 104, 258 + i * 58, 96, 50, v === '0.67' ? 3 : 0, [`${v === '0.67' ? '*' : ''}${v}`], { hatch: v === '0.67' })) })
  s.text(300, 404, 'two questions, three labels: a 2 \u00d7 3 table', { size: 21, bold: true })
})

draw('a1_scores', 330, 'Three ways to score a match. Dot: multiply and add, no weights. General: one matrix in between. Concat: a small network.', (s) => {
  const row = (y, t, sub, f, c) => { s.box(14, y, 128, 60, c, [`*${t}`]).text(160, y + 26, sub, { size: 20, anchor: 'start' }).text(160, y + 53, f, { size: 19.5, anchor: 'start', c: 'q' }) }
  row(18, 'dot', 'multiply and add', 'no weights in the score itself', 3)
  row(104, 'general', 'one learned matrix in between', 'today Wq and Wk do this together', 1)
  row(190, 'concat', 'a small network reads both', 'the idea of 2014', 2)
  s.text(300, 308, 'The dot product won, because it is fast.', { size: 21, bold: true })
})

draw('a1_window', 330, 'Local attention of 2015. Ten source words. The model predicts the place 4.2 and looks only at the words 3, 4, 5 and 6, with a bell-shaped weight.', (s) => {
  const x = (k) => 34 + (k - 1) * 59, bell = (v) => Math.exp(-((v - 4.2) ** 2) / 2)
  s.curve(Array.from({ length: 21 }, (_, i) => { const v = 2.2 + i * 0.2; return [x(v), 196 - 130 * bell(v)] }), 2, { thick: true })
  for (let k = 1; k <= 10; k++) s.box(x(k) - 25, 206, 50, 48, k >= 3 && k <= 6 ? 1 : 0, [`*${k}`], { dash: k < 3 || k > 6 })
  s.line(x(4.2), 196, x(4.2), 62, 2, { dash: true }).text(x(4.2), 46, 'guess: place 4.2', { size: 20, bold: true, c: 2 })
  s.text(586, 120, 'these words are', { size: 20, anchor: 'end', c: 'q' }).text(586, 146, 'never looked at', { size: 20, anchor: 'end', c: 'q' })
  s.text(300, 296, 'A window in 2015: an old idea, still in use.', { size: 21, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

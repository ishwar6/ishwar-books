// The whiteboard sketches of Part 1 (self-attention). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p1.mjs   (writes results/sketches_p1.json; build.sh runs it before the assembler)
// Colours: orange = the word that asks (query), blue = keys, violet = values, green = the share or the answer, red = a problem.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a1_map', 512, 'The path of the page. One: words become numbers. Two: one summary is too small. Three: one word asks and the others answer. Four: all words at once. Five: many heads. Then: why divide by the square root of d, what it costs, how it began.', (s) => {
  const row = (i, title, sub) => {
    const y = 12 + i * 78
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(196, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 53, 28, y + 86, 0)
    return y
  }
  let y = row(0, 'Words become numbers', 'one list for each word')
  for (let k = 0; k < 4; k++) s.box(70 + k * 26, y + 18, 22, 24, 1, [], { r: 4 })
  y = row(1, 'One summary is too small', 'so look back at every word')
  s.shape([[68, y + 8], [128, y + 24], [128, y + 36], [68, y + 52]], 'bad').box(134, y + 20, 34, 20, 'bad', [], { r: 4 })
  y = row(2, 'One word asks', 'score, share, mix')
  s.circle(76, y + 30, 20, 2)
  for (let k = 0; k < 3; k++) s.arrow(90, y + 30, 140, y + 12 + k * 18, 2, { thick: k === 0 }).circle(156, y + 12 + k * 18, 14, 1)
  y = row(3, 'All words at once', 'but nobody sees the future')
  for (let r = 0; r < 4; r++) for (let k = 0; k <= r; k++) s.box(92 + k * 15, y + r * 15, 12, 12, 1, [], { r: 3 })
  y = row(4, 'Many heads', 'each finds something else')
  for (let k = 0; k < 3; k++) s.box(80 + k * 16, y + 6 + k * 10, 46, 32, [1, 2, 3][k], [], { r: 5 })
  s.line(10, 412, 590, 412, 0, { dash: true })
  s.text(10, 442, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 454, 184, 48, 1, ['*why \u00f7\u221ad']).box(206, 454, 184, 48, 1, ['*what it costs']).box(402, 454, 188, 48, 1, ['*how it began'])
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

fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

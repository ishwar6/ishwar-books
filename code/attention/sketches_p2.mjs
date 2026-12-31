// The whiteboard sketches of Part 2 (MQA, GQA, MLA). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p2.mjs   (writes results/sketches_p2.json; build.sh runs it before the assembler)
// Colours: orange = queries, blue = keys, violet = values, green = the small shared note (latent) or the gain, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a2_map', 440, 'The path of the page. One: the notes of every word. Two: one shared pair, MQA. Three: a pair for each group, GQA. Four: one compressed note, MLA. Then: the algebra that makes MLA fast, and why position needs its own key.', (s) => {
  const row = (i, title, sub) => {
    const y = 12 + i * 80
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(206, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(206, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(28, y + 53, 28, y + 88, 0)
    return y
  }
  const pairs = (y, n, w) => { for (let k = 0; k < n; k++) s.box(66 + k * (w + 4), y + 8, w, 20, 1, [], { r: 4 }).box(66 + k * (w + 4), y + 34, w, 20, 4, [], { r: 4 }) }
  pairs(row(0, 'The notes of every word', 'a key and a value for each head'), 8, 12)
  pairs(row(1, 'MQA: one pair for all', 'smallest, can lose quality'), 1, 124)
  pairs(row(2, 'GQA: a pair for each group', 'the usual choice today'), 2, 60)
  const y = row(3, 'MLA: one compressed note', 'every head keeps its own view')
  s.box(66, y + 16, 124, 30, 3, [], { r: 6, hatch: true })
  s.line(10, 336, 590, 336, 0, { dash: true })
  s.text(10, 368, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 382, 284, 48, 1, ['*never rebuild the keys']).box(306, 382, 284, 48, 1, ['*position, on its own'])
})

draw('a2_notes', 400, 'The newest word brings a query, a key and a value. Its query is compared with all stored keys and then thrown away. Its key and value stay in memory for all later words.', (s) => {
  const w = ['The', 'cat', 'sat', 'on', 'the']
  s.text(14, 30, 'the notes that stay in memory', { size: 22, bold: true, anchor: 'start' })
  w.forEach((t, k) => {
    const x = 14 + k * 116, last = k === 4
    s.text(x + 52, 70, t, { size: 21, bold: last, c: last ? 2 : undefined })
    s.box(x, 86, 104, 46, 4, ['value']).box(x, 138, 104, 46, 1, ['key'])
  })
  s.box(456, 288, 126, 50, 2, ['*query'])
  for (let k = 0; k < 5; k++) s.arrow(500 + k * 7, 284, 72 + k * 114, 192, 2, { dash: k !== 4 })
  s.text(440, 308, 'used once,', { size: 20, anchor: 'end' }).text(440, 334, 'then thrown away', { size: 20, anchor: 'end', c: 'bad', bold: true })
  s.text(300, 384, 'So save on keys and values, not on queries.', { size: 21, bold: true })
})

draw('a2_dial', 440, 'A dial from MHA to MQA. With T5 XXL: MHA scores 47.2 in 1.51 s, GQA 47.1 in 0.28 s, MQA 46.6 in 0.24 s.', (s) => {
  s.text(300, 30, 'how many key/value heads?', { size: 22, bold: true })
  s.line(70, 92, 530, 92, 0, { thick: true })
  ;[[96, 'MHA', '64 pairs'], [300, 'GQA', '8 pairs'], [504, 'MQA', '1 pair']].forEach(([x, a, b], k) => {
    s.circle(x, 92, k === 1 ? 34 : 24, k === 1 ? 3 : 0).text(x, 140, a, { size: 22, bold: true, c: k === 1 ? 3 : undefined }).text(x, 166, b, { size: 19.5, c: 'q' })
  })
  s.line(14, 192, 586, 192, 0, { dash: true })
  s.text(14, 226, 'score', { size: 20, bold: true, anchor: 'start' }).text(14, 312, 'seconds each', { size: 20, bold: true, anchor: 'start' })
  ;[[96, '47.2', '1.51 s', 0], [300, '47.1', '0.28 s', 3], [504, '46.6', '0.24 s', 0]].forEach(([x, a, b, c]) => s.box(x - 76, 238, 152, 46, c, [`*${a}`], { hatch: c === 3 }).box(x - 76, 324, 152, 46, c, [`*${b}`], { hatch: c === 3 }))
  s.text(300, 420, 'GQA: nearly all of the score, most of the speed', { size: 20, bold: true })
})

draw('a2_zip', 440, 'Plain attention stores a key and a value for every head. MLA stores one short note of 512 numbers and a position key of 64. Each head opens the note in its own way.', (s) => {
  s.box(14, 150, 96, 70, 0, ['*word']).arrow(114, 185, 166, 185, 0, { thick: true })
  s.shape([[170, 130], [226, 160], [226, 210], [170, 240]], 0).text(198, 268, 'squeeze', { size: 20 })
  s.arrow(230, 185, 257, 185, 0, { thick: true }).box(262, 112, 138, 78, 3, ['*note', '~512 numbers'], { hatch: true }).box(262, 200, 138, 66, 2, ['*place', '~64 numbers'])
  s.text(332, 60, 'only this', { size: 20, bold: true, c: 3 }).text(332, 86, 'is stored:', { size: 20, bold: true, c: 3 })
  ;['head 1', 'head 2', '\u2026', 'head 128'].forEach((t, k) => { const y = 34 + k * 74; s.arrow(400, 150 + k * 6, 446, y + 28, 0).box(452, y, 134, 56, 1, [t]) })
  s.text(300, 362, 'Every head reads the same note', { size: 20 }).text(300, 390, 'through its own matrix.', { size: 20 }).text(300, 424, '576 numbers instead of 40,960', { size: 21, bold: true })
})

draw('a2_absorb', 420, 'Slow: rebuild the key of every stored word, thousands of times at each step. Fast: move the matrix to the one new query, once, and compare with the short notes directly.', (s) => {
  s.text(14, 30, 'slow: open every note', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  for (let k = 0; k < 6; k++) s.box(14 + k * 62, 48, 50, 34, 3, [], { r: 6 }).arrow(39 + k * 62, 86, 39 + k * 62, 108, 'bad').box(14 + k * 62, 114, 50, 52, 1, [], { r: 6 })
  s.box(456, 86, 130, 54, 2, ['*query']).arrow(452, 114, 392, 136, 2)
  s.text(14, 200, 'the matrix is used for every stored word', { size: 20, anchor: 'start', c: 'q' })
  s.line(14, 222, 586, 222, 0, { dash: true })
  s.text(14, 264, 'fast: change the question once', { size: 22, bold: true, anchor: 'start', c: 3 })
  for (let k = 0; k < 6; k++) s.box(14 + k * 62, 306, 50, 34, 3, [], { r: 6, hatch: true })
  s.box(456, 250, 130, 54, 2, ['*query']).arrow(521, 308, 521, 336, 3, { thick: true }).box(436, 342, 150, 54, 2, ['*new query']).arrow(432, 366, 388, 330, 2)
  s.text(14, 378, 'the matrix is used one time', { size: 20, anchor: 'start' }).text(14, 406, 'same score', { size: 20, bold: true, anchor: 'start', c: 3 })
})

draw('a2_split', 360, 'Without a split, a turn that is different at every place sits between the two matrices and blocks the shortcut. With a split, the note holds the meaning, a small separate key holds the place, and the two scores are added.', (s) => {
  s.text(14, 30, 'a turn in the middle blocks the way', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.box(14, 50, 130, 56, 2, ['query']).box(168, 50, 178, 56, 'bad', ['*turn', '~new at each place'], { size: 20 }).box(370, 50, 98, 56, 1, ['matrix']).box(492, 50, 94, 56, 3, ['note'])
  s.line(14, 138, 586, 138, 0, { dash: true })
  s.text(14, 178, 'so split the job', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 200, 232, 62, 3, ['*what is it?', '~score with the note'], { hatch: false }).text(278, 240, '+', { size: 30, bold: true }).box(310, 200, 276, 62, 2, ['*where is it?', '~score with the turned key'])
  s.arrow(130, 268, 230, 300, 0).arrow(446, 268, 370, 300, 0).box(190, 304, 220, 46, 0, ['*one score'])
})

fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

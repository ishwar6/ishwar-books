// The whiteboard sketches of Part 2 (the KV cache). Every number is on the page the sketch is in.
// Usage: node code/inference/p2.mjs   (writes results/sketches_p2.json; build.sh runs it before the assembler)
// Colours: violet = notes (keys and values), orange = weights, blue = queries, green = in use, red = wasted or slow.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const time = JSON.parse(fs.readFileSync(new URL('../writings/llm-inference/results/p2_timing.json', import.meta.url))).rows.find((r) => r.batch === 1 && r.n === 8192)
const NONE = `${time.none[0].toFixed(0)} ms`, KV = `${time.kv[0].toFixed(1)} ms`
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s2_map', 566, 'The path of this page. 1: why a model keeps notes. 2: what is stored. 3: how many conversations fit. 4: every step reads all the notes. 5: the wasted room. Then deeper: smaller notes, and real GPUs.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 84
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 58, 28, y + 94, 0)
    return y
  }
  let y = row(0, 'Why a model keeps notes', 'look back, but never reread')
  for (let k = 0; k < 4; k++) s.box(66 + k * 22, y + 14, 17, 42, 4, [], { r: 4 })
  s.box(158, y + 14, 17, 42, 3, [], { r: 4, hatch: true })
  y = row(1, 'What is stored', 'small for a token, big for a chat')
  s.box(68, y + 40, 16, 16, 4, [], { r: 3 }).arrow(90, y + 40, 112, y + 32, 0).box(118, y + 6, 56, 52, 4, [], { hatch: true })
  y = row(2, 'How many people fit', 'the notes share the memory')
  s.box(68, y + 10, 104, 50, 0, [], { r: 7 }).box(72, y + 14, 34, 42, 2, [], { r: 4 })
  for (let k = 0; k < 4; k++) s.box(110 + k * 15, y + 14, 11, 42, 4, [], { r: 3 })
  y = row(3, 'Every step reads it all', 'the weights, and then the notes')
  s.box(66, y + 22, 40, 26, 2, [], { r: 4 }).box(110, y + 22, 34, 26, 4, [], { r: 4 }).arrow(148, y + 35, 178, y + 35, 0, { thick: true })
  y = row(4, 'The wasted room', 'booked for the longest answer')
  for (let k = 0; k < 6; k++) s.box(66 + k * 18, y + 20, 14, 30, k < 2 ? 3 : 'bad', [], { r: 3, dash: k > 1 })
  s.line(10, 442, 590, 442, 0, { dash: true })
  s.text(10, 474, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 488, 284, 58, 4, ['*6  Smaller notes']).box(306, 488, 284, 58, 1, ['*7  Real GPUs'])
})

draw('s2_notes', 430, `Without notes the model reads all 8,192 tokens again for each new word, which takes ${NONE}. With notes it reads one new token and looks up the rest, which takes ${KV}.`, (s) => {
  s.text(16, 30, 'without notes: read it all again', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  for (let k = 0; k < 10; k++) s.box(16 + k * 36, 52, 30, 60, 'bad', [], { r: 5, hatch: true })
  s.text(193, 146, 'all 8,192 tokens, every time', { size: 20 })
  s.arrow(384, 82, 424, 82, 0, { thick: true }).box(430, 46, 156, 72, 'bad', [`*${NONE}`, '~for one word'], { size: 23 })
  s.line(16, 186, 584, 186, 0, { dash: true })
  s.text(16, 230, 'with notes: read only the new word', { size: 22, bold: true, anchor: 'start', c: 4 })
  s.box(16, 256, 246, 84, 4, ['*notes', '~on every older token']).box(286, 268, 76, 60, 3, ['*new'], { hatch: true })
  s.arrow(384, 298, 424, 298, 0, { thick: true }).box(430, 262, 156, 72, 3, [`*${KV}`, '~for one word'], { size: 23 })
  s.curve([[324, 334], [296, 366], [230, 378], [168, 366], [142, 348]], 4).head(140, 345, -2.2, 4).text(300, 414, 'then the new word gets its own note', { size: 20 })
})

draw('s2_adds', 400, 'The notes of Llama 3.1 8B: 128 KiB for one token, 512 MiB for a chat of 4,096 tokens, 16 GiB for a chat of 128K tokens, about as much as the weights.', (s) => {
  s.text(300, 30, 'the notes of one conversation', { size: 23, bold: true })
  s.box(66, 226, 34, 34, 4, [], { r: 5 }).box(190, 176, 84, 84, 4).box(324, 60, 256, 200, 4, ['*16 GiB', 'as big as', 'the whole model'], { size: 24, hatch: true })
  s.line(16, 264, 584, 264, 0)
  s.text(83, 298, '1 token', { bold: true }).text(232, 298, '4,096 tokens', { bold: true }).text(452, 298, '128K tokens', { bold: true })
  s.text(83, 326, '128 KiB').text(232, 326, '512 MiB').text(452, 326, 'the longest chat')
  s.arrow(110, 212, 180, 196, 0, { bend: -16 }).arrow(236, 168, 316, 130, 0, { bend: -20 })
  s.text(300, 380, 'Llama 3.1 8B (sizes not drawn to scale)', { size: 19.5, c: 'q' })
})

draw('s2_heads', 530, 'Three designs for Llama 3.1 8B. MHA: every query head has its own keys and values, 32 pairs and 512 KiB per token. GQA: four query heads share a pair, 8 pairs and 128 KiB. MQA: all share one pair, 16 KiB.', (s) => {
  s.text(186, 30, 'questions', { size: 20, bold: true, c: 1 }).text(500, 30, 'notes per token', { size: 20, bold: true, c: 4 })
  ;[['MHA', 'one each', 8, '512 KiB', '32 KV heads'], ['GQA', '4 share', 2, '128 KiB', '8 KV heads'], ['MQA', 'all share', 1, '16 KiB', '1 KV head']].forEach(([n, d, kv, size, heads], i) => {
    const y = 50 + i * 154
    s.text(14, y + 46, n, { size: 23, bold: true, anchor: 'start' }).text(14, y + 74, d, { size: 19.5, anchor: 'start', c: 'q' })
    for (let k = 0; k < 8; k++) { const qx = 120 + k * 38, g = Math.floor(k / (8 / kv)), kx = 120 + ((g + 0.5) * 8 / kv - 0.5) * 38; s.line(qx, y + 30, kx, y + 82, 0).circle(qx, y + 18, 24, 1) }
    for (let g = 0; g < kv; g++) { const kx = 120 + ((g + 0.5) * 8 / kv - 0.5) * 38, w = kv === 8 ? 30 : 74; s.box(kx - w / 2, y + 84, w, 36, 4, kv === 8 ? [] : ['*KV'], { r: 6 }) }
    s.box(424, y + 14, 162, 96, 4, [`*${size}`, `~${heads}`], { size: 24, hatch: i === 1 })
    if (i < 2) s.line(14, y + 138, 586, y + 138, 0, { dash: true })
  })
  s.text(300, 516, 'Fewer pairs to keep, fewer bytes to read.', { size: 20 })
})

draw('s2_budget', 420, 'An 80 GB H100 as a car park. The weights take 16.1 GB, 10 percent is kept for working memory, and 55.9 GB is left for notes: 8 rows of 13 spaces, one for each of 104 conversations of 4,096 tokens.', (s) => {
  s.text(300, 30, 'one 80 GB GPU as a car park', { size: 23, bold: true })
  s.box(14, 52, 572, 236, 0)
  s.box(28, 66, 124, 208, 2, ['*weights', '16.1 GB', '~staff cars,', '~all day'])
  s.box(162, 66, 72, 208, 0, ['*10%', '~for', '~work'])
  // 8 rows of 13 spaces, one for each of the 104 conversations
  s.box(246, 66, 325, 136, 4, [], { r: 3 })
  for (let r = 1; r < 8; r++) s.line(246, 66 + r * 17, 571, 66 + r * 17, 4)
  for (let k = 1; k < 13; k++) s.line(246 + k * 25, 66, 246 + k * 25, 202, 4)
  s.text(408, 236, 'notes: 55.9 GB', { size: 22, bold: true, c: 4 }).text(408, 264, '8 rows of 13 spaces', { size: 19.5, c: 'q' })
  s.arrow(408, 294, 408, 322, 4, { thick: true })
  s.box(246, 328, 324, 78, 4, ['*104 conversations', 'of 4,096 tokens'], { size: 22, hatch: true })
  s.text(120, 362, 'When it is full,', { size: 20 }).text(120, 388, 'the rest wait.', { size: 20 })
})

draw('s2_read', 424, 'What one decode step reads on an H100. A short chat: the weights, 4.5 ms. One chat of almost 128K tokens: the weights, 4.5 ms, and its notes, 5.1 ms more.', (s) => {
  s.text(14, 30, 'to write one word, read all of this', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 80, 'a short chat', { size: 21, anchor: 'start' })
  s.box(14, 96, 262, 76, 2, ['*weights', '~4.5 ms'], { size: 22 })
  s.line(14, 200, 586, 200, 0, { dash: true })
  s.text(14, 242, 'one chat of almost 128K tokens', { size: 21, anchor: 'start' })
  s.box(14, 258, 262, 76, 2, ['*weights', '~4.5 ms'], { size: 22 }).box(284, 258, 280, 76, 4, ['*its notes', '~5.1 ms'], { size: 22, hatch: true })
  s.text(300, 382, 'The next word reads all of it again.', { size: 21, bold: true })
  s.text(300, 410, 'least times on an H100', { size: 19.5, c: 'q' })
})

draw('s2_slab', 440, 'The server does not know the length of an answer, so it books 2,048 slots. The prompt takes 100, the answer 43. 143 are used, 7 percent, and 1,905 stay empty.', (s) => {
  s.text(14, 34, 'the server knows', { anchor: 'start', size: 20, c: 'q' }).text(336, 34, 'nobody knows', { anchor: 'start', size: 20, c: 'q' })
  s.box(14, 50, 240, 60, 1, ['*prompt: 100 tokens'], { size: 21 }).box(336, 50, 250, 60, 0, ['*answer: ? tokens'], { size: 21, dash: true })
  s.arrow(300, 124, 300, 164, 0, { thick: true }).text(322, 152, 'so it books 2,048 slots', { anchor: 'start', size: 19.5 })
  s.box(14, 182, 572, 82, 'bad', [], { dash: true }).box(18, 186, 40, 74, 3, [], { r: 5, hatch: true })
  s.text(322, 230, '1,905 slots stay empty', { size: 23, bold: true, c: 'bad' })
  s.arrow(74, 316, 42, 270, 3).text(84, 332, 'used: 100 + 43 = 143 slots', { anchor: 'start', size: 21, bold: true, c: 3 })
  s.text(300, 400, 'only 7% of the booking', { size: 23, bold: true })
})

const row = (s, x, y, cells) => cells.forEach((c, k) => { if (c !== '.') s.box(x + k * 36, y, 31, 40, c === 'u' ? 3 : c === 'r' ? 2 : c === 'x' ? 'bad' : 0, [], { r: 5, hatch: c === 'u', dash: c !== 'u' }); if (c === 'x') s.cross(x + k * 36 + 15.5, y + 20, 7) })
draw('s2_wastes', 520, 'Three wastes. Reserved: 5 slots in use, 3 wait for later tokens. Internal: 4 slots in use, 4 never used. External: 10 free slots in gaps of 4 and 6, and a request for 7 does not fit.', (s) => {
  s.text(16, 34, '1  reserved', { size: 23, bold: true, anchor: 'start', c: 2 }).text(584, 34, 'seats saved for friends', { size: 19.5, anchor: 'end', c: 'q' })
  row(s, 16, 54, [...'uuuuurrr']); s.text(322, 70, 'empty now,', { anchor: 'start' }).text(322, 95, 'used later', { anchor: 'start', bold: true })
  s.line(16, 126, 584, 126, 0, { dash: true })
  s.text(16, 168, '2  internal', { size: 23, bold: true, anchor: 'start', c: 'bad' }).text(584, 168, 'a table for eight, four guests', { size: 19.5, anchor: 'end', c: 'q' })
  row(s, 16, 188, [...'uuuuxxxx']); s.text(322, 204, 'empty now,', { anchor: 'start' }).text(322, 229, 'never used', { anchor: 'start', bold: true })
  s.line(16, 260, 584, 260, 0, { dash: true })
  s.text(16, 302, '3  external', { size: 23, bold: true, anchor: 'start' }).text(584, 302, 'gaps between parked cars', { size: 19.5, anchor: 'end', c: 'q' })
  s.box(16, 324, 84, 40, 3, ['*A'], { r: 6, hatch: true }); row(s, 108, 324, [...'ffff']); s.box(256, 324, 84, 40, 3, ['*C'], { r: 6, hatch: true }); row(s, 348, 324, [...'ffffff'])
  s.text(180, 392, 'gap of 4', { size: 20 }).text(454, 392, 'gap of 6', { size: 20 })
  s.box(16, 424, 250, 46, 0, ['*E needs 7'], { r: 6 }).cross(296, 447, 11).text(322, 454, '10 free, no single place', { anchor: 'start', size: 20 })
  s.text(300, 504, 'Green slots hold tokens. The rest is waste.', { size: 20 })
})

fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

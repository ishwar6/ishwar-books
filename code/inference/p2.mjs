// The whiteboard sketches of Part 2 (the KV cache). Every number is on the page the sketch is in.
// Usage: node code/inference/p2.mjs   (writes results/sketches_p2.json; build.sh runs it before the assembler)
// Colours: violet = notes (keys and values), orange = weights, blue = queries, green = in use, red = wasted or slow.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s2_notes', 430, 'Without notes the model reads all 8,192 tokens again for each new word, which takes 449 ms. With notes it reads one new token and looks up the rest, which takes 11.5 ms.', (s) => {
  s.text(16, 30, 'without notes: read it all again', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  for (let k = 0; k < 10; k++) s.box(16 + k * 36, 52, 30, 60, 'bad', [], { r: 5, hatch: true })
  s.text(193, 146, 'all 8,192 tokens, every time', { size: 20 })
  s.arrow(384, 82, 424, 82, 0, { thick: true }).box(430, 46, 156, 72, 'bad', ['*449 ms', '~for one word'], { size: 23 })
  s.line(16, 186, 584, 186, 0, { dash: true })
  s.text(16, 230, 'with notes: read only the new word', { size: 22, bold: true, anchor: 'start', c: 4 })
  s.box(16, 256, 246, 84, 4, ['*notes', '~on every older token']).box(286, 268, 76, 60, 3, ['*new'], { hatch: true })
  s.arrow(384, 298, 424, 298, 0, { thick: true }).box(430, 262, 156, 72, 3, ['*11.5 ms', '~for one word'], { size: 23 })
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

draw('s2_budget', 420, 'An 80 GB H100 as a car park. The weights take 16.1 GB, 10 percent is kept for working memory, and 55.9 GB is left for notes: 104 conversations of 4,096 tokens.', (s) => {
  s.text(300, 30, 'one 80 GB GPU as a car park', { size: 23, bold: true })
  s.box(14, 52, 572, 236, 0)
  s.box(28, 66, 124, 208, 2, ['*weights', '16.1 GB', '~staff cars,', '~all day'])
  s.box(162, 66, 72, 208, 0, ['*10%', '~for', '~work'])
  for (let r = 0; r < 4; r++) for (let k = 0; k < 8; k++) s.box(246 + k * 41, 66 + r * 36, 35, 28, 4, [], { r: 6 })
  s.text(408, 238, 'notes: 55.9 GB', { size: 22, bold: true, c: 4 }).text(408, 266, 'one space, one conversation', { size: 19.5, c: 'q' })
  s.arrow(408, 294, 408, 322, 4, { thick: true })
  s.box(246, 328, 324, 78, 4, ['*104 conversations', 'of 4,096 tokens'], { size: 22, hatch: true })
  s.text(120, 362, 'When it is full,', { size: 20 }).text(120, 388, 'the rest wait.', { size: 20 })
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

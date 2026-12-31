// The hand-drawn sketches of Part 3 (vLLM). Every number is on the page the sketch is in.
// Colours: 1 blue = stored blocks, 2 orange = reading a prompt, 3 green = writing answers, 4 violet = tables and planning.
// Usage: node code/inference/p3.mjs   (writes results/sketches_p3.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s3_table', 440, 'The same drawing twice. On a laptop, a program sees pages 0, 1 and 2 in order, and a page table finds them in scattered places in memory. On a GPU, a request sees blocks 0, 1 and 2 in order, and a block table finds them in scattered places in GPU memory.', (s) => {
  ;[['on a laptop', 'a program', 'page table', 'memory chips', 14, [5, 2, 8]], ['on a GPU', 'a request', 'block table', 'GPU memory', 308, [7, 1, 3]]].forEach(([t, who, table, mem, x, at], n) => {
    const m = x + 139, cx = [m - 70, m, m + 70], cell = (i) => x + 8 + i * 29.2
    s.box(x, 44, 278, 340, 0)
    s.text(m, 28, t, { size: 23, bold: true })
    s.text(m, 74, `${who} sees`, { size: 20 })
    cx.forEach((c, i) => { s.box(c - 27, 88, 54, 48, 1, [`*${i}`], { r: 8 }); s.arrow(c, 140, c, 172, 4) })
    s.box(m - 100, 178, 200, 54, 4, [`*${table}`], { hatch: true, size: 21 })
    at.forEach((p, i) => s.arrow(cx[i], 236, cell(p) + 13, 292, 4))
    for (let i = 0; i < 9; i++) { const k = at.indexOf(i); s.box(cell(i), 298, 26, 40, k < 0 ? 0 : 1, k < 0 ? [] : [`*${k}`], { r: 5 }) }
    s.text(m, 368, mem, { size: 20 })
  })
  s.text(300, 422, 'In order above, scattered below.', { size: 21, bold: true })
})

draw('s3_prefix', 400, 'Request 1 reads the system prompt and its question: 98.3 milliseconds to the first token. Request 2 points at the stored system prompt and reads only its own question: 14.2 milliseconds.', (s) => {
  s.text(16, 32, 'request 1 reads everything', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 50, 330, 72, 2, ['*system prompt', '~2,048 tokens']).box(352, 50, 98, 72, 2, ['question'])
  s.text(522, 82, '98.3 ms', { size: 23, bold: true }).text(522, 108, 'to 1st token', { size: 19.5, c: 'q' })
  s.arrow(179, 128, 179, 160, 1).text(196, 152, 'keep its blocks', { anchor: 'start', size: 19.5, c: 1 })
  s.box(14, 166, 330, 58, 1, ['*stored blocks'], { hatch: true })
  s.arrow(179, 284, 179, 230, 1, { thick: true }).text(196, 266, 'point at them', { anchor: 'start', size: 19.5, c: 1 })
  s.box(14, 290, 330, 72, 0, ['~nothing to read'], { dash: true }).box(352, 290, 98, 72, 2, ['question'])
  s.text(522, 322, '14.2 ms', { size: 23, bold: true, c: 3 }).text(522, 348, 'to 1st token', { size: 19.5, c: 'q' })
  s.text(16, 390, 'request 2 reads only its question', { size: 22, bold: true, anchor: 'start' })
})

draw('s3_bus', 420, 'A bus with four seats. At this stop, request C gets off because its answer is done, and request E from the queue takes the seat. A, B and D stay on.', (s) => {
  s.text(300, 30, 'every step is a bus stop', { size: 23, bold: true })
  s.text(300, 62, 'each step writes one token for every seat', { size: 20 })
  s.box(24, 82, 552, 118, 3, [], { r: 24 })
  ;['A', 'B', '', 'D'].forEach((t, i) => s.box(50 + i * 128, 100, 116, 72, t ? 1 : 0, t ? [`*${t}`] : ['~free seat'], { r: 10, dash: !t, size: 24 }))
  s.circle(108, 208, 44, 0).circle(492, 208, 44, 0)
  s.line(14, 234, 586, 234, 0)
  s.arrow(340, 180, 224, 292, 3, { thick: true }).box(108, 298, 116, 62, 3, ['*C'], { r: 10, size: 24 })
  s.text(166, 390, 'answer done', { size: 20 })
  s.arrow(374, 292, 374, 180, 2, { thick: true })
  ;['E', 'F', 'G'].forEach((t, i) => s.box(334 + i * 84, 298, 76, 62, i ? 0 : 2, [`*${t}`], { r: 10, size: 24, hatch: !i }))
  s.text(456, 390, 'the queue', { size: 20 })
})

draw('s3_chunks', 400, 'Top: the whole prompt in one step, and 16 users wait 463 milliseconds. Bottom: the prompt in slices between the writing steps, and the longest pause is 40 milliseconds.', (s) => {
  s.text(16, 32, 'the whole prompt in one step', { size: 22, bold: true, anchor: 'start' })
  for (let i = 0; i < 3; i++) s.box(16 + i * 26, 50, 20, 62, 3, [], { r: 4 })
  s.box(96, 50, 440, 62, 2, ['*one long prompt'], { hatch: true, size: 22 }).box(544, 50, 20, 62, 3, [], { r: 4 }).box(570, 50, 20, 62, 3, [], { r: 4 })
  s.line(96, 128, 536, 128, 'bad', { thick: true }).line(96, 120, 96, 136, 'bad').line(536, 120, 536, 136, 'bad')
  s.text(316, 158, '16 users wait 463 ms', { size: 21, bold: true, c: 'bad' })
  s.line(16, 184, 584, 184, 0, { dash: true })
  s.text(16, 222, 'the same prompt in slices', { size: 22, bold: true, anchor: 'start' })
  for (let i = 0; i < 8; i++) s.box(16 + i * 72, 240, 20, 62, 3, [], { r: 4 }).box(40 + i * 72, 240, 42, 62, 2, [], { r: 6 })
  s.line(88, 318, 154, 318, 3, { thick: true }).line(88, 310, 88, 326, 3).line(154, 310, 154, 326, 3)
  s.text(168, 325, 'longest pause: 40 ms', { size: 21, bold: true, c: 3, anchor: 'start' })
  s.box(70, 364, 20, 24, 3, [], { r: 4 }).text(100, 383, 'users get a token', { anchor: 'start', size: 19.5 })
  s.box(320, 364, 30, 24, 2, [], { r: 4 }).text(360, 383, 'reading the prompt', { anchor: 'start', size: 19.5 })
})

draw('s3_loop', 440, 'The engine loop. Plan: every running answer first, then slices of new prompts. Run the model once. Tidy up: add the tokens and free the blocks of finished requests. Then plan again.', (s) => {
  s.text(300, 30, 'one trip around the loop is one step', { size: 22, bold: true })
  s.box(14, 66, 112, 88, 0, ['*queue', '~new ones']).arrow(130, 110, 164, 110, 0)
  s.box(170, 56, 260, 108, 4, ['*1  plan', '~running answers first,', '~then prompt slices'], { size: 22 })
  s.box(326, 250, 260, 96, 2, ['*2  run', '~the model, once'], { hatch: true, size: 22 })
  s.box(14, 250, 260, 96, 3, ['*3  tidy up', '~add tokens, free blocks'], { size: 22 })
  s.arrow(376, 170, 432, 243, 4, { thick: true }).arrow(320, 298, 281, 298, 2, { thick: true }).arrow(168, 244, 224, 171, 3, { thick: true })
  s.arrow(144, 352, 144, 392, 3).text(144, 420, 'finished answers leave', { size: 20 })
})

fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

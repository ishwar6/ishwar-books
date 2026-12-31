// The hand-drawn sketches of Part 3 (vLLM). Every number is on the page the sketch is in.
// Colours: 1 blue = stored blocks, 2 orange = reading a prompt, 3 green = writing answers, 4 violet = tables and planning.
// Usage: node code/inference/p3.mjs   (writes results/sketches_p3.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
/** The first 32 answers of the batching simulation, from the saved output of p3_paging.py (section 10). */
const ANSWERS = JSON.parse(fs.readFileSync(new URL('../writings/llm-inference/results/p3_paging_stdout.txt', import.meta.url), 'utf8').match(/first 32 answers on 8 slots: (\[.*\])/)[1])
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s3_map', 560, 'The path of the page. One: an old idea, paging. Two: blocks for the KV cache. Three: what happens to the waste. Four: the price. Five: a batch that refills. Then deeper: sharing and reuse, long prompts, full memory, and running it.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 84
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 58, 28, y + 94, 0)
    return y
  }
  let y = row(0, 'An old idea: paging', 'loose pages and a contents page')
  s.box(68, y + 14, 34, 44, 4, [], { r: 5 }); for (let k = 0; k < 3; k++) s.line(74, y + 25 + k * 11, 96, y + 25 + k * 11, 4).box(116 + k * 20, y + 14 + (k % 2) * 16, 16, 24, 1, [], { r: 4 })
  y = row(1, 'Blocks for the KV cache', '16 tokens in each block')
  for (let r = 0; r < 2; r++) for (let k = 0; k < 4; k++) s.box(68 + k * 27, y + 10 + r * 27, 22, 22, (r * 4 + k) % 3 === 1 ? 0 : 1, [], { r: 4 })
  y = row(2, 'What happens to the waste', 'from 48 requests to about 415')
  s.box(68, y + 14, 104, 16, 'bad', [], { r: 4, hatch: true }).box(68, y + 14, 18, 16, 1, [], { r: 4 }).box(68, y + 42, 104, 16, 1, [], { r: 4 })
  y = row(3, 'The price of paging', 'attention is 20 to 26% slower')
  s.box(68, y + 14, 80, 16, 0, [], { r: 4 }).box(68, y + 42, 80, 16, 1, [], { r: 4 }).box(150, y + 42, 20, 16, 2, [], { r: 4 })
  y = row(4, 'Continuous batching', 'a free seat is taken at once')
  s.box(68, y + 12, 104, 38, 3, [], { r: 9 }); for (let k = 0; k < 4; k++) s.circle(83 + k * 24, y + 31, 16, k === 2 ? 2 : 3)
  s.circle(92, y + 58, 14, 0).circle(150, y + 58, 14, 0)
  s.line(10, 442, 590, 442, 0, { dash: true })
  s.text(10, 474, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  ;[['*share', '~and reuse'], ['*long', '~prompts'], ['*memory', '~is full'], ['*run it', '~yourself']].forEach((t, i) => s.box(10 + i * 147, 486, 138, 66, 1, t))
})

draw('s3_fit', 380, 'The same memory twice. One slab for each request: 48 requests fit and 11.6 percent of the memory holds tokens. Blocks of 16 tokens: about 415 requests fit and 99.2 percent holds tokens.', (s) => {
  s.text(14, 30, 'one slab for each request', { size: 22, bold: true, anchor: 'start' })
  for (let i = 0; i < 4; i++) s.box(14 + i * 90, 48, 84, 92, 0, [], { r: 6, dash: true }).box(18 + i * 90, 52, 14, 84, 1, [], { r: 4 })
  s.text(486, 84, '48 requests', { size: 23, bold: true }).text(486, 114, '11.6% holds tokens', { size: 19.5, c: 'q' })
  s.line(14, 174, 586, 174, 0, { dash: true })
  s.text(14, 214, 'blocks of 16 tokens', { size: 22, bold: true, anchor: 'start' })
  for (let r = 0; r < 4; r++) for (let k = 0; k < 14; k++) s.box(14 + k * 25.4, 232 + r * 24, 21, 20, [1, 3, 4, 2][(k * 5 + r * 3) % 4], [], { r: 4 })
  s.text(486, 268, 'about 415 requests', { size: 21, bold: true, c: 3 }).text(486, 298, '99.2% holds tokens', { size: 19.5, c: 'q' })
  s.text(300, 364, 'the same GPU, the same model', { size: 20 })
})

draw('s3_price', 360, 'The price: in an example step, attention grows from 25 to 31.5 parts, so the step grows from 100 to 106.5 parts. The gain: memory for about 415 requests, where 48 did fit. Both are drawn to scale.', (s) => {
  const U = 2.35, other = 75 * U, att = 25 * U, more = 6.5 * U
  s.text(16, 30, 'the price: a slightly longer step', { size: 22, bold: true, c: 2, anchor: 'start' })
  ;[[48, 0, '100'], [104, more, '106.5']].forEach(([y, add, total], i) => {
    s.box(150, y, other, 42, 0, ['other work']).box(152 + other, y, att, 42, 1, [], { r: 6 })
    if (add) s.box(154 + other + att, y, add, 42, 2, [], { r: 4 })
    s.text(16, y + 28, i ? 'with blocks' : 'before', { anchor: 'start' }).text(420, y + 28, total, { size: 22, bold: true, anchor: 'start' })
  })
  s.arrow(152 + other + att / 2, 176, 152 + other + att / 2, 152, 1).text(152 + other + att / 2, 196, 'attention', { size: 19.5, c: 1 })
  s.line(14, 216, 586, 216, 0, { dash: true })
  s.text(16, 250, 'the gain: memory for more requests', { size: 22, bold: true, c: 3, anchor: 'start' })
  s.box(16, 266, 48, 34, 0, [], { r: 6 }).text(76, 290, '48', { size: 22, bold: true, anchor: 'start' })
  s.box(16, 310, 415, 34, 3, [], { r: 6 }).text(444, 334, 'about 415', { size: 22, bold: true, c: 3, anchor: 'start' })
})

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

draw('s3_prefix', 400, 'Request 1 computes keys and values for the system prompt and its question: 100.4 milliseconds to the first token. Request 2 reuses the stored ones of the system prompt and computes only its own question: 13.2 milliseconds.', (s) => {
  s.text(16, 32, 'request 1 computes everything', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 50, 330, 72, 2, ['*system prompt', '~2,048 tokens']).box(352, 50, 98, 72, 2, ['question'])
  s.text(522, 82, '100.4 ms', { size: 23, bold: true }).text(522, 108, 'to 1st token', { size: 19.5, c: 'q' })
  s.arrow(179, 128, 179, 160, 1).text(196, 152, 'keep its blocks', { anchor: 'start', size: 19.5, c: 1 })
  s.box(14, 166, 330, 58, 1, ['*stored blocks'], { hatch: true })
  s.arrow(179, 284, 179, 230, 1, { thick: true }).text(196, 266, 'point at them', { anchor: 'start', size: 19.5, c: 1 })
  s.box(14, 290, 330, 72, 0, ['~reuse them'], { dash: true }).box(352, 290, 98, 72, 2, ['question'])
  s.text(522, 322, '13.2 ms', { size: 23, bold: true, c: 3 }).text(522, 348, 'to 1st token', { size: 19.5, c: 'q' })
  s.text(16, 390, 'request 2 computes only its question', { size: 22, bold: true, anchor: 'start' })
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

draw('s3_seats', 520, 'The same 32 answers on 8 seats, twice, on the same time scale. A bar is one answer and a dashed line is an empty seat. When the batch waits for all, it takes 3,862 steps and 42 percent of the seat time is used. When seats refill at each step, it takes 2,153 steps and 75 percent is used.', (s) => {
  const X = (t) => 14 + t * (572 / 3862), ROW = 21
  const panel = (y, refill) => {
    const open = Array(8).fill(0)
    let steps = 0, from = 0
    ANSWERS.forEach((n, i) => {
      if (!refill && i % 8 === 0) from = steps
      const at = refill ? Math.min(...open) : from, seat = refill ? open.indexOf(at) : i % 8
      const x = X(at), w = Math.max(2.5, X(at + n) - x - 1)
      s.box(+x.toFixed(1), y + seat * ROW, +w.toFixed(1), 15, 1 + Math.floor(i / 8), [], { r: Math.min(3, w / 2) })
      open[seat] = at + n
      steps = Math.max(steps, at + n)
      if (!refill && i % 8 === 7) for (let k = 0; k < 8; k++) if (X(steps) - X(open[k]) > 12) s.line(X(open[k]) + 4, y + k * ROW + 8, X(steps) - 4, y + k * ROW + 8, 0, { dash: true })
    })
    if (refill) for (let k = 0; k < 8; k++) if (X(steps) - X(open[k]) > 12) s.line(X(open[k]) + 4, y + k * ROW + 8, X(steps) - 4, y + k * ROW + 8, 0, { dash: true })
    return steps
  }
  s.text(14, 28, 'wait for all', { size: 22, bold: true, anchor: 'start' }).text(586, 28, '3,862 steps, 42% used', { size: 21, bold: true, anchor: 'end' })
  s.text(14, 276, 'refill each step', { size: 22, bold: true, c: 3, anchor: 'start' })
  const a = panel(44, false), b = panel(292, true)
  if (a !== 3862 || b !== 2153) throw new Error(`steps ${a} ${b}`)
  s.line(14, 238, 586, 238, 0, { dash: true })
  s.text(460, 370, '2,153 steps', { size: 23, bold: true, c: 3 }).text(460, 400, '75% used', { size: 21, bold: true, c: 3 })
  s.text(300, 498, '8 seats, 32 answers, one bar for each answer', { size: 19.5, c: 'q' })
})

draw('s3_chunks', 420, 'Two timelines on the same scale. Top: the whole prompt in one step, 16 users wait 463 milliseconds. Bottom: 16 slices, each with one writing step, so the longest pause is 40 milliseconds, but the first token of the long prompt comes only after 643 milliseconds.', (s) => {
  const X = (ms) => 16 + ms * 0.8, w = 12.8 * 0.8, end = 700
  const writes = (from, y) => { for (let t = from; t + 12.8 <= end; t += 12.8) s.box(X(t) + 1, y, w - 2, 58, 3, [], { r: 2 }) }
  s.text(16, 32, 'the whole prompt in one step', { size: 22, bold: true, anchor: 'start' })
  s.box(16, 48, X(463.3) - 17, 58, 2, ['*one long prompt'], { hatch: true, size: 22 })
  writes(463.3, 48)
  s.line(16, 122, X(463.3), 122, 'bad', { thick: true }).line(16, 114, 16, 130, 'bad').line(X(463.3), 114, X(463.3), 130, 'bad')
  s.text(200, 152, '16 users wait 463 ms', { size: 21, bold: true, c: 'bad' })
  s.line(16, 178, 584, 178, 0, { dash: true })
  s.text(16, 214, 'the same prompt in 16 slices', { size: 22, bold: true, anchor: 'start' })
  for (let i = 0; i < 16; i++) s.box(X(i * 40.2) + 1, 230, w - 2, 58, 3, [], { r: 2 }).box(X(i * 40.2 + 12.8) + 1, 230, 27.4 * 0.8 - 2, 58, 2, [], { r: 4 })
  writes(643.2, 230)
  s.line(16, 304, X(40.2), 304, 3, { thick: true }).line(16, 296, 16, 312, 3).line(X(40.2), 296, X(40.2), 312, 3)
  s.text(16, 338, 'longest pause: 40 ms', { size: 20, bold: true, c: 3, anchor: 'start' })
  s.arrow(X(643.2), 322, X(643.2), 294, 2).text(584, 344, '1st token of the prompt: 643 ms', { size: 19.5, c: 2, anchor: 'end' })
  s.box(30, 384, 20, 24, 3, [], { r: 4 }).text(60, 403, 'users get a token', { anchor: 'start', size: 19.5 })
  s.box(300, 384, 30, 24, 2, [], { r: 4 }).text(340, 403, 'reading the prompt', { anchor: 'start', size: 19.5 })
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

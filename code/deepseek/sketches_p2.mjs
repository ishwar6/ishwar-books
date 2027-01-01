// The whiteboard sketches of DeepSeek Part 2 (the V3 architecture). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p2.mjs   (writes results/sketches_p2.json; build.sh runs it before the assembler)
// Colours: orange = the experts a token uses, blue = experts that wait, green = the answer or the small note, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a path: the stops of the page, and the three pages that follow
draw('d2_map', 470, 'The path of the page. One: a map of the model, 61 layers. Two: why experts, use 9 and store 257. Three: small experts and one shared expert. Four: the gate, 8 of 256. The pages that follow: a bias keeps the experts busy, on at most 4 machines. Then MLA with its note of 576 numbers. Last, a layer that looks two tokens ahead, and the count of 671 billion parameters.', (s) => {
  const stops = [['A map of the model', '61 layers, two new parts'], ['Why experts', 'use 9, store 257'], ['Small experts, one shared', 'many more possible teams'], ['The gate', 'a token picks 8 of 256']]
  stops.forEach(([a, b], i) => {
    const y = 34 + i * 62
    s.circle(30, y, 38, i === 3 ? 3 : 0, String(i + 1)).text(64, y - 5, a, { size: 21, bold: true, anchor: 'start' }).text(64, y + 20, b, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(30, y + 21, 30, y + 41, 0)
  })
  s.line(10, 274, 590, 274, 0, { dash: true })
  s.text(10, 306, 'the pages that follow', { size: 21, bold: true, anchor: 'start' })
  ;[['a bias keeps the experts busy', 1], ['at most 4 machines for a token', 1], ['MLA: a note of 576 numbers', 4], ['two tokens ahead, and the 671B count', 3]].forEach(([t, c], k) => s.box(10, 320 + k * 38, 420, 32, c, [t], { size: 19.5 }))
})

// 2. before and after: a few big experts, many small ones
draw('d2_split', 430, 'Before: 16 big experts, and a token uses 2 of them, which gives 120 possible teams. After: each expert is cut into 4, so there are 64 small experts and a token uses 8, which gives 4,426,165,368 possible teams. The total size and the work for one token are the same.', (s) => {
  s.text(150, 30, 'before', { size: 22, bold: true }).text(450, 30, 'after', { size: 22, bold: true, c: 3 })
  const on1 = new Set([5, 10])
  for (let k = 0; k < 16; k++) s.box(62 + (k % 4) * 46, 48 + Math.floor(k / 4) * 46, 38, 38, on1.has(k) ? 2 : 1, [], { r: 6 })
  const on2 = new Set([3, 9, 20, 26, 37, 43, 54, 60])
  for (let k = 0; k < 64; k++) s.box(360 + (k % 8) * 23, 48 + Math.floor(k / 8) * 23, 18, 18, on2.has(k) ? 2 : 1, [], { r: 3 })
  s.arrow(262, 138, 338, 138, 0, { thick: true }).text(300, 122, 'cut in 4', { size: 19.5 })
  s.text(150, 262, '16 big experts', { size: 20 }).text(150, 288, 'a token uses 2', { size: 20, c: 2, bold: true })
  s.text(450, 262, '64 small experts', { size: 20 }).text(450, 288, 'a token uses 8', { size: 20, c: 2, bold: true })
  s.box(40, 306, 220, 52, 0, ['*120 teams']).box(310, 306, 280, 52, 3, ['*4,426,165,368 teams'], { hatch: true })
  s.text(300, 398, 'same size in total, same work for one token', { size: 20, bold: true })
})

// 3. a funnel: from 256 scores to 8 gates
draw('d2_gate', 470, 'A funnel. At the top, the router gives 256 scores, one for each expert. Only the best 8 pass. They are rescaled so that they add up to 1, and then multiplied by 2.5. The result is the 8 gates of one token.', (s) => {
  const tier = (y, wTop, wBot, c, a, b) => {
    s.shape([[300 - wTop / 2, y], [300 + wTop / 2, y], [300 + wBot / 2, y + 82], [300 - wBot / 2, y + 82]], c)
    s.text(300, y + 36, a, { size: 21, bold: true }).text(300, y + 62, b, { size: 19.5, c: 'q' })
  }
  tier(14, 572, 470, 1, '256 scores', 'one for each expert, each between 0 and 1')
  tier(112, 470, 380, 2, 'keep the best 8', 'the other 248 get a gate of 0')
  tier(210, 380, 300, 0, 'rescale', 'the 8 add up to 1')
  s.arrow(300, 296, 300, 330, 0, { thick: true }).text(360, 320, 'times 2.5', { size: 20, anchor: 'start' })
  s.box(150, 336, 300, 62, 3, ['*8 gates', '~they add up to 2.5'], { hatch: true })
  s.text(300, 440, 'a gate is the weight of one expert in the sum', { size: 20 })
})

// 4. a loop: the bias rule, step after step
draw('d2_loop', 420, 'A loop with three stops. Route a batch: every token takes the top 8 of score plus bias. Count the tokens of each expert. Move each bias by 0.001: down if the expert got more than the average, up if it got fewer. Then the next batch arrives.', (s) => {
  s.box(170, 12, 260, 70, 1, ['*route a batch', '~top 8 of score + bias'])
  s.box(346, 170, 244, 70, 0, ['*count the tokens', '~of each expert'])
  s.box(10, 170, 258, 96, 2, ['*move each bias', '~too many: down 0.001', '~too few: up 0.001'])
  s.arrow(434, 62, 500, 164, 0, { bend: -22, thick: true })
  s.arrow(342, 214, 274, 214, 0, { thick: true })
  s.arrow(96, 164, 164, 60, 0, { bend: -22, thick: true })
  s.text(300, 132, 'after', { size: 20 }).text(300, 158, 'every step', { size: 20 })
  s.box(110, 300, 380, 56, 3, ['*the loads come out even'], { hatch: true })
  s.text(300, 394, 'no gradient goes into the model', { size: 20, bold: true })
})

// 5. a balance: the bias tips a close call
draw('d2_tip', 440, 'A balance with two pans. Expert A has a score of 0.604 and a bias of minus 0.003, which gives 0.601. Expert B has a score of 0.600 and a bias of plus 0.003, which gives 0.603. B is now heavier and gets the token. A clear call, 0.62 against 0.60, does not flip.', (s) => {
  s.text(300, 30, 'a close call: the bias decides', { size: 22, bold: true })
  s.shape([[300, 108], [274, 262], [326, 262]], 0)
  s.line(92, 86, 508, 130, 0, { thick: true })
  s.line(92, 86, 62, 150, 0).line(92, 86, 122, 150, 0).line(508, 130, 478, 204, 0).line(508, 130, 538, 204, 0)
  s.box(14, 150, 200, 86, 1, ['*expert A', '~0.604 - 0.003', '*0.601'], { size: 20 })
  s.box(386, 204, 200, 86, 2, ['*expert B', '~0.600 + 0.003', '*0.603'], { size: 20 })
  s.text(486, 320, 'B gets the token', { size: 20, bold: true, c: 3 })
  s.line(14, 344, 586, 344, 0, { dash: true })
  s.text(300, 378, 'a clear call does not flip:', { size: 20 }).text(300, 408, '0.617 for A against 0.603 for B', { size: 20, bold: true })
})

// 6. bars drawn to scale: what one token leaves in memory
draw('d2_note', 400, 'Three bars drawn to scale: the memory that one token leaves in the 61 layers. Plain multi-head attention with the head sizes of V3: 4,880 KiB. Grouped-query attention with 8 groups: 244 KiB. MLA: 68.6 KiB, which is 71 times less than the first bar.', (s) => {
  s.text(14, 30, 'what one token leaves in memory', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 72, 'plain attention (MHA)', { size: 20, anchor: 'start' }).text(586, 72, '4,880 KiB', { size: 20, anchor: 'end', bold: true, c: 'bad' })
  s.box(14, 84, 572, 40, 'bad', [], { r: 6 })
  s.text(14, 172, 'GQA, 8 groups', { size: 20, anchor: 'start' }).text(586, 172, '244 KiB', { size: 20, anchor: 'end', bold: true })
  s.box(14, 184, 28.6, 40, 1, [], { r: 4 })
  s.text(14, 272, 'MLA', { size: 20, anchor: 'start', bold: true, c: 3 }).text(586, 272, '68.6 KiB', { size: 20, anchor: 'end', bold: true, c: 3 })
  s.box(14, 284, 8, 40, 3, [], { r: 2 })
  s.arrow(120, 304, 32, 304, 3).text(130, 311, '71 times less than the first bar', { size: 20, anchor: 'start' })
  s.text(300, 372, 'the bars are drawn to scale', { size: 19.5, c: 'q' })
})

// 7. a fan-out: one note, read by every head
draw('d2_fan', 400, 'A fan-out. One token leaves one note of 512 numbers and a position key of 64 numbers. All 128 heads read the same note, each through its own matrix. Nothing else is stored for the token in this layer.', (s) => {
  s.text(120, 30, 'stored once', { size: 22, bold: true, c: 3 })
  s.box(20, 110, 200, 84, 3, ['*the note', '~512 numbers'], { hatch: true })
  s.box(20, 206, 200, 66, 2, ['*position key', '~64 numbers'])
  s.text(470, 30, 'read by 128 heads', { size: 22, bold: true })
  ;['head 1', 'head 2', 'head 3', '\u2026', 'head 128'].forEach((t, k) => { const y = 48 + k * 62; s.arrow(224, 152, 372, y + 24, 0).box(378, y, 190, 48, 1, [t]) })
  s.text(300, 376, 'each head reads it through its own matrix', { size: 20, bold: true })
})

// 8. a cartoon of the running sentence: one step ahead, two steps ahead
draw('d2_ahead', 380, 'The sentence: The cat sat on. At the word cat, the main model predicts the next word, sat. The extra layer is given the word sat and predicts the word after it, on.', (s) => {
  ;['The', 'cat', 'sat', 'on'].forEach((t, k) => s.box(20 + k * 146, 150, 122, 56, k === 1 ? 2 : 0, [k === 1 ? '*' + t : t]))
  s.arrow(227, 144, 373, 144, 1, { bend: -44, thick: true }).text(300, 50, 'main model: the next word', { size: 20, c: 1, bold: true })
  s.arrow(227, 212, 510, 216, 3, { bend: 62, thick: true }).text(300, 296, 'extra layer: the word after it', { size: 20, bold: true, c: 3 }).text(300, 324, 'it is told that the next word is sat', { size: 19.5, c: 'q' })
  s.text(300, 362, 'two targets from every position', { size: 20 })
})

// 9. a number line: how much of the model one token uses
draw('d2_count', 300, 'A number line from 0 to 671 billion parameters, the whole main model. A short piece at the start, 37.55 billion, is what one token uses. That is 5.6 percent.', (s) => {
  s.text(14, 30, 'all 671B parameters, as one line', { size: 22, bold: true, anchor: 'start' })
  s.line(14, 110, 586, 110, 0, { thick: true }).line(14, 96, 14, 124, 0).line(586, 96, 586, 124, 0)
  s.text(14, 152, '0', { size: 20, anchor: 'start' }).text(586, 152, '671B', { size: 20, anchor: 'end' })
  s.box(14, 96, 32, 28, 3, [], { r: 3, hatch: true })
  s.arrow(110, 196, 34, 132, 3).text(120, 204, 'one token uses 37.55B', { size: 21, bold: true, anchor: 'start', c: 3 }).text(120, 232, '5.6% of the line', { size: 20, anchor: 'start' })
  s.text(300, 280, 'the rest waits for other tokens', { size: 20 })
})

fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

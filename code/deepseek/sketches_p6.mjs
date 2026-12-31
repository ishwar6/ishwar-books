// The whiteboard sketches of DeepSeek Part 6 (V4 and V4.1). Every number is in the text of the page.
// Usage: node code/deepseek/sketches_p6.mjs   (writes results/sketches_p6.json; build.sh runs it before the assembler)
// Colours: blue = what is stored, orange = the cost, green = the answer, violet = position, red = too much.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. the path of the page
draw('d6_map', 452, 'The path of the page. One: what one token of context costs in memory. Two: V4 stores one entry for many tokens. Three: count the bytes of V4. Four: V4.1 stores in only four layers. Then, deeper: mHC, FP4 weights, DSpark and Engram.', (s) => {
  const row = (i, title, sub, c) => {
    const y = 10 + i * 82
    s.circle(30, y + 30, 40, c, String(i + 1)).text(66, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(66, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(30, y + 54, 30, y + 88, 0)
  }
  row(0, 'One token costs memory', '389,120 bytes in 2023', 0)
  row(1, 'V4: one entry for many tokens', 'CSA: 4 tokens, HCA: 128 tokens', 1)
  row(2, 'Count the bytes of V4', '3,514 bytes in V4-Flash', 2)
  row(3, 'V4.1: only 4 layers store', '890 bytes', 3)
  s.line(10, 338, 590, 338, 0, { dash: true })
  s.text(10, 370, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  ;['*mHC', '*FP4', '*DSpark', '*Engram'].forEach((t, k) => s.box(10 + k * 147, 386, 137, 52, 4, [t]))
})

// 2. before and after: one conversation on one GPU
draw('d6_gpu', 400, 'Before and after. One conversation of one million tokens. With DeepSeek-V3 its cache takes 73.7 GB of a GPU of 80 GB. With DeepSeek-V4.1-Flash it takes 0.93 GB.', (s) => {
  s.text(300, 30, 'the cache of one million tokens, on one GPU of 80 GB', { size: 20, bold: true })
  const gpu = (x, name, c) => { s.text(x + 125, 74, name, { size: 22, bold: true, c }); s.box(x, 92, 250, 216, 0, [], { r: 10 }) }
  gpu(22, 'DeepSeek-V3', 'bad')
  s.box(30, 116, 234, 184, 'bad', ['*73.7 GB', '~one conversation'], { r: 8, size: 26 })
  s.text(147, 340, 'almost no room is left', { size: 20, c: 'bad' })
  s.arrow(280, 200, 318, 200, 0, { thick: true })
  gpu(328, 'DeepSeek-V4.1-Flash', 3)
  s.box(336, 286, 234, 14, 3, [], { r: 4, hatch: true })
  s.text(453, 190, 'free', { size: 24, c: 'q' })
  s.arrow(453, 250, 453, 280, 3)
  s.text(453, 240, '0.93 GB', { size: 26, bold: true, c: 3 })
  s.text(453, 340, 'room for many conversations', { size: 20, c: 3 })
  s.text(300, 384, 'the weights of the model need more memory, in both cases', { size: 19.5, c: 'q' })
})

// 3. zoom-in: what is inside one stored entry of V4
draw('d6_entry', 400, 'Zoom-in. One stored entry of V4 stands for 4 tokens in a CSA layer. It has 584 bytes: 448 bytes of content in FP8, 128 bytes of position in BF16 and 8 bytes of scales.', (s) => {
  s.text(14, 30, 'the stored entries of one CSA layer', { size: 21, bold: true, anchor: 'start' })
  for (let k = 0; k < 9; k++) s.box(14 + k * 64, 46, 54, 40, k === 5 ? 2 : 1, [], { r: 6 })
  s.text(14, 116, 'one entry for 4 tokens', { size: 19.5, c: 'q', anchor: 'start' })
  s.line(334, 88, 14, 176, 2, { dash: true }).line(388, 88, 586, 176, 2, { dash: true })
  s.box(14, 180, 572, 132, 0, [], { r: 10 })
  s.box(24, 190, 368, 112, 1, ['*448 bytes', 'content', '~FP8: 1 byte for a number'])
  s.box(400, 190, 132, 112, 4, ['*128 bytes', 'position', '~BF16'])
  s.box(540, 190, 36, 112, 2, ['*8'])
  s.text(558, 334, 'scales', { size: 19.5, c: 'q' })
  s.text(300, 372, '448 + 128 + 8 = 584 bytes', { size: 23, bold: true, c: 3 })
})

// 4. a grid of the 40 layers of V4.1-Flash, with the 4 that store
draw('d6_layers', 400, 'The 40 layers of DeepSeek-V4.1-Flash as a grid: 20 encoder layers and 20 decoder layers. Only layers 2, 8, 14 and 20 store entries. They add 178, 178, 178 and 356 bytes, 890 bytes in total.', (s) => {
  s.text(300, 30, 'the 40 layers of V4.1-Flash', { size: 22, bold: true })
  const cell = (l) => { const r = l < 20 ? 1 : 0, k = l % 20; return [16 + k * 28.6, 72 + r * 124] }
  for (let l = 0; l < 40; l++) { const [x, y] = cell(l), on = [2, 8, 14, 20].includes(l); s.box(x, y, 24, 52, on ? 3 : 0, [], { r: 5 }); if (on) s.box(x + 3, y + 3, 18, 46, 3, [], { r: 3 }) }
  s.text(16, 62, 'decoder, layers 20 to 39', { size: 19.5, c: 'q', anchor: 'start' })
  s.text(16, 186, 'encoder, layers 0 to 19', { size: 19.5, c: 'q', anchor: 'start' })
  s.text(28, 148, '356', { size: 21, bold: true, c: 3 })
  ;[2, 8, 14].forEach((l) => s.text(cell(l)[0] + 12, 272, '178', { size: 21, bold: true, c: 3 }))
  s.text(300, 316, 'green: the 4 layers that store', { size: 20, c: 3 })
  s.text(300, 344, 'the other layers read these entries', { size: 20 })
  s.text(300, 382, '178 + 178 + 178 + 356 = 890 bytes', { size: 23, bold: true, c: 3 })
})

// 5. a loop: Sinkhorn-Knopp
draw('d6_loop', 420, 'A loop. Sinkhorn-Knopp divides each column by its sum, then each row by its sum, and repeats. On the small example the row sums are 1.25 and 0.75 after one round, and 1.001 and 0.999 after three. V4 runs 20 rounds.', (s) => {
  s.text(300, 30, 'make every row and every column sum to 1', { size: 21, bold: true })
  s.box(24, 80, 232, 84, 1, ['*columns', 'divide each by its sum'])
  s.box(344, 80, 232, 84, 2, ['*rows', 'divide each by its sum'])
  s.arrow(262, 100, 338, 100, 0, { bend: -22, thick: true }).arrow(338, 146, 262, 146, 0, { bend: -22, thick: true })
  s.text(300, 208, '20 rounds in V4', { size: 21, bold: true })
  s.line(14, 232, 586, 232, 0, { dash: true })
  s.text(14, 268, 'row sums of the small example', { size: 20, bold: true, anchor: 'start' })
  ;[['round 1', '1.25, 0.75', 'bad'], ['round 2', '1.018, 0.982', 2], ['round 3', '1.001, 0.999', 3]].forEach(([a, b, c], k) => {
    s.box(14 + k * 194, 286, 184, 84, c, [`*${b}`, `~${a}`], { hatch: k === 2 })
    if (k < 2) s.arrow(200 + k * 194, 328, 206 + k * 194, 328, 0)
  })
  s.text(300, 404, 'the error falls about 14 times in each round', { size: 20 })
})

// 6. a funnel: Engram
draw('d6_funnel', 430, 'A funnel. Engram takes every possible short phrase, hashes it into tables with 768 million rows in total, and reads only 48 rows for one token.', (s) => {
  s.text(300, 30, 'Engram: a very large table, a very small read', { size: 21, bold: true })
  s.shape([[30, 52], [570, 52], [470, 124], [130, 124]], 1)
  s.text(300, 82, 'every possible phrase of 2, 3 or 4 tokens', { size: 20 }).text(300, 108, 'far too many to store one by one', { size: 19.5, c: 'q' })
  s.shape([[130, 136], [470, 136], [410, 208], [190, 208]], 2)
  s.text(300, 168, 'hash: phrase to row number', { size: 20 }).text(300, 194, '8 hashes', { size: 19.5, c: 'q' })
  s.shape([[190, 220], [410, 220], [370, 292], [230, 292]], 4)
  s.text(300, 252, '768 million', { size: 20, bold: true }).text(300, 278, 'rows', { size: 19.5, c: 'q' })
  s.arrow(300, 296, 300, 326, 3, { thick: true })
  s.box(190, 330, 220, 56, 3, ['*48 rows read'], { hatch: true })
  s.text(300, 416, 'for one token: about 12 KB out of 196.6B numbers', { size: 20 })
})

// 7. bars drawn to scale: the files of V4-Flash in BF16 and with FP4 experts
draw('d6_bars', 330, 'Two bars drawn to scale. The 284B parameters of V4-Flash in BF16 would need 568 GB. The published files, with the experts in FP4, are 159.6 GB.', (s) => {
  s.text(14, 30, 'the files of V4-Flash, drawn to scale', { size: 21, bold: true, anchor: 'start' })
  s.text(14, 76, '284B parameters in BF16', { size: 20, anchor: 'start' })
  s.box(14, 88, 568, 56, 'bad', ['*568 GB'], { r: 8, size: 23 })
  s.text(14, 190, 'experts in FP4, the rest in FP8', { size: 20, anchor: 'start' })
  s.box(14, 202, 160, 56, 3, [], { r: 8, hatch: true })
  s.text(190, 238, '159.6 GB', { size: 23, bold: true, c: 3, anchor: 'start' })
  s.text(14, 304, 'the files also hold the MTP block', { size: 20, c: 'q', anchor: 'start' })
})

fs.writeFileSync(new URL('./results/sketches_p6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

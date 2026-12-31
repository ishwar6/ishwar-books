// The whiteboard sketches of DeepSeek Part 7 (running DeepSeek, and serving it). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p7.mjs   (writes results/sketches_p7.json; build.sh runs it before the assembler)
// Colours: blue = weights, orange = the KV cache, green = the answer or what is saved, red = what does not fit.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// a path
draw('d7_map', 440, 'The path of the page. One: does it fit, in one table. Two: the weights. Three: the KV cache. Four: room to work, and the whole bill. The next pages: the speed and the home tools, then serving.', (s) => {
  const rows = [['Does it fit?', 'one table: model, file, memory'], ['The weights', 'parameters x bits / 8'], ['The KV cache', 'bytes per token x tokens'], ['Room to work', 'keep 10% free, then add it all up']]
  rows.forEach(([a, b], i) => {
    const y = 12 + i * 80
    s.circle(30, y + 30, 38, i === 0 ? 3 : 0, String(i + 1)).text(70, y + 25, a, { size: 22, bold: true, anchor: 'start' }).text(70, y + 52, b, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(30, y + 53, 30, y + 88, 0)
  })
  s.line(10, 336, 590, 336, 0, { dash: true })
  s.text(10, 368, 'the next pages', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 382, 284, 48, 1, ['*speed and tools']).box(306, 382, 284, 48, 1, ['*serving'])
})

// a number line: two rulers under one file
draw('d7_ruler', 330, 'One file measured on two rulers. On the GB ruler it ends at 140.2. On the GiB ruler, whose steps are 7.4% longer, it ends at 130.6.', (s) => {
  const x0 = 30, end = 520
  s.text(x0, 30, 'one file, two rulers', { size: 22, bold: true, anchor: 'start' })
  s.box(x0, 48, end - x0, 44, 1, ['*the 1.58-bit R1 file'])
  s.line(end, 40, end, 286, 3, { dash: true })
  const ruler = (y, n, name, c) => {
    s.line(x0, y, 580, y, 0, { thick: true })
    const step = (end - x0) / n
    for (let k = 0; x0 + k * step <= 580; k++) s.line(x0 + k * step, y, x0 + k * step, y + (k % 5 === 0 ? 16 : 9), 0)
    s.text(x0, y - 12, name, { size: 20, anchor: 'start', c })
  }
  ruler(150, 14.02, 'GB ruler', 1)
  s.text(end - 8, 138, '140.2', { size: 22, bold: true, anchor: 'end', c: 1 })
  ruler(236, 13.06, 'GiB ruler', 2)
  s.text(end - 8, 224, '130.6', { size: 22, bold: true, anchor: 'end', c: 2 })
  s.text(300, 312, 'one GiB step is 7.4% longer', { size: 20, bold: true })
})

// a stack drawn to scale
draw('d7_stack', 350, 'A bar for a 512 GB Mac, to scale. The weights of the 4-bit V3 fill 404.9 GB and the cache adds 2.3 GB. The need of 407.2 GB stays below the limit of 460.8 GB.', (s) => {
  const x0 = 20, k = 560 / 512, X = (gb) => x0 + gb * k
  s.text(x0, 30, 'a 512 GB Mac, to scale', { size: 22, bold: true, anchor: 'start' })
  s.box(x0, 104, 560, 84, 0, [], { r: 6 })
  s.box(x0, 104, 404.9 * k, 84, 1, ['*weights', '404.9 GB'], { r: 6 })
  s.box(X(404.9), 104, 5, 84, 2, [], { r: 1 })
  s.text(X(404.9) - 20, 62, 'cache 2.3 GB', { size: 20, bold: true, c: 2, anchor: 'end' }).arrow(X(404.9) - 60, 70, X(404.9) + 2, 100, 2)
  s.line(X(460.8), 84, X(460.8), 214, 'bad', { dash: true, thick: true })
  s.text(X(460.8) + 8, 240, 'limit 460.8 GB', { size: 20, bold: true, c: 'bad', anchor: 'end' })
  s.text(X(486), 152, 'free', { size: 19.5, c: 'q' })
  s.text(X(460.8) + 8, 264, '90% of the machine', { size: 19.5, c: 'q', anchor: 'end' })
  s.box(20, 276, 340, 56, 3, ['*need 407.2 GB: it fits'], { hatch: true })
})

// a zoom-in: the whole and one piece enlarged
draw('d7_zoom', 400, 'On the left, the whole model: 671B weights that must be stored. One small piece is enlarged on the right: the 37B that one token reads, made of 20.4B in its chosen experts and 16.2B that every token uses.', (s) => {
  s.text(120, 30, 'stored', { size: 22, bold: true }).text(440, 30, 'read by one token', { size: 22, bold: true, c: 3 })
  s.box(20, 48, 200, 290, 1, [], { r: 8 })
  for (let i = 1; i < 6; i++) s.line(20, 48 + i * 48.3, 220, 48 + i * 48.3, 1)
  for (let j = 1; j < 4; j++) s.line(20 + j * 50, 48, 20 + j * 50, 338, 1)
  s.box(170, 290, 50, 48, 3, [], { r: 4, hatch: true })
  s.text(120, 372, '671B weights', { size: 21, bold: true, c: 1 })
  s.line(220, 290, 310, 60, 3, { dash: true }).line(220, 338, 310, 300, 3, { dash: true })
  s.box(310, 60, 270, 110, 3, ['*20.4B', '8 experts in each layer'])
  s.box(310, 190, 270, 110, 2, ['*16.2B', 'used by every token'])
  s.text(445, 340, '37B in all', { size: 22, bold: true, c: 3 })
  s.text(445, 372, 'this sets the speed', { size: 19.5, c: 'q' })
})

// a balance
draw('d7_balance', 400, 'A balance. On the left pan, the 671B V3 reads 22.7 GB for one token. On the right pan, the dense 70B distill reads 41.9 GB. The right side is heavier. The lighter side writes faster: at most 36.0 against 19.5 tokens per second.', (s) => {
  s.text(300, 28, 'bytes read for one token', { size: 22, bold: true })
  s.shape([[300, 150], [276, 250], [324, 250]], 0)
  s.line(90, 112, 510, 188, 0, { thick: true })
  s.line(90, 112, 90, 132, 0).line(510, 188, 510, 208, 0)
  s.box(20, 50, 140, 60, 3, ['*22.7 GB'], { hatch: true })
  s.box(420, 100, 170, 86, 'bad', ['*41.9 GB'])
  s.text(90, 168, 'V3, 671B', { size: 20, bold: true, c: 3 }).text(90, 194, '37B active', { size: 19.5, c: 'q' })
  s.text(505, 244, '70B, dense', { size: 20, bold: true, c: 'bad' }).text(505, 270, 'all active', { size: 19.5, c: 'q' })
  s.line(20, 300, 580, 300, 0, { dash: true })
  s.text(20, 334, 'ceiling at 819 GB/s', { size: 20, bold: true, anchor: 'start' })
  s.box(20, 346, 270, 46, 3, ['*36.0 tokens/s']).box(310, 346, 270, 46, 'bad', ['*19.5 tokens/s'])
})

// a tree
draw('d7_tree', 420, 'A tree. One model splits into two branches. The attention part is small, so a copy goes on every GPU. The experts are 97% of the weights, so each GPU gets different ones.', (s) => {
  s.box(200, 12, 200, 52, 0, ['*one model'])
  s.arrow(260, 68, 150, 116, 0).arrow(340, 68, 450, 116, 0)
  s.box(20, 120, 260, 72, 2, ['*attention', 'small'])
  s.box(320, 120, 260, 72, 1, ['*experts', '97% of the weights'])
  for (let g = 0; g < 4; g++) {
    s.arrow(150, 196, 50 + g * 66, 252, 2)
    s.box(22 + g * 66, 256, 56, 56, 0, [], { r: 6 }).box(28 + g * 66, 262, 44, 20, 2, [], { r: 4 })
    s.arrow(450, 196, 350 + g * 66, 252, 1)
    s.box(322 + g * 66, 256, 56, 56, 0, [], { r: 6 }).box(328 + g * 66, 286, 44, 20, g === 0 ? 1 : g === 1 ? 3 : g === 2 ? 4 : 'bad', [], { r: 4 })
  }
  s.text(150, 344, 'the same copy', { size: 20, bold: true, c: 2 }).text(150, 370, 'on every GPU (DP)', { size: 20 })
  s.text(450, 344, 'different experts', { size: 20, bold: true, c: 1 }).text(450, 370, 'on each GPU (EP)', { size: 20 })
  s.text(300, 406, 'four GPUs shown', { size: 19.5, c: 'q' })
})

// a funnel
draw('d7_funnel', 400, 'A funnel. 608 billion input tokens enter in one day. 342 billion, 56.3%, are already in the cache on disk and leave to the side. 266 billion go on to be read by a GPU.', (s) => {
  s.box(40, 14, 520, 60, 1, ['*608 billion input tokens'])
  s.shape([[60, 92], [540, 92], [400, 250], [200, 250]], 0)
  s.text(300, 140, 'is it in the cache', { size: 20 }).text(300, 168, 'on disk?', { size: 20 })
  s.arrow(470, 176, 520, 262, 3, { bend: -18 })
  s.text(590, 292, '342 billion: yes', { size: 20, bold: true, c: 3, anchor: 'end' }).text(590, 320, '56.3%, no prefill', { size: 19.5, c: 'q', anchor: 'end' })
  s.arrow(300, 254, 300, 318, 0, { thick: true })
  s.box(150, 324, 300, 60, 2, ['*266 billion: read'], { hatch: true })
})

// a loop
draw('d7_loop', 440, 'A loop of four steps for one turn of a chat: load the stored notes from disk, read only the new message, write the answer, store the longer notes on disk. Then the next turn starts.', (s) => {
  s.box(170, 14, 260, 64, 3, ['*load the notes', 'from disk'], { hatch: true })
  s.box(392, 170, 204, 64, 1, ['*read only the', 'new message'])
  s.box(170, 330, 260, 64, 2, ['*write the answer'])
  s.box(4, 170, 204, 64, 3, ['*store the notes', 'on disk'])
  s.arrow(434, 60, 500, 164, 0, { bend: -22, thick: true })
  s.arrow(500, 240, 434, 350, 0, { bend: -22, thick: true })
  s.arrow(166, 350, 100, 240, 0, { bend: -22, thick: true })
  s.arrow(100, 164, 166, 60, 0, { bend: -22, thick: true })
  s.text(300, 196, 'one turn', { size: 21, bold: true }).text(300, 222, 'of a chat', { size: 21, bold: true })
  s.text(300, 426, 'on a cache hit, old messages are not read again', { size: 20, bold: true, c: 3 })
})

// a timeline
draw('d7_time', 420, 'A timeline of five dated steps. December 2024: Ascend is listed for V3. August 2025: UE8M0 scales in V3.1. September 2025: kernels in TileLang. April 2026: a V4 kernel checked on Ascend. October 2026: DeepInfer runs on Ascend 950.', (s) => {
  const rows = [['Dec 2024', 'Ascend listed for V3'], ['Aug 2025', 'UE8M0 scales in V3.1'], ['Sep 2025', 'kernels in TileLang'], ['Apr 2026', 'V4 kernel checked on Ascend'], ['Oct 2026', 'DeepInfer on Ascend 950']]
  s.line(150, 24, 150, 396, 0, { thick: true })
  rows.forEach(([d, t], i) => {
    const y = 44 + i * 82, last = i === 4
    s.circle(150, y, 18, last ? 3 : 0)
    s.text(134, y + 7, d, { size: 20, bold: true, anchor: 'end' })
    if (last) s.box(172, y - 26, 300, 52, 3, ['*' + t], { hatch: true })
    else s.text(176, y + 7, t, { size: 20, anchor: 'start' })
  })
})

fs.writeFileSync(new URL('./results/sketches_p7.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// The sketches of Part 7, beyond one GPU. Every number is on the page. Writes results/sketches_p7.json.
import fs from 'node:fs'
import { createRequire } from 'node:module'
import { Sketch } from '../papers/sketch.mjs'
const rough = createRequire(import.meta.url)('roughjs/bundled/rough.cjs.js').generator()
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s7_why', 440, 'Three reasons to use more GPUs. The model does not fit: 141 GB of weights against 80 GB. It is too slow: 20.7 ms per step on 2 GPUs and 5.2 ms on 8. There are many users: add copies.', (s) => {
  s.text(300, 30, 'three reasons to use more GPUs', { size: 23, bold: true })
  const x = [14, 210, 406]
  ;[['it does not fit', 2], ['it is too slow', 2], ['many users', 3]].forEach(([t, c], i) => { s.box(x[i], 50, 180, 282, c); s.text(x[i] + 90, 84, t, { size: 21, bold: true, c }) })
  s.box(34, 106, 62, 160, 2, ['*141', '~GB'], { hatch: true }).box(112, 175, 62, 91, 0, ['*80', '~GB'])
  s.text(65, 296, '70B', { size: 20 }).text(143, 296, 'one GPU', { size: 20 })
  s.text(65, 320, 'weights', { size: 19.5, c: 'q' })
  s.text(230, 130, '2 GPUs', { size: 20, anchor: 'start' }).box(230, 140, 140, 32, 0, []).text(300, 163, '20.7 ms', { size: 20, bold: true })
  s.text(230, 220, '8 GPUs', { size: 20, anchor: 'start' }).box(230, 230, 35, 32, 2, [], { hatch: true, r: 8 }).text(278, 253, '5.2 ms', { size: 20, bold: true, anchor: 'start' })
  s.text(300, 308, 'for each step', { size: 19.5, c: 'q' })
  for (let i = 0; i < 3; i++) s.box(434, 108 + i * 58, 124, 44, 3, ['*a copy'])
  s.text(496, 308, 'one GPU each', { size: 19.5, c: 'q' })
  s.box(14, 352, 376, 74, 2, ['*split one model', 'the GPUs must talk'], { hatch: true }).box(406, 352, 180, 74, 3, ['*add copies', 'no talking'])
})

draw('s7_map', 560, 'The page in five stops: why one GPU is not enough, the wires, split every layer, split between layers, choose a layout. Four sections go deeper: how GPUs add up, many experts, split prefill and decode, real engines.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 84
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 58, 28, y + 94, 0)
    return y
  }
  let y = row(0, 'Why one is not enough', 'too big, or too slow')
  s.box(66, y + 8, 60, 54, 2, [], { hatch: true, r: 6 }).box(136, y + 26, 34, 36, 0, [], { r: 6 })
  y = row(1, 'The wires', 'fast inside a server, slow outside')
  s.box(66, y + 14, 30, 40, 1, [], { r: 6 }).box(142, y + 14, 30, 40, 1, [], { r: 6 }).line(100, y + 28, 138, y + 28, 3, { thick: true }).line(100, y + 42, 138, y + 42, 3, { thick: true })
  y = row(2, 'Split every layer', 'all GPUs work on each token')
  for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) s.box(68 + k * 27, y + 8 + r * 19, 22, 14, [2, 1, 3, 4][k], [], { r: 3 })
  y = row(3, 'Split between layers', 'one GPU after another')
  for (let r = 0; r < 4; r++) s.box(68, y + 4 + r * 16, 103, 11, [2, 1, 3, 4][r], [], { r: 3 })
  y = row(4, 'Choose a layout', 'two questions, then count')
  s.arrow(74, y + 34, 118, y + 16, 3, { thick: true }).arrow(74, y + 34, 118, y + 54, 3, { thick: true }).box(124, y + 4, 46, 24, 3, [], { r: 5 }).box(124, y + 42, 46, 24, 3, [], { r: 5 })
  s.line(10, 438, 590, 438, 0, { dash: true }).text(10, 468, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  ;[['how GPUs add up', 10, 478], ['many experts', 306, 478], ['split read and write', 10, 520], ['real engines', 306, 520]].forEach(([t, x, yy]) => s.box(x, yy, 284, 36, 1, ['*' + t], { r: 9 }))
})

draw('s7_msg', 380, 'A van on a road. The drive is the fixed cost of a message, about 5 microseconds. The letter inside is 16 KiB of data and takes 0.036 microseconds.', (s) => {
  s.text(300, 30, 'one small message, GPU to GPU', { size: 23, bold: true })
  s.box(14, 66, 92, 96, 1, ['*GPU 0']).box(494, 66, 92, 96, 1, ['*GPU 1'])
  s.line(112, 164, 488, 164, 0).line(130, 178, 470, 178, 0, { dash: true })
  s.box(212, 78, 120, 66, 0, [], { r: 8 }).box(332, 100, 42, 44, 0, [], { r: 8 }).circle(244, 150, 26, 0).circle(344, 150, 26, 0)
  s.box(222, 104, 28, 20, 2, [], { r: 3, hatch: true }).text(290, 98, '16 KiB', { size: 19.5, bold: true, c: 2 })
  s.arrow(386, 118, 468, 118, 0)
  s.text(14, 222, 'the drive (assumed)', { size: 21, bold: true, anchor: 'start' }).text(586, 222, '5 µs', { size: 22, bold: true, anchor: 'end' })
  s.box(14, 234, 572, 34, 'bad', [], { r: 6 })
  s.text(14, 308, 'the data itself', { size: 21, bold: true, anchor: 'start' }).text(586, 308, '0.036 µs', { size: 22, bold: true, anchor: 'end', c: 2 })
  s.box(14, 320, 5, 34, 2, [], { r: 2 })
  s.text(300, 345, 'about 140 times shorter', { size: 20, c: 'q' })
})

draw('s7_tp', 390, 'One step of Llama 3.1 70B. On 2 GPUs: 21.3 ms of reading and 1.6 ms of talking, 22.9 ms. On 8 GPUs: 5.3 ms of reading and still 1.6 ms of talking, 6.9 ms.', (s) => {
  s.text(14, 34, '2 GPUs', { size: 22, bold: true, anchor: 'start' }).text(586, 34, '22.9 ms', { size: 23, bold: true, anchor: 'end' })
  s.box(14, 50, 528, 62, 2, ['*reading the weights: 21.3 ms'], { r: 7 }).box(544, 50, 40, 62, 'bad', ['*1.6'], { r: 7, size: 19.5 })
  s.text(14, 170, '8 GPUs', { size: 22, bold: true, anchor: 'start' }).text(586, 170, '6.9 ms', { size: 23, bold: true, anchor: 'end', c: 3 })
  s.box(14, 186, 132, 62, 2, ['*5.3 ms'], { r: 7 }).box(148, 186, 40, 62, 'bad', ['*1.6'], { r: 7, size: 19.5 })
  s.arrow(560, 118, 200, 206, 'bad', { dash: true }).text(446, 192, 'the same', { size: 20, bold: true, c: 'bad' })
  s.line(14, 280, 586, 280, 0, { dash: true })
  s.box(14, 298, 278, 78, 2, ['*reading', '4 times shorter'], { size: 21 }).box(308, 298, 278, 78, 'bad', ['*talking: 160 stops', 'not shorter at all'], { size: 21 })
})

draw('s7_pp', 460, 'Two servers with 8 GPUs each. Inside a server every layer is split 8 ways over fast wires. Between the servers one result passes over the slow network. There is room for about 160 chats, against 80 with ordinary TP=16, which stores the KV cache twice.', (s) => {
  const server = (x, n, l) => {
    s.box(x, 14, 232, 214, 0).text(x + 116, 44, n, { size: 21, bold: true }).text(x + 116, 70, l, { size: 19.5, c: 'q' })
    for (let r = 0; r < 2; r++) for (let k = 0; k < 4; k++) s.box(x + 16 + k * 52, 88 + r * 78, 44, 44, 1, [], { r: 6 })
    s.box(x + 16, 139, 200, 20, 3, [], { r: 4, hatch: true })
  }
  server(14, 'server 1', 'layers 1 to 63'); server(354, 'server 2', 'layers 64 to 126')
  s.arrow(252, 148, 348, 148, 'bad', { thick: true }).text(300, 128, 'once', { size: 21, bold: true, c: 'bad' }).text(300, 184, 'slow wire', { size: 19.5, c: 'q' })
  s.text(130, 262, 'fast wires: talk often', { size: 20, bold: true, c: 3 }).text(470, 262, 'fast wires: talk often', { size: 20, bold: true, c: 3 })
  s.line(14, 284, 586, 284, 0, { dash: true })
  s.text(14, 322, 'ordinary TP=16', { size: 19.5, anchor: 'start' }).box(240, 302, 138, 32, 0, [], { r: 6 }).text(388, 325, 'about 80 chats', { size: 19.5, bold: true, anchor: 'start' })
  s.text(14, 374, 'the two cuts together', { size: 19.5, anchor: 'start' }).box(240, 354, 276, 32, 3, [], { r: 6 }).text(378, 377, 'about 160 chats', { size: 20, bold: true })
  s.text(300, 434, 'how many chats of 4,096 tokens fit', { size: 20, c: 'q' })
})

draw('s7_wires', 430, 'Four roads with widths to scale: HBM 3,350 GB per second, and in one direction NVLink 450, PCIe 64 and InfiniBand 50.', (s) => {
  s.text(300, 30, 'how wide is the road? (peak GB/s)', { size: 23, bold: true })
  const row = (y, n, d, v, c) => { s.text(16, y - 2, n, { size: 21, bold: true, anchor: 'start', c }).text(16, y + 24, d, { size: 19.5, anchor: 'start', c: 'q' }).text(584, y + 8, v, { size: 24, bold: true, anchor: 'end' }) }
  const road = (y, w, c) => s.put(gen(y), `sk-l${c}`, ` style="stroke-width:${w}"`), gen = (y) => rough.line(200, y, 490, y, s.opts({ roughness: 0.4, disableMultiStroke: true }))   // width in units, 134 units = 3,350 GB/s
  row(120, 'HBM', 'inside one GPU', '3,350', 1); s.box(200, 53, 290, 134, 1, ['*its own memory'], { r: 6 })
  row(230, 'NVLink', 'GPU to GPU', '450', 3); s.box(200, 223, 290, 18, 3, [], { r: 4, hatch: true })
  row(298, 'PCIe', 'without NVLink', '64', 2); road(300, 2.56, 2)
  s.line(14, 344, 586, 344, 0, { dash: true })
  row(382, 'InfiniBand', 'server to server', '50', 'bad'); road(384, 2, 'bad')
  s.text(345, 364, 'here the server ends', { size: 19.5, c: 'q' })
})

draw('s7_hot', 420, 'Four GPUs with one expert each and 12 tokens. Before: queues of 8, 1, 2 and 1, the busiest is 2.67 times the average. After copying the hot expert to GPU 4: queues of 4, 1, 2 and 5, 1.67 times the average.', (s) => {
  const panel = (x, t, Q, copy) => {
    s.text(x + 139, 30, t, { size: 22, bold: true })
    Q.forEach(([red, blue], g) => {
      const gx = x + 8 + g * 68
      s.box(gx, 270, 58, 46, copy && red ? 3 : red ? 'bad' : 0, [`*${g + 1}`], { size: 21 })
      for (let k = 0; k < red + blue; k++) s.box(gx + 17, 240 - k * 25, 23, 20, k < blue ? 1 : 'bad', [], { r: 4 })
    })
  }
  panel(10, 'one hot expert', [[8, 0], [0, 1], [0, 2], [0, 1]], false)
  panel(312, 'copy the hot expert', [[4, 0], [0, 1], [0, 2], [4, 1]], true)
  s.line(300, 46, 300, 322, 0, { dash: true })
  s.text(184, 150, 'these three wait', { size: 20, c: 'q' })
  s.arrow(520, 104, 366, 128, 3, { dash: true }).head(520, 104, -0.15, 3).text(446, 88, 'shared', { size: 20, bold: true, c: 3 })
  s.box(14, 336, 270, 72, 'bad', ['*8 / 3 = 2.67 ×', '~the busiest / the average']).box(316, 336, 270, 72, 3, ['*5 / 3 = 1.67 ×', '~the busiest / the average'], { hatch: true })
})

draw('s7_teams', 640, 'Two timelines on one clock. Sent at the end: reading takes 314 ms, then the trip of the KV cache 54 ms, and decode starts at 368 ms. Sent layer by layer: the trip runs under the reading and decode starts at 315 ms. The wait left over is 0.07 ms on NVLink, 0.67 ms on one 400 Gb/s card and 2.7 ms on 100 Gb/s Ethernet.', (s) => {
  const X = (ms) => 14 + ms * 1.42, read = 314.4, trip = 53.7   // one clock for both timelines
  s.text(14, 30, 'send the cache at the end', { size: 22, bold: true, anchor: 'start' })
  s.box(X(0), 46, X(read) - X(0), 46, 1, ['*prefill reads 80 layers: 314 ms'], { r: 6, size: 20 })
  s.box(X(read), 100, X(read + trip) - X(read), 46, 3, ['*54'], { r: 6, hatch: true })
  s.text(X(read) - 12, 130, 'the KV cache travels', { size: 20, anchor: 'end', c: 3 })
  s.line(X(read + trip), 46, X(read + trip), 162, 2, { dash: true }).text(586, 186, 'decode starts: 368 ms', { size: 20, bold: true, c: 2, anchor: 'end' })
  s.line(14, 208, 586, 208, 0, { dash: true })
  s.text(14, 244, 'send each layer as soon as it is ready', { size: 22, bold: true, anchor: 'start' })
  s.box(X(0), 260, X(read) - X(0), 46, 1, ['*prefill reads 80 layers: 314 ms'], { r: 6, size: 20 })
  // 80 layers drawn as 16 groups of 5: a group is ready after 5/80 of the reading, and its trip takes 5/80 of 53.7 ms
  for (let g = 1; g <= 16; g++) s.box(X((read * g) / 16) - (g === 16 ? 1 : 0), 314, 4.8, 46, 3, [], { r: 1 })
  s.line(X(read + 0.7) + 6, 260, X(read + 0.7) + 6, 376, 2, { dash: true }).text(586, 400, 'decode starts: 315 ms', { size: 20, bold: true, c: 2, anchor: 'end' })
  s.text(14, 400, '16 trips of 5 layers each', { size: 19.5, c: 'q', anchor: 'start' })
  s.line(14, 424, 586, 424, 0, { dash: true })
  s.text(14, 462, 'wait after the reading', { size: 21, bold: true, anchor: 'start' }).text(410, 462, 'at the end', { size: 20, c: 'q', anchor: 'end' }).text(586, 462, 'by layer', { size: 20, bold: true, c: 3, anchor: 'end' })
  ;[['NVLink, same server', '6.0 ms', '0.07 ms'], ['one 400 Gb/s card', '53.7 ms', '0.67 ms'], ['100 Gb/s Ethernet', '214.7 ms', '2.7 ms']].forEach(([n, a, b], i) => {
    const y = 506 + i * 48
    s.text(14, y, n, { size: 20, anchor: 'start' }).text(410, y, a, { size: 21, bold: true, anchor: 'end' }).text(586, y, b, { size: 21, bold: true, c: 3, anchor: 'end' })
    if (i < 2) s.line(14, y + 16, 586, y + 16, 0)
  })
})

draw('s7_choose', 590, 'Choosing a layout. If the model fits on one GPU, add copies. If it fits on one server, use tensor parallelism. If not, tensor parallelism inside and pipeline parallelism between servers. For mixture of experts, spread the experts. For long prompts and a strict time per token on many GPUs, split prefill and decode.', (s) => {
  const q = (y, l, h = 74) => s.box(14, y, 236, h, 0, l), a = (y, c, l, o = {}) => s.box(336, y, 250, 74, c, l, o)
  const yes = (y) => s.arrow(256, y, 329, y, 3, { thick: true }).text(292, y - 12, 'yes', { size: 20, bold: true, c: 3 })
  const no = (y) => s.arrow(132, y, 132, y + 38, 'bad', { thick: true }).text(148, y + 26, 'no', { size: 20, bold: true, c: 'bad', anchor: 'start' })
  q(14, ['*fits on one GPU?', '~weights + KV cache']); yes(51); a(14, 3, ['*one GPU, more copies', '~Llama 3.1 8B'])
  no(92)
  q(134, ['*fits on one server?', '~8 GPUs with NVLink']); yes(171); a(134, 1, ['*split every layer (TP)', '~Llama 3.1 70B'])
  no(212)
  s.box(14, 254, 572, 74, 2, ['*TP inside each server, PP between servers', '~Llama 3.1 405B'])
  s.line(14, 354, 586, 354, 0, { dash: true }).text(300, 384, 'then look at the model and the traffic', { size: 20, c: 'q' })
  q(402, ['*mixture of experts?']); yes(439); a(402, 4, ['*spread experts (EP)', '~DeepSeek-V3'])
  q(494, ['*long prompts, strict', '*time per token,', '*many GPUs?'], 84); yes(536); a(499, 4, ['*split prefill', '*and decode'])
})

fs.writeFileSync(new URL('./results/sketches_p7.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

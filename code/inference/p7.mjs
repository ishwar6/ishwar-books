// The sketches of Part 7, beyond one GPU. Every number is on the page. Writes results/sketches_p7.json.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s7_why', 440, 'Three reasons to use more GPUs. The model does not fit: 141 GB of weights against 80 GB. It is too slow: 21.1 ms per step on 2 GPUs and 5.3 ms on 8. There are many users: add copies.', (s) => {
  s.text(300, 30, 'three reasons to use more GPUs', { size: 23, bold: true })
  const x = [14, 210, 406]
  ;[['it does not fit', 2], ['it is too slow', 2], ['many users', 3]].forEach(([t, c], i) => { s.box(x[i], 50, 180, 282, c); s.text(x[i] + 90, 84, t, { size: 21, bold: true, c }) })
  s.box(34, 106, 62, 160, 2, ['*141', '~GB'], { hatch: true }).box(112, 175, 62, 91, 0, ['*80', '~GB'])
  s.text(65, 296, '70B', { size: 20 }).text(143, 296, 'one GPU', { size: 20 })
  s.text(65, 320, 'weights', { size: 19.5, c: 'q' })
  s.text(230, 130, '2 GPUs', { size: 20, anchor: 'start' }).box(230, 140, 140, 32, 0, []).text(300, 163, '21.1 ms', { size: 20, bold: true })
  s.text(230, 220, '8 GPUs', { size: 20, anchor: 'start' }).box(230, 230, 35, 32, 2, [], { hatch: true, r: 8 }).text(278, 253, '5.3 ms', { size: 20, bold: true, anchor: 'start' })
  s.text(300, 308, 'for each step', { size: 19.5, c: 'q' })
  for (let i = 0; i < 3; i++) s.box(434, 108 + i * 58, 124, 44, 3, ['*a copy'])
  s.text(496, 308, 'one GPU each', { size: 19.5, c: 'q' })
  s.box(14, 352, 376, 74, 2, ['*split one model', 'the GPUs must talk'], { hatch: true }).box(406, 352, 180, 74, 3, ['*add copies', 'no talking'])
})

draw('s7_wires', 430, 'Four roads with widths to scale: HBM 3,350 GB per second, NVLink 450, PCIe 64, InfiniBand 50.', (s) => {
  s.text(300, 30, 'how wide is the road? (GB/s, each way)', { size: 23, bold: true })
  const row = (y, n, d, v, c) => { s.text(16, y - 2, n, { size: 21, bold: true, anchor: 'start', c }).text(16, y + 24, d, { size: 19.5, anchor: 'start', c: 'q' }).text(584, y + 8, v, { size: 24, bold: true, anchor: 'end' }) }
  row(120, 'HBM', 'inside one GPU', '3,350', 1); s.box(200, 53, 290, 134, 1, ['*its own memory'], { r: 6 })
  row(230, 'NVLink', 'GPU to GPU', '450', 3); s.box(200, 223, 290, 18, 3, [], { r: 4, hatch: true })
  row(298, 'PCIe', 'without NVLink', '64', 2); s.line(200, 300, 490, 300, 2, { thick: true })
  s.line(14, 344, 586, 344, 0, { dash: true })
  row(382, 'InfiniBand', 'server to server', '50', 'bad'); s.line(200, 384, 490, 384, 'bad', { thick: true })
  s.text(345, 364, 'here the server ends', { size: 19.5, c: 'q' })
})

draw('s7_hot', 420, 'Four GPUs with one expert each. Before: one popular expert has a long queue and the other GPUs wait, 6.75 times the average. After copying the hot expert, the queue is shared, 1.67 times the average.', (s) => {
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
  s.box(14, 336, 270, 72, 'bad', ['*6.75 ×', '~the busiest / the average']).box(316, 336, 270, 72, 3, ['*1.67 ×', '~the busiest / the average'], { hatch: true })
})

draw('s7_teams', 420, 'A prefill team reads the prompt and a decode team writes the answer. The KV cache of 2.5 GiB travels between them. Sent at the end it adds 54 ms, sent layer by layer 0.67 ms.', (s) => {
  s.box(14, 74, 190, 128, 1, ['*prefill team', 'reads the prompt', '~needs arithmetic'], { size: 21 }).box(396, 74, 190, 128, 2, ['*decode team', 'writes the answer', '~needs bandwidth'], { size: 21 })
  s.text(109, 30, 'a long question', { size: 20 }).arrow(109, 40, 109, 68, 1)
  s.arrow(491, 68, 491, 40, 2).text(491, 30, 'word, word, word', { size: 20 })
  s.box(232, 86, 136, 68, 3, ['*KV cache', '2.5 GiB'], { hatch: true })
  s.circle(262, 164, 20, 0).circle(338, 164, 20, 0)
  s.arrow(210, 188, 390, 188, 3, { thick: true })
  s.text(300, 252, 'extra wait before the second word', { size: 21, bold: true })
  s.box(14, 270, 278, 88, 0, ['*54 ms', '~sent when all is read'], { size: 25 }).box(308, 270, 278, 88, 3, ['*0.67 ms', '~sent layer by layer'], { size: 25, hatch: true })
  s.text(300, 398, 'The trip hides behind the reading.', { size: 20 })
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

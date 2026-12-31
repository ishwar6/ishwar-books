// The whiteboard sketches of Part 1 (prefill and decode). Every number is on the page the sketch is in.
// Usage: node code/inference/p1.mjs   (writes results/sketches_p1.json; build.sh runs it before the assembler)
// Colours: blue = reading (prefill), orange = writing (decode) and the weights' trip, green = tokens that come out, violet = notes.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s1_phases', 470, 'Prefill reads all 512 prompt tokens in one step of 27 ms and gives the first word. Decode writes one token per step, 10 ms each, and each new token goes back in.', (s) => {
  s.text(16, 32, 'prefill: read it all at once', { size: 23, bold: true, anchor: 'start', c: 1 })
  s.box(14, 52, 236, 118, 1)
  s.lines(132, 111, ['*the whole prompt', '512 tokens'], { size: 22 })
  s.arrow(256, 111, 296, 111, 1, { thick: true }).box(302, 72, 136, 78, 1, ['*1 step', '~27 ms'], { hatch: true })
  s.arrow(444, 111, 484, 111, 3, { thick: true }).box(490, 82, 96, 58, 3, ['*word 1'])
  s.line(16, 204, 584, 204, 0, { dash: true })
  s.text(16, 246, 'decode: write one by one', { size: 23, bold: true, anchor: 'start', c: 2 })
  const w = ['word 1', 'word 2', 'word 3', 'word 4'], x = [14, 162, 310, 458]
  w.slice(0, 3).forEach((t, i) => {
    s.box(x[i], 286, 118, 48, 3, [`*${t}`])
    s.arrow(x[i] + 59, 338, x[i] + 59, 368, 2).box(x[i], 374, 118, 62, 2, ['*1 step', '~10 ms'])
    s.arrow(x[i] + 122, 392, x[i + 1] + 14, 340, 2)
  })
  s.box(x[3], 286, 128, 48, 3, ['*word 4'])
  s.text(522, 400, 'each word', { size: 19.5, c: 'q' }).text(522, 425, 'waits', { size: 19.5, c: 'q' })
})

draw('s1_door', 480, 'A kitchen with a narrow door. Every round brings all the jars, which are the weights, through the door. In decode they serve one dish and the chef waits. In prefill they serve 512 dishes and the chef is busy.', (s) => {
  s.text(100, 30, 'pantry', { size: 22, bold: true }).text(100, 56, '= GPU memory', { size: 19.5, c: 'q' })
  s.text(286, 30, 'narrow door', { size: 22, bold: true }).text(286, 56, '= bandwidth', { size: 19.5, c: 'q' })
  s.text(488, 30, 'chef', { size: 22, bold: true }).text(488, 56, '= compute cores', { size: 19.5, c: 'q' })
  ;[[78, 'decode', 'bad', '*1 dish', '~the chef waits', 2], [280, 'prefill', 3, '*512 dishes', '~the chef is busy', 1]].forEach(([y, name, c, a, b, k], i) => {
    s.box(14, y, 172, 132, 0)
    for (let r = 0; r < 2; r++) for (let j = 0; j < 4; j++) s.box(30 + j * 37, y + 18 + r * 36, 28, 28, 2, [], { r: 5 })
    s.text(100, y + 116, 'all the weights', { size: 20 })
    s.line(286, y, 286, y + 48, 0, { thick: true }).line(286, y + 84, 286, y + 132, 0, { thick: true })
    s.arrow(192, y + 66, 384, y + 66, 2, { thick: true })
    s.box(392, y, 194, 132, c, [`*${name}`, a, b], { size: 22, hatch: i === 1 })
  })
  s.text(300, 246, 'same jars, same trip, every step', { size: 21, bold: true, c: 2 })
  s.text(300, 456, 'The door is the slow part, not the chef.', { size: 21 })
})

const bus = (s, x, y, n, c) => {
  s.box(x, y, 250, 104, c, [], { r: 20 })
  for (let k = 0; k < 4; k++) { s.box(x + 20 + k * 54, y + 18, 44, 44, 0, [], { r: 7 }); if (k < n) s.circle(x + 42 + k * 54, y + 40, 26, 3) }
  s.circle(x + 58, y + 121, 32, 0).circle(x + 192, y + 121, 32, 0)
}
draw('s1_bus', 400, 'One passenger: a trip of 10.0 ms gives 100 tokens per second. Four passengers: a trip of 11.1 ms gives 361 tokens per second.', (s) => {
  s.text(300, 32, 'one trip = read all the weights once', { size: 22, bold: true, c: 2 })
  s.text(145, 76, '1 conversation', { size: 21, bold: true }).text(455, 76, '4 conversations', { size: 21, bold: true })
  bus(s, 20, 94, 1, 2); bus(s, 330, 94, 4, 2)
  s.text(145, 254, 'trip: 10.0 ms', { size: 21 }).text(455, 254, 'trip: 11.1 ms', { size: 21 })
  s.box(40, 278, 210, 80, 0, ['*100', 'tokens per second'], { size: 21 }).box(350, 278, 210, 80, 3, ['*361', 'tokens per second'], { size: 21, hatch: true })
  s.arrow(258, 318, 342, 318, 3, { thick: true })
  s.text(300, 388, 'Almost the same trip, more people on it.', { size: 20 })
})

draw('s1_limits', 440, 'Two limits on the batch. The step grows from 10.0 ms at batch 1 to 29.3 ms at batch 128. And the GPU memory fills up with the notes of each conversation, next to the weights.', (s) => {
  s.text(300, 30, 'what stops the batch?', { size: 23, bold: true })
  s.box(14, 52, 278, 370, 2).box(308, 52, 278, 370, 4)
  s.text(153, 90, '1  slower steps', { size: 22, bold: true, c: 2 }).text(447, 90, '2  full memory', { size: 22, bold: true, c: 4 })
  s.text(34, 142, 'batch 1', { anchor: 'start' }).box(34, 154, 80, 44, 2, [], { r: 7 }).text(126, 183, '10.0 ms', { anchor: 'start', bold: true })
  s.text(34, 240, 'batch 128', { anchor: 'start' }).box(34, 252, 234, 44, 2, ['*29.3 ms'], { r: 7 })
  s.text(153, 362, 'Everyone waits', {}).text(153, 388, 'for the whole step.', {})
  s.box(330, 116, 234, 64, 0, ['*weights'])
  for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) s.box(330 + k * 60, 190 + r * 46, 54, 38, 4, [], { r: 6, hatch: true })
  s.text(447, 362, 'Each conversation', {}).text(447, 388, 'brings its own notes.', {})
})

draw('s1_trade', 420, 'The batch size is a dial. At batch 1 each user gets 100 tokens per second and the GPU makes 100. At batch 128 each user gets 34 and the GPU makes 4,367.', (s) => {
  s.text(300, 32, 'the batch size is a dial', { size: 23, bold: true })
  s.line(60, 84, 540, 84, 0, { thick: true })
  for (let k = 0; k < 8; k++) s.line(60 + k * 68.5, 74, 60 + k * 68.5, 94, 0)
  s.circle(60, 84, 30, 0).circle(540, 84, 30, 3)
  s.text(16, 136, 'batch 1', { size: 21, bold: true, anchor: 'start' }).text(584, 136, 'batch 128', { size: 21, bold: true, anchor: 'end', c: 3 })
  s.box(14, 156, 272, 184, 0).box(314, 156, 272, 184, 3)
  ;[[150, '100', '100', false], [450, '34', '4,367', true]].forEach(([x, u, g, big]) => {
    s.text(x, 188, 'each user gets', { size: 20, c: 'q' }).text(x, 222, u, { size: big ? 24 : 30, bold: true })
    s.text(x, 272, 'the GPU makes', { size: 20, c: 'q' }).text(x, big ? 312 : 306, g, { size: big ? 34 : 24, bold: true })
  })
  s.text(150, 372, 'fast for one user', { size: 21, bold: true }).text(450, 372, 'cheap for many users', { size: 21, bold: true })
  s.text(300, 408, 'numbers in tokens per second', { size: 19.5, c: 'q' })
})

draw('s1_map', 560, 'Five stops: two phases, why writing is slow, the roofline, a batch as the fix, what stops the batch. Then two deeper stops: inside one step, and choosing a GPU.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 84
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 58, 28, y + 94, 0)
    return y
  }
  let y = row(0, 'Two phases', 'read all at once, write one by one')
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) s.box(66 + k * 15, y + 12 + r * 15, 12, 12, 1, [], { r: 3 })
  for (let k = 0; k < 3; k++) s.box(120 + k * 20, y + 27, 13, 13, 2, [], { r: 3 })
  y = row(1, 'Why writing is slow', 'the weights must pass a narrow door')
  s.line(120, y + 6, 120, y + 25, 0, { thick: true }).line(120, y + 44, 120, y + 64, 0, { thick: true }).arrow(70, y + 34, 172, y + 34, 2, { thick: true })
  y = row(2, 'The roofline', 'both limits in one picture')
  s.line(68, y + 62, 126, y + 16, 1, { thick: true }).line(126, y + 16, 176, y + 16, 1, { thick: true })
  y = row(3, 'The fix: a batch', 'one trip, many conversations')
  s.box(68, y + 12, 104, 38, 3, [], { r: 9 }); for (let k = 0; k < 4; k++) s.circle(83 + k * 24, y + 31, 16, 3)
  s.circle(92, y + 58, 14, 0).circle(150, y + 58, 14, 0)
  y = row(4, 'What stops the batch', 'slower steps, and full memory')
  s.box(68, y + 10, 104, 50, 0, [], { r: 7 }).box(72, y + 14, 34, 42, 2, [], { r: 4 }); for (let k = 0; k < 4; k++) s.box(110 + k * 15, y + 14, 11, 42, 4, [], { r: 3 })
  s.line(10, 442, 590, 442, 0, { dash: true })
  s.text(10, 474, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 488, 284, 58, 1, ['*6  Inside one step']).box(306, 488, 284, 58, 1, ['*7  Choosing a GPU'])
})

draw('s1_roof', 440, 'A slope and a flat roof. Decode for one conversation is at the bottom of the slope, at 1 FLOP per byte. Prefill of 512 tokens is on the roof. The bend is at 295.', (s) => {
  s.line(56, 24, 56, 372, 0).line(56, 372, 588, 372, 0)
  s.text(70, 32, 'speed', { size: 20, c: 'q', anchor: 'start' }).text(322, 428, 'work for each byte read', { size: 20, c: 'q' })
  s.line(80, 340, 388, 104, 1, { thick: true }).line(388, 104, 584, 104, 1, { thick: true })
  s.text(486, 84, 'the roof: compute', { size: 21, bold: true })
  s.text(186, 150, 'the slope:', { size: 21, bold: true }).text(186, 178, 'memory', { size: 21, bold: true })
  s.line(388, 112, 388, 370, 0, { dash: true }).text(388, 398, '295', { size: 20, bold: true })
  s.circle(80, 340, 24, 2).text(80, 398, '1', { size: 20, bold: true }).text(106, 354, 'decode, one user', { size: 20, bold: true, anchor: 'start', c: 2 })
  s.circle(460, 104, 24, 1).text(460, 398, '512', { size: 20, bold: true }).text(488, 144, 'prefill', { size: 20, bold: true, c: 1 }).text(488, 170, '512 tokens', { size: 19.5, c: 'q' })
  s.arrow(212, 270, 296, 206, 3, { thick: true }).text(274, 258, 'more users', { size: 20, bold: true, anchor: 'start', c: 3 })
})

draw('s1_launch', 450, 'Without a graph the CPU gives 880 orders and the GPU waits between them. With a CUDA graph it gives one order and the kernels run back to back.', (s) => {
  s.text(14, 30, 'one order for each kernel', { size: 22, bold: true, anchor: 'start' }).text(586, 30, '880 orders', { size: 21, bold: true, anchor: 'end', c: 2 })
  s.text(14, 78, 'CPU', { bold: true, anchor: 'start' }).text(14, 154, 'GPU', { bold: true, anchor: 'start' })
  for (let k = 0; k < 6; k++) {
    const x = 76 + k * 86
    s.box(x, 54, 38, 36, 2, [], { r: 6 }).arrow(x + 24, 94, x + 38, 126, 0).box(x + 32, 130, 36, 36, 1, [], { r: 6, hatch: true })
  }
  s.text(322, 200, 'the GPU waits in the gaps', { size: 20, c: 'q' })
  s.line(14, 226, 586, 226, 0, { dash: true })
  s.text(14, 266, 'with a CUDA graph', { size: 22, bold: true, anchor: 'start' }).text(586, 266, '1 order', { size: 21, bold: true, anchor: 'end', c: 3 })
  s.text(14, 314, 'CPU', { bold: true, anchor: 'start' }).text(14, 390, 'GPU', { bold: true, anchor: 'start' })
  s.box(76, 290, 38, 36, 2, [], { r: 6 }).arrow(100, 330, 114, 362, 0)
  for (let k = 0; k < 6; k++) s.box(108 + k * 40, 366, 36, 36, 1, [], { r: 6, hatch: true })
  s.arrow(352, 384, 392, 384, 3).text(400, 391, 'done earlier', { size: 20, bold: true, anchor: 'start', c: 3 })
  s.text(228, 434, 'no gaps', { size: 20, c: 'q' })
})

draw('s1_gpu', 410, 'Memory of 80 GB decides what fits. Bandwidth of 3.35 TB/s decides the speed for one user, at most 209 tokens per second. Compute of 989 TFLOP/s decides the largest useful batch, about 295.', (s) => {
  const col = (x, c, a, b) => { s.box(x, 12, 186, 384, c).text(x + 93, 46, a, { size: 22, bold: true }).text(x + 93, 76, b, { size: 20, c: 'q' }) }
  col(8, 4, 'memory', '80 GB'); col(207, 2, 'bandwidth', '3.35 TB/s'); col(406, 1, 'compute', '989 TFLOP/s')
  s.box(40, 100, 122, 146, 0).box(46, 208, 110, 32, 2, [], { r: 5 })
  for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) s.box(47 + k * 28, 107 + r * 24, 22, 18, 4, [], { r: 4 })
  s.line(300, 100, 300, 152, 0, { thick: true }).line(300, 194, 300, 246, 0, { thick: true }).arrow(228, 173, 374, 173, 2, { thick: true })
  s.line(426, 244, 500, 132, 1, { thick: true }).line(500, 132, 574, 132, 1, { thick: true }).circle(500, 132, 20, 3)
  ;[[101, 'what fits', 'weights 16.1 GB,', 'then the notes'], [300, 'speed for one', 'at most 209', 'tokens per second'], [499, 'useful batch', 'up to about', '295 at once']].forEach(([x, a, b, c]) => {
    s.text(x, 292, a, { size: 21, bold: true }).text(x, 332, b, { size: 19.5 }).text(x, 360, c, { size: 19.5 })
  })
})

fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

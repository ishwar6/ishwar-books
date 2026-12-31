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

fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

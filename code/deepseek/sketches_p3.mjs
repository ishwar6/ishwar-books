// The whiteboard sketches of DeepSeek Part 3 (how V3 was trained). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p3.mjs   (writes results/sketches_p3.json; build.sh runs it before the assembler)
// Colours: blue = GPU work, orange = money and the outlier, green = the answer, violet = the wide FP32 total, red = what is lost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a path: the map of the first page
draw('d3_map', 500, 'The path of the page. One: the bill, worked by hand. Two: does the compute add up. Three: the data. Four: the learning rate and the batch. Five: the stretch to 128K tokens. Then two more pages: the cluster and DualPipe, and FP8 training.', (s) => {
  const row = (i, title, sub, c) => {
    const y = 10 + i * 76
    s.circle(30, y + 30, 40, c, String(i + 1)).text(66, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(66, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(30, y + 54, 30, y + 84, 0)
  }
  row(0, 'The bill, worked by hand', 'tokens, GPU hours, days, dollars', 2)
  row(1, 'Does the compute add up?', 'a check from first principles', 2)
  row(2, 'The data', '14.8 trillion tokens', 1)
  row(3, 'The schedule', 'learning rate and batch size', 1)
  row(4, 'The long context', 'from 4K to 128K tokens', 1)
  s.line(10, 398, 590, 398, 0, { dash: true })
  s.text(10, 430, 'the next two pages', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 444, 284, 46, 0, ['the cluster and DualPipe']).box(306, 444, 284, 46, 0, ['FP8 training'])
})

// 2. bars drawn to scale: the three rows of GPU hours
draw('d3_bill', 430, 'Three bars of GPU hours, drawn to scale. Pre-training: 2,664K. Context extension: 119K. Post-training: 5K. Together 2,788K GPU hours. Times an assumed 2 dollars, that is 5.576 million dollars.', (s) => {
  const full = 540, k = full / 2664
  s.text(14, 30, 'GPU hours, to scale', { size: 22, bold: true, anchor: 'start' }).text(586, 30, '95.6% is pre-training', { size: 20, anchor: 'end', c: 'q' })
  s.box(14, 46, full, 50, 1, ['*pre-training: 2,664K'])
  s.box(14, 116, Math.round(119 * k), 50, 1, [], { r: 6 }).text(50, 148, 'context extension: 119K', { size: 20, anchor: 'start' })
  s.box(14, 186, 4, 50, 1, [], { r: 1 }).text(30, 218, 'post-training: 5K', { size: 20, anchor: 'start' })
  s.line(14, 258, 586, 258, 0, { thick: true })
  s.text(14, 294, 'total', { size: 21, anchor: 'start' }).text(300, 294, '2,788K GPU hours', { size: 22, bold: true })
  s.box(14, 322, 166, 62, 1, ['*2,788,000', '~measured']).text(204, 362, '\u00d7', { size: 30, bold: true })
  s.box(228, 322, 110, 62, 2, ['*$2', '~assumed'], { dash: true }).text(362, 362, '=', { size: 30, bold: true })
  s.box(386, 322, 200, 62, 3, ['*$5.576M'], { size: 24, hatch: true })
  s.text(300, 416, 'Change the $2 and only the last box changes.', { size: 20 })
})

// 3. a number line: the marks FP8 has between 1 and 2
draw('d3_line', 400, 'A number line from 1 to 2 with the marks FP8 can store: 1, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875 and 2. The number 1.1 falls between two marks and moves to 1.125. In the same way 300 moves to 288, because between 256 and 512 the marks are 32 apart.', (s) => {
  const x0 = 40, x1 = 560, X = (v) => x0 + (v - 1) * (x1 - x0)
  s.text(300, 30, 'the only values FP8 has from 1 to 2', { size: 22, bold: true })
  s.line(x0 - 16, 150, x1 + 16, 150, 0, { thick: true })
  for (let k = 0; k <= 8; k++) s.line(X(1 + k / 8), 132, X(1 + k / 8), 168, k === 1 ? 3 : 0, { thick: true })
  ;[[1, '1'], [1.25, '1.25'], [1.5, '1.5'], [1.75, '1.75'], [2, '2']].forEach(([v, t]) => s.text(X(v), 198, t, { size: 20 }))
  s.text(X(1.125), 226, '1.125', { size: 20, bold: true, c: 3 })
  s.circle(X(1.1), 88, 18, 2).text(X(1.1) - 16, 70, '1.1', { size: 21, bold: true, c: 2, anchor: 'end' })
  s.arrow(X(1.1) + 3, 100, X(1.125) - 1, 128, 3, { thick: true })
  s.text(X(1.125) + 16, 94, 'moves to the nearest mark', { size: 20, anchor: 'start' })
  s.line(14, 248, 586, 248, 0, { dash: true })
  s.text(300, 284, 'the marks grow with the number', { size: 21, bold: true })
  s.box(14, 302, 174, 66, 2, ['*300', '~wanted']).arrow(194, 335, 250, 335, 3, { thick: true })
  s.box(256, 302, 174, 66, 3, ['*288', '~stored'], { hatch: true }).text(446, 328, 'marks here are', { size: 19.5, anchor: 'start', c: 'q' }).text(446, 354, '32 apart', { size: 19.5, anchor: 'start', c: 'q' })
})

// 4. before and after: the same number in two groups
draw('d3_scale', 450, 'Before and after. In a group whose largest number is 2, the scale is 224 and the number 0.01 comes back as 0.010045, an error of 0.4 percent. In a group with an outlier of 1,000, the scale is 0.448 and 0.01 comes back as 0.00872, an error of 12.8 percent.', (s) => {
  const side = (x, title, c, big, scale, mid, back, err, ok) => {
    s.text(x + 135, 30, title, { size: 22, bold: true, c })
    s.box(x, 46, 270, 88, 0)
    ;['0.5', '\u22121.2', big, '0.01'].forEach((t, k) => s.box(x + 6 + [0, 58, 116, 200][k], 58, k === 2 ? 78 : 52, 40, k === 2 ? c : k === 3 ? 1 : 0, [k === 2 ? `*${t}` : t], { r: 6, size: 19.5 }))
    s.text(x + 135, 124, 'one group, one scale', { size: 19.5, c: 'q' })
    s.arrow(x + 135, 138, x + 135, 166, 0)
    s.text(x + 135, 192, `scale = ${scale}`, { size: 21, bold: true })
    s.box(x + 10, 208, 250, 62, 1, ['*0.01 becomes', mid], { size: 20 })
    s.arrow(x + 135, 274, x + 135, 302, 0)
    s.box(x + 10, 306, 250, 62, ok ? 3 : 'bad', ['*comes back as', back], { size: 20, hatch: ok })
    s.text(x + 135, 402, err, { size: 22, bold: true, c: ok ? 3 : 'bad' })
  }
  side(14, 'friendly group', 3, '2.0', '224', '2.24, stored 2.25', '0.010045', 'error 0.4%', true)
  side(316, 'with an outlier', 2, '1,000', '0.448', '0.00448, stored 0.0039', '0.00872', 'error 12.8%', false)
  s.line(300, 20, 300, 410, 0, { dash: true })
  s.text(300, 438, 'The largest number sets the scale for all.', { size: 20 })
})

// 5. a loop: add 128, copy to FP32, clear, again
draw('d3_loop', 430, 'A loop with three stops. Add 128 products in the narrow register that keeps about 14 bits. Copy the subtotal to a wide FP32 total. Clear the register. Go round 32 times for 4,096 products.', (s) => {
  s.text(300, 30, 'adding 4,096 products', { size: 22, bold: true })
  s.box(170, 52, 260, 78, 1, ['*add 128 products', '~narrow, keeps 14 bits'])
  s.box(366, 232, 220, 78, 4, ['*copy the subtotal', '~to a wide FP32 total'], { hatch: true })
  s.box(14, 232, 220, 78, 0, ['*clear the register', '~start from zero'])
  s.arrow(434, 104, 500, 226, 0, { bend: -30, thick: true })
  s.arrow(362, 276, 240, 276, 0, { thick: true })
  s.arrow(100, 226, 166, 104, 0, { bend: -30, thick: true })
  s.text(300, 190, '32 times', { size: 22, bold: true, c: 3 }).text(300, 216, 'round', { size: 20, c: 'q' })
  s.line(14, 338, 586, 338, 0, { dash: true })
  s.text(300, 374, 'Small sums lose little in a narrow register.', { size: 20 })
  s.text(300, 404, 'Only the wide total holds the large sum.', { size: 20, bold: true })
})

// 6. a tree: 2,048 GPUs divided three times
draw('d3_tree', 500, 'A tree of three divisions. 2,048 GPUs are cut into 16 pipeline stages of 128 GPUs. One stage is cut into 2 expert groups of 64 GPUs, which is 8 nodes. In a group, the 256 routed experts of a layer are spread 4 on each GPU.', (s) => {
  s.box(200, 12, 200, 58, 1, ['*2,048 GPUs'], { size: 22 })
  s.text(586, 60, '\u00f7 16', { size: 21, bold: true, anchor: 'end', c: 2 })
  for (let k = 0; k < 8; k++) { const x = 30 + k * 70; s.arrow(300, 74, x + 25, 116, 0).box(x, 120, 50, 36, k === 3 ? 1 : 0, [], { r: 6 }) }
  s.text(300, 186, '16 stages, 128 GPUs in each', { size: 21, bold: true }).text(300, 212, '(8 of the 16 drawn)', { size: 19.5, c: 'q' })
  s.arrow(250, 226, 190, 268, 1).arrow(350, 226, 410, 268, 1)
  s.text(586, 250, '\u00f7 2', { size: 21, bold: true, anchor: 'end', c: 2 })
  s.box(90, 272, 200, 58, 1, ['*64 GPUs', '~8 nodes']).box(310, 272, 200, 58, 1, ['*64 GPUs', '~8 nodes'])
  s.text(586, 362, 'two groups, the same experts', { size: 20, anchor: 'end' })
  s.arrow(190, 334, 190, 402, 3)
  s.text(586, 420, '256 \u00f7 64', { size: 21, bold: true, anchor: 'end', c: 2 })
  s.box(60, 406, 260, 62, 3, ['*4 experts on a GPU', '~of the 256 in a layer'], { hatch: true })
  s.text(456, 456, 'no matrix is cut', { size: 20, c: 'q' })
})

// 7. a balance: computing against sending
draw('d3_balance', 430, 'A balance with two pans of equal weight: computing on one side, sending over the network on the other. The ratio is about 1 to 1. Below it: done in turn, half of the time is waiting; overlapped, the sending hides under the computing.', (s) => {
  s.text(300, 30, 'one chunk of work on V3\'s cluster', { size: 22, bold: true })
  s.line(90, 112, 510, 112, 0, { thick: true }).shape([[300, 112], [276, 196], [324, 196]], 0)
  s.line(130, 112, 130, 136, 0).line(470, 112, 470, 136, 0)
  s.box(40, 136, 180, 60, 1, ['*compute', '~GPU arithmetic']).box(380, 136, 180, 60, 2, ['*send', '~over the network'])
  s.text(300, 92, 'about 1 : 1', { size: 22, bold: true, c: 'bad' })
  s.line(14, 222, 586, 222, 0, { dash: true })
  s.text(14, 256, 'in turn', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  ;[1, 2, 1, 2].forEach((c, k) => s.box(150 + k * 108, 236, 102, 34, c, [], { r: 6 }))
  s.text(14, 330, 'overlapped', { size: 21, bold: true, anchor: 'start', c: 3 })
  ;[0, 1].forEach((k) => s.box(150 + k * 108, 298, 102, 34, 1, [], { r: 6 }).box(150 + k * 108, 338, 102, 34, 2, [], { r: 6 }))
  s.text(390, 322, 'compute', { size: 19.5, anchor: 'start', c: 'q' }).text(366, 362, 'send, at the same time', { size: 19.5, anchor: 'start', c: 'q' })
  s.text(300, 412, 'The GPU never waits for the network.', { size: 20, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

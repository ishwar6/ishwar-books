// The whiteboard sketches of Part 3 (windows and sparse attention). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p3.mjs   (writes results/sketches_p3.json; build.sh runs it before the assembler)
// Colours: orange = the word that looks, blue = words it looks at, violet = the first words (sinks), green = the gain, red = the cost or a failure.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a3_map', 520, 'The path of the page. One: everyone looks at everyone, and the cost grows with the square. Two: only the last words, a window. Three: keep the first words too. Four: mix short and long layers. Five: let the model choose. Then: the price, the training, and a test on a real model.', (s) => {
  const row = (i, title, sub, on, c = 1) => {
    const y = 12 + i * 80
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(222, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(222, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 53, 28, y + 88, 0)
    for (let k = 0; k < 8; k++) s.box(62 + k * 18, y + 18, 14, 26, k === 7 ? 2 : on(k) ? c : 0, [], { r: 3, dash: !on(k) && k !== 7 })
  }
  row(0, 'Everyone looks at everyone', 'the cost grows with the square', () => true)
  row(1, 'Only the last words', 'a sliding window', (k) => k > 3)
  row(2, 'Keep the first words too', 'or a normal model breaks', (k) => k === 0 || k > 4)
  row(3, 'Mix short and long layers', 'the usual choice today', (k) => k > 4)
  row(4, 'Let the model choose', 'a small helper picks the words', (k) => [0, 2, 6].includes(k), 3)
  s.line(10, 418, 590, 418, 0, { dash: true })
  s.text(10, 448, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 462, 180, 48, 1, ['*the price']).box(210, 462, 180, 48, 1, ['*the training']).box(410, 462, 180, 48, 1, ['*a real test'])
})

draw('a3_window', 400, 'Two grids of 8 words. Full attention fills the whole triangle: 36 looks. A window of 3 fills a thin band: 21 looks.', (s) => {
  const grid = (x0, title, ok, c, sum) => {
    s.text(x0 + 124, 30, title, { size: 22, bold: true })
    for (let i = 0; i < 8; i++) for (let j = 0; j <= i; j++) s.box(x0 + j * 31, 48 + i * 31, 27, 27, ok(i, j) ? (i === j ? 2 : c) : 0, [], { r: 4, dash: !ok(i, j) })
    s.text(x0 + 124, 330, sum, { size: 21, bold: true, c })
  }
  grid(30, 'everyone', () => true, 'bad', '36 looks')
  grid(326, 'the last 3 words', (i, j) => i - j < 3, 3, '21 looks')
  s.text(300, 378, 'Text twice as long: 136 looks against 45.', { size: 20.5, bold: true })
})

draw('a3_reach', 400, 'With a window of 3, the last word of layer 3 reads 3 words of layer 2. Those read 5 words of layer 1, and those read 7 words of the text.', (s) => {
  const n = 9, x = (k) => 150 + k * 50, y = (l) => 300 - l * 84
  for (let l = 0; l < 4; l++) {
    const reach = l === 3 ? 1 : 1 + (3 - l) * 2
    s.text(14, y(l) + 27, l ? `layer ${l}` : 'the text', { size: 20, anchor: 'start', bold: true })
    for (let k = 0; k < n; k++) { const on = k >= n - reach; s.box(x(k), y(l), 38, 38, on ? (l === 3 ? 2 : 1) : 0, [], { r: 6, dash: !on }) }
    if (l) for (let k = n - reach; k < n; k++) for (let b = 0; b < 3; b++) s.line(x(k) + 19, y(l) + 40, x(k - b) + 19, y(l - 1) - 2, l === 3 ? 2 : 1)
  }
  s.text(300, 378, 'Three layers, a window of 3: it reaches 7 words.', { size: 21, bold: true })
})

draw('a3_sinks', 400, 'A normal model scores 17.4. With a window of the last 1,024 tokens it scores 509. With the first 4 tokens kept and the last 1,020 tokens it scores 17.8.', (s) => {
  const row = (y, title, parts, score, c) => {
    s.text(14, y, title, { size: 21, bold: true, anchor: 'start' })
    s.box(14, y + 16, 400, 40, 0, [], { r: 5, dash: true })
    parts.forEach(([x, w, k]) => s.box(14 + x, y + 16, w, 40, k, [], { r: 3 }))
    s.box(440, y + 8, 146, 54, c, [`*${score}`], { size: 24, hatch: c === 'bad' })
  }
  s.text(513, 26, 'perplexity', { size: 19.5, c: 'q' })
  row(34, 'look at everything', [[0, 400, 1]], '17.4', 0)
  row(136, 'only the last 1,024', [[200, 200, 1]], '509', 'bad')
  row(238, 'the first 4 and the last 1,020', [[0, 6, 4], [206, 194, 1]], '17.8', 3)
  s.arrow(17, 328, 17, 300, 4).text(32, 336, 'the first 4: only 0.4% of the window', { size: 20, anchor: 'start', c: 4 })
  s.text(300, 380, 'Lower is better. Four words make the difference.', { size: 20.5, bold: true })
})

draw('a3_mix', 400, 'Six layers of Gemma 3. Five are local: each word sees the last 1,024 tokens. One is global: each word sees everything. The pattern then repeats.', (s) => {
  for (let l = 0; l < 6; l++) {
    const y = 14 + (5 - l) * 48, global = l === 5
    s.box(14, y, 400, 36, 0, [], { r: 8 })
    global ? s.box(20, y + 5, 388, 26, 2, [], { r: 6, hatch: true }) : s.box(330, y + 5, 78, 26, 1, [], { r: 6 })
    s.text(432, y + 25, global ? 'global: all' : l === 2 ? 'local: 1,024' : '', { size: 20.5, bold: true, anchor: 'start', c: global ? 2 : 1 })
  }
  s.text(14, 336, 'Most layers read a little. One layer in six', { size: 20.5, anchor: 'start' }).text(14, 364, 'can still look up any old word.', { size: 20.5, anchor: 'start' }).text(14, 392, '128K tokens: 62 GiB becomes 10.4 GiB', { size: 20.5, bold: true, anchor: 'start', c: 3 })
})

draw('a3_scout', 420, 'A small scout scores three words: A gets 2, B gets 0.5 and C gets 4. Only the best two, A and C, are kept. The large attention reads those two and shares its attention 0.4 and 0.6.', (s) => {
  const X = [170, 310, 450], w = ['A', 'B', 'C'], v = [2, 0.5, 4], on = [true, false, true]
  w.forEach((t, k) => s.text(X[k] + 50, 28, `word ${t}`, { size: 21, bold: true, c: on[k] ? 3 : 'q' }))
  s.text(12, 92, '1  scout', { size: 21, bold: true, anchor: 'start' }).text(12, 118, 'quick score', { size: 19.5, anchor: 'start', c: 'q' })
  v.forEach((n, k) => s.box(X[k], 136 - n * 21, 100, n * 21, on[k] ? 3 : 0, [], { r: 4 }).text(X[k] + 50, 162, String(n), { size: 21, bold: true }))
  s.text(12, 214, '2  keep', { size: 21, bold: true, anchor: 'start' }).text(12, 240, 'the best 2', { size: 19.5, anchor: 'start', c: 'q' })
  w.forEach((t, k) => s.box(X[k], 190, 100, 56, on[k] ? 3 : 0, [on[k] ? '*' + t : 'left out'], { dash: !on[k], hatch: on[k] }))
  s.arrow(220, 252, 220, 290, 3, { thick: true }).arrow(500, 252, 500, 290, 3, { thick: true })
  s.text(12, 322, '3  read', { size: 21, bold: true, anchor: 'start' }).text(12, 348, 'large heads', { size: 19.5, anchor: 'start', c: 'q' })
  s.box(170, 296, 100, 62, 2, ['*0.4']).box(450, 296, 100, 62, 2, ['*0.6'])
  s.text(300, 402, 'The large attention never reads word B.', { size: 21, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

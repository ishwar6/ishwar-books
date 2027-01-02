// The whiteboard sketches of DeepSeek Part 11 (the ideas in the models of September to December 2026, and the kernels under them). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p11.mjs   (writes results/sketches_p11.json; build.sh runs it before the assembler)
// Colours: blue = input or the earlier state, orange = the model, green = what is kept or gained, violet = a tool or a helper, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// kind: strips, one above the other (page 1)
draw('d11_prefix', 400, 'Two prompts as strips of pieces. Top: rules, tools, history and a new line at the end. The first three match the last request and are reused; only the new line is computed. Bottom: a clock on line 1 has changed, so the clock, the rules, the tools and the history are all computed again.', (s) => {
  s.text(14, 30, 'the next request, in two orders', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 76, 'the change is at the end', { size: 20, anchor: 'start' })
  ;[[14, 108, 'rules'], [126, 108, 'tools'], [238, 238, 'history']].forEach(([x, w, t]) => s.box(x, 90, w, 54, 3, [t], { size: 20, r: 8 }))
  s.box(480, 90, 106, 54, 'bad', ['clock'], { size: 20, r: 8 })
  s.text(245, 178, 'reused from the cache', { size: 20, c: 3, bold: true }).text(533, 178, 'computed', { size: 20, c: 'bad', bold: true })
  s.line(14, 206, 586, 206, 0, { dash: true })
  s.text(14, 250, 'the same change is at the top', { size: 20, anchor: 'start' })
  ;[[14, 106, 'clock'], [124, 108, 'rules'], [236, 108, 'tools'], [348, 238, 'history']].forEach(([x, w, t]) => s.box(x, 264, w, 54, 'bad', [t], { size: 20, r: 8 }))
  s.text(300, 352, 'all computed again', { size: 20, c: 'bad', bold: true })
  s.text(300, 386, 'a match must start at the first token', { size: 19.5, c: 'q' })
})

// kind: before and after (page 1)
draw('d11_calls', 400, 'Before and after, for six file reads. One call in each turn: six round trips of 7 seconds, 42 seconds in total. Six calls in one turn: one round trip, 12 seconds in total.', (s) => {
  s.text(14, 30, 'six file reads', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 76, 'one call in each turn', { size: 20, anchor: 'start' })
  for (let i = 0; i < 6; i++) s.box(14 + i * 80, 90, 72, 50, i % 2 ? 0 : 1, ['7 s'], { size: 19.5, r: 8 })
  s.text(14, 172, '6 round trips', { size: 20, c: 'q', anchor: 'start' }).text(586, 172, '42 seconds', { size: 22, bold: true, c: 'bad', anchor: 'end' })
  s.line(14, 200, 586, 200, 0, { dash: true })
  s.text(14, 244, 'six calls in one turn', { size: 20, anchor: 'start' })
  s.box(14, 258, 126, 50, 3, ['12 s'], { size: 19.5, r: 8, hatch: true })
  s.text(14, 340, '1 round trip', { size: 20, c: 'q', anchor: 'start' }).text(586, 340, '12 seconds', { size: 22, bold: true, c: 3, anchor: 'end' })
  s.text(300, 382, 'the same six calls written, far less waiting', { size: 19.5, c: 'q' })
})

// kind: a loop (page 1)
draw('d11_loop', 400, 'A loop of four steps. One: the helper takes a picture of the app window. Two: the model decides the next action. Three: the helper clicks or types. Four: the app changes, and the loop starts again.', (s) => {
  s.box(190, 14, 220, 70, 1, ['*1 picture of', '*the window'])
  s.box(380, 160, 206, 70, 2, ['*2 the model', '*decides'])
  s.box(190, 306, 220, 70, 4, ['*3 the helper', '*clicks or types'])
  s.box(14, 160, 206, 70, 0, ['*4 the app', '*changes'])
  s.arrow(414, 56, 480, 154, 0, { bend: -18, thick: true })
  s.arrow(480, 236, 414, 334, 0, { bend: -18, thick: true })
  s.arrow(186, 334, 118, 236, 0, { bend: -18, thick: true })
  s.arrow(118, 154, 186, 56, 0, { bend: -18, thick: true })
  s.text(300, 186, 'only in apps', { size: 19.5, c: 'q' }).text(300, 212, 'you approve', { size: 19.5, c: 'q' })
})

// kind: a grid with a few cells marked, the worked example (page 2)
draw('d11_scan', 430, 'The worked example as a grid of three blocks of four scores. Block 0: 5, 1, 9, 3, the bar is minus infinity, four pass, the bar rises to 5. Block 1: 2, 8, 4, 7, two pass, the bar rises to 8. Block 2: 6, 0, 10, 2, one passes. The answer is 10 and 9.', (s) => {
  s.text(14, 30, 'the best 2 of 12 scores', { size: 22, bold: true, anchor: 'start' })
  s.text(318, 70, 'bar', { size: 19.5, c: 'q' }).text(420, 70, 'pass', { size: 19.5, c: 'q' }).text(530, 70, 'new bar', { size: 19.5, c: 'q' })
  const rows = [[[5, 1, 9, 3], [1, 1, 1, 1], '\u2212\u221e', '4', '5'], [[2, 8, 4, 7], [0, 1, 0, 1], '5', '2', '8'], [[6, 0, 10, 2], [0, 0, 1, 0], '8', '1', '']]
  rows.forEach(([v, on, bar, n, nb], r) => {
    const y = 86 + r * 86
    v.forEach((x, i) => s.box(14 + i * 64, y, 56, 56, on[i] ? 3 : 0, [on[i] ? `*${x}` : String(x)], { r: 8 }))
    s.text(318, y + 36, bar, { size: 22, bold: true, c: 'bad' }).text(420, y + 36, n, { size: 22, bold: true, c: 3 })
    if (nb) s.arrow(456, y + 28, 494, y + 28, 0).text(530, y + 36, nb, { size: 22, bold: true, c: 'bad' })
  })
  s.line(14, 348, 586, 348, 0, { dash: true })
  s.text(14, 396, 'answer', { size: 21, bold: true, anchor: 'start' })
  s.box(120, 362, 150, 54, 3, ['*10 and 9'], { hatch: true })
  s.text(586, 396, 'green = above the bar', { size: 19.5, c: 'q', anchor: 'end' })
})

// kind: bars drawn to scale (page 2). 540 units = 1,000,000 scores.
draw('d11_bars', 360, 'Three bars to scale. Read once: 1,000,000 scores. The proven bound on the work of the small top-k calls: 28,655. What our run measured: 10,815, which is 1.08%.', (s) => {
  s.text(14, 30, 'one million scores, k = 512', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 74, 'read once', { size: 20, anchor: 'start' })
  s.box(14, 84, 540, 44, 1, ['*1,000,000'])
  s.text(14, 168, 'bound on the small top-k calls', { size: 20, anchor: 'start' })
  s.box(14, 178, 15.5, 44, 'bad', [], { r: 4 }).text(42, 208, '28,655', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.text(14, 262, 'measured in our run', { size: 20, anchor: 'start' })
  s.box(14, 272, 6, 44, 3, [], { r: 2, hatch: true }).text(34, 302, '10,815, which is 1.08%', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.text(586, 346, 'bars to scale', { size: 19.5, c: 'q', anchor: 'end' })
})

// kind: a fan-in, or tree (page 2)
draw('d11_fold', 436, 'Two small trees. Top: with the ReLU, one key meets 64 query heads, so 64 dot products. Bottom: without the ReLU, the 64 heads fold into one query first, and the key meets it once, so 1 dot product.', (s) => {
  s.text(14, 30, 'with the ReLU', { size: 21, bold: true, anchor: 'start' })
  ;[0, 1, 2].forEach((i) => { s.box(14, 48 + i * 44, 120, 36, 2, [i === 2 ? 'head 64' : `head ${i + 1}`], { size: 19.5, r: 8 }); s.arrow(138, 66 + i * 44, 300, 106, 0) })
  s.box(304, 78, 110, 56, 1, ['*one key'])
  s.text(586, 100, '64 dot', { size: 21, bold: true, c: 'bad', anchor: 'end' }).text(586, 128, 'products', { size: 21, bold: true, c: 'bad', anchor: 'end' })
  s.line(14, 206, 586, 206, 0, { dash: true })
  s.text(14, 244, 'without it: fold first', { size: 21, bold: true, anchor: 'start' })
  ;[0, 1, 2].forEach((i) => { s.box(14, 262 + i * 44, 120, 36, 2, [i === 2 ? 'head 64' : `head ${i + 1}`], { size: 19.5, r: 8 }); s.arrow(138, 280 + i * 44, 176, 320, 0) })
  s.box(180, 292, 108, 56, 3, ['*one', '*query'], { hatch: true })
  s.arrow(292, 320, 330, 320, 0, { thick: true })
  s.box(334, 292, 110, 56, 1, ['*one key'])
  s.text(586, 314, '1 dot', { size: 21, bold: true, c: 3, anchor: 'end' }).text(586, 342, 'product', { size: 21, bold: true, c: 3, anchor: 'end' })
  s.text(300, 420, 'in a small test it still finds 77.1% of the top 512', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p11.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

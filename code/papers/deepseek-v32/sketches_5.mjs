// Whiteboard sketches of Part 5. Usage: node code/papers/deepseek-v32/sketches_5.mjs   (writes results/sketches_5.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk5_ladder', 372, 'Rating gaps as chances, if there are no draws. Equal ratings mean 50 wins in 100 games, a gap of 100 means 64, 200 means 76, and 400 means 91.', (s) => {
  s.text(16, 34, 'rating gap', { size: 21, bold: true, anchor: 'start' }).text(150, 34, 'wins in 100 games, no draws', { size: 21, bold: true, anchor: 'start', c: 1 })
  const r = [[0, 50], [100, 64], [200, 76], [400, 91]]
  r.forEach(([g, w], i) => {
    const y = 58 + i * 76
    s.text(70, y + 33, String(g), { size: 25, bold: true })
    s.box(150, y, w * 4.2, 50, 1, [], { r: 4, hatch: i === 0 }).text(150 + w * 2.1, y + 33, String(w), { size: 24, bold: true })
    s.box(150 + w * 4.2, y, (100 - w) * 4.2, 50, 2, [], { r: 4 })
  })
  s.text(360, 362, 'blue: the higher rating wins', { size: 20, c: 1 })
})
draw('rk5_phases', 392, 'Two jobs. In prefill, a prompt of many tokens goes through the model at once. In decoding, one new token is written at a time, and each one looks back at everything before it.', (s) => {
  s.text(16, 34, 'prefill: read the prompt, all at once', { size: 22, bold: true, anchor: 'start', c: 1 })
  'why is long text so slow'.split(' ').forEach((w, i) => s.box(16 + i * 96, 54, 86, 50, 1, [w]))
  s.arrow(300, 112, 300, 150, 1, { thick: true }).text(320, 140, 'one pass', { size: 20, anchor: 'start' })
  s.text(16, 200, 'decoding: write the answer, one by one', { size: 22, bold: true, anchor: 'start', c: 2 })
  const a = ['each', 'token', 'looks', 'back']
  a.forEach((w, i) => { s.box(16 + i * 148, 250, 104, 54, i === 3 ? 2 : 0, [w], { hatch: i === 3 }); if (i) s.arrow(16 + i * 148 - 40, 277, 16 + i * 148 - 6, 277, 2) })
  s.arrow(510, 312, 70, 314, 2, { bend: -52, dash: true }).text(300, 380, 'each new word looks back at all', { size: 20 })
})
draw('rk5_bill', 330, 'How a rent becomes the cost of a million tokens. One GPU costs 2 dollars an hour. In that hour it writes 8 million tokens at 2,230 tokens a second. So a million tokens cost 25 cents.', (s) => {
  s.box(14, 50, 168, 104, 2, ['*2 dollars', '1 GPU, 1 hour'])
  s.text(214, 112, '÷', { size: 40, bold: true })
  s.box(246, 50, 168, 104, 1, ['*8 million', 'tokens an hour'])
  s.text(442, 112, '=', { size: 40, bold: true })
  s.box(470, 50, 118, 104, 3, ['*$0.25', 'a million'], { hatch: true })
  s.arrow(330, 226, 330, 162, 1, { thick: true }).box(176, 230, 308, 76, 0, ['2,230 tokens a second', '× 3,600 seconds'])
  s.text(16, 30, 'V3.2, decoding, the last of 131,072 tokens', { size: 20, anchor: 'start', c: 'q' })
})
fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

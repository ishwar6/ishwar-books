// The whiteboard sketches of DeepSeek Part 9 (DeepInfer). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p9.mjs   (writes results/sketches_p9.json; build.sh runs it before the assembler)
// Colours: blue = decode or stored blocks, orange = prefill or guesses, green = the answer, violet = experts, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a path: the map of the page
draw('d9_map', 560, 'The path of the page. One: what was released. Two: one request through the engine. Three: a vote keeps every step pure. Four: 890 bytes for each token. Five: the busy expert gets copies. On the next page: DSpark, the cache store, and the comparison with vLLM and SGLang.', (s) => {
  const rows = [['What was released', 'one model, no web server'], ['One request, six stops', 'a C++ loop in each process'], ['A vote keeps steps pure', 'all prefill or all decode'], ['890 bytes for each token', '4 of 40 layers store'], ['The busy expert gets copies', 'no GPU falls behind']]
  rows.forEach(([a, b], i) => {
    const y = 14 + i * 84
    s.circle(34, y + 30, 40, i === 3 ? 3 : 0, String(i + 1)).text(76, y + 25, a, { size: 22, bold: true, anchor: 'start' }).text(76, y + 52, b, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(34, y + 54, 34, y + 90, 0)
  })
  s.box(420, 262, 166, 62, 3, ['*890 B'], { hatch: true, size: 24 })
  s.line(10, 440, 590, 440, 0, { dash: true })
  s.text(10, 472, 'next page', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 488, 180, 56, 2, ['*DSpark']).box(210, 488, 180, 56, 1, ['*cache store']).box(410, 488, 180, 56, 4, ['*side by side'])
})

// 2. before and after: a mixed step and pure steps
draw('d9_mix', 430, 'Two ways to fill steps. vLLM: one step can hold a slice of a new prompt and the next tokens of running requests. DeepInfer: a step is all decode or all prefill.', (s) => {
  s.text(14, 30, 'vLLM: one step can mix', { size: 22, bold: true, anchor: 'start' })
  for (let k = 0; k < 3; k++) {
    const x = 14 + k * 194
    s.box(x, 46, 100, 62, 1, ['decode']).box(x + 100, 46, 82, 62, 2, ['prefill'])
    s.text(x + 91, 136, `step ${k + 1}`, { size: 19.5, c: 'q' })
  }
  s.line(14, 164, 586, 164, 0, { dash: true })
  s.text(14, 204, 'DeepInfer: a step is pure', { size: 22, bold: true, anchor: 'start', c: 3 })
  ;['decode', 'decode', 'prefill', 'decode'].forEach((t, k) => {
    const x = 14 + k * 146
    s.box(x, 222, 134, 62, t === 'prefill' ? 2 : 1, [t === 'prefill' ? '*prefill' : 'decode'], { hatch: t === 'prefill' })
    s.text(x + 67, 312, `step ${k + 1}`, { size: 19.5, c: 'q' })
  })
  s.arrow(373, 370, 373, 322, 2).text(373, 396, 'only after a vote', { size: 20, bold: true, c: 2 })
  s.text(14, 396, 'every GPU: the same kind', { size: 20, anchor: 'start' })
})

// 3. a zoom-in: the request, one block, one token
draw('d9_zoom', 470, 'A zoom in three levels. The request of 131,072 tokens is 1,024 blocks. One block is 128 tokens in 113,920 bytes. One token is 890 bytes: 178, 178, 178 and 356 for the four owner layers.', (s) => {
  s.text(14, 30, 'the request: 131,072 tokens', { size: 22, bold: true, anchor: 'start' })
  for (let k = 0; k < 16; k++) s.box(14 + k * 36, 44, 30, 40, k === 5 ? 3 : 1, [], { r: 4 })
  s.text(586, 110, '1,024 blocks', { size: 20, anchor: 'end', c: 'q' })
  s.line(194, 86, 150, 152, 3).line(224, 86, 540, 150, 3)
  s.text(14, 134, 'one block', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.box(60, 154, 480, 62, 3, ['*128 tokens', '~113,920 bytes'])
  for (let k = 1; k < 12; k++) s.line(60 + k * 40, 156, 60 + k * 40, 168, 3)
  s.line(124, 218, 140, 302, 2).line(140, 218, 540, 300, 2)
  s.text(14, 264, 'one token', { size: 21, bold: true, anchor: 'start', c: 2 })
  ;[['layer 2', '178'], ['layer 8', '178'], ['layer 14', '178'], ['layer 20', '356']].forEach(([a, b], k) => {
    const x = [60, 144, 228, 312][k], w = k === 3 ? 228 : 78
    s.box(x, 304, w, 62, k === 3 ? 4 : 1, [`*${b}`]).text(x + w / 2, 392, a, { size: 19.5, c: 'q' })
  })
  s.box(190, 408, 220, 52, 3, ['*890 bytes'], { hatch: true, size: 23 })
})

// 4. a number line: the ring of 144 places
draw('d9_ring', 330, 'A number line from 0 to 144. The first 16 places are spare, for going back after a wrong guess. The other 128 places are the sliding window. The newest token is at the right end.', (s) => {
  s.text(300, 30, 'one ring of one layer: 144 places', { size: 22, bold: true })
  const x0 = 30, x1 = 570, y = 130, at = (v) => x0 + (v / 144) * (x1 - x0)
  s.box(at(0), y - 36, at(16) - at(0), 72, 2, []).box(at(16), y - 36, at(144) - at(16), 72, 1, ['*128: the window'], { hatch: true })
  s.line(x0, y + 60, x1, y + 60, 0, { thick: true })
  ;[0, 16, 144].forEach((v) => s.line(at(v), y + 50, at(v), y + 70, 0).text(at(v), y + 96, String(v), { size: 20 }))
  s.text(at(8), y - 52, '16', { size: 21, bold: true, c: 2 })
  s.arrow(120, 280, at(8), y + 108, 2, { bend: -18 }).text(126, 300, 'spare: go back when a guess is wrong', { size: 20, anchor: 'start', c: 2 })
  s.text(570, 62, 'newest token', { size: 19.5, anchor: 'end', c: 'q' }).arrow(560, 68, 566, 90, 0)
})

// 5. a funnel: the guesses that are checked
draw('d9_funnel', 440, 'A funnel. At the top, 20 guessed tokens from 4 requests. In the middle, the 12 most likely guesses are checked. At the bottom, 9.69 of them are expected to survive.', (s) => {
  s.text(300, 30, '4 requests, 5 guesses each', { size: 22, bold: true })
  s.shape([[40, 50], [560, 50], [470, 150], [130, 150]], 2).text(300, 110, '20 guessed tokens', { size: 22, bold: true })
  s.shape([[130, 162], [470, 162], [400, 262], [200, 262]], 1).text(300, 208, '12 are checked', { size: 22, bold: true }).text(300, 236, 'the most likely first', { size: 19.5, c: 'q' })
  s.box(200, 276, 200, 70, 3, ['*9.69 survive', '~expected'], { hatch: true })
  s.text(590, 252, '8 skipped', { size: 20, bold: true, c: 'bad', anchor: 'end' }).arrow(440, 208, 520, 232, 'bad')
  s.text(300, 386, 'plus 4 real tokens, one for each request:', { size: 20 }).text(300, 416, '16 tokens in the pass', { size: 21, bold: true })
})

// 6. a balance: what you get and what you must add
draw('d9_balance', 450, 'A balance with two pans. Left, what DeepInfer gives: a C++ scheduler, the 890-byte cache, expert balancing and DSpark. Right, what you must add: a server, a KV store, load balancers and the transfer from prefill to decode.', (s) => {
  s.line(300, 60, 300, 400, 0, { thick: true }).line(70, 96, 530, 76, 0, { thick: true }).shape([[240, 400], [360, 400], [300, 368]], 0)
  s.text(150, 40, 'DeepInfer gives', { size: 22, bold: true, c: 3 }).text(450, 40, 'you must add', { size: 22, bold: true, c: 'bad' })
  s.line(150, 92, 150, 118, 0).line(450, 80, 450, 106, 0)
  ;['C++ scheduler', '890-byte cache', 'expert copies', 'DSpark checks'].forEach((t, k) => s.box(30, 120 + k * 56, 240, 48, 3, [t]))
  ;['a server', 'a KV store', 'load balancers', 'P to D transfer'].forEach((t, k) => s.box(330, 108 + k * 56, 240, 48, 'bad', [t]))
  s.text(300, 436, 'hard to design on the left, a service on the right', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p9.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

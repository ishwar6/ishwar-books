// The whiteboard sketches of part6.md (the six maths pages). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p6.mjs   (writes results/sketches_p6.json; build.sh runs it before the assembler)
// Colours: orange = query, blue = keys, violet = values, green = the share or the answer, red = a problem.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const range = (n) => [...Array(n).keys()]

// ------------------------------------------------------------------------------- page 1
draw('m_path', 506, 'Six pages. One: scores and softmax. Two: root d and the backward pass. Three: position. Four: memory and low rank. Five: work, windows and blocks. Six: linear memory.', (s) => {
  const row = (i, title, sub) => {
    const y = 8 + i * 82
    s.circle(28, y + 32, 40, i ? 0 : 3, String(i + 1)).text(186, y + 27, title, { size: 22, bold: true, anchor: 'start', c: i ? undefined : 3 }).text(186, y + 54, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 5) s.arrow(28, y + 56, 28, y + 90, 0)
    return y
  }
  let y = row(0, 'Scores and softmax', 'you are here: a match becomes a share')
  ;[46, 12, 24, 12].forEach((h, k) => s.box(74 + k * 24, y + 56 - h, 18, h, 3, [], { r: 3 }))
  y = row(1, '√d and the backward pass', 'how the layer learns')
  s.arrow(74, y + 20, 166, y + 20, 0).arrow(166, y + 46, 74, y + 46, 3, { thick: true })
  y = row(2, 'Position', 'arrows that turn')
  s.circle(118, y + 32, 56, 0).arrow(118, y + 32, 140, y + 20, 2).arrow(118, y + 32, 118, y + 8, 1)
  y = row(3, 'Memory and low rank', 'count the bytes, then store less')
  ;[60, 30, 14].forEach((w, k) => s.box(74, y + 4 + k * 20, w, 15, 1, [], { r: 3 }))
  y = row(4, 'Work, windows and blocks', 'count the multiplications')
  range(4).forEach((r) => range(r + 1).forEach((k) => s.box(86 + k * 15, y + 2 + r * 15, 12, 12, 2, [], { r: 3 })))
  y = row(5, 'Linear memory', 'the whole past in one matrix')
  s.box(90, y + 6, 54, 54, 4, ['*S'])
})

draw('m_dot', 262, 'Three pairs of arrows. Same direction: a large score. Right angle: score 0. Opposite directions: a negative score.', (s) => {
  const pair = (x, kx, ky, a, b, c) => { s.arrow(x, 130, x + 62, 130 - 62, 2, { thick: true }).arrow(x, 130, x + kx, 130 + ky, 1, { thick: true }); s.text(x + (c === 'bad' ? 8 : 20), 206, a, { size: 21, bold: true, c }).text(x + (c === 'bad' ? 8 : 20), 234, b, { size: 19.5, c: 'q' }) }
  pair(70, 80, -44, 'large score', 'small angle', 3)
  pair(270, 58, 58, 'score 0', 'right angle', 'q')
  pair(490, -62, 46, 'below 0', 'opposite', 'bad')
  s.text(300, 30, 'query', { size: 20, bold: true, c: 2, anchor: 'end' }).text(316, 30, 'and', { size: 20, anchor: 'start' }).text(362, 30, 'key', { size: 20, bold: true, c: 1, anchor: 'start' })
})

draw('m_grid', 380, 'The query of it, 2 2 0 0, times the column of cat, 1 1 0 0, gives 4. The same row gives 0 for sat, 2 for mat and 0 for it.', (s) => {
  const K = [[1, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], Q = [[2, 2, 0, 0], [0, 1, 0, 2]], G = [[4, 0, 2, 0], [1, 0, 2, 0]]
  ;['cat', 'sat', 'mat', 'it'].forEach((w, j) => s.text(305 + j * 66, 26, w, { size: 20, bold: true, c: 1 }))
  K.forEach((r, i) => r.forEach((v, j) => s.box(276 + j * 66, 38 + i * 42, 58, 36, j ? 0 : 1, [String(v)], { r: 7 })))
  Q.forEach((r, i) => r.forEach((v, j) => s.box(20 + j * 56, 232 + i * 44, 48, 38, i ? 0 : 2, [String(v)], { r: 7 })))
  G.forEach((r, i) => r.forEach((v, j) => s.box(276 + j * 66, 232 + i * 44, 58, 38, i || j ? 0 : 3, [`${i || j ? '' : '*'}${v}`], { r: 7, hatch: !i && !j })))
  s.text(130, 120, 'K, turned', { size: 21, bold: true, c: 1 }).arrow(186, 114, 262, 114, 1).text(130, 214, 'Q', { size: 21, bold: true, c: 2 })
  s.text(560, 256, '', {}).text(300, 356, '2 × 1 + 2 × 1 + 0 × 0 + 0 × 0 = 4', { size: 21, bold: true, c: 3 })
})

draw('m_jac', 322, 'Push the score of cat. Its share grows with slope 0.238. Sat loses 0.050, mat loses 0.137 and it loses 0.050. Together that is 0.', (s) => {
  const v = [0.238, -0.05, -0.137, -0.05], y0 = 190
  s.text(300, 28, 'push the score of “cat” up', { size: 21, bold: true })
  s.line(30, y0, 570, y0, 0)
  ;['cat', 'sat', 'mat', 'it'].forEach((w, k) => {
    const x = 52 + k * 132, h = Math.abs(v[k]) * 440
    s.box(x, v[k] > 0 ? y0 - h : y0, 96, h, v[k] > 0 ? 3 : 'bad', [], { r: 4, hatch: true })
    s.text(x + 48, v[k] > 0 ? y0 - h - 12 : y0 + h + 26, `${v[k] > 0 ? '+' : '−'}${Math.abs(v[k]).toFixed(3)}`, { size: 20, bold: true, c: v[k] > 0 ? 3 : 'bad' })
    s.text(x + 48, v[k] > 0 ? y0 + 26 : y0 - 12, w, { size: 20 })
  })
  s.text(300, 306, 'the gain and the three losses add up to 0', { size: 20 })
})

draw('m_mask', 372, 'Shares 0.2, 0.5, 0.3. Hide B, and A and C become 0.4 and 0.6. If a first word holds 0.9 and is hidden, all the others become ten times larger.', (s) => {
  const bar = (y, parts) => { let x = 24; for (const [w, c, t, o] of parts) { s.box(x, y, w * 552 - 4, 44, c, [t], { r: 6, ...o }); x += w * 552 } }
  s.text(24, 26, 'hide B: the rest is divided by 0.5', { size: 20, bold: true, anchor: 'start' })
  bar(38, [[0.2, 3, 'A 0.2'], [0.5, 'bad', 'B 0.5', { hatch: true }], [0.3, 1, 'C 0.3']])
  s.arrow(300, 86, 300, 110, 0)
  bar(114, [[0.4, 3, 'A 0.4'], [0.6, 1, 'C 0.6']])
  s.line(24, 180, 576, 180, 0, { dash: true })
  s.text(24, 216, 'hide a first word that holds 0.9', { size: 20, bold: true, anchor: 'start' })
  bar(228, [[0.9, 'bad', 'first word 0.9', { hatch: true }], [0.1, 3, '0.1']])
  s.arrow(545, 276, 420, 306, 3)
  bar(310, [[1, 3, '*every other share: 10 times larger']])
})

// ------------------------------------------------------------------------------- page 2
draw('m_walk', 330, 'A random walk of 64 steps stays inside a band that grows like the square root. After 16 steps the spread is 4, after 64 steps it is 8.', (s) => {
  const X = (t) => 60 + t * 6.6, y0 = 160, k = 13; let seed = 11, p = 0
  const pts = [[X(0), y0]]
  for (let t = 1; t <= 64; t++) { seed = (seed * 1103515245 + 12345) % 2147483648; p += (seed >> 12) & 1 ? 1 : -1; pts.push([X(t), y0 - p * k]) }
  s.arrow(40, y0, 540, y0, 0)
  for (const g of [1, -1]) s.curve(range(17).map((i) => [X(i * 4), y0 - g * Math.sqrt(i * 4) * k]), 3, { thick: true })
  s.curve(pts, 2)
  for (const [t, v] of [[16, 4], [64, 8]]) s.line(X(t), y0 - v * k, X(t), y0 + v * k, 'q', { dash: true }).text(X(t) + (t > 20 ? 0 : 0), y0 + v * k + 28, `${t} steps`, { size: 20 }).text(X(t) + (t > 20 ? 14 : 0), y0 - v * k - 14, `±${v}`, { size: 22, bold: true, c: 3 })
  s.text(64, 322, 'four times the steps, twice the spread', { size: 20, bold: true, anchor: 'start' })
})

draw('m_flat', 340, 'The share of the first of two words against the gap between the scores. In the middle the slope is 0.25. At a gap of 4 it is 0.018, and the curve is flat.', (s) => {
  const X = (g) => 300 + g * 33, Y = (a) => 260 - a * 200, f = (g) => 1 / (1 + Math.exp(-g))
  s.arrow(24, 260, 584, 260, 0).line(30, 60, 570, 60, 'q', { dash: true })
  s.curve(range(33).map((i) => [X(i / 2 - 8), Y(f(i / 2 - 8))]), 3, { thick: true })
  s.line(X(-1.6), Y(0.5 - 0.4), X(1.6), Y(0.5 + 0.4), 2, { thick: true }).text(X(1.2), Y(0.45), 'slope 0.25: learns', { size: 20, bold: true, c: 2, anchor: 'start' })
  s.line(X(3), Y(f(4) - 0.018), X(6.5), Y(f(4) + 0.045), 'bad', { thick: true }).text(X(4.6), 30, 'gap 4: slope 0.018', { size: 20, bold: true, c: 'bad' })
  s.text(40, 50, 'share 1', { size: 19.5, anchor: 'start', c: 'q' }).text(300, 292, 'gap 0', { size: 20 }).text(X(-6.4), 292, 'far behind', { size: 20 }).text(X(6.4), 292, 'far ahead', { size: 20 })
  s.text(300, 328, 'a push at the flat ends changes nothing', { size: 20, c: 'q' })
})

draw('m_chain', 400, 'Forward: X gives Q, K and V. Q and K give the scores G, then the shares A. A and V give Z, then Y. The signal goes back over the same road, and at each product it is multiplied by the other factor.', (s) => {
  const B = (x, y, c, t) => s.box(x, y, 56, 46, c, [`*${t}`])
  B(16, 92, 0, 'X'); B(126, 24, 2, 'Q'); B(126, 92, 1, 'K'); B(126, 160, 4, 'V'); B(246, 58, 0, 'G'); B(346, 58, 3, 'A'); B(446, 92, 3, 'Z'); B(534, 92, 0, 'Y')
  s.arrow(74, 104, 122, 52, 0).arrow(76, 115, 122, 115, 0).arrow(74, 126, 122, 180, 0)
  s.arrow(186, 50, 242, 74, 0).arrow(186, 112, 242, 90, 0).arrow(306, 81, 342, 81, 0).arrow(406, 84, 442, 104, 0).arrow(186, 184, 442, 124, 0).arrow(506, 115, 530, 115, 0)
  s.text(324, 48, 'softmax', { size: 19.5, c: 'q' })
  s.line(16, 226, 584, 226, 0, { dash: true }).text(584, 254, 'the signal goes back', { size: 20, bold: true, c: 3, anchor: 'end' })
  const S = [[534, 'Y'], [420, 'Z'], [306, 'A'], [180, 'G'], [56, 'Q']]
  S.forEach(([x, t]) => s.box(x - 8, 284, 56, 46, 3, [`*${t}`]))
  ;[['× Wᵀ'], ['× Vᵀ'], ['share × (value', '− average)'], ['× K', '÷ √d']].forEach((t, i) => { const a = S[i][0] - 12, b = S[i + 1][0] + 52; s.arrow(a, 307, b, 307, 3, { thick: true }); t.forEach((l, k) => s.text((a + b) / 2, 352 + k * 26, l, { size: 19.5 })) })
})

draw('m_credit', 306, 'Word 1 has the signal 2 and word 2 has the signal 4. The average, weighted by the shares, is 2.66. Word 1 is below it, so its score goes up. Word 2 is above it, so its score goes down.', (s) => {
  const X = (v) => 60 + (v - 1.2) * 150
  s.text(300, 28, 'how much each word raises the loss', { size: 20, bold: true })
  s.arrow(40, 140, 570, 140, 0)
  s.circle(X(2), 140, 40, 1, '2').circle(X(4), 140, 40, 1, '4')
  s.line(X(2.66), 70, X(2.66), 182, 3, { dash: true, thick: true }).text(X(2.66), 62, 'average 2.66', { size: 20, bold: true, c: 3 })
  s.text(X(2), 108, 'word 1', { size: 20, anchor: 'end' }).text(X(4), 108, 'word 2', { size: 20 })
  s.arrow(X(2.62), 196, X(2), 196, 3, { thick: true }).arrow(X(2.7), 196, X(4), 196, 'bad', { thick: true })
  s.text(X(2), 232, 'below average', { size: 20 }).text(X(2), 260, 'score goes up', { size: 20, bold: true, c: 3 })
  s.text(X(4) - 10, 232, 'above average', { size: 20 }).text(X(4) - 10, 260, 'score goes down', { size: 20, bold: true, c: 'bad' })
  s.text(300, 296, 'signal = share × (value − average)', { size: 19.5, c: 'q' })
})

// ------------------------------------------------------------------------------- page 3
const hand = (s, x, y, r, deg, c) => s.arrow(x, y, x + r * Math.cos(deg * Math.PI / 180), y - r * Math.sin(deg * Math.PI / 180), c, { thick: true })
draw('m_clock', 320, 'Two clocks. At places 1 and 3, the key points to 30 degrees and the query to 90. At places 7 and 9, they point to 210 and 270. The angle between them is 60 degrees both times, and the score is 0.5.', (s) => {
  ;[[150, 30, 90, 'places 1 and 3'], [450, 210, 270, 'places 7 and 9']].forEach(([x, a, b, t]) => {
    s.text(x, 28, t, { size: 21, bold: true }).circle(x, 150, 200, 0)
    s.shape([[x, 150], ...range(7).map((i) => { const q = (a + (b - a) * i / 6) * Math.PI / 180; return [x + 52 * Math.cos(q), 150 - 52 * Math.sin(q)] })], 3)
    hand(s, x, 150, 90, a, 1); hand(s, x, 150, 90, b, 2)
    const m = (a + b) / 2 * Math.PI / 180; s.text(x + 76 * Math.cos(m), 157 - 76 * Math.sin(m), '60°', { size: 20, bold: true, c: 3 })
  })
  s.text(300, 142, 'query', { size: 20, bold: true, c: 2 }).text(300, 170, 'key', { size: 20, bold: true, c: 1 })
  s.text(300, 300, 'the same angle, so the same score: 0.5', { size: 21, bold: true })
})

draw('m_speeds', 330, 'Three waves, not to scale. Pair 1 repeats after 6.28 words, pair 33 after 628 words and pair 64 after 54,410 words.', (s) => {
  ;[[14, 'pair 1', '6.28 words', 2], [3.2, 'pair 33', '628 words', 3], [0.7, 'pair 64', '54,410 words', 1]].forEach(([n, a, b, c], i) => {
    const y = 52 + i * 92
    s.text(14, y - 2, a, { size: 21, bold: true, anchor: 'start', c }).text(14, y + 24, b, { size: 19.5, anchor: 'start', c: 'q' })
    const N = Math.max(40, Math.round(n * 10)); s.curve(range(N + 1).map((k) => [150 + k / N * 436, y + 4 - 28 * Math.cos(2 * Math.PI * n * k / N)]), c, { thick: true })
  })
  s.text(368, 318, 'the text (not to scale)', { size: 19.5, c: 'q' })
})

draw('m_ramp', 350, 'For 64 pairs: the first 17 keep their speed, the next 24 are blended, and the last 23 become four times slower.', (s) => {
  const X = (r) => 40 + (r - 1) * 8.4, Y = (v) => 250 - v * 170, rho = (r) => Math.min(1, Math.max(0, (326 * 10 ** (-(r - 1) / 16) - 1) / 31))
  s.box(X(1) - 6, 62, X(17.5) - X(1) + 2, 188, 3, [], { r: 6 }).box(X(17.5), 62, X(41.5) - X(17.5) - 4, 188, 0, [], { r: 6 }).box(X(41.5), 62, X(64) - X(41.5) + 6, 188, 2, [], { r: 6 })
  s.curve([[X(1), Y(1)], [X(9), Y(1)], [X(17), Y(1)]], 3, { thick: true }).curve(range(25).map((i) => [X(17 + i), Y(rho(17 + i))]), 3, { thick: true }).curve([[X(41), Y(0) - 2], [X(52), Y(0) - 2], [X(64), Y(0) - 2]], 3, { thick: true })
  s.text((X(1) + X(17)) / 2, 40, 'keep', { size: 21, bold: true, c: 3 }).text((X(17) + X(41)) / 2, 40, 'blend', { size: 21, bold: true }).text((X(41) + X(64)) / 2, 40, '4 times slower', { size: 21, bold: true, c: 2 })
  s.text((X(1) + X(17)) / 2, 282, '17 pairs', { size: 20 }).text((X(17) + X(41)) / 2, 282, '24 pairs', { size: 20 }).text((X(41) + X(64)) / 2, 282, '23 pairs', { size: 20 })
  s.arrow(40, 308, 560, 308, 0).text(40, 338, 'fast pairs', { size: 19.5, c: 'q', anchor: 'start' }).text(560, 338, 'slow pairs', { size: 19.5, c: 'q', anchor: 'end' })
})

draw('m_alibi', 300, 'Points taken off: 0, one half and 1 for the distances 0, 1 and 2. After softmax, the shares are 0.506, 0.307 and 0.186.', (s) => {
  s.text(140, 28, 'points taken off', { size: 20, bold: true }).text(460, 28, 'shares', { size: 20, bold: true, c: 3 })
  s.line(36, 70, 250, 70, 0)
  ;['0', '−½', '−1'].forEach((t, k) => { const x = 60 + k * 76, h = k * 62; if (k) s.box(x - 20, 70, 42, h, 'bad', [], { r: 4, hatch: true }); s.text(x, 70 + h + 28, t, { size: 20, bold: true, c: 'bad' }) })
  s.arrow(266, 140, 336, 140, 3, { thick: true }).text(300, 122, 'softmax', { size: 19.5, c: 'q' })
  s.line(356, 230, 584, 230, 0)
  ;[0.506, 0.307, 0.186].forEach((v, k) => { const x = 372 + k * 74; s.box(x, 230 - v * 320, 54, v * 320, 3, [], { r: 4, hatch: true }).text(x + 27, 230 - v * 320 - 10, v.toFixed(3), { size: 20, bold: true }) })
  for (const x0 of [60, 399]) range(3).forEach((k) => s.text(x0 + k * (x0 < 100 ? 76 : 74), 258, String(k), { size: 20 }))
  s.text(300, 290, 'distance between the two words', { size: 19.5, c: 'q' })
})

draw('m_clash', 360, 'In the middle of the product stands a turn that is new for every stored word, so the matrix cannot move to the query. The way out: a content part without a turn, plus a small position part.', (s) => {
  s.text(20, 28, 'the turn blocks the way', { size: 21, bold: true, c: 'bad', anchor: 'start' })
  s.box(20, 46, 100, 54, 2, ['*query']).box(160, 46, 130, 54, 'bad', ['*turn j'], { hatch: true }).box(330, 46, 110, 54, 1, ['*matrix']).box(480, 46, 100, 54, 1, ['*note j'])
  for (const x of [140, 310, 460]) s.text(x, 80, '·', { size: 30, bold: true })
  s.arrow(384, 106, 236, 128, 'bad', { dash: true }).cross(226, 132, 9).text(404, 138, 'cannot pass', { size: 20, anchor: 'start' })
  s.line(20, 168, 580, 168, 0, { dash: true }).text(20, 204, 'the way out: two scores, added', { size: 21, bold: true, c: 3, anchor: 'start' })
  s.box(20, 222, 180, 54, 2, ['*matrix · query']).box(230, 222, 100, 54, 1, ['*note j']).text(215, 256, '·', { size: 30, bold: true }).text(176, 306, 'content, no turn', { size: 20, c: 'q' })
  s.text(354, 258, '+', { size: 28, bold: true }).box(378, 222, 92, 54, 2, ['*query'], { dash: true }).box(492, 222, 92, 54, 1, ['*key j'], { dash: true }).text(481, 256, '·', { size: 30, bold: true }).text(481, 306, 'position, small', { size: 20, c: 'q' })
  s.text(300, 346, 'both are divided by the same root', { size: 19.5, c: 'q' })
})

// ------------------------------------------------------------------------------- page 4
draw('m_store', 384, 'A toy layer with 8 heads of 4 numbers. MHA stores 64 numbers for a word, GQA with 2 pairs 16, MQA 8. MLA stores one note and a position key.', (s) => {
  const cells = (y, n) => { range(n).forEach((k) => s.box(92 + k * 24, y, 20, 24, 1, [], { r: 3 })); range(n).forEach((k) => s.box(92 + k * 24, y + 28, 20, 24, 4, [], { r: 3 })) }
  const row = (y, a, b, c) => s.text(14, y + 34, a, { size: 21, bold: true, anchor: 'start' }).text(584, y + 22, b, { size: 20, bold: true, anchor: 'end' }).text(584, y + 48, c, { size: 19.5, c: 'q', anchor: 'end' })
  s.text(188, 24, 'keys', { size: 20, bold: true, c: 1, anchor: 'end' }).text(200, 24, 'and', { size: 20, anchor: 'start' }).text(242, 24, 'values of one word', { size: 20, bold: true, c: 4, anchor: 'start' })
  row(44, 'MHA', '64 numbers', 'a pair for each head'); cells(44, 8)
  row(128, 'GQA', '16 numbers', 'a pair for each group'); cells(128, 2)
  row(212, 'MQA', '8 numbers', 'one pair for all'); cells(212, 1)
  row(296, 'MLA', 'note + position key', 'opened by matrices'); s.box(92, 302, 110, 44, 3, ['*note']).box(210, 302, 50, 44, 2, ['pos'])
})

draw('m_svd', 356, 'Two words as the points (3, 0) and (4, 5). Both are projected onto the line through (1, 1), at (1.5, 1.5) and (4.5, 4.5). One number for each word keeps 90 percent.', (s) => {
  const P = (x, y) => [50 + x * 54, 316 - y * 54]
  s.arrow(...P(0, 0), ...P(5.6, 0), 0).arrow(...P(0, 0), ...P(0, 5.6), 0).line(...P(0, 0), ...P(5.5, 5.5), 3, { thick: true })
  for (const [x, y, m, t, dx, dy, an] of [[3, 0, 1.5, 'word 1', 14, -16, 'start'], [4, 5, 4.5, 'word 2', -16, 0, 'end']]) {
    s.line(...P(x, y), ...P(m, m), 'bad', { dash: true }); const [a, b] = P(x, y), [c, d] = P(m, m)
    s.circle(a, b, 20, 1).circle(c, d, 16, 3).text(a + dx, b + dy, t, { size: 20, bold: true, c: 1, anchor: an })
  }
  s.text(366, 60, 'the shared row', { size: 20, bold: true, c: 3, anchor: 'start' }).text(366, 86, 'is the line', { size: 20, anchor: 'start' })
  s.text(366, 142, 'the note of a word', { size: 20, bold: true, c: 3, anchor: 'start' }).text(366, 168, 'is its place on it', { size: 20, anchor: 'start' })
  s.text(366, 224, 'red: what is lost', { size: 20, bold: true, c: 'bad', anchor: 'start' }).text(366, 250, '5 of 50', { size: 20, anchor: 'start' })
})

draw('m_absorb', 350, 'Left: every stored note passes through the matrix before it meets the query. Right: the query passes through the matrix once and meets the closed notes.', (s) => {
  s.text(144, 28, 'open every note', { size: 21, bold: true, c: 'bad' }).text(452, 28, 'change the query once', { size: 21, bold: true, c: 3 })
  s.line(296, 44, 296, 300, 0, { dash: true })
  range(3).forEach((k) => {
    const y = 50 + k * 84
    s.box(12, y, 76, 48, 1, ['note']).arrow(92, y + 24, 112, y + 24, 0).box(116, y, 56, 48, 'bad', ['*W'], { hatch: true }).arrow(176, y + 24, 206, 142 + (k - 1) * 14, 0)
    s.box(510, y, 76, 48, 1, ['note']).arrow(474, 142 + (k - 1) * 12, 504, y + 24, 2)
  })
  s.box(210, 118, 76, 48, 2, ['query']).box(306, 118, 76, 48, 2, ['query']).arrow(386, 142, 404, 142, 0).box(408, 118, 60, 48, 3, ['*W'], { hatch: true })
  s.text(144, 334, 'W works n times', { size: 20 }).text(452, 334, 'W works once', { size: 20 })
})

// ------------------------------------------------------------------------------- page 5
draw('m_stairs', 304, 'Two staircases of 1 to 8 cells fit together into a rectangle of 8 times 9 cells. Half of 72 is 36.', (s) => {
  range(8).forEach((r) => range(9).forEach((k) => s.box(20 + k * 32, 20 + r * 32, 27, 27, k <= r ? 2 : 1, [], { r: 4 })))
  s.text(340, 76, '8 rows × 9 columns', { size: 21, bold: true, anchor: 'start' }).text(340, 104, '= 72 cells', { size: 20, anchor: 'start' })
  s.text(340, 166, 'one staircase:', { size: 20, anchor: 'start', c: 2 }).text(340, 196, '72 ÷ 2 = 36', { size: 23, bold: true, anchor: 'start', c: 2 })
  s.text(340, 246, 'row 1 has 1 cell,', { size: 19.5, c: 'q', anchor: 'start' }).text(340, 272, 'row 8 has 8 cells', { size: 19.5, c: 'q', anchor: 'start' })
})

draw('m_parts', 340, 'Work of one layer against the number of words. The part for the pairs is a curve that bends up. The part for the matrices is a straight line. They cross at n = 2D.', (s) => {
  const X = (n) => 50 + n / 2000 * 380, Y = (m) => 282 - m / 4096 * 240
  s.arrow(50, 282, 470, 282, 0).arrow(50, 282, 50, 24, 0)
  s.curve(range(21).map((i) => [X(i * 100), Y(1024 * (i / 10) ** 2)]), 2, { thick: true }).curve([[X(0), Y(0)], [X(1000), Y(1048.6)], [X(2000), Y(2097)]], 1, { thick: true })
  s.text(446, 50, 'pairs', { size: 21, bold: true, c: 2, anchor: 'start' }).text(446, 76, 'grow like n²', { size: 19.5, anchor: 'start', c: 'q' })
  s.text(446, 166, 'matrices', { size: 21, bold: true, c: 1, anchor: 'start' }).text(446, 192, 'grow like n', { size: 19.5, anchor: 'start', c: 'q' })
  s.circle(X(1024), Y(1074), 18, 3).line(X(1024), Y(1000), X(1024), 282, 3, { dash: true }).text(X(1024), 312, 'n = 2D', { size: 21, bold: true, c: 3 })
  s.text(62, 30, 'work', { size: 20, anchor: 'start' }).text(470, 312, 'words', { size: 20, anchor: 'end' })
})

draw('m_pays', 360, 'Work for one new word against the length of the text. Full attention is a straight line. With the scout, the line is a little steeper up to 2,048 words and then almost flat. They cross at 2,304 words.', (s) => {
  const X = (n) => 46 + n / 4600 * 420, Y = (c) => 286 - c * 108, k = 2048
  s.arrow(46, 286, 500, 286, 0).arrow(46, 286, 46, 20, 0)
  s.line(X(0), Y(0), X(4600), Y(4600 / k), 2, { thick: true }).line(X(0), Y(0), X(k), Y(10 / 9), 3, { thick: true }).line(X(k), Y(10 / 9), X(4600), Y(4600 / 9 / k + 1), 3, { thick: true })
  s.line(X(k), Y(10 / 9), X(k), 286, 'q', { dash: true }).line(X(2304), Y(1.125), X(2304), 286, 3, { dash: true }).circle(X(2304), Y(1.125), 16, 3)
  s.text(X(k) - 8, 314, '2,048', { size: 20, anchor: 'end' }).text(X(2304) + 2, 314, '2,304', { size: 21, bold: true, c: 3, anchor: 'start' })
  s.text(476, 50, 'full', { size: 21, bold: true, c: 2, anchor: 'start' }).text(476, 158, 'with a', { size: 20, bold: true, c: 3, anchor: 'start' }).text(476, 184, 'scout', { size: 20, bold: true, c: 3, anchor: 'start' })
  s.text(60, 30, 'work for one word', { size: 20, anchor: 'start' }).text(500, 314, 'words', { size: 20, anchor: 'end' }).text(300, 350, 'right of the circle, the scout saves work', { size: 20 })
})

draw('m_blocks', 372, 'The scores 2 and 0 form block 1, with maximum 2, total 1.135 and mix (10, 0). The scores 1 and 0 form block 2, with maximum 1, total 1.368 and mix (0, 10). Joined: maximum 2, total 1.639, mix (10, 3.68).', (s) => {
  const col = (x, a, b, st, c) => {
    s.box(x, 12, 112, 48, 1, [a]).box(x + 120, 12, 112, 48, 1, [b]).arrow(x + 116, 64, x + 116, 88, 0)
    s.box(x, 92, 232, 108, c, st)
  }
  col(30, 'cat: 2', 'sat: 0', ['maximum 2', 'total 1.135', 'mix (10, 0)'], 0); col(338, 'mat: 1', 'it: 0', ['maximum 1', 'total 1.368', 'mix (0, 10)'], 0)
  s.arrow(150, 204, 240, 244, 0).arrow(450, 204, 360, 244, 2, { thick: true }).text(428, 238, 'times e⁻¹', { size: 20, bold: true, c: 2, anchor: 'start' })
  s.box(170, 248, 260, 110, 3, ['*maximum 2', '*total 1.639', '*mix (10, 3.68)'])
})

// ------------------------------------------------------------------------------- page 6
draw('m_brackets', 392, 'First way: Q times K turned gives an n by n grid, and then V is mixed. Second way: K turned times V gives a small d by d matrix, and then Q reads it.', (s) => {
  const tall = (x, y, c, t) => s.box(x, y, 40, 120, c, [`*${t}`]), wide = (x, y, c, t) => s.box(x, y, 120, 40, c, [`*${t}`])
  s.text(16, 26, 'pairs first', { size: 21, bold: true, c: 'bad', anchor: 'start' })
  s.text(20, 110, '(', { size: 56 }); tall(34, 40, 2, 'Q'); wide(84, 80, 1, 'K'); s.text(216, 110, ')', { size: 56 }); tall(234, 40, 4, 'V')
  s.arrow(292, 100, 336, 100, 0).box(350, 40, 120, 120, 'bad', ['*n × n'], { hatch: true }).text(484, 96, 'grows', { size: 20, anchor: 'start' }).text(484, 122, 'with n²', { size: 20, anchor: 'start' })
  s.line(16, 186, 584, 186, 0, { dash: true })
  s.text(16, 220, 'memory first', { size: 21, bold: true, c: 3, anchor: 'start' })
  tall(20, 240, 2, 'Q'); s.text(76, 310, '(', { size: 56 }); wide(88, 280, 1, 'K'); tall(218, 240, 4, 'V'); s.text(272, 310, ')', { size: 56 })
  s.arrow(292, 300, 384, 300, 0).box(398, 278, 44, 44, 3, ['*S']).text(484, 296, 'never', { size: 20, anchor: 'start' }).text(484, 322, 'grows', { size: 20, anchor: 'start' })
  s.text(300, 384, 'the same three matrices', { size: 19.5, c: 'q' })
})

draw('m_halflife', 312, 'A fact with the gate 0.99. After 69 words half is left, after 138 words a quarter and after 207 words an eighth.', (s) => {
  const X = (m) => 60 + m / 240 * 500, Y = (v) => 250 - v * 200
  s.arrow(60, 250, 580, 250, 0).arrow(60, 250, 60, 30, 0)
  s.curve(range(25).map((i) => [X(i * 10), Y(0.99 ** (i * 10))]), 2, { thick: true })
  ;[[0, 1, '1', '0'], [69, 0.5, '0.5', '69'], [138, 0.25, '0.25', '138'], [207, 0.125, '0.125', '207']].forEach(([m, v, t, a], i) => { if (i) s.line(X(m), Y(v), X(m), 250, 3, { dash: true }); s.circle(X(m), Y(v), 14, 3).text(X(m) + 14, Y(v) - 12, t, { size: 23, bold: true, c: 3, anchor: 'start' }).text(X(m), 278, a, { size: 20 }) })
  s.text(576, 304, 'words later', { size: 19.5, c: 'q', anchor: 'end' }).text(330, 52, 'gate 0.99: half is gone', { size: 20, bold: true, anchor: 'start' }).text(330, 78, 'every 69 words', { size: 20, anchor: 'start' })
})

draw('m_family', 440, 'One weighted sum of earlier values. With softmax a model keeps a list: turn, cut, choose, share or open a note. Without softmax it keeps one matrix: add, forget, correct, or both.', (s) => {
  s.box(130, 10, 340, 62, 3, ['*a weighted sum of', '*earlier values'])
  s.arrow(220, 76, 150, 104, 1, { thick: true }).arrow(380, 76, 450, 104, 4, { thick: true })
  s.box(16, 108, 270, 62, 1, ['*with softmax', 'keep a list']).box(314, 108, 270, 62, 4, ['*without softmax', 'keep one matrix'])
  ;[['turn by place', 'RoPE'], ['cut the distance', 'window'], ['choose the best', 'sparse'], ['share the pair', 'GQA'], ['store a note', 'MLA']].forEach(([a, b], i) => s.text(22, 208 + i * 48, a, { size: 20, anchor: 'start' }).text(284, 208 + i * 48, b, { size: 20, bold: true, c: 1, anchor: 'end' }))
  ;[['add', 'linear'], ['forget', 'Mamba-2'], ['correct', 'delta rule'], ['both', 'Gated DeltaNet'], ['per channel', 'KDA']].forEach(([a, b], i) => s.text(320, 208 + i * 48, a, { size: 20, anchor: 'start' }).text(584, 208 + i * 48, b, { size: 20, bold: true, c: 4, anchor: 'end' }))
  s.line(300, 186, 300, 424, 0, { dash: true })
})

fs.writeFileSync(new URL('./results/sketches_p6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches written')

// The whiteboard sketches of Part 10 (the six maths pages). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p10.mjs   (writes results/sketches_p10.json; build.sh runs it before the assembler)
// Colours: blue = what goes in, orange = the thing in focus, green = the answer, violet = a second input, red = an error.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// a stair of six steps; the reader stands on the first
draw('d10_map', 440, 'A stair of six steps. One: scores and shares, rungs 1 to 3. Two: one training step, rungs 4 and 5. Three: the model, rungs 6 to 8. Four: saving work, rungs 9 to 11. Five: learning from a reward, rungs 12 and 13. Six: the GRPO objective, rungs 14 and 15. You are on step one.', (s) => {
  const steps = [['scores and shares', '1 to 3'], ['one training step', '4, 5'], ['the model', '6 to 8'], ['saving work', '9 to 11'], ['learning from a reward', '12, 13'], ['the GRPO objective', '14, 15']]
  steps.forEach(([name, rungs], k) => {
    const x = 14 + k * 38, y = 372 - k * 68
    s.box(x, y, 258, 56, k === 0 ? 2 : k === 5 ? 3 : 0, [`*${name}`], { hatch: k === 0 || k === 5, r: 9 })
    if (k < 5) s.text(x + 270, y + 35, k ? `rungs ${rungs}` : `rungs ${rungs}: start here`, { size: 20, c: k ? 'q' : 2, bold: !k, anchor: 'start' })
  })
  s.text(92, 30, 'the whole line,', { size: 20, bold: true, c: 3 }).text(92, 56, 'by hand', { size: 20, bold: true, c: 3 }).arrow(168, 44, 198, 54, 3)
})

draw('d10_exp', 400, 'Four bars drawn to scale. The scores -1, 0, 1 and 2 give 0.368, 1, 2.718 and 7.389. Each bar is 2.718 times as high as the one before.', (s) => {
  const v = [0.368, 1, 2.718, 7.389], y0 = 330, u = 36
  s.line(30, y0, 580, y0, 0, { thick: true })
  v.forEach((h, k) => {
    const x = 60 + k * 134
    s.box(x, y0 - h * u, 84, h * u, k === 3 ? 3 : 1, [], { r: Math.min(8, h * u / 3) })
    s.text(x + 42, y0 - h * u - 14, h === 1 ? '1' : h.toFixed(3), { size: 21, bold: true, c: k === 3 ? 3 : 1 })
    s.text(x + 42, 362, ['\u22121', '0', '1', '2'][k], { size: 21, bold: true })
    if (k < 3) s.arrow(x + 76, y0 - h * u - 40, x + 136, y0 - Math.min(v[k + 1], 5.4) * u - (k === 2 ? 0 : 38), 2, { bend: -10 })
  })
  s.text(300, 390, 'the score', { size: 20, c: 'q' }).text(196, 120, 'each step: \u00d7 2.718', { size: 21, bold: true, c: 2 })
})

draw('d10_dot', 400, 'The dot product of (1, 2) and (3, 1). The first numbers give 1 times 3 = 3, the second numbers give 2 times 1 = 2, and the sum is 5.', (s) => {
  s.text(40, 62, 'q', { size: 24, bold: true, c: 2 }).text(40, 172, 'k', { size: 24, bold: true, c: 1 })
  ;[[1, 3], [2, 1]].forEach(([a, b], j) => {
    const x = 110 + j * 190
    s.box(x, 28, 110, 54, 2, [`*${a}`]).text(x + 55, 120, '\u00d7', { size: 26, bold: true }).box(x, 138, 110, 54, 1, [`*${b}`])
    s.arrow(x + 55, 198, x + 55, 236, 0).box(x - 20, 242, 150, 54, 0, [`${a} \u00d7 ${b} = ${a * b}`])
  })
  s.text(260, 278, '+', { size: 28, bold: true })
  s.arrow(434, 269, 478, 269, 0, { thick: true }).box(484, 236, 100, 66, 3, ['*5'], { hatch: true, size: 26 })
  s.text(300, 350, 'multiply place by place, then add', { size: 21, bold: true })
  s.text(300, 380, 'one number says how much two lists agree', { size: 19.5, c: 'q' })
})

draw('d10_loss', 400, 'A curve of the loss against the share of the right token. It is high on the left and falls to zero at a share of 1. Three points are marked: a share of 0.090 costs 2.408, a share of 0.245 costs 1.408 and a share of 0.665 costs 0.408.', (s) => {
  const X = (p) => 60 + 500 * p, Y = (l) => 330 - 92 * l
  s.arrow(60, 330, 584, 330, 0).arrow(60, 330, 60, 24, 0)
  s.text(70, 36, 'loss', { size: 21, bold: true, anchor: 'start' }).text(320, 386, 'share of the right token', { size: 21, bold: true })
  s.text(60, 356, '0', { size: 20 }).text(560, 356, '1', { size: 20 })
  const pts = []
  for (let p = 0.045; p <= 1.0001; p += 0.035) pts.push([X(p), Y(-Math.log(p))])
  s.curve(pts, 1, { thick: true })
  ;[[0.09, 2.408, 'bad', 26, 6], [0.245, 1.408, 2, 24, 4], [0.665, 0.408, 3, -16, 28]].forEach(([p, l, c, dx, dy]) => {
    s.circle(X(p), Y(l), 16, c)
    s.text(X(p) + dx, Y(l) + dy, `${p.toFixed(3)} costs ${l.toFixed(3)}`, { size: 20, bold: true, c, anchor: dx > 0 ? 'start' : 'end' })
  })
  s.text(552, 312, 'no cost', { size: 19.5, c: 'q', anchor: 'end' })
})

draw('d10_funnel', 430, 'A funnel. At the top, 256 experts each get a score. The funnel keeps the 8 best. Below it, the 8 scores are divided by their sum, which gives 8 gates that add up to 1.', (s) => {
  s.box(14, 14, 572, 54, 1, ['*256 experts, each with a score'])
  s.shape([[50, 82], [550, 82], [390, 176], [210, 176]], 0).text(300, 138, 'keep the 8 best', { size: 21, bold: true })
  for (let k = 0; k < 8; k++) s.box(140 + k * 41, 192, 33, 40, 2, [], { r: 5 })
  s.text(486, 220, '8 scores', { size: 20, anchor: 'start' })
  s.arrow(300, 238, 300, 268, 0).box(150, 274, 300, 50, 0, ['divide by their sum'])
  s.arrow(300, 330, 300, 356, 0).box(110, 362, 380, 54, 3, ['*8 gates that add up to 1'], { hatch: true })
})

draw('d10_line', 400, 'Two number lines. On the first, from 1 to 2, FP8 has nine points 0.125 apart, and the number 1.1 moves to 1.125. On the second, from 256 to 448, the points are 32 apart, and the number 300 moves to 288.', (s) => {
  const line = (y, a, b, n, labels, x, to, name) => {
    const X = (v) => 40 + ((v - a) / (b - a)) * 520
    s.line(40, y, 560, y, 0, { thick: true })
    for (let k = 0; k <= n; k++) { const v = a + ((b - a) * k) / n; s.line(X(v), y - 9, X(v), y + 9, 0) }
    labels.forEach((v) => s.text(X(v), y + 36, String(v), { size: 19.5, c: v === to ? 3 : undefined, bold: v === to }))
    s.circle(X(x), y - 46, 14, 'bad').text(X(x) + 14, y - 40, name, { size: 20, bold: true, c: 'bad', anchor: 'start' })
    s.circle(X(to), y, 18, 3)
    s.arrow(X(x), y - 36, X(to) + (to > x ? -3 : 3), y - 12, 3)
  }
  s.text(14, 30, 'FP8 between 1 and 2: steps of 0.125', { size: 21, bold: true, anchor: 'start' })
  line(120, 1, 2, 8, [1, 1.125, 1.5, 2], 1.1, 1.125, '1.1 is stored as 1.125')
  s.line(14, 190, 586, 190, 0, { dash: true })
  s.text(14, 228, 'from 256 to 448: steps of 32', { size: 21, bold: true, anchor: 'start' })
  line(318, 256, 448, 6, [256, 288, 352, 448], 300, 288, '300 is stored as 288')
  s.text(300, 388, 'larger numbers, larger steps', { size: 20, bold: true })
})

draw('d10_pairs', 400, 'Two grids of 8 by 8. Left: every token reads every earlier token, a filled triangle of 36 pairs. Right: every token reads at most 2 tokens, 15 pairs in all.', (s) => {
  const C = 27
  const grid = (x0, cells, c) => {
    s.box(x0 - 4, 70 - 4, 8 * C + 8, 8 * C + 8, 0, [], { r: 6, dash: true })
    cells.forEach(([r, k]) => s.box(x0 + k * C + 2, 70 + r * C + 2, C - 4, C - 4, c, [], { r: 4 }))
  }
  const dense = []
  for (let r = 0; r < 8; r++) for (let k = 0; k <= r; k++) dense.push([r, k])
  const pick = [[0], [0, 1], [0, 2], [1, 3], [0, 4], [2, 5], [4, 6], [1, 7]]
  s.text(152, 30, 'read every earlier token', { size: 20, bold: true }).text(448, 30, 'read the best 2 only', { size: 20, bold: true })
  grid(44, dense, 1)
  grid(340, pick.flatMap((ks, r) => ks.map((k) => [r, k])), 3)
  s.arrow(272, 178, 326, 178, 0, { thick: true })
  s.text(152, 326, '36 pairs', { size: 22, bold: true, c: 1 }).text(448, 326, '15 pairs', { size: 22, bold: true, c: 3 })
  s.text(300, 364, 'each row is one token that reads', { size: 19.5, c: 'q' }).text(300, 390, '8 tokens, k = 2', { size: 19.5, c: 'q' })
})

draw('d10_seesaw', 400, 'A beam with four answers on it, placed by reward. Answer 4 sits at reward 0, answers 2 and 3 at reward 1, answer 1 at reward 2. The beam balances at the mean, 1. Answer 1 has the advantage +1.414, answer 4 has -1.414, and the two in the middle have 0.', (s) => {
  const X = (r) => 100 + r * 200
  s.line(40, 236, 560, 236, 0, { thick: true })
  s.shape([[300, 240], [264, 296], [336, 296]], 2).text(300, 326, 'mean = 1', { size: 21, bold: true, c: 2 })
  s.box(X(0) - 62, 184, 124, 48, 'bad', ['answer 4']).box(X(2) - 62, 184, 124, 48, 3, ['answer 1'])
  s.box(X(1) - 62, 184, 124, 48, 0, ['answer 3']).box(X(1) - 62, 130, 124, 48, 0, ['answer 2'])
  ;[0, 2].forEach((r) => s.text(X(r), 268, `reward ${r}`, { size: 20 }))
  s.text(X(0), 126, '\u22121.414', { size: 24, bold: true, c: 'bad' }).text(X(2), 126, '+1.414', { size: 24, bold: true, c: 3 }).text(X(1), 106, '0', { size: 24, bold: true })
  s.text(300, 40, 'advantage', { size: 21, bold: true })
  s.arrow(244, 52, X(0) + 30, 98, 0, { bend: 10 }).arrow(356, 52, X(2) - 30, 98, 0, { bend: -10 })
  s.text(300, 370, 'distance from the mean, divided by the spread 0.707', { size: 19.5, c: 'q' })
})

draw('d10_square', 410, 'A square of side 3 with the area 9. The side grows by 0.1. Two strips of 3 by 0.1 add 0.3 each. A tiny corner of 0.1 by 0.1 adds 0.01.', (s) => {
  const x = 60, y = 96, a = 220, h = 34
  s.box(x, y + h, a, a, 1, ['*area 9'], { r: 4, size: 24 })
  s.box(x, y, a, h, 2, [], { r: 3 }).box(x + a, y + h, h, a, 2, [], { r: 3 }).box(x + a, y, h, h, 'bad', [], { r: 3 })
  s.text(x + a / 2, y - 14, 'side 3', { size: 20 }).text(x + a + h / 2 + 8, y - 14, '+ 0.1', { size: 20, bold: true, c: 2 })
  s.arrow(372, 128, x + a + h + 6, y + h / 2, 'bad').text(380, 122, 'corner: 0.01', { size: 20, bold: true, c: 'bad', anchor: 'start' }).text(380, 148, 'too small to count', { size: 19.5, c: 'q', anchor: 'start' })
  s.arrow(372, 224, x + a + h + 6, 240, 2).text(380, 218, 'two strips:', { size: 20, bold: true, c: 2, anchor: 'start' }).text(380, 246, '0.3 + 0.3 = 0.6', { size: 20, bold: true, c: 2, anchor: 'start' })
  s.text(380, 308, '0.6 for 0.1:', { size: 20, anchor: 'start' }).text(380, 338, 'slope 6 = 2 \u00d7 3', { size: 23, bold: true, c: 3, anchor: 'start' })
  s.text(300, 394, 'the strips are drawn wider than they are', { size: 19.5, c: 'q' })
})

draw('d10_chain', 360, 'Three wheels in a row: x, the inside x squared, and the outside, its logarithm. From x to the inside the slope is 6. From the inside to the outside it is 1/9. Together 0.667.', (s) => {
  const gear = (cx, cy, r, n, c, lines) => {
    const pts = []
    for (let k = 0; k < n; k++) for (const [f, q] of [[-0.3, r], [-0.18, r + 13], [0.18, r + 13], [0.3, r]]) { const t = ((k + f) / n) * 2 * Math.PI; pts.push([+(cx + q * Math.cos(t)).toFixed(1), +(cy + q * Math.sin(t)).toFixed(1)]) }
    s.shape(pts, c).lines(cx, cy, lines, { size: 21 })
  }
  gear(96, 150, 62, 12, 1, ['*x', '3']); gear(300, 150, 62, 12, 2, ['*inside', '9']); gear(504, 150, 62, 12, 3, ['*outside', 'ln 9'])
  s.arrow(176, 150, 220, 150, 0, { thick: true }).arrow(380, 150, 424, 150, 0, { thick: true })
  s.text(198, 54, '\u00d7 6', { size: 25, bold: true, c: 2 }).text(402, 54, '\u00d7 1/9', { size: 25, bold: true, c: 3 })
  s.arrow(110, 250, 490, 250, 3, { bend: 30 })
  s.text(300, 328, '6 \u00d7 1/9 = 0.667', { size: 24, bold: true, c: 3 })
})

draw('d10_walk', 420, 'Two random walks on a line. The first takes 4 steps and its typical distance is 2. The second takes 16 steps and its typical distance is 4.', (s) => {
  const walk = (y0, sx, sy, steps, c, n, d) => {
    let x = 40, y = y0; const reach = d * sy
    s.line(40, y0, 40 + sx * n, y0, 0, { dash: true })
    s.line(40 + sx * n + 14, y0 - reach, 40 + sx * n + 14, y0 + reach, c, { thick: true }).line(40 + sx * n + 6, y0 - reach, 40 + sx * n + 22, y0 - reach, c).line(40 + sx * n + 6, y0 + reach, 40 + sx * n + 22, y0 + reach, c)
    s.circle(40, y0, 14, 0)
    for (const q of steps) { s.line(x, y, x + sx, y - q * sy, c, { thick: true }); x += sx; y -= q * sy }
    s.circle(x, y, 14, c)
    s.text(40 + sx * n + 36, y0 - 6, `${n} steps`, { size: 21, bold: true, anchor: 'start' }).text(40 + sx * n + 36, y0 + 22, `typical: ${d}`, { size: 21, bold: true, c, anchor: 'start' })
  }
  walk(90, 24, 20, [1, 1, -1, 1], 1, 4, 2)
  walk(262, 24, 20, [1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1], 2, 16, 4)
  s.text(420, 60, '4 times as many steps,', { size: 20, bold: true }).text(420, 88, 'only 2 times as far', { size: 20, bold: true })
  s.text(300, 398, 'each step: up or down by the toss of a coin', { size: 19.5, c: 'q' })
})

draw('d10_sides', 430, 'Two orders of the same work. Left: three stored latents each go through the matrix W and then meet the query, 3 uses of W. Right: the query goes through W once and meets the three latents as they are, 1 use of W.', (s) => {
  s.text(146, 32, 'rebuild every key', { size: 21, bold: true }).text(456, 32, 'change the query once', { size: 21, bold: true })
  s.line(300, 14, 300, 370, 0, { dash: true })
  for (let k = 0; k < 3; k++) {
    const y = 56 + k * 74
    s.box(14, y, 52, 48, 1, ['*c']).arrow(70, y + 24, 92, y + 24, 0).box(98, y, 58, 48, 'bad', ['*W']).arrow(160, y + 24, 214, 156 + (k - 1) * 14, 0)
  }
  s.box(220, 128, 56, 56, 2, ['*q'])
  s.box(318, 128, 52, 56, 2, ['*q']).arrow(374, 156, 394, 156, 0).box(400, 128, 58, 56, 3, ['*W'], { hatch: true })
  for (let k = 0; k < 3; k++) { const y = 56 + k * 74; s.arrow(462, 156 + (k - 1) * 14, 518, y + 24, 0).box(524, y, 56, 48, 1, ['*c']) }
  s.text(146, 316, 'W is used 3 times', { size: 21, bold: true, c: 'bad' }).text(456, 316, 'W is used once', { size: 21, bold: true, c: 3 })
  s.text(146, 350, 'once for each latent c', { size: 19.5, c: 'q' }).text(456, 350, 'for any number of c', { size: 19.5, c: 'q' })
  s.text(300, 408, 'same scores', { size: 22, bold: true })
})

draw('d10_mtp', 380, 'A row of five tokens. From token 1 the main model guesses token 2. The extra module is shown token 2 and guesses token 3. The first loss counts 1, the second 0.3 or 0.1.', (s) => {
  const X = (k) => 14 + k * 117
  for (let k = 0; k < 5; k++) s.box(X(k), 168, 100, 52, k === 1 ? 3 : k === 2 ? 4 : k === 0 ? 1 : 0, [`*token ${k + 1}`], { r: 9 })
  s.arrow(X(0) + 50, 160, X(1) + 42, 160, 3, { bend: -54, thick: true })
  s.text(20, 48, 'main model: the next token', { size: 20, bold: true, c: 3, anchor: 'start' }).text(20, 76, 'its loss counts 1', { size: 20, c: 3, anchor: 'start' })
  s.arrow(X(1) + 60, 228, X(2) + 50, 228, 4, { bend: 54, thick: true })
  s.arrow(X(0) + 50, 228, X(2) + 34, 230, 4, { bend: 104, dash: true })
  s.text(586, 306, 'extra module: the one after', { size: 20, bold: true, c: 4, anchor: 'end' }).text(586, 334, 'its loss counts 0.3 or 0.1', { size: 20, c: 4, anchor: 'end' })
})

draw('d10_loop', 440, 'A cycle of four steps. Write a group of answers, score each one, compare each with the group, take one step. Then again.', (s) => {
  s.box(190, 14, 220, 72, 1, ['*write', '16 answers']).box(392, 176, 194, 72, 2, ['*score', 'right or wrong'])
  s.box(180, 338, 240, 72, 4, ['*compare', 'with the group']).box(14, 176, 194, 72, 3, ['*step', 'change the weights'], { hatch: true })
  s.arrow(416, 52, 494, 168, 0, { bend: -34, thick: true }).arrow(494, 256, 428, 374, 0, { bend: -34, thick: true })
  s.arrow(172, 374, 106, 256, 0, { bend: -34, thick: true }).arrow(106, 168, 182, 52, 0, { bend: -34, thick: true })
  s.text(300, 206, 'one round', { size: 22, bold: true }).text(300, 234, 'of learning', { size: 22, bold: true })
})

draw('d10_votes', 430, 'A tree of three answers. Each answer is right with probability 0.6 or wrong with 0.4. Of the 8 ends, 4 have at least two right answers: one with 0.216 and three with 0.144. Together 0.648.', (s) => {
  const at = (l, k) => [[300], [156, 444], [84, 228, 372, 516], [48, 120, 192, 264, 336, 408, 480, 552]][l][k], Y = [30, 108, 186, 268]
  for (let l = 0; l < 3; l++) for (let k = 0; k < 2 ** l; k++) for (const w of [0, 1]) s.line(at(l, k), Y[l] + (l ? 14 : 6), at(l + 1, 2 * k + w), Y[l + 1] - (l === 2 ? 20 : 14), w ? 'bad' : 3)
  s.circle(300, 30, 14, 0)
  for (let l = 1; l < 3; l++) for (let k = 0; k < 2 ** l; k++) (k % 2 ? s.cross(at(l, k), Y[l], 8) : s.tick(at(l, k), Y[l], 9))
  s.text(180, 60, 'right 0.6', { size: 20, bold: true, c: 3 }).text(426, 60, 'wrong 0.4', { size: 20, bold: true, c: 'bad' })
  for (let k = 0; k < 8; k++) {
    const wrong = [k >> 2, (k >> 1) & 1, k & 1].reduce((a, b) => a + b), win = wrong < 2
    s.box(at(3, k) - 31, Y[3] - 18, 62, 42, win ? 3 : 0, [], { hatch: false, r: 7 }).text(at(3, k), Y[3] + 10, `${3 - wrong} of 3`, { size: 19.5, bold: win })
    if (win) s.text(at(3, k), Y[3] + 54, (0.6 ** (3 - wrong) * 0.4 ** wrong).toFixed(3), { size: 20, bold: true, c: 3 })
  }
  s.text(300, 372, '0.216 + 0.144 + 0.144 + 0.144 = 0.648', { size: 22, bold: true, c: 3 }).text(300, 408, 'one answer alone: 0.6', { size: 20, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p10.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

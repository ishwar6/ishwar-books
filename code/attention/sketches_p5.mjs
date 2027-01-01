// The whiteboard sketches of source 5 (position). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p5.mjs   (writes results/sketches_p5.json; build.sh runs it before the assembler)
// Colours: orange = the word that asks (query), blue = keys, violet = positions and values, green = the answer, red = a problem.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const rad = (d) => (d * Math.PI) / 180

// ---------------------------------------------------------------- page 1
draw('a5_bag', 372, 'Two sentences with the same five words in another order. For attention without positions both are the same bag of words, so the full stop at the end gets the same answer.', (s) => {
  const line = (y, w) => w.forEach((t, k) => s.box(14 + k * 104, y, k === 5 ? 56 : 96, 46, k === 5 ? 2 : [1, 4].includes(k) ? 1 : 0, [([1, 4, 5].includes(k) ? '*' : '') + t]))
  line(14, ['the', 'dog', 'bites', 'the', 'man', '.']); line(84, ['the', 'man', 'bites', 'the', 'dog', '.'])
  s.arrow(220, 140, 262, 186, 0).arrow(380, 140, 338, 186, 0)
  s.shape([[196, 196], [404, 196], [432, 316], [168, 316]], 'bad')
  s.text(300, 232, 'the  the', { size: 20 }).text(300, 262, 'dog  man', { size: 20, bold: true }).text(300, 292, 'bites', { size: 20 })
  s.text(16, 262, 'same bag', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.text(588, 262, 'same answer', { size: 21, bold: true, anchor: 'end', c: 'bad' })
  s.text(300, 356, 'The sum does not know who came first.', { size: 21, bold: true })
})

draw('a5_four', 470, 'Four ways to tell a model the position. Add a wave to the word. Add a learned vector. Give each distance its own number. Take away a penalty for each step back.', (s) => {
  const row = (i, title, sub) => { const y = 14 + i * 114; s.text(226, y + 34, title, { size: 22, bold: true, anchor: 'start' }).text(226, y + 64, sub, { size: 19.5, c: 'q', anchor: 'start' }); if (i < 3) s.line(12, y + 100, 588, y + 100, 0, { dash: true }); return y }
  let y = row(0, 'a wave for each place', 'added to the word, 2017')
  s.curve(Array.from({ length: 25 }, (_, k) => [20 + k * 7.4, y + 44 - 26 * Math.sin(k * 0.78)]), 4, { thick: true })
  y = row(1, 'a learned vector', 'one for each place, then it ends')
  for (let k = 0; k < 5; k++) s.box(20 + k * 30, y + 12, 25, 60, 4, [], { r: 4 }); s.cross(190, y + 42, 9)
  y = row(2, 'a number for each distance', 'added to the score')
  s.circle(36, y + 42, 26, 2).circle(186, y + 42, 26, 1).arrow(52, y + 42, 168, y + 42, 4, { thick: true }).text(110, y + 32, '5 back', { size: 19.5, c: 4 })
  y = row(3, 'a penalty for each step', 'ALiBi: nothing is learned')
  for (let k = 0; k < 6; k++) s.box(20 + k * 30, y + 66 - k * 10 - 6, 25, k * 10 + 10, 3, [], { r: 3 })
})

draw('a5_wave', 408, 'Position 3 read from four numbers. The fast pair gives 0.14 and minus 0.99, the slow pair gives 0.03 and 1.00. Three places later the fast pair has turned a lot and the slow pair almost not.', (s) => {
  const wave = (y, w, c, name) => {
    s.line(148, y, 588, y, 0).curve(Array.from({ length: 45 }, (_, k) => [148 + k * 10, y - 34 * Math.sin(w * k * 0.16)]), c, { thick: true })
    s.text(12, y - 6, name, { size: 21, bold: true, anchor: 'start', c })
  }
  wave(62, 1, 1, 'fast'); wave(166, 0.01, 4, 'slow')
  s.text(12, 84, '1 per step', { size: 19.5, c: 'q', anchor: 'start' }).text(12, 188, '0.01 per step', { size: 19.5, c: 'q', anchor: 'start' })
  s.line(335, 12, 335, 224, 2, { thick: true }).text(335, 250, 'place 3', { size: 21, bold: true, c: 2 })
  ;['0.14', '\u22120.99', '0.03', '1.00'].forEach((t, k) => s.box(56 + k * 126, 274, 112, 52, k < 2 ? 1 : 4, ['*' + t], { hatch: false }))
  s.text(174, 354, 'sine and cosine, fast', { size: 19.5, c: 1 }).text(430, 354, 'sine and cosine, slow', { size: 19.5, c: 4 })
  s.text(300, 394, 'These four numbers are the address of place 3.', { size: 21, bold: true })
})

draw('a5_drawers', 330, 'GPT-2 has a table with one vector for each of 1,024 places. Word 1,025 has no vector. And the vectors hang on the absolute place: moving all words by one place breaks the model.', (s) => {
  ;['0', '1', '2', '3'].forEach((t, k) => s.box(14 + k * 78, 50, 70, 74, 4, ['*' + t]))
  s.text(350, 96, '\u2026', { size: 26, bold: true }).box(378, 50, 92, 74, 4, ['*1,023']).box(490, 50, 98, 74, 'bad', ['*1,024'], { dash: true })
  s.text(190, 30, 'one learned vector for each place', { size: 20 }).cross(539, 148, 11)
  s.text(588, 194, 'no such vector', { size: 20, c: 'bad', anchor: 'end', bold: true })
  s.text(14, 194, 'the table of GPT-2', { size: 20, c: 'q', anchor: 'start' })
  s.line(12, 216, 588, 216, 0, { dash: true })
  s.text(14, 254, 'every word one place later:', { size: 20, anchor: 'start' })
  s.text(14, 296, 'perplexity 41.5', { size: 22, bold: true, anchor: 'start', c: 3 }).arrow(206, 290, 292, 290, 'bad', { thick: true }).text(310, 296, '257', { size: 24, bold: true, anchor: 'start', c: 'bad' })
  s.text(588, 296, 'same text', { size: 20, c: 'q', anchor: 'end' })
})

draw('a5_buckets', 330, 'Distances are put in buckets. Distances 0 to 15 have one bucket each. Then the buckets grow: 16 to 18, 19 to 20, up to 99 to 112, and the last one holds everything from 113 on.', (s) => {
  s.text(12, 32, 'near: one bucket for each distance', { size: 21, bold: true, anchor: 'start', c: 1 })
  for (let k = 0; k < 8; k++) s.box(12 + k * 44, 48, 38, 52, 1, [String(k)], { r: 6 })
  s.text(392, 82, '\u2026', { size: 24, bold: true }).box(418, 48, 48, 52, 1, ['15'], { r: 6 })
  s.text(12, 148, 'far: wider and wider buckets', { size: 21, bold: true, anchor: 'start', c: 4 })
  s.box(12, 164, 86, 56, 4, ['16\u201318']).box(106, 164, 96, 56, 4, ['27\u201330']).box(210, 164, 104, 56, 4, ['40\u201345']).box(322, 164, 112, 56, 4, ['99\u2013112']).box(442, 164, 146, 56, 4, ['*113 and up'], { size: 19.5 })
  s.text(300, 268, 'A head learns one number for each bucket.', { size: 21, bold: true })
  s.text(300, 302, '\u201c3 back\u201d and \u201c4 back\u201d differ, 120 and 500 do not', { size: 19.5, c: 'q' })
})

draw('a5_alibi', 416, 'The same scores 2, 1, 1, 1 in two heads. With slope one half the penalty is 1.5, 1, 0.5 and 0, and the word itself wins with 0.39. With slope 1 over 256 the far match keeps 0.47.', (s) => {
  const X = [196, 296, 396, 496]
  const row = (y, name, v, c, hot = -1) => { s.text(12, y + 30, name, { size: 20, anchor: 'start', bold: c === 3 }); v.forEach((t, k) => s.box(X[k], y, 88, 46, c, [(c === 3 ? '*' : '') + t], { hatch: k === hot })) }
  ;['3 back', '2 back', '1 back', 'itself'].forEach((t, k) => s.text(X[k] + 44, 28, t, { size: 20, c: 'q' }))
  row(42, 'score', ['2', '1', '1', '1'], 1)
  s.line(12, 104, 588, 104, 0, { dash: true })
  s.text(12, 136, 'steep head, slope 1/2', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  row(150, 'penalty', ['\u22121.5', '\u22121', '\u22120.5', '0'], 'bad'); row(204, 'share', ['0.24', '0.14', '0.24', '0.39'], 3, 3)
  s.line(12, 266, 588, 266, 0, { dash: true })
  s.text(12, 298, 'flat head, slope 1/256', { size: 21, bold: true, anchor: 'start', c: 4 })
  row(312, 'share', ['0.47', '0.17', '0.18', '0.18'], 3, 0)
  s.text(300, 398, 'One head looks near, the other still looks far.', { size: 20, bold: true })
})

// ---------------------------------------------------------------- page 2
const needle = (s, x, y, r, deg, c, o = { thick: true }) => s.arrow(x, y, x + r * Math.cos(rad(deg)), y - r * Math.sin(rad(deg)), c, o)
draw('a5_turn', 330, 'One pair of numbers is an arrow. At each place it is turned 30 degrees more. Its length does not change.', (s) => {
  const X = [78, 226, 374, 522]
  X.forEach((x, k) => {
    s.circle(x, 142, 122, 0); needle(s, x, 142, 56, 26.6 + 30 * k, 2)
    if (k) needle(s, x, 142, 56, 26.6, 0, { dash: true })
    s.text(x, 38, `place ${k}`, { size: 21, bold: true }).text(x, 236, `${30 * k}\u00b0`, { size: 23, bold: true, c: 2 })
  })
  s.text(300, 282, 'same word, same length, another direction', { size: 21, bold: true }).text(300, 314, 'The dashed arrow is the pair before the turn.', { size: 19.5, c: 'q' })
})

draw('a5_apart', 402, 'A query and a key that stand two places apart. At places 1 and 3 and at places 7 and 9 the arrows point elsewhere, but the angle between them is the same, so the score is 6.83 in both.', (s) => {
  // key (1,3): 71.57 degrees, length 3.16. query (2,1): 26.57 degrees, length 2.24
  const dial = (x, n, m) => {
    s.circle(x, 166, 188, 0)
    needle(s, x, 166, 88, 71.57 + 30 * n, 1); needle(s, x, 166, 62, 26.57 + 30 * m, 2)
    s.text(x, 34, `key at ${n}, query at ${m}`, { size: 21, bold: true })
    s.box(x - 92, 284, 184, 50, 3, ['*score 6.83'], { hatch: true })
  }
  dial(150, 1, 3); dial(450, 7, 9)
  s.text(300, 160, 'slide', { size: 20 }).text(300, 186, 'both by 6', { size: 20 })
  s.text(300, 384, 'Both turn. The angle between them stays 15\u00b0.', { size: 21, bold: true })
})

draw('a5_hands', 350, 'The pairs are like the hands of clocks. The first pair turns once in 6.3 places, others much slower, and the last one needs 47,117 places for one turn.', (s) => {
  const P = [['pair 1', '6.3', 200], ['pair 11', '112', 140], ['pair 21', '1,987', 75], ['pair 32', '47,117', 22]]
  P.forEach(([n, w, a], k) => {
    const x = 78 + k * 148
    s.circle(x, 122, 124, k < 2 ? 1 : 4); needle(s, x, 122, 54, 90 - a, 2)
    s.text(x, 36, n, { size: 21, bold: true }).text(x, 218, w, { size: 23, bold: true, c: k < 2 ? 1 : 4 })
  })
  s.text(300, 250, 'places for one full turn', { size: 20, c: 'q' })
  s.arrow(70, 282, 530, 282, 0, { thick: true }).text(14, 326, 'near words, exact order', { size: 20, anchor: 'start', bold: true, c: 1 }).text(588, 326, 'far words, rough distance', { size: 20, anchor: 'end', bold: true, c: 4 })
})

draw('a5_fast', 396, 'The big matrix is zero almost everywhere. So the computer does not build it: it multiplies the vector by the cosines, multiplies the swapped vector by the sines, and adds the two.', (s) => {
  s.text(124, 32, 'the matrix', { size: 21, bold: true })
  for (let r = 0; r < 6; r++) for (let k = 0; k < 6; k++) { const on = Math.floor(r / 2) === Math.floor(k / 2); s.box(22 + k * 35, 48 + r * 35, 30, 30, on ? [1, 4, 3][Math.floor(r / 2)] : 0, [], { r: 4, hatch: on }) }
  s.text(124, 288, 'almost all zeros', { size: 20, c: 'q' })
  s.arrow(244, 150, 290, 150, 0, { thick: true })
  s.text(446, 32, 'the fast form', { size: 21, bold: true })
  s.box(306, 52, 130, 52, 1, ['x1  x2']).text(454, 86, '\u00d7', { size: 24, bold: true }).box(472, 52, 116, 52, 0, ['cosines'])
  s.text(446, 138, '+', { size: 26, bold: true })
  s.box(306, 156, 130, 52, 'bad', ['\u2212x2  x1']).text(454, 190, '\u00d7', { size: 24, bold: true }).box(472, 156, 116, 52, 0, ['sines'])
  s.text(446, 246, 'swap each pair,', { size: 20, c: 'q' }).text(446, 272, 'change one sign', { size: 20, c: 'q' })
  s.text(300, 336, '64 numbers: 128 products instead of 4,096', { size: 21, bold: true }).text(300, 372, 'and exactly the same result', { size: 20, c: 3, bold: true })
})

draw('a5_values', 350, 'Query and key are turned, and their score gives the share. The value is not turned. It brings what the word says, and that should not change with the place.', (s) => {
  s.box(14, 30, 130, 56, 2, ['*query']).box(14, 112, 130, 56, 1, ['*key']).box(14, 240, 130, 56, 4, ['*value'])
  s.box(186, 30, 110, 56, 2, ['turn']).box(186, 112, 110, 56, 1, ['turn']).arrow(146, 58, 180, 58, 2).arrow(146, 140, 180, 140, 1)
  s.box(344, 66, 106, 64, 3, ['*share']).arrow(300, 60, 338, 86, 2).arrow(300, 140, 338, 112, 1)
  s.arrow(148, 268, 462, 268, 4, { thick: true }).arrow(398, 134, 486, 236, 3, { thick: true })
  s.box(470, 242, 118, 54, 3, ['*answer'], { hatch: true })
  s.text(300, 250, 'not turned', { size: 20, bold: true, c: 4 })
  s.text(588, 60, 'how much', { size: 20, anchor: 'end', c: 'q' }).text(588, 86, 'to listen', { size: 20, anchor: 'end', c: 'q' })
  s.text(300, 334, 'The place decides who is heard, not what is said.', { size: 21, bold: true })
})

// ---------------------------------------------------------------- page 3
draw('a5_beyond', 368, 'In training the slow hand moved only between 0 and 146 degrees. In a text four times longer it goes on to angles that the model never met. The fast hand has been all around the circle many times.', (s) => {
  s.text(150, 32, 'a fast pair', { size: 22, bold: true }).text(450, 32, 'a slow pair', { size: 22, bold: true })
  s.circle(150, 142, 176, 3); needle(s, 150, 142, 78, 130, 2)
  s.circle(450, 142, 176, 0)
  const arc = (r, a, b) => Array.from({ length: 25 }, (_, k) => [450 + r * Math.cos(rad(a + ((b - a) * k) / 24)), 142 - r * Math.sin(rad(a + ((b - a) * k) / 24))])
  s.shape([[450, 142], ...arc(84, 0, 147)], 3); s.shape([[450, 142], ...arc(84, 149, 358)], 'bad')
  s.text(446, 104, 'seen', { size: 20, bold: true, c: 3 }).text(452, 196, 'never seen', { size: 20, bold: true, c: 'bad' })
  s.text(150, 264, '40.7 turns in training', { size: 20, c: 3 }).text(450, 264, '0.41 turns in training', { size: 20, c: 'bad' })
  s.text(300, 314, 'A longer text brings new angles', { size: 21, bold: true }).text(300, 342, 'only to the slow pairs.', { size: 21, bold: true })
})

draw('a5_squeeze', 372, 'Position interpolation. A model trained on places 0 to 256 reads 1,024 words. Each word moves only a quarter of a step, so place 1,000 counts as 250. Nothing is outside, but the neighbours are closer.', (s) => {
  s.text(12, 30, 'trained', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.line(20, 84, 580, 84, 3, { thick: true }); for (let k = 0; k <= 8; k++) s.line(20 + k * 70, 72, 20 + k * 70, 96, 3)
  s.text(20, 124, '0', { size: 20 }).text(566, 124, '256', { size: 20 }).text(300, 58, 'one step for each word', { size: 20, c: 'q' })
  s.text(12, 180, '4 times longer, squeezed into the same range', { size: 21, bold: true, anchor: 'start', c: 2 })
  s.line(20, 226, 580, 226, 2, { thick: true }); for (let k = 0; k <= 32; k++) s.line(20 + k * 17.5, k % 4 ? 218 : 212, 20 + k * 17.5, k % 4 ? 234 : 240, 2)
  s.text(20, 268, '0', { size: 20 }).text(566, 268, '1,024', { size: 20 })
  s.text(300, 268, 'a quarter of a step', { size: 20, c: 'q' })
  s.text(300, 318, 'word 1,000 stands at 1,000 \u00f7 4 = 250', { size: 21, bold: true }).text(300, 352, 'safe for far words, blurry for near ones', { size: 20, c: 'bad' })
})

draw('a5_ramp', 410, 'The idea of YaRN. Fast pairs keep their speed, because they show the order of near words. Slow pairs are slowed by the full factor, so they meet no new angle. Pairs in between get a mix.', (s) => {
  s.line(60, 262, 580, 262, 0).line(60, 262, 60, 40, 0)
  s.text(16, 72, '1\u00d7', { size: 21, bold: true, anchor: 'start' }).text(16, 246, '4\u00d7', { size: 21, bold: true, anchor: 'start' }).text(74, 32, 'slower by', { size: 20, c: 'q', anchor: 'start' })
  s.line(66, 64, 226, 64, 3, { thick: true }).curve([[226, 64], [286, 96], [350, 206], [402, 240]], 4, { thick: true }).line(402, 240, 578, 240, 2, { thick: true })
  s.line(226, 50, 226, 262, 0, { dash: true }).line(402, 50, 402, 262, 0, { dash: true })
  s.text(146, 100, 'keep', { size: 22, bold: true, c: 3 }).text(354, 110, 'mix', { size: 22, bold: true, c: 4 }).text(490, 216, 'slow down', { size: 22, bold: true, c: 2 })
  s.text(146, 294, 'fast pairs', { size: 21, bold: true }).text(490, 294, 'slow pairs', { size: 21, bold: true })
  s.text(146, 322, 'over 32 turns', { size: 19.5, c: 'q' }).text(490, 322, 'under 1 turn', { size: 19.5, c: 'q' }).text(314, 322, 'in training', { size: 19.5, c: 'q' })
  s.text(300, 368, 'near words stay sharp, far words stay familiar', { size: 21, bold: true })
})

draw('a5_grid', 410, 'A picture of 2 rows and 3 columns between words. Every patch has three numbers: time, row and column. Text words have three equal numbers, and the text goes on after the largest number used.', (s) => {
  s.box(12, 128, 80, 66, 0, ['*Look']).text(52, 222, '0 0 0', { size: 20, bold: true, c: 4 })
  const col = [1, 2, 3], x0 = 126
  for (let r = 0; r < 2; r++) for (let k = 0; k < 3; k++) s.box(x0 + k * 104, 62 + r * 108, 96, 98, 1, [`*1 ${1 + r} ${1 + k}`], { size: 21 })
  s.text(x0 + 152, 42, 'a picture', { size: 21, bold: true, c: 1 })
  s.box(466, 128, 122, 66, 0, ['*a dog']).text(527, 222, '4 4 4, 5 5 5', { size: 19.5, bold: true, c: 4 })
  s.text(x0 + 152, 306, 'time, row, column', { size: 21, bold: true, c: 1 })
  s.text(300, 350, '6 patches move the counter by only 3', { size: 21, bold: true }).text(300, 384, 'the next word takes the largest number + 1', { size: 20, c: 'q' })
})

draw('a5_u', 372, 'Accuracy by the place of the answer among 20 documents: 75.8 percent when it is first, 53.8 when it is tenth, 63.2 when it is last. Without any document it is 56.1.', (s) => {
  s.line(70, 300, 580, 300, 0).line(70, 300, 70, 36, 0)
  s.curve([[92, 62], [150, 196], [200, 232], [300, 262], [420, 250], [500, 232], [566, 178]], 1, { thick: true })
  s.line(74, 242, 580, 242, 'bad', { dash: true })
  s.circle(92, 62, 16, 1).circle(300, 262, 16, 'bad').circle(566, 178, 16, 1)
  s.text(112, 62, '75.8%', { size: 23, bold: true, anchor: 'start', c: 1 }).text(300, 290, '53.8%', { size: 23, bold: true, c: 'bad' }).text(584, 156, '63.2%', { size: 23, bold: true, anchor: 'end', c: 1 })
  s.text(330, 226, 'without documents: 56.1%', { size: 20, c: 'bad' })
  s.text(92, 332, 'first', { size: 21, bold: true }).text(300, 332, 'in the middle', { size: 21, bold: true }).text(562, 332, 'last', { size: 21, bold: true })
  s.text(300, 364, 'the place of the answer in the prompt', { size: 20, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

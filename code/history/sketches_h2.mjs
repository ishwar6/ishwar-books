// Whiteboard sketches of source part 2. Usage: node code/history/sketches_h2.mjs   (writes results/sketches_p2.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('h2_three', 400, 'Four streams run from left to right and meet in 2012: the idea of networks from 1958 and 1986, gaming chips from 2007, labelled photos from 2009, and small repairs from 2010 to 2012. They meet in AlexNet.', (s) => {
  const rows = [['the old idea', '1958, 1986', 4], ['gaming chips', 'CUDA, 2007', 1], ['labelled photos', 'ImageNet, 2009', 2], ['small repairs', 'ReLU, dropout', 0]]
  rows.forEach(([a, b, c], i) => { const y = 20 + i * 92; s.box(20, y, 220, 72, c, [`*${a}`, `~${b}`]); s.arrow(246, y + 36, 396, 176 + (i - 1.5) * 18, c, { thick: true }) })
  s.box(404, 116, 180, 124, 3, ['*AlexNet', '2012', '~26.2% to 15.3%'], { size: 23 })
  s.text(494, 284, 'none of the four', { size: 20 }).text(494, 310, 'was enough alone', { size: 20 })
})
draw('h2_dropout', 372, 'The same small network drawn twice. For the first picture, two of the four hidden neurons are crossed out. For the second picture, two others are crossed out.', (s) => {
  const net = (x, off, t) => {
    s.text(x + 120, 34, t, { size: 22, bold: true })
    const a = [0, 1, 2].map((i) => [x + 20, 92 + i * 90]), h = [0, 1, 2, 3].map((i) => [x + 120, 72 + i * 72]), o = [[x + 220, 138], [x + 220, 222]]
    h.forEach((p, i) => { if (!off.includes(i)) { a.forEach((q) => s.line(q[0] + 15, q[1], p[0] - 17, p[1], 0)); o.forEach((q) => s.line(p[0] + 17, p[1], q[0] - 15, q[1], 0)) } })
    a.forEach((p) => s.circle(...p, 30, 1)); o.forEach((p) => s.circle(...p, 30, 3)); h.forEach((p, i) => { s.circle(...p, 34, off.includes(i) ? 0 : 2); if (off.includes(i)) s.cross(...p, 14) })
  }
  net(20, [1, 2], 'photo 1'); net(340, [0, 3], 'photo 2'); s.line(300, 20, 300, 320, 0, { dash: true })
  s.text(300, 356, 'In use, all the neurons are back.', { size: 21 })
})
draw('h2_slide', 400, 'Left: a glass slide with a black dot in the middle. The dot points to a cell that stays quiet. Right: the edge of the glass throws a straight line, and the cell fires many times.', (s) => {
  s.text(150, 34, 'what they tested', { size: 22, bold: true }).text(450, 34, 'what the cell saw', { size: 22, bold: true, c: 2 }); s.line(300, 20, 300, 380, 0, { dash: true })
  s.box(60, 60, 180, 120, 1, [], { r: 4 }); s.circle(150, 120, 26, 0); s.out.push('<circle class="sk-f0" cx="150" cy="120" r="12"/>'); s.text(150, 206, 'a black dot', { size: 20 })
  s.box(360, 60, 180, 120, 0, [], { r: 4 }); s.line(400, 70, 500, 170, 2, { thick: true }).line(403, 69, 503, 169, 2, { thick: true }); s.text(450, 206, 'the edge of the glass', { size: 20 })
  for (const x of [60, 360]) s.line(x, 310, x + 180, 310, 0)
  s.line(110, 310, 110, 280, 0).line(190, 310, 190, 282, 0); for (let i = 0; i < 13; i++) s.line(378 + i * 12, 310, 378 + i * 12, 246, 2, { thick: true })
  s.text(150, 344, 'the cell: almost quiet', { size: 20 }).text(450, 344, '"like a machine gun"', { size: 21, bold: true, c: 2 })
  s.text(450, 374, 'one angle only', { size: 20 })
})
draw('h2_slideK', 420, 'A 6 by 6 picture, dark on the left and bright on the right. A 3 by 3 kernel with rows minus 1, 0, 1 lies on the edge. The output map is 4 by 4: columns 0, 3, 3, 0.', (s) => {
  const c = 38, X = 20, Y = 60; s.text(X + 3 * c, 36, 'the picture', { size: 21, bold: true })
  for (let r = 0; r < 6; r++) for (let k = 0; k < 6; k++) { s.box(X + k * c, Y + r * c, c - 3, c - 3, k > 2 ? 2 : 0, [], { r: 2 }); s.text(X + k * c + 17, Y + r * c + 25, k > 2 ? '1' : '0', { size: 19.5 }) }
  s.line(X + c - 3, Y + c - 3, X + 4 * c, Y + c - 3, 1, { thick: true }).line(X + c - 3, Y + 4 * c, X + 4 * c, Y + 4 * c, 1, { thick: true }).line(X + c - 3, Y + c - 3, X + c - 3, Y + 4 * c, 1, { thick: true }).line(X + 4 * c, Y + c - 3, X + 4 * c, Y + 4 * c, 1, { thick: true })
  s.text(322, 78, 'the kernel', { size: 21, bold: true, c: 1 }); for (let r = 0; r < 3; r++) ['-1', '0', '1'].forEach((t, k) => { s.box(268 + k * 36, 92 + r * 36, 33, 33, 1, [], { r: 2 }); s.text(284 + k * 36, 116 + r * 36, t, { size: 19.5 }) })
  s.arrow(268, 220, 394, 220, 0, { thick: true }).text(330, 250, 'slide it', { size: 20 })
  s.text(504, 78, 'the map', { size: 21, bold: true, c: 3 }); for (let r = 0; r < 4; r++) [0, 3, 3, 0].forEach((v, k) => { s.box(424 + k * 41, 98 + r * 41, 38, 38, v ? 3 : 0, [], { r: 2, hatch: !!v }); s.text(443 + k * 41, 125 + r * 41, String(v), { size: 21, bold: !!v }) })
  s.text(300, 334, 'Rows of the blue window: 0, 0, 1.', { size: 21 }).text(300, 366, '0 x (-1) + 0 x 0 + 1 x 1 = 1, and three rows make 3.', { size: 21 }).text(300, 398, 'The map is high only at the edge.', { size: 21, c: 3, bold: true })
})
draw('h2_line', 470, 'A winding path with seven stations: 1959 cells that find lines, 1979 Neocognitron, 1989 LeCun, 2012 AlexNet, 2014 VGG, 2015 ResNet, 2020 ViT.', (s) => {
  const P = [[100, 70, '1959', 'cat cells', 4], [300, 70, '1979', 'Neocognitron', 4], [500, 70, '1989', 'LeCun', 1], [500, 230, '2012', 'AlexNet', 2], [300, 230, '2014', 'VGG', 2], [100, 230, '2015', 'ResNet', 2], [100, 390, '2020', 'ViT', 3]]
  const note = ['find a line', 'find, forgive', 'learn from errors', 'much bigger', 'small windows', 'a shortcut', 'cut into words']
  P.forEach((p, i) => { const q = P[i + 1]; if (q) { if (p[1] === q[1]) s.arrow(p[0] + Math.sign(q[0] - p[0]) * 76, p[1], q[0] - Math.sign(q[0] - p[0]) * 78, q[1], 0, { thick: true }); else s.arrow(p[0], p[1] + 66, q[0], q[1] - 40, 0, { thick: true }) } })
  P.forEach(([x, y, a, b, c], i) => { s.box(x - 74, y - 36, 148, 68, c, [`*${a}`, b]); s.text(x, y + 56, note[i], { size: 19.5, c: 'q' }) })
  s.text(390, 384, 'from copying the brain', { size: 21 }).text(390, 414, 'to learning from data', { size: 21, bold: true, c: 3 })
})
draw('h2_road', 380, 'Three steps. First, words become points: cat and dog are near, bank is far. Second, a whole sentence is squeezed into one vector. Third, attention keeps every word and draws lines of different strength to the word being written.', (s) => {
  s.text(100, 34, '1. words', { size: 22, bold: true }).text(300, 34, '2. one vector', { size: 22, bold: true }).text(500, 34, '3. attention', { size: 22, bold: true }); s.line(200, 20, 200, 300, 0, { dash: true }).line(400, 20, 400, 300, 0, { dash: true })
  s.circle(56, 110, 16, 1).text(56, 92, 'cat', { size: 20 }).circle(100, 140, 16, 1).text(124, 132, 'dog', { size: 20, anchor: 'start' }).circle(140, 240, 16, 2).text(140, 274, 'violin', { size: 20 })
  for (let i = 0; i < 4; i++) { s.box(222 + i * 41, 64, 34, 34, 1, [], { r: 4 }); s.arrow(239 + i * 41, 102, 288 + i * 8, 158, 0) }
  s.box(266, 164, 70, 40, 'bad', [], { r: 4, hatch: true }); s.arrow(300, 208, 300, 242, 0, { thick: true }).box(266, 246, 70, 36, 3, [], { r: 4 })
  const w = [0, 1, 0, 0]; for (let i = 0; i < 4; i++) s.box(422 + i * 41, 64, 34, 34, 1, [], { r: 4, hatch: !!w[i] })
  for (let i = 0; i < 4; i++) s.arrow(439 + i * 41, 102, 486 + i * 9, 240, w[i] ? 2 : 0, { thick: !!w[i], dash: !w[i] })
  s.box(466, 246, 70, 36, 3, [], { r: 4 })
  s.text(100, 336, 'alike = near', { size: 20 }).text(300, 336, 'a tight squeeze', { size: 20, c: 'bad' }).text(500, 336, 'look back at all', { size: 20, c: 3 })
})
draw('h2_gan', 372, 'A forger with a box of noise makes a picture. It goes to a detective, who also sees real photos and answers: real or fake. Two arrows go back: one teaches the forger, one teaches the detective.', (s) => {
  s.box(20, 50, 120, 60, 0, ['noise']).arrow(144, 80, 186, 80, 0, { thick: true }).box(190, 40, 170, 80, 2, ['*generator', '~the forger'])
  s.box(20, 196, 120, 60, 1, ['real photos']).arrow(144, 226, 376, 190, 0, { thick: true }).arrow(364, 84, 424, 128, 0, { thick: true }).text(440, 90, 'a fake', { size: 20, anchor: 'start' })
  s.box(384, 134, 196, 84, 3, ['*discriminator', '~the detective']).arrow(482, 222, 482, 262, 0, { thick: true }).text(482, 288, 'real: 0.9   fake: 0.2', { size: 20 })
  s.arrow(372, 282, 268, 126, 2, { dash: true, thick: true }).text(200, 300, 'you were caught,', { size: 20, c: 2 }).text(200, 326, 'so do better', { size: 20, c: 2 })
  s.text(440, 340, 'They learn in turns.', { size: 20 })
})
draw('h2_search', 410, 'A tree of moves. From the top, three of seven branches are drawn strong and four are faint: the policy cuts the width. Two levels down the tree stops and a value is written, 0.7, 0.4 and 0.6: the value network cuts the depth.', (s) => {
  const X = [40, 125, 210, 300, 390, 475, 560], on = { 2: '0.4', 3: '0.7', 5: '0.6' }
  X.forEach((x, i) => { const g = i in on; s.line(300, 62, x, 138, g ? 1 : 0, { dash: !g, thick: g }); s.circle(x, 152, 28, g ? 1 : 0) }); s.circle(300, 46, 34, 4)
  for (const i of [2, 3, 5]) { s.line(X[i], 168, X[i] - 18, 232, 1, { thick: true }).line(X[i], 168, X[i] + 22, 232, 0, { dash: true }).circle(X[i] - 18, 246, 28, 1); s.arrow(X[i] - 18, 262, X[i] - 18, 288, 3, { thick: true }).text(X[i] - 18, 312, on[i], { size: 22, bold: true, c: 3 }) }
  s.text(20, 36, 'policy: look here', { size: 20, anchor: 'start', c: 1 }); s.text(20, 258, 'value: who', { size: 20, anchor: 'start', c: 3 }).text(20, 284, 'is winning?', { size: 20, anchor: 'start', c: 3 })
  s.text(300, 356, 'Dashed: never looked at.', { size: 21 }).text(300, 388, 'The search reads a few good lines, not all of them.', { size: 21 })
})
draw('h2_fold', 400, 'Four steps from left to right: a chain of beads; the same chain in three relatives with two beads that change together; a table of pairs with one marked cell; and the folded chain in which those two beads touch.', (s) => {
  const bead = (x, y, c) => s.circle(x, y, 20, c)
  s.text(150, 32, '1. the chain', { size: 21, bold: true }); for (let i = 0; i < 9; i++) bead(40 + i * 27, 66, i === 1 || i === 7 ? 2 : 1)
  s.text(450, 32, '2. its relatives', { size: 21, bold: true }); for (let r = 0; r < 3; r++) for (let i = 0; i < 9; i++) bead(342 + i * 27, 62 + r * 30, i === 1 || i === 7 ? [2, 3, 4][r] : 1)
  s.text(450, 166, 'two beads change together', { size: 20, c: 2 }); s.arrow(286, 76, 320, 88, 0, { thick: true }).arrow(450, 180, 450, 212, 0, { thick: true })
  for (let r = 0; r < 5; r++) for (let k = 0; k < 5; k++) s.box(392 + k * 26, 220 + r * 24, 23, 21, (r === 1 && k === 3) || (r === 3 && k === 1) ? 2 : 0, [], { r: 2, hatch: (r === 1 && k === 3) || (r === 3 && k === 1) })
  s.text(456, 374, '3. who is near whom?', { size: 21, bold: true }); s.arrow(376, 280, 268, 280, 0, { thick: true })
  const P = [[60, 214], [98, 234], [70, 258], [56, 288], [72, 318], [106, 330], [142, 318], [122, 242], [168, 222]].map(([x, y]) => [x + 30, y]); for (let i = 0; i < 8; i++) s.line(...P[i], ...P[i + 1], 0, { thick: true }); P.forEach((p, i) => bead(...p, i === 1 || i === 7 ? 2 : 1))
  s.text(150, 374, '4. the two beads touch', { size: 21, bold: true })
})
fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F, null, 1)); console.log(Object.keys(F).length, 'sketches')

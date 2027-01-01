// Whiteboard sketches of source part 7. Usage: node code/history/sketches_h7.mjs   (writes results/sketches_p7.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. what pre-training optimises
draw('h7_game', 330, 'A guessing game. The text so far is: the cat sat on the. The model gives mat 60 percent, floor 25 percent and moon 1 percent. Then the real word, mat, is shown and the model is corrected.', (s) => {
  s.text(20, 44, 'the cat sat on the', { anchor: 'start', bold: true, size: 26 }).box(270, 14, 80, 44, 2, ['*?'], { dash: true })
  s.text(20, 96, 'the model bets:', { anchor: 'start', c: 1, size: 21 })
  for (const [i, [w, p]] of [['mat', 60], ['floor', 25], ['moon', 1]].entries()) { const y = 114 + i * 52; s.text(92, y + 27, w, { anchor: 'end', size: 21 }); s.box(104, y, Math.max(8, p * 3.1), 38, i ? 0 : 1, [], { r: 4 }); s.text(116 + Math.max(8, p * 3.1), y + 27, p + '%', { anchor: 'start' }) }
  s.arrow(312, 60, 450, 108, 3, { bend: -34 }).box(400, 116, 182, 74, 3, ['*the book says:', 'mat'])
  s.text(300, 306, 'loss = how surprised the model is by the real word', { bold: true, size: 21 })
})
draw('h7_budget', 400, 'One budget can buy three things: a large model that reads little, a small model that reads a lot, or a balance. The test loss has its lowest point near the balance.', (s) => {
  s.line(60, 330, 570, 330).line(60, 330, 60, 40).text(20, 30, 'test loss', { anchor: 'start' })
  s.curve([[90, 84], [150, 176], [230, 250], [315, 270], [400, 250], [480, 176], [545, 78]], 1, { thick: true })
  s.circle(315, 270, 24, 3).text(315, 312, 'the best split', { c: 3, bold: true })
  s.box(104, 46, 178, 64, 2, ['small model', 'reads a lot']).box(352, 46, 150, 64, 4, ['large model', 'reads little'])
  s.arrow(150, 356, 500, 356, 0).text(325, 388, 'more weights, and so fewer tokens, for the same cost', { size: 20 })
})

// 2. data and tokenizer
draw('h7_sieve', 430, 'Web pages fall through four sieves. Menus and code, copies, and weak pages are caught. Clean text comes out at the bottom.', (s) => {
  s.shape([[20, 62], [330, 62], [220, 330], [130, 330]], 0)
  for (const [x, y] of [[40, 24], [90, 34], [140, 20], [188, 36], [238, 22], [286, 34], [320, 20]]) s.box(x - 15, y - 12, 30, 24, 1, [], { r: 3 })
  for (const [i, [t, c]] of [['menus and code', 2], ['broken text', 2], ['copies of other pages', 'bad'], ['pages that teach little', 4]].entries()) {
    const y = 102 + i * 58, k = (y - 62) / 268
    s.line(20 + 110 * k, y, 330 - 110 * k, y, c, { dash: true, thick: true }).arrow(334 - 110 * k, y, 356 - 110 * k, y, c)
    s.text(364 - 110 * k, y + 7, t, { anchor: 'start', size: 20, c })
  }
  s.arrow(175, 334, 175, 362, 3, { thick: true }).box(50, 368, 250, 48, 3, ['*text to learn from'])
})
draw('h7_tiles', 340, 'Tiles with letters of the word lowest are joined step by step: e and s, then es and t, then l and o, then lo and w. At the end two tiles remain: low and est.', (s) => {
  const row = (y, ws, on) => { let x = 24; for (const w of ws) { const n = w.length, W = 34 + n * 18; s.box(x, y, W, 46, on.includes(w) ? 3 : 1, ['*' + w], { size: 23, r: 6 }); x += W + 10 } }
  row(20, ['l', 'o', 'w', 'e', 's', 't'], []); row(98, ['l', 'o', 'w', 'es', 't'], ['es']); row(176, ['l', 'o', 'w', 'est'], ['est']); row(254, ['low', 'est'], ['low'])
  s.text(584, 50, 'letters', { anchor: 'end' }).text(584, 128, 'join e + s', { anchor: 'end', c: 3 }).text(584, 206, 'join es + t', { anchor: 'end', c: 3 }).text(584, 284, 'join l + o, then lo + w', { anchor: 'end', c: 3 })
  s.text(24, 330, 'the most frequent neighbours are joined first', { anchor: 'start', bold: true, size: 21 })
})

// 3. the layer
draw('h7_road', 380, 'Two roads through a layer. In 2017 the norm stands on the main road, so the signal must pass through it. Later the norm stands on the side road, and the main road stays free.', (s) => {
  s.text(20, 32, '2017: the norm is on the main road', { anchor: 'start', bold: true, c: 'bad', size: 21 })
  s.line(20, 120, 330, 120, 1, { thick: true }).box(334, 94, 100, 52, 'bad', ['*norm']).arrow(438, 120, 584, 120, 1, { thick: true })
  s.arrow(70, 116, 126, 78, 0).box(130, 52, 130, 46, 2, ['attention']).arrow(264, 78, 290, 104, 0).circle(302, 120, 30, 3, '+')
  s.text(20, 212, 'since GPT-2: the norm is on the side road', { anchor: 'start', bold: true, c: 3, size: 21 })
  s.arrow(20, 316, 584, 316, 1, { thick: true })
  s.arrow(70, 312, 116, 272, 0).box(120, 244, 92, 46, 3, ['*norm']).arrow(216, 267, 248, 267, 0).box(252, 244, 130, 46, 2, ['attention']).arrow(386, 272, 426, 300, 0).circle(440, 316, 30, 3, '+')
  s.text(584, 352, 'the main road stays free', { anchor: 'end', size: 20, c: 1 })
})
draw('h7_hands', 340, 'Two pairs of clock hands. The words cat and sat are two places apart at the start of a text and also later. All hands have turned, but the angle between the two hands is the same.', (s) => {
  const clock = (x, a, l1, l2, t) => { s.circle(x, 130, 190, 0); for (const [d, c, l] of [[a, 1, l1], [a + 60, 2, l2]]) { const r = d * Math.PI / 180; s.arrow(x, 130, x + 82 * Math.cos(r), 130 + 82 * Math.sin(r), c, { thick: true }); s.text(x + 118 * Math.cos(r), 137 + 112 * Math.sin(r), l, { c, bold: true }) } s.text(x, 276, t) }
  clock(140, -80, 'cat', 'sat', 'places 1 and 3'); clock(450, 50, 'cat', 'sat', 'places 101 and 103')
  s.text(300, 324, 'both hands turned; the angle stayed the same', { bold: true, size: 20 })
})

// 4. experts
draw('h7_team', 390, 'Two ways to train four experts. When their answers are blended, all four are corrected for each case and they depend on each other. When they compete, the one that does a case best gets most of the lesson and becomes a specialist.', (s) => {
  s.text(150, 32, 'blend', { bold: true, c: 'bad', size: 24 }).text(450, 32, 'compete', { bold: true, c: 3, size: 24 }).line(300, 20, 300, 370, 0, { dash: true })
  for (let i = 0; i < 4; i++) {
    const x = 44 + i * 70, X = 344 + i * 70
    s.circle(x, 200, 52, 2, String(i + 1)).arrow(150, 108, x, 168, 'bad')
    s.circle(X, 200, 52, i === 2 ? 3 : 0, String(i + 1)); i === 2 ? s.arrow(450, 108, X, 168, 3, { thick: true }) : s.line(450, 108, X, 168, 0, { dash: true })
  }
  s.box(84, 56, 132, 48, 1, ['one case']).box(384, 56, 132, 48, 1, ['one case'])
  s.lines(150, 282, ['all four share the blame,', 'and all four change']).lines(450, 282, ['the preferred one gets', 'most of the lesson'])
  s.text(150, 356, 'they stay mixed', { c: 'bad', bold: true }).text(450, 356, 'they specialise', { c: 3, bold: true })
})
draw('h7_senses', 360, 'A picture is cut into squares, a sound into short slices and a text into tokens. All become vectors in one row, and one decoder reads the row.', (s) => {
  for (let i = 0; i < 9; i++) s.box(24 + (i % 3) * 40, 24 + Math.floor(i / 3) * 40, 36, 36, 1, [], { r: 3 })
  s.curve([[222, 84], [240, 40], [256, 126], [272, 30], [290, 130], [306, 54], [322, 104], [342, 84]], 2, { thick: true }); for (const x of [252, 284, 316]) s.line(x, 26, x, 140, 0, { dash: true })
  s.box(426, 56, 150, 56, 3, ['a red ball'])
  s.text(82, 170, 'picture').text(282, 170, 'sound').text(500, 170, 'words')
  for (let i = 0; i < 12; i++) s.box(30 + i * 46, 216, 38, 38, i < 5 ? 1 : i < 9 ? 2 : 3, [], { r: 5 })
  s.arrow(82, 180, 130, 210, 1).arrow(282, 180, 336, 210, 2).arrow(500, 180, 510, 210, 3)
  s.arrow(300, 260, 300, 288, 0, { thick: true }).box(150, 294, 300, 52, 4, ['*one decoder reads the row'])
})

// 5. training at scale
draw('h7_cuts', 400, 'Three ways to share the work of a large model. Data parallel: each machine has the whole model and a part of the batch. Tensor parallel: each matrix is cut. Pipeline: each machine has some layers.', (s) => {
  const col = [1, 2]
  const layers = (x, f) => { for (let l = 0; l < 4; l++) f(x, 62 + l * 52) }
  s.text(96, 34, 'share the data', { bold: true }).text(300, 34, 'cut the matrices', { bold: true }).text(504, 34, 'cut the stack', { bold: true })
  layers(18, (x, y) => s.box(x, y, 72, 42, 1, [], { r: 4 }).box(x + 84, y, 72, 42, 2, [], { r: 4 }))
  layers(222, (x, y) => s.box(x, y, 76, 42, 1, [], { r: 4 }).box(x + 80, y, 76, 42, 2, [], { r: 4 }))
  layers(426, (x, y) => s.box(x, y, 156, 42, y < 160 ? 1 : 2, [], { r: 4 }))
  s.lines(96, 302, ['two full copies,', 'swap once a step']).lines(300, 302, ['each layer is split,', 'swap in each one']).lines(504, 302, ['first layers here,', 'last layers there'])
  s.box(150, 348, 30, 30, 1, [], { r: 4 }).text(188, 370, 'machine A', { anchor: 'start' }).box(330, 348, 30, 30, 2, [], { r: 4 }).text(368, 370, 'machine B', { anchor: 'start' })
})
draw('h7_saves', 300, 'A training run as a line. Green flags are saves. A machine fails. The work since the last save, in red, is lost and must be done again.', (s) => {
  s.line(24, 150, 410, 150, 1, { thick: true }).line(300, 150, 410, 150, 'bad', { thick: true })
  for (const x of [60, 180, 300]) s.line(x, 150, x, 84, 3, { thick: true }).shape([[x, 84], [x + 44, 98], [x, 112]], 3)
  s.text(60, 66, 'save', { c: 3, bold: true }).text(180, 66, 'save', { c: 3, bold: true }).text(300, 66, 'save', { c: 3, bold: true })
  s.cross(412, 150, 14).text(412, 120, 'a GPU fails', { c: 'bad', bold: true }).arrow(408, 176, 306, 176, 'bad', { bend: -46 })
  s.text(356, 240, 'lost work, done again', { c: 'bad' })
  s.text(20, 284, 'too many saves: slow. Too few: much is lost.', { anchor: 'start', bold: true, size: 20 })
})

// 6. serving and the end
draw('h7_draft', 360, 'A small fast model writes four words: on, the, old, mat. The large model checks all four in one pass. It accepts on and the, and replaces old with red. The guess mat is not used.', (s) => {
  s.box(16, 30, 150, 62, 2, ['*small model', 'writes fast']); const w = ['on', 'the', 'old', 'mat']
  w.forEach((t, i) => s.box(196 + i * 98, 36, 86, 50, 2, [t], { size: 22 }))
  s.box(16, 154, 150, 62, 1, ['*large model', 'checks once'])
  w.forEach((t, i) => { const x = 239 + i * 98; s.arrow(x, 92, x, 150, 0); if (i < 2) s.tick(x, 182, 15); else if (i < 3) s.cross(x, 182, 13); else s.text(x, 189, 'not used', { size: 20 }) })
  s.arrow(435, 204, 435, 240, 1).box(392, 246, 86, 50, 3, ['*red'], { size: 22 }); s.box(196, 246, 86, 50, 3, ['on'], { size: 22 }).box(294, 246, 86, 50, 3, ['the'], { size: 22 })
  s.text(300, 340, 'three words for one pass of the large model', { bold: true, size: 21 })
})
draw('h7_whole', 510, 'The road of the whole section as a winding path: 1805 a line through dots, 1943 a neuron, 1986 learning by going back, 2012 a deep net sees, 2017 attention, 2020 scale, 2022 people teach it, 2024 it learns to reason, and then a question mark.', (s) => {
  s.curve([[30, 60], [300, 54], [540, 70], [572, 150], [320, 196], [60, 212], [30, 310], [300, 338], [540, 350], [566, 440], [470, 460]], 0, { thick: true })
  const P = [[70, 58, 1, '1805', 'a line', 'through dots'], [300, 54, 1, '1943', 'a neuron', 'on paper'], [500, 64, 2, '1986', 'errors', 'go back'], [440, 182, 2, '2012', 'a deep', 'net sees'], [250, 200, 3, '2017', 'the Trans-', 'former'], [80, 212, 3, '2020', 'the laws', 'of scale'], [120, 326, 4, '2022', 'people', 'teach it'], [340, 340, 4, '2024', 'it learns', 'to reason']]
  for (const [x, y, c, yr, a, b] of P) s.circle(x, y, 20, c).text(x, y - 18, yr, { bold: true, c, size: 22 }).text(x, y + 34, a).text(x, y + 58, b)
  s.circle(446, 464, 52, 'bad', '?', 28).text(404, 472, 'what comes next', { anchor: 'end', bold: true, size: 22 })
})

fs.writeFileSync(new URL('results/sketches_p7.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

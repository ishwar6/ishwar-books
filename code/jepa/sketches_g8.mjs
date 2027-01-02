// Whiteboard sketches of JEPA page group 8. Usage: node code/jepa/sketches_g8.mjs   (writes results/sketches_g8.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ---------- 29: vision and language
draw('vl_near', 330, 'Two correct answers to one question. As words they share nothing and stand far apart. As embeddings they lie close together, and one guess can sit near both.', (s) => {
  s.text(150, 32, 'as words', { bold: true }).text(450, 32, 'as embeddings', { bold: true }).line(300, 20, 300, 276, 0, { dash: true })
  s.box(20, 62, 260, 52, 3, ['the lamp is turned off']).box(20, 190, 260, 52, 3, ['room will go dark'])
  s.arrow(130, 122, 130, 182, 'bad', { thick: true }).text(216, 158, 'no word shared', { c: 'bad' })
  s.circle(424, 130, 24, 3).circle(478, 168, 24, 3).circle(448, 156, 20, 2)
  s.text(414, 104, 'lamp off', { c: 3 }).text(520, 206, 'room dark', { c: 3 })
  s.arrow(388, 236, 438, 170, 2, { thick: true }).text(374, 258, 'one guess', { c: 2, bold: true })
  s.text(300, 312, 'same meaning, so one target area and not two', { bold: true, size: 21 })
})

draw('vl_parts', 420, 'The four parts of VL-JEPA. The video goes through an encoder with 304 million numbers, frozen for most of the training, then with the question into a predictor with 490 million. The answer goes through a text encoder. The two embeddings meet in the loss. A decoder writes words only when needed.', (s) => {
  s.box(14, 24, 120, 50, 1, ['*video']).box(14, 104, 120, 50, 1, ['*question'])
  s.box(174, 14, 170, 72, 1, ['*X-encoder', '~mostly frozen'], { hatch: true }).arrow(136, 49, 170, 49, 1)
  s.box(174, 126, 170, 72, 2, ['*predictor', '~8 Llama layers']).arrow(258, 90, 258, 122, 1).arrow(136, 132, 170, 150, 1)
  s.text(360, 44, '304M', { c: 1, anchor: 'start' }).text(174, 222, '490M, trained', { c: 2, anchor: 'start' })
  s.arrow(348, 162, 420, 162, 2, { thick: true }).circle(452, 162, 54, 2, 'ŝy')
  s.box(14, 268, 120, 50, 3, ['*answer']).box(174, 258, 170, 72, 3, ['*Y-encoder', '~EmbeddingGemma'])
  s.arrow(136, 293, 170, 293, 3).arrow(348, 293, 420, 293, 3, { thick: true }).circle(452, 293, 54, 3, 'sy')
  s.arrow(452, 192, 452, 262, 'bad').arrow(452, 262, 452, 192, 'bad').text(468, 234, 'loss', { c: 'bad', bold: true, anchor: 'start' })
  s.arrow(480, 148, 514, 112, 0, { dash: true }).box(490, 54, 100, 52, 0, ['*decoder'], { dash: true })
  s.text(528, 36, 'if needed')
  s.text(300, 388, 'training compares two embeddings, no word is written', { bold: true, size: 21 })
})

// ---------- 30: text
draw('tx_average', 372, 'A hidden patch can have the values 0.9 or 1.1, and the average 1.0 is a good answer. A hidden word can be hot, plus one, or cold, minus one, and the average 0 is no word.', (s) => {
  const axis = (y, name) => { s.line(40, y, 560, y, 0).text(20, y - 82, name, { anchor: 'start', bold: true }) }
  const X = (v) => 300 + v * 190
  axis(120, 'a hidden patch of fur')
  s.circle(X(0.9), 120, 24, 3).circle(X(1.1), 120, 24, 3).circle(X(1), 120, 16, 2)
  s.text(X(0.9) - 8, 154, '0.9', { c: 3 }).text(X(1.1) + 8, 154, '1.1', { c: 3 }).text(X(1), 92, 'guess 1.0', { c: 2, bold: true }).text(370, 102, 'error 0.01')
  axis(276, 'a hidden word: "the soup is ..."')
  s.circle(X(1), 276, 24, 3).circle(X(-1), 276, 24, 3).circle(X(0), 276, 20, 2)
  s.text(X(1), 312, 'hot, +1', { c: 3 }).text(X(-1), 312, 'cold, −1', { c: 3 }).text(X(0), 248, 'guess 0', { c: 2, bold: true }).text(X(0), 312, 'error 1, and no word', { c: 'bad' })
  s.text(300, 354, 'the average of two patches is a patch', { bold: true, size: 21 })
})

draw('tx_views', 320, 'LLM-JEPA. One language model reads a request in words and, separately, the code that answers it. Extra predictor tokens turn the embedding of the text into a guess for the embedding of the code.', (s) => {
  s.box(14, 30, 190, 56, 1, ['*the request', '~in words']).box(14, 214, 190, 56, 3, ['*the code', '~that answers it'])
  s.box(246, 30, 120, 240, 0, ['*one', '*language', '*model'])
  s.arrow(208, 58, 242, 58, 1, { thick: true }).arrow(208, 242, 242, 242, 3, { thick: true })
  s.arrow(370, 58, 434, 58, 2, { thick: true }).text(404, 36, '[PRED]', { c: 2 }).circle(470, 58, 56, 2, 'guess', 19.5)
  s.arrow(370, 242, 434, 242, 3, { thick: true }).circle(470, 242, 56, 3, 'true', 19.5)
  s.arrow(470, 92, 470, 208, 'bad').arrow(470, 208, 470, 92, 'bad').text(486, 156, 'cosine', { c: 'bad', anchor: 'start', bold: true })
  s.text(300, 308, '+ the usual loss on the next word', { bold: true, size: 21 })
})

// ---------- 31: other data
draw('od_patch', 470, 'Four kinds of data and their patch. Sound: a square of the spectrogram. Graph: a group of connected nodes. Point cloud: a small cluster of points. Heart: a short time slot in all leads at once. The hidden part is hatched.', (s) => {
  s.line(300, 16, 300, 420, 0, { dash: true }).line(16, 218, 584, 218, 0, { dash: true })
  s.text(150, 32, 'sound', { bold: true }).text(450, 32, 'graph', { bold: true }).text(150, 250, 'points', { bold: true }).text(450, 250, 'heart', { bold: true })
  for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) { const h = (i === 2 || i === 3) && j < 2; s.box(42 + i * 36, 54 + j * 36, 32, 32, h ? 3 : 1, [], { hatch: h, r: 4 }) }
  s.text(150, 194, 'a square of the picture')
  const g = [[352, 70], [390, 110], [344, 130], [470, 64], [518, 84], [482, 122], [430, 150], [540, 140]]
  for (const [a, b] of [[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5], [1, 3], [5, 6], [1, 6], [5, 7]]) s.line(...g[a], ...g[b], 0)
  g.forEach(([x, y], i) => s.circle(x, y, 20, i >= 3 && i <= 5 ? 3 : 1))
  s.text(450, 194, 'a group of nodes')
  const cl = [[70, 300], [130, 340], [200, 296], [236, 350]]
  cl.forEach(([x, y], k) => { for (let i = 0; i < 6; i++) s.circle(x + 17 * Math.cos(i * 1.05 + k), y + 17 * Math.sin(i * 1.05 + k), 9, k === 2 ? 3 : 1) })
  s.text(150, 406, 'a cluster of 32 points')
  for (let l = 0; l < 3; l++) { const y = 288 + l * 36; for (let b = 0; b < 4; b++) { const x = 336 + b * 58; s.line(x, y, x + 20, y, 1).line(x + 20, y, x + 26, y - 20, 1).line(x + 26, y - 20, x + 32, y + 8, 1).line(x + 32, y + 8, x + 37, y, 1).line(x + 37, y, x + 58, y, 1) } }
  s.box(452, 262, 58, 114, 3, [], { hatch: true, r: 4 })
  s.text(450, 406, 'one moment, in all leads')
  s.text(300, 452, 'green: hidden, and predicted as an embedding', { c: 3, bold: true, size: 21 })
})

draw('od_ladder', 300, 'Three steps, from a weak to a good case for JEPA. Top: strong rivals and several tests, sound and heart scans. Middle: one paper, its own test. Bottom: compared and did not help, such as health records.', (s) => {
  s.box(30, 200, 170, 60, 'bad', ['*did not help', '~in a fair test']).box(215, 140, 170, 120, 2, ['*one paper', '~its own test']).box(400, 70, 170, 190, 3, ['*tested well', '~strong rivals,', '~several tests'])
  s.text(115, 184, 'health records', { c: 'bad' }).text(300, 124, 'graphs, policies', { c: 2 }).text(485, 54, 'sound, heart scans', { c: 3 })
  s.line(16, 260, 584, 260, 0).text(300, 290, 'higher step = a better case for JEPA', { bold: true })
})

// ---------- 32: why it is good
draw('good_views', 360, 'Two photos of the same dog in different rain. The dog is the same in both, the drops are not. Rebuilding must copy every drop. Predicting one photo from the other keeps only the dog.', (s) => {
  const dog = (x, y) => s.shape([[x, y], [x + 64, y], [x + 64, y + 42], [x + 54, y + 42], [x + 54, y + 24], [x + 12, y + 24], [x + 12, y + 42], [x, y + 42]], 1).circle(x + 78, y - 8, 32, 1)
  s.box(20, 50, 200, 150, 0).box(380, 50, 200, 150, 0); dog(70, 116); dog(430, 116)
  const rain = (x0, set) => set.forEach(([x, y]) => s.line(x0 + x, y, x0 + x - 6, y + 16, 4))
  rain(20, [[22, 66], [60, 74], [110, 62], [160, 78], [186, 120], [34, 130], [178, 166], [26, 172]])
  rain(380, [[40, 62], [84, 82], [132, 66], [182, 70], [20, 104], [176, 140], [36, 158], [188, 176]])
  s.text(120, 34, 'one view', { bold: true }).text(480, 34, 'another view', { bold: true })
  s.arrow(230, 116, 370, 116, 2, { thick: true }).text(300, 98, 'predict', { c: 2, bold: true }).text(300, 146, 'the dog')
  s.text(300, 246, 'violet: new in every view, so nobody can predict it', { c: 4, bold: true })
  s.text(300, 290, 'rebuild: pay for every drop', { c: 'bad', size: 21 }).text(300, 326, 'predict the embedding: the drops cost nothing to drop', { c: 3, size: 21 })
})

draw('good_strength', 330, 'How strong the evidence is for six claims. Measured by another group too: steady features under noise, and motion. Two dots: the embedding target in three papers, few labels and planning speed with one outside check. One dot, authors only: less compute.', (s) => {
  const rows = [['steady under noise', 3, 'another group', 3], ['motion in video', 3, 'another group too', 3], ['embedding target, not pixels', 2, 'three papers', 0], ['few labels', 2, 'one outside check', 0], ['less compute', 1, 'authors only', 0], ['fast planning', 2, 'one outside check', 0]]
  rows.forEach(([t, n, w, c], i) => { const y = 40 + i * 46; s.text(14, y, t, { anchor: 'start', bold: true }); for (let k = 0; k < 3; k++) k < n ? s.circle(330 + k * 30, y - 2, 22, 3) : s.circle(330 + k * 30, y - 2, 22, 0); s.text(428, y, w, { anchor: 'start', c: c === 3 ? 3 : 0, size: 19.5 }) })
  s.text(300, 318, 'more green = harder to explain away', { c: 3, bold: true })
})

// ---------- 33: why it is bad
draw('bad_compass', 340, 'Two pictures of the loss and the usefulness. In some studies a lower loss goes with better results. In others the loss still falls and the result stays flat.', (s) => {
  s.text(150, 32, 'in some studies', { bold: true }).text(450, 32, 'in others', { bold: true }).line(300, 20, 300, 290, 0, { dash: true })
  for (const x of [50, 350]) s.line(x, 60, x, 250, 0).line(x, 250, x + 210, 250, 0)
  s.text(154, 276, 'loss gets lower →').text(454, 276, 'loss gets lower →')
  ;[[70, 226], [105, 190], [140, 160], [178, 122], [214, 96], [246, 74]].forEach(([x, y], i) => s.circle(x, y, 14 + i * 4, 3))
  ;[[366, 140], [394, 128], [422, 142], [450, 130], [478, 141], [506, 129], [536, 138]].forEach(([x, y]) => s.circle(x, y, 20, 2))
  s.text(92, 84, 'useful', { c: 3 }).text(452, 96, 'no better plans', { c: 'bad', bold: true })
  s.text(300, 322, 'both are measured, so check the task itself', { bold: true, size: 21 })
})

draw('bad_lost', 350, 'A chest scan in two parts. The ribs repeat, so the predictor fills them in well: the skill of a probe goes from 0.921 to 0.873. The small spot is not foreseen by its neighbours, so it fades: 0.388 to 0.271.', (s) => {
  const ribs = (x, c) => { for (let i = 0; i < 5; i++) s.curve([[x, 84 + i * 32], [x + 70, 70 + i * 32], [x + 140, 84 + i * 32]], c, { thick: true }) }
  s.text(130, 34, 'what the target holds', { bold: true }).text(470, 34, 'what the guess holds', { bold: true })
  s.box(40, 52, 180, 180, 0).box(380, 52, 180, 180, 0); ribs(60, 3); ribs(400, 2)
  s.circle(150, 130, 26, 'bad').circle(490, 130, 26, 0)
  s.arrow(232, 142, 368, 142, 2, { thick: true }).text(300, 124, 'predict', { c: 2, bold: true })
  s.text(130, 268, 'anatomy 0.921', { c: 3 }).text(470, 268, 'anatomy 0.873', { c: 2 }).text(130, 300, 'disease 0.388', { c: 'bad' }).text(470, 300, 'disease 0.271', { c: 'bad', bold: true })
  s.text(300, 338, 'what neighbours do not foretell, fades', { bold: true, size: 21 })
})

// ---------- 34: what is missing
draw('miss_z', 350, 'A ball rolls behind a box and can come out left or right. Without a hidden variable the model gives one guess in the middle, where the ball never is. With z there is one guess for each way.', (s) => {
  const side = (x, name) => { s.text(x + 130, 34, name, { bold: true }).box(x + 84, 110, 92, 70, 0, ['box']).circle(x + 130, 214, 24, 1); s.arrow(x + 130, 250, x + 130, 230, 1) }
  side(10, 'today: one guess'); side(330, 'with z: two guesses'); s.line(300, 20, 300, 290, 0, { dash: true })
  for (const x of [10, 330]) s.circle(x + 40, 84, 24, 3).circle(x + 220, 84, 24, 3)
  s.circle(140, 84, 24, 2).text(140, 62, '?', { c: 'bad', bold: true })
  s.arrow(428, 104, 388, 90, 4, { thick: true }).arrow(492, 104, 532, 90, 4, { thick: true })
  s.text(376, 126, 'z = 1', { c: 4, bold: true }).text(548, 126, 'z = 2', { c: 4, bold: true })
  s.text(150, 284, 'nothing ever comes out here', { c: 'bad' }).text(460, 284, 'pick z, get one way', { c: 4 })
  s.text(300, 332, 'green: where the ball really comes out', { c: 3, bold: true })
})

draw('miss_order', 400, 'Our order of the open problems: keep what matters, a score that measures progress, several futures and doubt, long plans, memory, and fair tests under all of them.', (s) => {
  const r = [['1  keep what matters', 'the target may drop it', 'bad'], ['2  a score for progress', 'near is not almost there', 2], ['3  several futures, and doubt', 'z is still missing', 4], ['4  long plans', 'levels help in some tasks', 2], ['5  memory and speed', 'hidden or moving things', 1], ['6  fewer action labels', 'video has no actions', 1]]
  r.forEach(([a, b, c], i) => { s.box(14, 14 + i * 52, 306, 44, c, []).text(28, 36 + i * 52, a, { anchor: 'start', bold: true, size: 20 }).text(334, 36 + i * 52, b, { anchor: 'start' }) })
  s.box(14, 338, 572, 46, 3, ['*fair tests carry all of them'])
})

fs.writeFileSync(new URL('./results/sketches_g8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

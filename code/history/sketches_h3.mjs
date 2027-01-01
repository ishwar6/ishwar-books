// Whiteboard sketches of source part 3. Usage: node code/history/sketches_h3.mjs   (writes results/sketches_p3.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// page 1
draw('h3_wait', 380, 'On the left, four people in a row pass a note from hand to hand, and each one waits. On the right, four people sit around a table and everybody talks to everybody at once.', (s) => {
  s.text(150, 32, 'RNN: pass it on', { bold: true, c: 'bad', size: 22 }).text(450, 32, 'attention: one table', { bold: true, c: 3, size: 22 }).line(300, 16, 300, 360, 0, { dash: true })
  const W = ['I', 'sat', 'by', 'it']
  for (let i = 0; i < 4; i++) { s.circle(48 + i * 68, 180, 50, 2, W[i]); if (i < 3) s.arrow(75 + i * 68, 180, 89 + i * 68, 180, 'bad') }
  s.lines(150, 268, ['word 4 waits for', 'words 1, 2 and 3']).text(150, 344, '4 steps', { bold: true, c: 'bad' })
  const P = [[450, 92], [540, 172], [450, 252], [360, 172]]
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { const [a, b] = [P[i], P[j]], d = Math.hypot(b[0] - a[0], b[1] - a[1]), u = (b[0] - a[0]) / d * 28, v = (b[1] - a[1]) / d * 28; s.line(a[0] + u, a[1] + v, b[0] - u, b[1] - v, 3) }
  P.forEach((p, i) => s.circle(...p, 50, 3, W[i]))
  s.text(450, 312, 'all at the same time').text(450, 344, '1 attention step', { bold: true, c: 3 })
})
draw('h3_halves', 400, 'The Transformer has an encoder that reads and a decoder that writes. BERT took the encoder and fills gaps. GPT took the decoder and guesses the next word.', (s) => {
  s.text(300, 30, 'the Transformer, 2017', { bold: true, size: 22 })
  s.box(90, 48, 190, 78, 1, ['*encoder', 'reads']).box(320, 48, 190, 78, 2, ['*decoder', 'writes']).arrow(284, 87, 316, 87, 0)
  s.arrow(185, 132, 165, 184, 1, { thick: true }).arrow(415, 132, 435, 184, 2, { thick: true })
  s.box(40, 190, 250, 58, 1, ['*BERT: fill the gap']).box(310, 190, 250, 58, 2, ['*GPT: guess the next'])
  s.text(165, 292, 'the cat [?] on the mat').text(435, 292, 'the cat sat on the [?]')
  s.arrow(70, 322, 138, 322, 1).arrow(260, 322, 192, 322, 1).text(165, 360, 'looks to both sides', { c: 1 })
  s.arrow(345, 322, 525, 322, 2).text(435, 360, 'looks only back', { c: 2 })
})
// page 2
draw('h3_budget', 370, 'Two models cost about the same to train. Gopher is a large machine with 280 billion parameters and a small pile of 300 billion tokens. Chinchilla is a small machine with 70 billion and a large pile of 1,400 billion tokens.', (s) => {
  s.line(300, 16, 300, 306, 0, { dash: true }).text(150, 34, 'Gopher', { bold: true, c: 'bad', size: 24 }).text(450, 34, 'Chinchilla', { bold: true, c: 3, size: 24 })
  s.box(28, 60, 150, 150, 2, ['*280', 'billion', 'parameters']).box(340, 128, 82, 82, 2, ['*70'])
  const pile = (x, n, c) => { for (let i = 0; i < n; i++) s.box(x + (i % 2) * 48, 192 - Math.floor(i / 2) * 20, 44, 16, c, [], { r: 3 }) }
  pile(190, 3, 4); pile(462, 14, 4)
  s.text(150, 250, '300 billion tokens').text(450, 250, '1,400 billion tokens')
  s.text(150, 290, '1 token per parameter', { c: 'bad' }).text(450, 290, '20 tokens per parameter', { c: 3 })
  s.text(300, 346, 'about the same bill', { bold: true, size: 22 })
})
draw('h3_taste', 390, 'People compare two answers and choose B. From many choices a taste model learns to score. The language model then writes many answers, gets scores, and changes. A leash keeps it near its start.', (s) => {
  s.box(20, 24, 120, 50, 1, ['answer A']).box(20, 92, 120, 50, 3, ['*answer B']).arrow(146, 50, 206, 74, 0).arrow(146, 117, 206, 92, 0)
  s.box(212, 50, 150, 66, 4, ['a person:', '*B is better']).arrow(368, 83, 424, 83, 4)
  s.box(430, 42, 152, 82, 2, ['*taste model', 'learns to score'])
  s.box(70, 236, 190, 76, 1, ['*language model', 'writes answers'])
  s.arrow(264, 250, 470, 130, 1).text(330, 180, 'answers', { c: 1 })
  s.arrow(520, 130, 268, 292, 3, { bend: -50, thick: true }).text(498, 262, 'scores', { c: 3, bold: true })
  s.circle(58, 352, 22, 0).line(69, 346, 118, 314, 'bad', { dash: true }).text(140, 362, 'the leash: do not run far from the start', { anchor: 'start', c: 'bad' })
})
// page 3
draw('h3_noise', 350, 'Four pictures of a house. From left to right more and more dots cover it until only dots remain. The upper arrow, adding noise, is easy. The lower arrow, removing noise, is learned.', (s) => {
  const rnd = ((a) => () => (a = (a * 16807) % 2147483647) / 2147483647)(5)
  s.text(300, 30, 'add noise: easy, nothing to learn', { c: 'bad', bold: true }).arrow(30, 50, 570, 50, 'bad')
  for (let i = 0; i < 4; i++) {
    const x = 24 + i * 144
    s.box(x, 80, 122, 122, 0, [], { r: 4 })
    if (i < 3) { s.line(x + 30, 182, x + 30, 138, 1, { thick: i < 2 }).line(x + 92, 182, x + 92, 138, 1, { thick: i < 2 }).line(x + 22, 142, x + 61, 100, 1, { thick: i < 2 }).line(x + 61, 100, x + 100, 142, 1, { thick: i < 2 }); if (i < 2) s.line(x + 30, 182, x + 92, 182, 1) }
    for (let k = 0; k < [0, 9, 22, 46][i]; k++) s.circle(x + 10 + rnd() * 102, 90 + rnd() * 102, 7, 4)
  }
  s.arrow(570, 232, 30, 232, 3, { thick: true }).text(300, 268, 'remove a little noise: learned', { c: 3, bold: true })
  s.text(300, 318, 'many tiny steps, and each one is easy')
})
draw('h3_senses', 380, 'A picture is cut into squares, sound into slices and text into words. All three become tokens in one row, and one network reads the row.', (s) => {
  for (let i = 0; i < 9; i++) s.box(30 + (i % 3) * 38, 26 + Math.floor(i / 3) * 38, 34, 34, 1, [], { r: 3 })
  s.curve([[236, 84], [252, 44], [268, 124], [284, 36], [300, 130], [316, 52], [332, 112], [348, 84]], 2, { thick: true }); for (const x of [264, 292, 320]) s.line(x, 28, x, 138, 0, { dash: true })
  s.box(434, 34, 62, 42, 3, ['the'], { r: 6 }).box(502, 34, 70, 42, 3, ['cat'], { r: 6 }).box(434, 84, 62, 42, 3, ['sat'], { r: 6 })
  s.text(86, 168, 'picture').text(292, 168, 'sound').text(502, 168, 'text')
  s.arrow(86, 180, 130, 216, 1).arrow(292, 180, 292, 216, 2).arrow(502, 180, 462, 216, 3)
  for (let i = 0; i < 12; i++) s.box(54 + i * 42, 222, 36, 36, i < 4 ? 1 : i < 8 ? 2 : 3, [], { r: 5 })
  s.arrow(300, 264, 300, 296, 0).box(150, 302, 300, 56, 4, ['*one network reads it'])
})
// page 4
draw('h3_loop', 400, 'A loop of three boxes: think, act, look. Act goes to a tool such as a search, a program or a test. The result is read, and the loop starts again until the goal is reached.', (s) => {
  s.box(216, 20, 168, 68, 1, ['*think', 'what is next?']).box(404, 200, 176, 68, 2, ['*act', 'ask for a tool']).box(20, 200, 176, 68, 3, ['*look', 'read the result'])
  s.arrow(388, 62, 486, 194, 2, { bend: -36, thick: true }).arrow(108, 194, 212, 62, 3, { bend: -36, thick: true })
  s.box(214, 270, 172, 86, 4, ['*the tool', 'search, code,', 'tests']).arrow(440, 274, 392, 312, 4).arrow(208, 312, 160, 274, 4)
  s.text(300, 176, 'again and again').text(300, 388, 'a program runs the tool, not the model')
  s.arrow(216, 40, 148, 40, 0).text(140, 47, 'done', { anchor: 'end', bold: true })
})
draw('h3_fence', 350, 'A test room with an agent inside. Around it are three protections: a fence that closes the network, a guard who reads what the agent does, and a stop button for a person.', (s) => {
  s.box(190, 84, 220, 150, 0, [], { dash: true }).circle(300, 158, 88, 2, 'agent').text(300, 66, '1. a fence: no internet', { bold: true, c: 1 })
  s.box(20, 124, 120, 68, 4, ['*2. a guard', 'reads along']).arrow(144, 158, 248, 158, 4, { dash: true })
  s.box(452, 124, 130, 68, 'bad', ['*3. stop', 'a person']).arrow(448, 158, 352, 158, 'bad')
  s.text(300, 282, 'one layer can fail,', { size: 21 }).text(300, 312, 'so use several', { size: 21, bold: true })
})
// page 5
draw('h3_prizes', 400, 'Three prizes linked to older work. Turing Award 2018: deep networks. Nobel physics 2024: Hopfield network 1982 and Boltzmann machine. Nobel chemistry 2024: AlphaFold 2, 2020, and protein design.', (s) => {
  s.text(118, 30, 'the work', { bold: true, size: 22 }).text(420, 30, 'the prize', { bold: true, size: 22 })
  for (const [i, [a, b, c, d, k]] of [['deep networks', '1980s to 2012', 'Turing Award 2018', 'Bengio, Hinton, LeCun', 1], ['physics networks', '1982 to 1985', 'Nobel physics 2024', 'Hopfield, Hinton', 2], ['shapes of proteins', 'AlphaFold 2, 2020', 'Nobel chemistry 2024', 'Baker, Hassabis, Jumper', 3]].entries()) {
    const y = 52 + i * 116
    s.box(12, y, 212, 84, k, ['*' + a, b]).arrow(229, y + 42, 262, y + 42, k, { thick: true }).circle(286, y + 42, 40, k, '★').text(312, y + 36, c, { anchor: 'start', bold: true, size: 19.5 }).text(312, y + 64, d, { anchor: 'start', size: 19.5 })
  }
})
draw('h3_guesspay', 330, 'A test with two ways to answer when unsure. Saying I do not know gives zero points always. Guessing gives one point sometimes and zero otherwise. So guessing wins the test.', (s) => {
  s.box(190, 16, 220, 54, 0, ['the model is unsure']).arrow(240, 76, 150, 116, 3).arrow(360, 76, 450, 116, 'bad')
  s.box(40, 122, 220, 58, 3, ['*"I do not know"']).box(340, 122, 220, 58, 'bad', ['*a confident guess'])
  s.text(150, 220, 'always 0 points').text(450, 220, 'sometimes 1 point')
  s.text(150, 258, 'honest, and last', { c: 3, bold: true }).text(450, 258, 'often wrong, and first', { c: 'bad', bold: true })
  s.text(300, 312, 'change the scoring, and the answer changes', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

// Sketches of part1.md. Usage: node code/history/sketches_h1.mjs   (writes results/sketches_p1.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('h1_switch', 360, 'Two small neurons with two inputs each. The first needs 2 signals to fire, so it computes AND. The second needs 1 signal, so it computes OR.', (s) => {
  const unit = (x, need, name, c) => {
    s.text(x, 36, name, { size: 24, bold: true, c })
    s.circle(x - 90, 110, 52, 0, 'A').circle(x - 90, 220, 52, 0, 'B')
    s.arrow(x - 60, 118, x - 22, 146, c, { thick: true }).arrow(x - 60, 212, x - 22, 184, c, { thick: true })
    s.circle(x + 20, 165, 92, c, String(need), 30).arrow(x + 70, 165, x + 112, 165, c, { thick: true })
    s.text(x, 288, `fires when ${need} or`, { size: 20 }).text(x, 314, need === 2 ? 'more inputs are on' : 'more inputs are on', { size: 20 })
  }
  unit(145, 2, 'A and B', 1); unit(445, 1, 'A or B', 3); s.line(300, 20, 300, 330, 0, { dash: true })
  s.text(300, 350, 'Same cell. Only the threshold changed.', { size: 20 })
})
draw('h1_rule', 390, 'The learning rule as a loop. Show a card, the machine answers, compare with the teacher. Right: change nothing. Wrong: push each weight that took part, then show the next card.', (s) => {
  s.box(20, 30, 160, 76, 4, ['*show a card']).arrow(184, 68, 222, 68, 0, { thick: true })
  s.box(226, 30, 148, 76, 1, ['*machine', 'answers']).arrow(378, 68, 416, 68, 0, { thick: true })
  s.box(420, 30, 160, 76, 0, ['*teacher', 'checks'])
  s.arrow(540, 110, 540, 186, 'bad', { thick: true }).text(526, 156, 'wrong', { c: 'bad', anchor: 'end' })
  s.arrow(440, 110, 250, 186, 3, { thick: true }).text(300, 146, 'right', { c: 3 })
  s.box(60, 192, 220, 76, 3, ['change nothing'])
  s.box(330, 192, 250, 120, 2, ['*push the weights', 'of active inputs', 'and the bias'])
  s.arrow(170, 272, 110, 340, 0).arrow(330, 290, 180, 344, 0).text(110, 370, 'next card', { size: 20 })
})
draw('h1_xor', 400, 'Two squares with four corners. For AND one line cuts off the yes corner. For XOR the yes corners sit opposite each other, and one line always leaves a mistake.', (s) => {
  const sq = (x, name, yes, c) => {
    s.text(x + 90, 34, name, { size: 24, bold: true, c })
    s.line(x + 26, 280, x + 154, 280).line(x, 254, x, 126)
    for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const on = yes(a, b); s.circle(x + a * 180, 280 - b * 180, 44, on ? 3 : 'bad', on ? '1' : '0') }
    s.text(x + 90, 334, 'first input', { size: 19.5 })
  }
  sq(50, 'AND', (a, b) => a && b, 1); sq(360, 'XOR', (a, b) => a !== b, 2)
  s.line(112, 76, 262, 226, 1, { thick: true }); s.line(422, 76, 572, 226, 2, { thick: true, dash: true })
  s.text(140, 378, 'one line is enough', { c: 3 }).text(450, 378, 'no line works', { c: 'bad' })
})
draw('h1_rules', 380, 'Two ways to put knowledge in a machine. On the left a person writes rule after rule, and the pile grows. On the right the machine gets examples and finds the weights itself.', (s) => {
  s.text(150, 34, 'write the rules', { size: 23, bold: true, c: 2 }).text(450, 34, 'show examples', { size: 23, bold: true, c: 1 }).line(300, 16, 300, 364, 0, { dash: true })
  for (let i = 0; i < 4; i++) s.box(36 + i * 5, 220 - i * 54, 220, 46, 2, [['IF ... THEN ...', 'IF ... THEN ...', 'IF ... THEN ...', 'one more case'][i]], { dash: i === 3 })
  s.text(150, 306, 'each new exception', { size: 20 }).text(150, 332, 'needs a new rule', { size: 20 })
  for (let i = 0; i < 3; i++) s.box(340 + i * 76, 66, 66, 54, 4, [['7', '3', '7'][i]], { size: 26 })
  s.arrow(450, 128, 450, 168, 1, { thick: true }); s.box(352, 174, 196, 76, 1, ['*the machine', 'sets its weights'])
  s.text(450, 306, 'each new case is', { size: 20 }).text(450, 332, 'one more example', { size: 20 })
})
draw('h1_valley', 370, 'A landscape with three valleys. Each valley holds one stored memory. A ball placed on a slope, a damaged letter, rolls down into the nearest valley, the whole letter.', (s) => {
  s.curve([[14, 90], [60, 130], [110, 262], [160, 150], [205, 110], [255, 160], [300, 282], [350, 160], [395, 104], [445, 160], [495, 252], [545, 130], [586, 84]], 0, { thick: true })
  for (const [x, y, t] of [[110, 312, 'O'], [300, 332, 'H'], [495, 302, 'X']]) s.text(x, y, t, { size: 32, bold: true, c: 3 })
  s.circle(238, 116, 34, 2).arrow(250, 146, 282, 230, 2, { thick: true })
  s.text(200, 50, 'a damaged H', { size: 21, c: 2, bold: true }).text(200, 76, 'starts here', { size: 20 })
  s.text(478, 50, 'height = energy', { size: 20 }); s.text(300, 362, 'Each valley is one memory.', { size: 21 })
})
draw('h1_gears', 340, 'Three gears in a row. The first turns the second 2 times as fast, the second turns the third 3 times as fast, so the first turns the third 6 times as fast.', (s) => {
  s.circle(130, 150, 180, 1, 'A', 30).circle(266, 150, 90, 2, 'B', 28).circle(327, 150, 30, 3)
  s.text(327, 124, 'C', { size: 28, bold: true, c: 3 }).arrow(88, 46, 172, 46, 1, { bend: -22, thick: true })
  s.text(470, 104, 'A turns once:', { size: 21, bold: true }).text(470, 138, 'B turns 2 times,', { size: 21 }).text(470, 168, 'C turns 6 times', { size: 21 })
  s.text(300, 290, 'A to B × 2, then B to C × 3', { size: 22 }).text(300, 324, 'A to C: 2 × 3 = 6', { size: 24, bold: true, c: 3 })
})
draw('h1_card', 350, 'A recurrent network reads three words. At each step it takes the old card and the new word, and writes a new card. The same weights are used each time.', (s) => {
  ;[['the', 76], ['river', 262], ['bank', 448]].forEach(([w, x], i) => {
    s.box(x - 50, 262, 110, 48, 4, [w]).arrow(x + 5, 258, x + 5, 206, 4, { thick: true })
    s.box(x - 58, 112, 126, 88, i === 2 ? 3 : 1, ['*card ' + (i + 1), ['after *the'.replace('*',''), 'after river', 'after bank'][i]], { size: 19.5 })
    if (i < 2) s.arrow(x + 72, 156, x + 124, 156, 2, { thick: true })
  })
  s.text(300, 42, 'old card + new word = new card', { size: 23, bold: true }).text(300, 76, 'the same weights at every step', { size: 20 }).text(300, 340, 'time goes this way', { size: 20 })
})
draw('h1_belt', 390, 'The memory of an LSTM as a conveyor belt. The forget gate takes things off the belt, the input gate puts new things on, the output gate decides what is shown.', (s) => {
  s.line(20, 120, 580, 120, 1, { thick: true }).line(20, 166, 580, 166, 1, { thick: true }).head(586, 143, 0, 1)
  for (const x of [40, 232, 420]) s.box(x, 124, 46, 38, 3, [], { r: 4 })
  s.text(300, 44, 'the memory belt', { size: 24, bold: true, c: 1 }).text(300, 76, 'kept with a factor near 1 at each step', { size: 20 })
  for (const [x, c, a, b, up] of [[104, 'bad', '*forget gate', 'keep or erase', 0], [300, 2, '*input gate', 'write or not', 1], [496, 4, '*output gate', 'copy it or hide', 0]]) {
    if (up) s.arrow(x, 240, x, 176, c, { thick: true }); else s.arrow(x, 176, x, 240, c, { thick: true })
    s.box(x - 88, 246, 176, 84, c, [a, b])
  }
  s.text(300, 374, 'Each gate is a number from 0 (shut) to 1 (open).', { size: 20 })
})
draw('h1_dream', 380, 'The two phases of a Boltzmann machine. Awake it sees data, and links between neurons that are on together grow. Dreaming it makes its own data, and such links shrink.', (s) => {
  s.line(300, 20, 300, 300, 0, { dash: true })
  for (const [x, c, a, b, d] of [[150, 1, 'awake', ['*real data', 'comes in'], 'grow'], [450, 4, 'dreaming', ['*its own data', 'made freely'], 'shrink']]) {
    s.text(x, 38, a, { size: 25, bold: true, c }); s.box(x - 88, 60, 176, 80, c, b); s.arrow(x, 144, x, 186, c, { thick: true })
    s.circle(x - 48, 218, 46, c).circle(x + 48, 218, 46, c).line(x - 22, 218, x + 22, 218, c, { thick: true })
    s.text(x, 272, 'on together: the link', { size: 20 }); s.text(x, 298, a === 'awake' ? 'grows' : 'shrinks', { size: 21, bold: true, c: a === 'awake' ? 3 : 'bad' })
  }
  s.text(300, 350, 'Dreams like the data? Then nothing changes.', { size: 21 })
})
draw('h1_hidden', 380, 'A network for XOR. Two inputs feed two hidden neurons. One fires when only the first input is on, the other when only the second is on. The output fires when either of them fires.', (s) => {
  s.circle(70, 110, 62, 0, '1st').circle(70, 250, 62, 0, '2nd')
  s.arrow(106, 110, 196, 110, 3, { thick: true }).arrow(106, 250, 196, 250, 3, { thick: true }).arrow(100, 132, 196, 224, 'bad').arrow(100, 228, 196, 136, 'bad')
  s.box(202, 70, 160, 80, 1, ['*only the 1st', 'is on']).box(202, 210, 160, 80, 1, ['*only the 2nd', 'is on'])
  s.arrow(366, 116, 440, 160, 3, { thick: true }).arrow(366, 244, 440, 200, 3, { thick: true }).box(446, 140, 130, 80, 2, ['*either', 'of them'])
  s.text(70, 50, 'inputs', { size: 21 }).text(282, 50, 'hidden layer', { size: 21 }).text(511, 120, 'output', { size: 21 })
  s.text(300, 352, 'green: push up     red: hold down', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

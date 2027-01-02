// Whiteboard sketches of page group 1. Usage: node code/jepa/sketches_g1.mjs   (writes results/sketches_g1.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ---- jepa-predict-the-meaning ----
draw('ball', 372, 'A ball rolls on a table and goes behind a box. Its place, its speed and its side can be guessed. The turn of the scratch, the dust and the light on it cannot.', (s) => {
  s.line(14, 168, 586, 168, 0, { thick: true })
  s.circle(70, 140, 50, 1).line(58, 128, 80, 146, 1).arrow(104, 140, 186, 140, 1, { thick: true })
  s.box(204, 54, 190, 112, 0, [], { hatch: true })
  s.circle(299, 140, 46, 2, '?')
  s.circle(526, 140, 50, 3).arrow(410, 140, 490, 140, 2, { dash: true })
  s.text(84, 96, 'seen', { c: 1, bold: true }).text(299, 40, 'hidden', { c: 2, bold: true }).text(526, 96, 'truth', { c: 3, bold: true })
  s.box(14, 204, 276, 154, 3).text(152, 234, 'you can guess', { bold: true }).lines(152, 298, ['where it is', 'how fast it goes', 'when it comes out'])
  s.box(310, 204, 276, 154, 4).text(448, 234, 'you cannot guess', { bold: true }).lines(448, 298, ['how the scratch lies', 'where the dust went', 'how the light falls'])
})

draw('arch', 470, 'The JEPA architecture. The context x goes through an encoder and gives the embedding s x. The predictor turns s x into a guess of s y. An optional z may help it. The target y goes through a second encoder and gives s y. The distance D compares the guess with s y.', (s) => {
  s.text(120, 28, 'the part you see', { c: 1, bold: true }).text(478, 28, 'the hidden part', { c: 3, bold: true })
  // right column: the target
  s.box(398, 396, 160, 56, 3, ['*target y']).arrow(478, 392, 478, 342, 3, { thick: true }).box(398, 282, 160, 56, 3, ['encoder']).arrow(478, 278, 478, 232, 3, { thick: true }).box(408, 176, 140, 52, 3, ['*s', ]).text(491, 211, 'y', { size: 19.5 })
  // left column: the context
  s.box(40, 396, 160, 56, 1, ['*context x']).arrow(120, 392, 120, 342, 1, { thick: true }).box(40, 282, 160, 56, 1, ['encoder']).arrow(120, 278, 120, 232, 1, { thick: true }).box(50, 176, 140, 52, 1, ['*s']).text(133, 211, 'x', { size: 19.5 })
  // predictor and the comparison
  s.arrow(120, 172, 120, 122, 2, { thick: true }).box(40, 62, 160, 56, 2, ['*predictor'])
  s.circle(262, 176, 46, 4, 'z').arrow(246, 156, 204, 116, 4, { dash: true })
  s.text(296, 216, 'optional extra', { c: 4, size: 19.5 })
  s.arrow(206, 90, 300, 90, 2, { thick: true }).text(252, 74, 'guess', { c: 2, bold: true })
  s.box(306, 60, 120, 60, 'bad', ['*distance'])
  s.arrow(478, 172, 432, 104, 3, { thick: true })
})

draw('trap', 330, 'Two models with perfect loss. Each sees a fast ball and a slow ball before the box. The left model answers 6, 1 for the fast one and 4, 0.5 for the slow one, for guess and truth. The right model answers zero, zero for both.', (s) => {
  s.text(150, 28, 'learned', { bold: true, c: 3 }).text(450, 28, 'collapsed', { bold: true, c: 'bad' })
  s.line(300, 12, 300, 318, 0, { dash: true })
  const row = (x, y, d, c, what, out, oc) => { s.circle(x, y, d, c).arrow(x + 28, y, x + 68, y, 0); s.box(x + 74, y - 26, 146, 52, oc, ['*' + out]); s.text(x + 147, y + 50, what, { size: 19.5, c: 'q' }) }
  row(40, 76, 34, 1, 'fast ball', '(6, 1)', 3); row(40, 176, 34, 1, 'slow ball', '(4, 0.5)', 3)
  row(338, 76, 34, 1, 'fast ball', '(0, 0)', 'bad'); row(338, 176, 34, 1, 'slow ball', '(0, 0)', 'bad')
  s.text(150, 276, 'distance 0', { bold: true }).text(150, 306, 'and it knows the ball', { size: 20 })
  s.text(450, 276, 'distance 0', { bold: true }).text(450, 306, 'and it knows nothing', { size: 20 })
})

// ---- jepa-why-not-pixels ----
draw('fork', 356, 'A ball rolls towards a stone. It can go left or right, each in half of the cases. The average of the two lies in the middle, behind the stone, where the ball never goes.', (s) => {
  s.circle(300, 322, 44, 1).arrow(300, 294, 300, 232, 1, { thick: true })
  s.shape([[272, 216], [284, 192], [314, 188], [330, 206], [326, 224], [278, 226]], 0).text(348, 216, 'stone', { anchor: 'start', size: 19.5, c: 'q' })
  s.arrow(268, 190, 130, 92, 3, { thick: true }).arrow(332, 184, 470, 92, 3, { thick: true })
  s.circle(106, 76, 46, 3).circle(494, 76, 46, 3)
  s.text(106, 36, 'left, 50%', { c: 3, bold: true }).text(494, 36, 'right, 50%', { c: 3, bold: true })
  s.circle(300, 90, 46, 2, '0').text(300, 36, 'the best single guess', { c: 2, bold: true }).cross(300, 142, 10)
  s.text(170, 250, 'the ball never', { size: 19.5, c: 'q' }).text(170, 276, 'goes there', { size: 19.5, c: 'q' }).arrow(190, 228, 274, 122, 0, { dash: true })
})

draw('effort', 330, 'Two bars for two parts of a photo. The soft part holds 90 percent of the pixel variance and gives 45 percent accuracy. A part with 20 percent of the variance, edges and texture, gives 55 percent.', (s) => {
  const row = (y, name, sub, v, acc, c) => {
    s.text(16, y, name, { anchor: 'start', bold: true }).text(16, y + 28, sub, { anchor: 'start', size: 19.5, c: 'q' })
    s.text(250, y - 2, 'pixel variance', { anchor: 'end', size: 19.5 })
  }
  s.text(14, 34, 'large soft shapes', { anchor: 'start', bold: true })
  s.text(30, 76, 'share of pixel variance', { anchor: 'start', size: 19.5 }).box(270, 54, 2.5 * 90, 32, 1, ['90%'], { r: 6 })
  s.text(30, 122, 'names the object', { anchor: 'start', size: 19.5 }).box(270, 100, 2.5 * 45, 32, 2, ['45%'], { r: 6 })
  s.line(14, 156, 586, 156, 0, { dash: true })
  s.text(14, 194, 'edges and texture', { anchor: 'start', bold: true })
  s.text(30, 236, 'share of pixel variance', { anchor: 'start', size: 19.5 }).box(270, 214, 2.5 * 20, 32, 1, ['20%'], { r: 6 })
  s.text(30, 282, 'names the object', { anchor: 'start', size: 19.5 }).box(270, 260, 2.5 * 55, 32, 3, ['55%'], { r: 6 })
  s.text(414, 282, 'more', { c: 3, bold: true, anchor: 'start' })
})

// ---- jepa-lecuns-plan ----
draw('modules', 470, 'The machine. The world sends a picture to perception. Perception gives the state to the world model. The actor proposes actions to the world model. The world model gives imagined states to the cost. The cost answers the actor. Memory stores states. The configurator sets up all of them. The actor sends one action to the world.', (s) => {
  s.box(14, 14, 572, 50, 4, ['configurator: sets up all the others for the task'])
  s.box(14, 104, 160, 60, 1, ['*perception']).box(222, 176, 172, 80, 2, ['*world model', '~what if?'])
  s.box(426, 104, 160, 60, 0, ['*memory']).box(426, 268, 160, 84, 'bad', ['*cost', '~how bad?'])
  s.box(14, 268, 160, 84, 2, ['*actor', '~tries plans'])
  s.arrow(120, 168, 216, 206, 1, { thick: true }).text(196, 166, 'now', { size: 19.5, c: 1, anchor: 'start' })
  s.arrow(398, 200, 470, 168, 0).arrow(398, 236, 448, 264, 0, { thick: true })
  s.arrow(130, 264, 216, 234, 2, { thick: true })
  s.arrow(420, 322, 180, 322, 'bad', { thick: true }).text(300, 312, 'this plan costs 2.25', { size: 19.5 })
  s.box(14, 404, 572, 52, 3, ['*the world'])
  s.arrow(50, 356, 50, 400, 2, { thick: true }).text(64, 386, 'only the first action', { size: 19.5, c: 2, anchor: 'start' })
  s.curve([[6, 420], [2, 300], [2, 190], [8, 146]], 1, { dash: true }).head(12, 138, -0.9, 1)
})

draw('floors', 378, 'Two levels of a plan. The upper level: office, airport, Paris. The lower level: door, street, taxi, airport. The airport of the upper level is the goal of the lower level.', (s) => {
  s.text(14, 30, 'upper level: hours', { anchor: 'start', bold: true })
  s.box(14, 48, 130, 58, 1, ['office']).arrow(150, 77, 222, 77, 2, { thick: true }).box(228, 48, 140, 58, 2, ['*airport']).arrow(374, 77, 446, 77, 2, { thick: true }).box(452, 48, 134, 58, 3, ['*Paris'])
  s.arrow(298, 112, 298, 168, 3, { thick: true, dash: true }).text(314, 148, 'becomes the goal below', { anchor: 'start', c: 3, size: 20 })
  s.text(14, 196, 'lower level: minutes', { anchor: 'start', bold: true })
  s.box(14, 216, 110, 54, 1, ['office']).arrow(128, 243, 160, 243, 2, { thick: true }).box(166, 216, 110, 54, 2, ['street']).arrow(280, 243, 312, 243, 2, { thick: true }).box(318, 216, 110, 54, 2, ['taxi']).arrow(432, 243, 464, 243, 2, { thick: true }).box(470, 216, 116, 54, 3, ['*airport'])
  s.arrow(222, 276, 222, 318, 0, { dash: true }).text(300, 350, 'and below that: doors, stairs, single steps', { size: 20 })
})

// ---- jepa-where-it-came-from ----
draw('pmax', 424, 'PMAX of 1992 beside JEPA. In PMAX, network T1 reads one input and its output should equal the output of T2, which reads another input. In JEPA there is an extra predictor between the two outputs.', (s) => {
  s.text(146, 28, 'PMAX, 1992', { bold: true }).text(454, 28, 'JEPA, 2022', { bold: true }).line(300, 14, 300, 410, 0, { dash: true })
  const col = (x, c, a, b) => s.box(x - 58, 350, 116, 50, c, [a]).arrow(x, 346, x, 302, c, { thick: true }).box(x - 58, 246, 116, 52, c, [b])
  col(76, 1, 'input 1', 'T1'); col(218, 3, 'input 2', 'T2')
  s.arrow(76, 242, 76, 112, 1, { thick: true }).arrow(218, 242, 218, 112, 3, { thick: true })
  s.box(22, 56, 250, 52, 'bad', ['small distance'])
  s.text(147, 156, 'T1 itself', { size: 19.5 }).text(147, 182, 'guesses T2', { size: 19.5 })
  col(382, 1, 'x', 'encoder'); col(526, 3, 'y', 'encoder')
  s.arrow(382, 242, 382, 212, 1, { thick: true }).box(320, 156, 124, 52, 2, ['*predictor']).arrow(382, 152, 382, 112, 2, { thick: true }).arrow(526, 242, 526, 112, 3, { thick: true })
  s.box(330, 56, 250, 52, 'bad', ['small distance'])
})

// ---- jepa-the-debate ----
draw('tree', 366, 'A path of tokens inside a green band of correct answers. At one token the path leaves the band and continues in red. A dashed arrow shows the way back.', (s) => {
  s.box(14, 60, 572, 104, 3).text(28, 46, 'answers that are still correct', { anchor: 'start', c: 3, bold: true })
  const X = [52, 132, 212, 292]
  X.forEach((x, i) => { s.circle(x, 112, 34, 1); if (i) s.arrow(X[i - 1] + 20, 112, x - 20, 112, 1, { thick: true }) })
  s.arrow(312, 112, 352, 112, 1, { dash: true }).circle(372, 112, 34, 1).arrow(392, 112, 432, 112, 1, { dash: true }).circle(452, 112, 34, 1).arrow(472, 112, 540, 112, 1, { dash: true })
  s.arrow(302, 130, 352, 212, 'bad', { thick: true }).circle(366, 232, 34, 'bad').arrow(386, 232, 432, 232, 'bad', { thick: true }).circle(452, 232, 34, 'bad').arrow(472, 232, 540, 232, 'bad', { thick: true })
  s.text(310, 196, 'chance e', { anchor: 'end', c: 'bad', bold: true })
  s.arrow(462, 212, 526, 134, 3, { dash: true, thick: true }).text(524, 192, 'r', { anchor: 'start', c: 3, bold: true, size: 24 })
  s.lines(300, 306, ['without the way back: everything ends in the red part', 'with it: answers can return to the green part'])
})

draw('child', 380, 'Bytes compared. January 2024: text 20 trillion bytes, child about 1,150 trillion bytes. November 2026: text about 100 trillion bytes, child about 115 trillion bytes.', (s) => {
  const row = (y, name, v, c, t) => { s.text(118, y + 26, name, { anchor: 'end' }).box(130, y, Math.max(8, v * 0.3), 38, c, [], { r: 4 }); s.text(142 + Math.max(8, v * 0.3), y + 26, t, { anchor: 'start', bold: true, c }) }
  s.text(14, 30, 'January 2024, in trillion bytes', { anchor: 'start', bold: true })
  row(48, 'text read', 20, 1, '20'); row(98, 'child saw', 1150, 3, '1,150')
  s.line(14, 168, 586, 168, 0, { dash: true })
  s.text(14, 204, 'November 2026, in trillion bytes', { anchor: 'start', bold: true })
  row(222, 'text read', 100, 1, '100'); row(272, 'child saw', 115, 3, '115')
  s.text(300, 354, 'from 50 times more to about the same', { bold: true })
})

draw('three', 320, 'Three questions in three boxes. Are language models enough? Do we need world models? Is JEPA the best way to learn them? A yes to one does not give a yes to the next.', (s) => {
  const row = (y, c, q, w) => s.box(14, y, 572, 78, c, ['*' + q, w])
  row(14, 1, '1. Are language models enough?', 'the two arguments of this page are about this')
  row(120, 4, '2. Do we need world models?', 'many agree, also those who predict pixels')
  row(226, 2, '3. Is JEPA the best way to learn them?', 'only measurements can answer')
})

fs.writeFileSync(new URL('./results/sketches_g1.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

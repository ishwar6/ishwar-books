// Whiteboard sketches of page group 7. Usage: node code/jepa/sketches_g7.mjs   (writes results/sketches_g7.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const thick = { thick: true }

// ---- jepa-leworldmodel ----
draw('g7_lewm_train', 420, 'The picture now and the next picture go through the same encoder. The predictor gets the first embedding and the action and makes a guess. The guess is compared with the second embedding. All embeddings go into SIGReg.', (s) => {
  s.box(12, 40, 120, 66, 1, ['picture', 'now']).box(12, 238, 120, 66, 3, ['next', 'picture'])
  s.box(174, 40, 120, 66, 0, ['encoder']).box(174, 238, 120, 66, 0, ['encoder']).line(234, 112, 234, 232, 0, { dash: true }).text(246, 178, 'the same', { anchor: 'start' })
  s.arrow(138, 73, 168, 73, 0, thick).arrow(138, 271, 168, 271, 0, thick)
  s.arrow(300, 73, 352, 73, 1, thick).box(358, 40, 120, 66, 2, ['predictor']).text(418, 24, 'action', { c: 2, bold: true })
  s.arrow(418, 112, 418, 148, 2, thick).text(430, 172, 'guess', { c: 2, bold: true, anchor: 'start' }).arrow(418, 182, 418, 226, 2, thick)
  s.arrow(300, 271, 352, 271, 3, thick).box(358, 232, 226, 78, 0, ['*1. distance', 'guess to truth'], { hatch: true })
  s.arrow(234, 310, 234, 346, 0, thick).box(60, 350, 348, 54, 0, ['*2. SIGReg: keep the cloud round'], { hatch: true })
})
draw('g7_lewm_speed', 300, 'LeWorldModel keeps one vector of 192 numbers for a picture and plans in 0.98 seconds. DINO-WM keeps all patches and plans in 47 seconds.', (s) => {
  s.box(14, 104, 96, 96, 1, ['one', 'picture']).arrow(116, 128, 168, 82, 0, thick).arrow(116, 178, 168, 226, 0, thick)
  s.text(262, 34, 'one vector', { bold: true, c: 3 }).box(178, 54, 168, 42, 3, ['192 numbers'])
  for (let i = 0; i < 6; i++) for (let j = 0; j < 4; j++) s.box(186 + i * 26, 186 + j * 24, 18, 16, 2, [], { r: 2 })
  s.text(262, 168, 'all patches', { bold: true, c: 2 })
  s.arrow(356, 74, 402, 74, 0, thick).arrow(356, 230, 402, 230, 0, thick)
  s.box(410, 40, 176, 70, 3, ['*0.98 s', 'LeWorldModel'], { hatch: true }).box(410, 196, 176, 70, 2, ['*47 s', 'DINO-WM'], { hatch: true })
  s.text(498, 158, 'for one plan', { bold: true })
})
draw('g7_lewm_protocol', 330, 'Two tests of the same weights. With a goal 25 steps ahead and 50 steps of time the score is 84 percent. With a goal 100 steps ahead and 150 steps of time it is 14 percent.', (s) => {
  const row = (y, x2, c, a, b, r) => {
    s.circle(44, y, 30, 1).line(64, y, x2 - 20, y, 0, { dash: true }).circle(x2, y, 30, 3).text(14, y - 34, a, { anchor: 'start', bold: true }).text(14, y + 46, b, { anchor: 'start' })
    s.box(468, y - 34, 118, 68, c, ['*' + r], { hatch: true, size: 28 })
  }
  row(82, 140, 3, 'goal 25 steps ahead', '50 steps of time: the code', '84%'); row(232, 428, 'bad', 'goal 100 steps ahead', '150 steps of time: the old appendix', '14%')
  s.text(300, 318, 'same weights, same planner', { bold: true, size: 21 })
})

// ---- jepa-train-a-world-model ----
draw('g7_grid_model', 330, 'On the left the grid world: the agent goes right, from square A to square B. On the right the embedding space: the point of A plus the arrow for right lands close to the point of B. The gap is the loss.', (s) => {
  s.text(136, 30, 'the world', { bold: true })
  for (let i = 0; i <= 4; i++) s.line(36 + i * 50, 56, 36 + i * 50, 256, 0).line(36, 56 + i * 50, 236, 56 + i * 50, 0)
  s.text(111, 190, 'A', { c: 1, bold: true, size: 26 }).text(161, 190, 'B', { c: 3, bold: true, size: 26 }).arrow(122, 214, 152, 214, 2, thick)
  s.text(136, 290, 'the move: right', { c: 2, bold: true })
  s.text(434, 30, 'the points in the head', { bold: true }).arrow(246, 156, 292, 156, 0, thick).box(304, 56, 282, 200, 0, [])
  s.circle(346, 196, 20, 1).text(346, 230, 'A', { c: 1, bold: true, size: 24 }).arrow(360, 190, 474, 142, 2, thick).circle(520, 112, 20, 3).text(546, 106, 'B', { c: 3, bold: true, size: 24 })
  s.line(480, 138, 510, 118, 'bad', { dash: true }).text(426, 112, 'the gap', { c: 'bad', bold: true }).text(470, 226, 'arrow for right', { c: 2 })
  s.text(434, 290, 'A + arrow should be B', { bold: true })
})
draw('g7_grid_why', 330, 'Three maps. The large map has the right order and steers well. The small map has the same order and steers as well. In the lump the order is gone, and the agent is lost.', (s) => {
  const map = (cx, k, c) => { const n = 4; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) s.circle(cx + (i - 1.5) * k, 130 + (j - 1.5) * k, 11, c) }
  map(104, 44, 3); map(304, 17, 3)
  for (const [x, y] of [[0, 0], [5, 3], [-4, 5], [3, -6], [-5, -3], [7, -2], [1, 7]]) s.circle(500 + x, 130 + y, 11, 'bad')
  s.text(104, 30, 'a large map', { bold: true }).text(304, 30, 'a small map', { bold: true }).text(500, 30, 'a lump', { bold: true })
  s.text(104, 244, 'order: right', { c: 3 }).text(304, 244, 'order: right', { c: 3 }).text(500, 244, 'order: lost', { c: 'bad' })
  s.text(104, 276, 'it steers', { c: 3, bold: true }).text(304, 276, 'it steers', { c: 3, bold: true }).text(500, 276, 'it is lost', { c: 'bad', bold: true })
  s.text(300, 318, 'the planner only asks: which point is nearer?', { bold: true })
})

// ---- jepa-good-prediction-bad-plan ----
draw('g7_plan_horseshoe', 400, 'A corridor of six places. In the embedding space it is bent like a horseshoe. Place 6 lies 5 steps from place 1 on foot and only 1 away in a straight line. The way back first makes the distance larger: 1, then 1.41, then 2.24.', (s) => {
  s.text(300, 30, 'the world: a corridor', { bold: true })
  for (let i = 0; i < 6; i++) { s.circle(90 + i * 84, 76, 38, i === 0 ? 3 : i === 5 ? 1 : 0).text(90 + i * 84, 83, String(i + 1), { bold: true }); if (i < 5) s.line(112 + i * 84, 76, 152 + i * 84, 76, 0) }
  s.text(176, 146, 'the embedding space', { bold: true })
  const P = [[90, 346], [90, 264], [90, 182], [212, 182], [212, 264], [212, 346]]
  P.forEach(([x, y], i) => { if (i < 5) { const [u, v] = P[i + 1]; u === x ? s.line(x, y + (v > y ? 22 : -22), x, v + (v > y ? -22 : 22), 0) : s.line(x + 22, y, u - 22, v, 0) } })
  P.forEach(([x, y], i) => s.circle(x, y, 38, i === 0 ? 3 : i === 5 ? 1 : 0).text(x, y + 7, String(i + 1), { bold: true }))
  s.line(112, 346, 190, 346, 'bad', { dash: true, thick: true }).text(151, 334, '1', { c: 'bad', bold: true })
  s.text(276, 196, 'distance from place 1:', { anchor: 'start', bold: true }).text(276, 234, 'at 6:  1', { anchor: 'start' }).text(276, 266, 'at 5:  1.41', { anchor: 'start' }).text(276, 298, 'at 4:  2.24', { anchor: 'start' })
  s.text(276, 348, 'the first steps look worse,', { anchor: 'start', c: 'bad', bold: true }).text(276, 376, 'so the agent stays at 6', { anchor: 'start', c: 'bad', bold: true })
})
draw('g7_plan_block', 350, 'One block has five actions. The released planner draws each of the five alone, and their mean has a standard deviation of 0.45. In the training data the five actions are alike. Drawing one action and holding it for five steps gives a mean with a standard deviation of 1.', (s) => {
  const row = (y, ups, c, name, val) => {
    s.text(14, y - 50, name, { anchor: 'start', bold: true }).line(14, y, 330, y, 0)
    ups.forEach((u, i) => s.arrow(40 + i * 66, y, 40 + i * 66, y - u, c, thick))
    s.box(366, y - 36, 220, 72, c, ['*' + val, 'spread of the mean'], { hatch: true })
  }
  row(104, [34, -30, 20, -36, 24], 2, 'five actions, each drawn alone', '0.45'); row(256, [32, 32, 32, 32, 32], 3, 'one action, held five times', '1.00')
  s.text(300, 334, 'the model moves once per block: only the mean counts', { bold: true, size: 20 })
})

// ---- jepa-hierarchy ----
draw('g7_h_count', 372, 'Flat: 16 steps in a row with 4 choices each, 4,294,967,296 plans. Two levels: four jumps with 25 places each, 390,625 plans, and for each jump 256 short plans, 1,024 together.', (s) => {
  s.text(14, 30, 'flat: 16 steps, 4 choices each', { anchor: 'start', bold: true })
  for (let i = 0; i < 16; i++) { s.circle(26 + i * 36, 66, 14, 1); if (i < 15) s.line(35 + i * 36, 66, 53 + i * 36, 66, 0) }
  s.box(120, 92, 360, 48, 'bad', ['*4,294,967,296 plans'], { hatch: true })
  s.text(14, 184, 'two levels: 4 jumps, 25 places each', { anchor: 'start', bold: true })
  for (let i = 0; i < 4; i++) { const x = 26 + i * 137; s.arrow(x + 12, 222, x + 124, 222, 2, { thick: true, bend: -22 }).circle(x, 226, 18, 2); for (let j = 1; j < 4; j++) s.circle(x + j * 34, 260, 11, 1) }
  s.circle(574, 226, 18, 3)
  s.text(300, 298, '390,625 + 4 × 256', { bold: true }).box(120, 312, 360, 48, 3, ['*391,649 plans'], { hatch: true })
})
draw('g7_h_macro', 318, 'Many small actions go into an action encoder. Out comes one macro-action of 4 numbers. The upper predictor takes the state and this macro-action and makes one long step.', (s) => {
  for (let i = 0; i < 10; i++) s.arrow(28 + i * 17, 104, 28 + i * 17, 104 - [26, 40, 18, 44, 30, 22, 46, 34, 20, 38][i], 2)
  s.text(104, 40, 'many actions', { c: 2, bold: true }).arrow(206, 84, 244, 84, 0, thick).box(250, 54, 118, 60, 0, ['squeeze']).arrow(374, 84, 412, 84, 0, thick).box(418, 54, 168, 60, 2, ['*4 numbers'], { hatch: true })
  s.text(502, 40, 'macro-action', { c: 2, bold: true }).arrow(502, 120, 350, 196, 2, { thick: true })
  s.box(14, 202, 150, 64, 1, ['state now']).arrow(170, 234, 222, 234, 0, thick).box(228, 202, 150, 64, 0, ['upper', 'predictor']).arrow(384, 234, 430, 234, 0, thick).box(436, 202, 150, 64, 3, ['*state much', '*later'])
  s.text(300, 304, 'one long step, and only 4 numbers to search', { bold: true })
})

fs.writeFileSync(new URL('results/sketches_g7.json', import.meta.url), JSON.stringify(F, null, 1)); console.log(Object.keys(F).join(' '))

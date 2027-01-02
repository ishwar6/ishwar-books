// Whiteboard sketches of page group 6. Usage: node code/jepa/sketches_g6.mjs   (writes results/sketches_g6.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ---- jepa-world-models ----
draw('wm_same', 372, 'Two films. In both, the newest picture shows the ball in the middle of the table. In the first film the ball came from the left and goes on to the right. In the second it came from the right and goes on to the left. The newest picture is the same.', (s) => {
  const film = (y, dir, name) => {
    const X = [18, 212, 406], P = dir > 0 ? [0.25, 0.5, 0.75] : [0.75, 0.5, 0.25]
    s.text(300, y - 14, name, { bold: true })
    X.forEach((x, i) => {
      s.box(x, y, 176, 84, i === 2 ? 3 : i === 1 ? 1 : 0).line(x + 12, y + 62, x + 164, y + 62, 0, { thick: true })
      s.circle(x + 176 * P[i], y + 46, 26, i === 2 ? 3 : 1)
    })
    s.text(106, y + 112, 'before', { size: 20 }).text(300, y + 112, 'now', { c: 1, bold: true }).text(494, y + 112, 'next', { c: 3, bold: true })
  }
  film(44, 1, 'film 1: the ball rolls to the right'); film(226, -1, 'film 2: the ball rolls to the left')
})

draw('wm_step', 300, 'Above, a policy: from the state to an action. Below, a world model: from the state and an action to the next state. Many actions can be tried, and nothing moves in the real world.', (s) => {
  s.text(14, 30, 'a policy answers: what should I do?', { anchor: 'start', bold: true })
  s.box(14, 48, 120, 60, 1, ['*state']).arrow(140, 78, 232, 78, 0, { thick: true }).box(238, 48, 130, 60, 0, ['policy']).arrow(374, 78, 458, 78, 0, { thick: true }).box(464, 48, 122, 60, 2, ['*action'])
  s.text(14, 160, 'a world model answers: what happens if?', { anchor: 'start', bold: true })
  s.box(14, 178, 120, 48, 1, ['*state']).box(14, 240, 120, 48, 2, ['*action']).arrow(140, 204, 232, 224, 0, { thick: true }).arrow(140, 264, 232, 242, 0, { thick: true })
  s.box(238, 196, 130, 74, 0, ['world', 'model']).arrow(374, 232, 458, 232, 0, { thick: true }).box(464, 200, 122, 66, 3, ['*next', '*state'])
})

draw('wm_kinds', 452, 'Four kinds of world models and what each must get right: the whole video, the picture and the reward, only reward, value and move, or only the embedding of the next picture.', (s) => {
  const rows = [['draw the future', 'the whole video', 'Genie, Cosmos, Sora', 1], ['draw and score', 'picture and reward', 'PlaNet, Dreamer', 1], ['score only', 'reward, value, move', 'MuZero', 2], ['predict the meaning', 'the next embedding', 'DINO-WM, V-JEPA 2-AC', 3]]
  s.text(112, 30, 'the kind', { bold: true }).text(348, 30, 'must be right', { bold: true }).text(522, 30, 'for example', { bold: true })
  rows.forEach(([a, b, c, k], i) => {
    const y = 48 + i * 100, w = c.split(', ')
    s.box(8, y, 212, 76, k, ['*' + a]).arrow(225, y + 38, 248, y + 38, 0).text(348, y + 44, b, { size: 20 })
    w.forEach((t, j) => s.text(522, y + 44 + (j - (w.length - 1) / 2) * 25, t, { size: 20 }))
  })
})

// ---- jepa-planning ----
draw('pl_loop', 356, 'The loop of model predictive control: look at the world, imagine many plans, keep the best plan, do only its first step, and look again.', (s) => {
  s.box(20, 40, 160, 82, 1, ['*1. look', 'encode now']).box(220, 40, 160, 82, 4, ['*2. imagine', 'many plans']).box(420, 40, 160, 82, 3, ['*3. choose', 'low energy'])
  s.arrow(186, 80, 214, 80, 0, { thick: true }).arrow(386, 80, 414, 80, 0, { thick: true })
  s.box(220, 196, 160, 88, 2, ['*4. do', 'only step one']).arrow(500, 128, 388, 232, 0, { thick: true, bend: -30 }).arrow(214, 240, 100, 130, 0, { thick: true, bend: -30 })
  s.text(300, 330, 'the rest of the plan is thrown away', { bold: true, c: 2 })
})

draw('pl_hand', 420, 'The six plans of the example on a grid. The start is at 0, 0 and the goal at 3, 1. Plan D ends on the goal. Plans A and B end one field away. Plans C, E and F end further away.', (s) => {
  const X = (x) => 150 + x * 112, Y = (y) => 236 - y * 92
  for (let i = -1; i <= 3; i++) s.line(X(i), Y(2) - 20, X(i), Y(-1) + 20, 0, { dash: true })
  for (let j = -1; j <= 2; j++) s.line(X(-1) - 14, Y(j), X(3) + 30, Y(j), 0, { dash: true })
  const path = (pts, c, off) => pts.slice(1).forEach((p, i) => { const q = pts[i]; if (p[0] !== q[0] || p[1] !== q[1]) s.arrow(X(q[0]) + off, Y(q[1]) + off, X(p[0]) + off, Y(p[1]) + off, c, { thick: c === 3 }) })
  path([[0, 0], [0, 1], [0, 2], [1, 2]], 'bad', -7); path([[0, 0], [1, -1], [2, -1], [3, -1]], 'bad', 7); path([[0, 0], [-1, 0], [-1, 0], [0, 1]], 'bad', -3)
  path([[0, 0], [1, 0], [2, 0], [3, 0]], 3, 6); path([[0, 0], [1, 1], [2, 1]], 3, -5); path([[0, 0], [1, 0], [2, 1], [3, 1]], 3, 0)
  s.circle(X(0), Y(0), 30, 1).circle(X(3), Y(1), 34, 3)
  s.text(X(0) - 6, Y(0) + 40, 'start', { c: 1, bold: true }).text(X(3) + 30, Y(1) - 28, 'goal', { c: 3, bold: true })
  s.text(X(3) + 62, Y(1) + 8, 'D: 0', { c: 3, bold: true }).text(X(3) + 48, Y(0) + 4, 'A: 1', { c: 3, bold: true }).text(X(2) - 4, Y(1) - 20, 'B: 1', { c: 3, bold: true })
  s.text(X(1) + 40, Y(2) - 2, 'C: 5', { c: 'bad', bold: true }).text(X(3) + 48, Y(-1) + 14, 'E: 4', { c: 'bad', bold: true }).text(X(-1) + 32, Y(1) - 2, 'F: 9', { c: 'bad', bold: true })
  s.text(300, 402, 'the number is the energy of the plan', { bold: true })
})

draw('pl_wall', 380, 'Two rooms with a wall between them and a door at the top. The agent stands at the wall, near the goal in a straight line, and cannot go on. The way through the door is longer and would reach the goal.', (s) => {
  s.box(30, 30, 540, 270, 0).line(300, 30, 300, 62, 0, { thick: true }).line(300, 124, 300, 300, 0, { thick: true })
  s.circle(284, 226, 28, 'bad').circle(470, 226, 34, 3).circle(110, 226, 26, 1)
  s.arrow(128, 226, 264, 226, 'bad', { thick: true }).line(316, 226, 448, 226, 'bad', { dash: true })
  s.arrow(118, 210, 292, 94, 3, { thick: true }).arrow(308, 94, 456, 208, 3, { thick: true })
  s.text(110, 266, 'start', { c: 1, bold: true }).text(470, 268, 'goal', { c: 3, bold: true }).text(232, 266, 'stuck', { c: 'bad', bold: true }).text(352, 80, 'door', { bold: true })
  s.text(300, 334, 'red: near in a straight line, far on foot', { c: 'bad', bold: true }).text(300, 364, 'green: first away from the goal, then there', { c: 3, bold: true })
})

// ---- jepa-dino-wm-and-pldm ----
draw('dw_two', 410, 'Two recipes. DINO-WM: a frozen eye that comes from 2D pictures, and a trained predictor with one loss. PLDM: eye and predictor are trained together from the films, with the prediction loss and four helper terms.', (s) => {
  const col = (x, name, eye, c, sub, loss, lc) => {
    s.text(x + 130, 30, name, { bold: true, size: 23 })
    s.box(x, 50, 260, 46, 0, ['film and actions']).arrow(x + 130, 100, x + 130, 122, 0, { thick: true })
    s.box(x, 126, 260, 74, c, ['*' + eye, sub]).arrow(x + 130, 204, x + 130, 226, 0, { thick: true })
    s.box(x, 230, 260, 46, 2, ['*predictor, trained']).arrow(x + 130, 280, x + 130, 302, 0, { thick: true })
    s.box(x, 306, 260, 84, lc, loss)
  }
  col(16, 'DINO-WM', 'eye: frozen', 0, 'taught by pictures', ['*one loss', 'guess = next embedding'], 3)
  col(324, 'PLDM', 'eye: trained', 1, 'taught by these films', ['*one loss', '+ four helper terms'], 4)
})

draw('dw_lazy', 356, 'A lazy eye looks only at the colour of the wall. In a film the agent moves, but the embedding stays the same, so the next embedding is easy to predict. Four terms are zero. Only the question which action was done catches it.', (s) => {
  const X = [14, 158, 302]
  X.forEach((x, i) => s.box(x, 26, 126, 84, 1, [], { hatch: true }).circle(x + 30 + i * 32, 72, 24, 2).arrow(x + 63, 116, x + 63, 148, 0).box(x + 8, 152, 110, 46, 1, ['*blue']))
  s.text(514, 62, 'the agent', { c: 2, bold: true }).text(514, 88, 'moves', { c: 2, bold: true }).text(514, 168, 'the embedding', { c: 1, bold: true }).text(514, 194, 'stays', { c: 1, bold: true })
  s.box(14, 226, 272, 100, 3, ['*the four other terms', '0, 0, 0 and 0:', 'all look perfect']).box(314, 226, 272, 100, 'bad', ['*which action was it?', 'no idea: loss 1'])
})

// ---- jepa-robots ----
draw('rb_tokens', 372, 'What the predictor of V-JEPA 2-AC reads for each moment: one token for the action, one for the pose of the arm, and 256 tokens for the picture. It may look at earlier moments, never at later ones.', (s) => {
  const cols = [[14, 'moment 1'], [212, 'moment 2'], [410, 'moment 3']]
  cols.forEach(([x, n]) => {
    s.text(x + 88, 30, n, { bold: true }).box(x, 46, 176, 42, 2, ['action: 7']).box(x, 94, 176, 42, 4, ['pose: 7'])
    s.box(x, 142, 176, 80, 1, ['*picture', '16 x 16 = 256'])
  })
  s.arrow(40, 246, 560, 246, 0, { thick: true }).text(300, 274, 'each moment sees itself and the past', { bold: true })
  s.box(120, 292, 360, 62, 3, ['*out: the picture of the next', 'moment, as 256 embeddings'])
})

draw('rb_goals', 300, 'A pick and place task as it was given to the robot. Three goal pictures, one after the other: hand at the cup, cup over the target, cup on the target. They get 4, 10 and 4 steps.', (s) => {
  const t = [['1. hold it', '4 steps'], ['2. bring it', '10 steps'], ['3. put it down', '4 steps']]
  t.forEach(([a, b], i) => {
    const x = 14 + i * 198, up = i === 1 ? 62 : 104
    s.box(x, 46, 176, 130, 3).line(x + 14, 156, x + 162, 156, 0, { thick: true })
    s.box(x + (i ? 104 : 34), up, 34, 40, 2).line(x + (i ? 121 : 51), 52, x + (i ? 121 : 51), up - 4, 0, { thick: true })
    s.text(x + 88, 206, a, { bold: true }).text(x + 88, 234, b, { c: 2 })
    if (i < 2) s.arrow(x + 178, 110, x + 196, 110, 0, { thick: true })
  })
  s.text(300, 30, 'three goal pictures, not one', { bold: true, c: 3 }).text(300, 282, 'a person, not the model, chose the steps between', { bold: true })
})

draw('rb_bug', 348, 'The rollout loss. The model starts at state 1 and guesses state 2 and state 3. The right loss compares the second guess with the true state 3. The code compared it with the true state 2.', (s) => {
  const X = [70, 290, 500]
  s.text(14, 30, 'truth', { anchor: 'start', c: 3, bold: true }).text(14, 176, 'guesses', { anchor: 'start', c: 2, bold: true })
  X.forEach((x, i) => s.box(x - 46, 46, 92, 58, 3, ['*' + ['1', '2', '3'][i]]))
  s.box(X[1] - 46, 196, 92, 58, 2, ['*1.9']).box(X[2] - 46, 196, 92, 58, 2, ['*2.8'])
  s.arrow(X[0] + 20, 108, X[1] - 52, 214, 0, { thick: true }).arrow(X[1] + 50, 225, X[2] - 52, 225, 0, { thick: true })
  s.arrow(X[2], 192, X[2], 110, 3, { thick: true }).text(554, 156, 'right', { c: 3, bold: true })
  s.arrow(X[2] - 36, 192, X[1] + 40, 110, 'bad', { thick: true }).text(350, 176, 'the bug', { c: 'bad', bold: true })
  s.text(300, 296, 'right: 2.8 against 3, error 0.2', { c: 3, bold: true }).text(300, 328, 'the bug: 2.8 against 2, error 0.8', { c: 'bad', bold: true })
})
fs.writeFileSync(new URL('./results/sketches_g6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

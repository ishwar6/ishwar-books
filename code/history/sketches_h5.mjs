// Whiteboard sketches of source part 5. Usage: node code/history/sketches_h5.mjs   (writes results/sketches_p5.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('h5_signs', 330, 'Four towns in a row with the goal at the right. The sign at each town is the distance to the goal. It is filled in from the goal backwards: 0, 2, 5 and 9 hours.', (s) => {
  const xs = [70, 220, 380, 530], v = ['9 h', '5 h', '2 h', '0 h']
  xs.forEach((x, i) => { s.line(x, 128, x, 168, 0).box(x - 44, 76, 88, 52, i === 3 ? 3 : 2, ['*' + v[i]]).circle(x, 186, 34, i === 3 ? 3 : 1) })
  for (const [a, b, t] of [[0, 1, '4 h'], [1, 2, '3 h'], [2, 3, '2 h']]) { s.arrow(xs[a] + 24, 186, xs[b] - 24, 186, 1, { thick: true }).text((xs[a] + xs[b]) / 2, 216, t, { c: 1 }) }
  s.text(530, 238, 'the goal', { c: 3, bold: true }).text(70, 238, 'the start', { c: 1, bold: true })
  s.arrow(520, 44, 90, 44, 2, { thick: true }).text(300, 30, 'fill in the signs in this order', { c: 2, bold: true })
  s.text(300, 296, 'sign here = road to the next town + its sign', { bold: true, size: 21 })
})

draw('h5_beads', 372, 'Two matchboxes with beads. Before the game: four beads for each of three moves. The blue move was played and the game was won. After the game: seven blue beads, and four of each of the others.', (s) => {
  const put = (x0, n1) => {
    let k = 0; for (const [c, n] of [[1, n1], [2, 4], [3, 4]]) for (let i = 0; i < n; i++) { s.circle(x0 + 26 + (k % 5) * 41, 112 + Math.floor(k / 5) * 46, 28, c); k++ }
  }
  s.text(122, 34, 'before the game', { bold: true }).box(14, 74, 216, 164, 0).text(122, 62, '4 + 4 + 4 beads')
  s.text(478, 34, 'after a win', { bold: true }).box(370, 74, 216, 164, 0).text(478, 62, '7 + 4 + 4 beads')
  put(14, 4); put(370, 7)
  s.arrow(244, 156, 356, 156, 1, { thick: true }).text(300, 140, 'blue won', { c: 1, bold: true }).text(300, 186, '+3 blue', { c: 1 })
  s.text(300, 288, 'chance of blue: 4 of 12, then 7 of 15', { bold: true, size: 21 })
  s.text(300, 330, 'after a loss: take the blue bead away', { c: 'bad' })
})

draw('h5_forecast', 352, 'Forecasts for rain on Saturday: Monday 50, Tuesday 75, Wednesday 60, Friday 90 percent, and on Saturday it rains. Each forecast is pulled towards the next one.', (s) => {
  const d = [['Mon', 50], ['Tue', 75], ['Wed', 60], ['Fri', 90], ['Sat', 100]], X = (i) => 66 + i * 117, Y = (p) => 300 - (p - 30) * 3.1
  s.line(20, 296, 580, 296, 0)
  d.forEach(([n, p], i) => {
    s.circle(X(i), Y(p), 26, i === 4 ? 3 : 1).text(X(i), 326, n, { bold: true })
    s.text(X(i) + (i === 1 ? 8 : 0), Y(p) + 40, i === 4 ? 'rain' : p + '%', { c: i === 4 ? 3 : 1, bold: true })
    if (i < 4) { const q = d[i + 1][1]; s.line(X(i) + 18, Y(p), X(i + 1) - 18, Y(q), 0, { dash: true }).arrow(X(i) - 32, Y(p), X(i) - 32, Y(p) - Math.sign(q - p) * 34, 2, { thick: true }) }
  })
  s.text(20, 34, 'orange: how the next guess corrects this one', { c: 2, bold: true, anchor: 'start' })
})

draw('h5_dopamine', 400, 'Three time lines of a dopamine cell. Juice without warning: it fires at the juice. Light, then juice: it fires at the light only. Light, no juice: it fires at the light and goes quiet when the juice was due.', (s) => {
  const row = (y, name, light, juice, mark) => {
    s.text(14, y - 62, name, { anchor: 'start', bold: true }).line(30, y, 580, y, 0)
    const peak = (x) => s.curve([[x - 26, y], [x - 12, y - 8], [x, y - 52], [x + 12, y - 8], [x + 26, y]], 2, { thick: true })
    if (light) { peak(250); s.text(250, y + 26, 'light', { c: 1, bold: true }) }
    if (mark === 'fire') peak(470)
    if (mark === 'dip') s.curve([[440, y], [456, y + 6], [470, y + 30], [484, y + 6], [500, y]], 'bad', { thick: true })
    s.text(mark === 'dip' ? 548 : 470, y + 26, juice ? 'juice' : 'no juice', { c: juice ? 3 : 'bad', bold: true })
  }
  row(96, 'a surprise', false, true, 'fire'); row(226, 'announced', true, true, ''); row(352, 'announced, but it does not come', true, false, 'dip')
})

draw('h5_replay', 360, 'On top, four steps in the order of the game look almost the same. They go into a large memory. Below, a random draw from the memory gives four very different steps.', (s) => {
  s.text(14, 30, 'in order: almost the same', { anchor: 'start', bold: true, c: 1 })
  const pic = (x, y, bx, by, c) => s.box(x, y, 78, 70, c).circle(x + 14 + bx * 50, y + 12 + by * 34, 14, 2).line(x + 8 + bx * 34, y + 60, x + 34 + bx * 34, y + 60, 0, { thick: true })
  for (let i = 0; i < 4; i++) pic(14 + i * 88, 46, 0.1 + i * 0.07, 0.1 + i * 0.08, 1)
  s.arrow(372, 82, 424, 120, 0, { thick: true }).box(432, 100, 154, 140, 4, ['*memory', 'the last', 'million', 'steps']).arrow(424, 226, 372, 262, 0, { thick: true })
  s.text(14, 210, 'drawn at random: a mixture', { anchor: 'start', bold: true, c: 3 })
  for (const [i, bx, by] of [[0, 0.9, 0.2], [1, 0.1, 0.9], [2, 0.5, 0], [3, 0.8, 0.8]]) pic(14 + i * 88, 226, bx, by, 3)
  s.text(190, 334, 'the network learns from these', { bold: true })
})

draw('h5_leash', 330, 'The ratio of new to old chance on a line from 0.6 to 1.4. Between 0.8 and 1.2 there is a gain from moving. For a good action, past 1.2 there is no more gain.', (s) => {
  const X = (r) => 300 + (r - 1) * 620
  s.box(X(0.8), 92, X(1.2) - X(0.8), 96, 3).line(40, 140, 560, 140, 0, { thick: true })
  for (const r of [0.6, 0.8, 1, 1.2, 1.4]) s.line(X(r), 130, X(r), 150, 0).text(X(r), 216, String(r), { bold: r === 1 })
  s.circle(X(1), 140, 34, 1).text(X(1), 42, 'the old policy', { c: 1, bold: true }).arrow(X(1), 52, X(1), 118, 1)
  s.arrow(X(1) + 24, 140, X(1.2) - 4, 140, 3, { thick: true }).arrow(X(1.2) + 8, 140, X(1.38), 140, 'bad', { thick: true, dash: true })
  s.text(586, 84, 'no more gain', { c: 'bad', bold: true, anchor: 'end' })
  s.text(300, 262, 'new chance ÷ old chance', { size: 20 }).text(300, 306, 'for a good action: no more gain after 1.2', { bold: true, size: 21 })
})

draw('h5_mirror', 330, 'A circle of two boxes. The network gives first ideas to the search. The search looks ahead and gives a better move back. The network learns to say that move at once.', (s) => {
  s.box(20, 104, 200, 96, 1, ['*the network', 'a first idea']).box(380, 104, 200, 96, 2, ['*the search', 'looks ahead'])
  s.arrow(150, 96, 450, 96, 1, { bend: -56, thick: true }).arrow(450, 210, 150, 210, 2, { bend: -56, thick: true })
  s.text(300, 34, '"try these moves first"', { c: 1, bold: true }).text(300, 294, '"this one was really best"', { c: 2, bold: true })
  s.text(300, 158, 'again and', { size: 20 }).text(300, 184, 'again', { size: 20 })
})

draw('h5_worlds', 360, 'Six simulated worlds, each with one thing changed: ice, heavy, slow motor, big cube, light, sticky. One policy learns in all of them, and then it is put on the real robot.', (s) => {
  const w = ['icy', 'heavy', 'slow', 'big cube', 'light', 'sticky']
  w.forEach((t, i) => { const x = 14 + (i % 3) * 118, y = 52 + Math.floor(i / 3) * 96; s.box(x, y, 106, 78, [1, 4, 2][i % 3], [t]) })
  s.text(190, 32, 'made-up worlds, all different', { bold: true })
  s.arrow(376, 136, 424, 136, 0, { thick: true }).box(430, 96, 156, 80, 3, ['*one policy', 'for all'])
  s.arrow(508, 184, 508, 244, 3, { thick: true }).box(430, 250, 156, 80, 'bad', ['*the real', '*robot'])
  s.text(206, 296, 'the real world is', { size: 20 }).text(206, 322, 'only one more', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_p5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// Sketches of part1.md. Usage: node code/optimizers/sketches_o1.mjs   (writes results/sketches_p1.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const person = (s, x, y, c) => { s.circle(x, y - 62, 24, c); s.line(x, y - 50, x, y - 22, c, { thick: true }).line(x, y - 22, x - 10, y, c, { thick: true }).line(x, y - 22, x + 10, y, c, { thick: true }).line(x, y - 42, x + 18, y - 32, c, { thick: true }) }

draw('o1_fog', 370, 'A person on a hill in fog. Only the ground under the feet is visible. An arrow points one step downhill. The lowest point is hidden in the fog.', (s) => {
  s.curve([[20, 96], [90, 118], [170, 170], [250, 236], [330, 284], [400, 300], [470, 286], [580, 200]], 0, { thick: true })
  person(s, 150, 152, 1)
  s.arrow(178, 132, 238, 178, 2, { thick: true })
  s.text(262, 128, 'one step downhill', { c: 2, anchor: 'start', bold: true })
  for (const [x, y] of [[330, 190], [420, 168], [500, 120], [450, 226], [352, 236]]) s.curve([[x - 42, y], [x - 20, y - 9], [x, y], [x + 20, y - 9], [x + 42, y]], 0, { dash: true })
  s.text(506, 76, 'fog', { size: 24 })
  s.circle(404, 300, 14, 3).text(404, 340, 'the lowest point, which you cannot see', { c: 3 })
  s.text(112, 40, 'feel the slope here', { c: 1 }).arrow(120, 50, 142, 76, 1)
})
draw('o1_rates', 330, 'Four valleys with a walking ball. A small rate gives tiny steps. A good rate reaches the floor soon. A large rate jumps across the floor with shorter and shorter jumps. A too large rate jumps higher each time.', (s) => {
  const V = (x, c, name, note, ws) => {
    const px = (w) => x + w * 62, py = (w) => 242 - 140 * w * w
    s.curve([-1.05, -.8, -.5, -.25, 0, .25, .5, .8, 1.05].map((w) => [px(w), py(w)]), 0)
    ws.forEach((w, i) => { s.circle(px(w), py(w) - 8, 13, c); if (i) { const a = ws[i - 1]; s.line(px(a), py(a) - 8, px(w), py(w) - 8, c, { dash: true }) } })
    s.text(x, 42, name, { size: 22, bold: true, c })
    note.forEach((n, i) => s.text(x, 282 + i * 26, n, { size: 20 }))
  }
  V(76, 1, 'too small', ['you arrive', 'late'], [-.96, -.88, -.81, -.74]); V(226, 3, 'right', ['you arrive', 'soon'], [-.96, -.5, -.24, 0])
  V(376, 2, 'large', ['jumps get', 'shorter'], [-.96, .7, -.5, .34]); V(524, 'bad', 'too large', ['jumps get', 'longer'], [-.5, .62, -.78, .97])
})
draw('o1_soup', 380, 'On the left a big pot with all examples: one exact slope, one step. On the right a spoon with a few examples: a rough slope, and many steps in the same time.', (s) => {
  s.line(300, 20, 300, 360, 0, { dash: true })
  s.text(148, 40, 'all examples', { size: 24, bold: true, c: 1 }).text(450, 40, 'a small batch', { size: 24, bold: true, c: 2 })
  s.box(58, 92, 180, 118, 1, []).line(44, 92, 252, 92, 1, { thick: true }).line(40, 128, 58, 128, 1, { thick: true }).line(238, 128, 256, 128, 1, { thick: true })
  for (let i = 0; i < 15; i++) s.circle(82 + (i % 5) * 33, 122 + Math.floor(i / 5) * 30, 15, 0)
  s.circle(408, 146, 84, 2).line(450, 138, 556, 92, 2, { thick: true })
  for (const [x, y] of [[392, 134], [420, 136], [406, 162]]) s.circle(x, y, 15, 0)
  s.text(148, 250, 'an exact slope').text(450, 250, 'a rough slope')
  s.arrow(60, 296, 236, 296, 1, { thick: true }).text(148, 340, 'one step')
  for (let i = 0; i < 5; i++) s.arrow(338 + i * 46, 300 - (i % 2) * 14, 380 + i * 46, 290 + (i % 2) * 8, 2, { thick: true })
  s.text(450, 340, 'many steps')
})
draw('o1_arrows', 360, 'Three fans of arrows around the same true direction. With one example the arrows spread widely. With sixteen they are closer. With a hundred they almost agree.', (s) => {
  const fan = (x, name, spread, c) => {
    for (const a of [-1, -.55, .4, .9]) { const t = a * spread; s.arrow(x, 270, x + 150 * Math.sin(t), 270 - 150 * Math.cos(t), c) }
    s.arrow(x, 270, x, 84, 3, { thick: true }).circle(x, 276, 14, 0).text(x, 322, name, { size: 21, bold: true, c })
  }
  fan(100, '1 example', .72, 'bad'); fan(300, '16 examples', .36, 2); fan(490, '100 examples', .14, 1)
  s.text(300, 48, 'thick arrow = the true slope', { c: 3 })
})
draw('o1_swing', 360, 'Left: pushes that all point right, and the sum is one long arrow. Right: pushes that point right and left in turn, and the sum is a short arrow.', (s) => {
  s.line(300, 20, 300, 300, 0, { dash: true })
  s.text(150, 40, 'same direction', { size: 23, bold: true, c: 3 }).text(450, 40, 'back and forth', { size: 23, bold: true, c: 'bad' })
  for (let i = 0; i < 4; i++) { s.arrow(110, 80 + i * 32, 186, 80 + i * 32, 2, { thick: true }); i % 2 ? s.arrow(488, 80 + i * 32, 412, 80 + i * 32, 2, { thick: true }) : s.arrow(412, 80 + i * 32, 488, 80 + i * 32, 2, { thick: true }) }
  s.text(150, 222, 'they add up').text(450, 222, 'they cancel')
  s.arrow(30, 266, 272, 266, 1, { thick: true }).arrow(430, 266, 470, 266, 1, { thick: true })
  s.text(300, 334, 'orange: the slopes, blue: the momentum', { size: 21 })
})
draw('o1_sum', 380, 'Two piles of old slopes, each older one shorter: 1, 0.9, 0.81, 0.73. With equal signs they add up to 3.4 and grow toward 10. With changing signs they add up to 0.18.', (s) => {
  s.line(300, 20, 300, 360, 0, { dash: true }); const v = [1, .9, .81, .73]
  s.text(150, 40, 'steady: + + + +', { size: 22, bold: true, c: 3 }).text(450, 40, 'flips: − + − +', { size: 22, bold: true, c: 'bad' })
  v.forEach((a, i) => { s.box(104, 68 + i * 48, 180 * a, 38, 3, [String(a)], { r: 4 }); s.box(404, 68 + i * 48, 180 * a, 38, i % 2 ? 'bad' : 3, [(i % 2 ? '−' : '+') + a], { r: 4 }) })
  ;['now', '1 ago', '2 ago', '3 ago'].forEach((t, i) => s.text(94, 94 + i * 48, t, { anchor: 'end' }).text(394, 94 + i * 48, t, { anchor: 'end' }))
  s.text(150, 302, 'sum 3.44', { size: 24, bold: true }).text(450, 302, 'sum 0.18', { size: 24, bold: true })
  s.text(150, 342, 'still growing, up to 10').text(450, 342, 'it stays small')
})
draw('o1_bike', 340, 'A bicycle on a slope toward a wall. Momentum looks at the ground under the wheel. Nesterov looks at the place where the bicycle will be in a moment.', (s) => {
  s.line(20, 110, 370, 262, 0, { thick: true }).line(370, 262, 590, 262, 0, { thick: true }).box(530, 148, 40, 112, 'bad', [], { hatch: true, r: 3 })
  s.circle(96, 116, 46, 1).circle(168, 148, 46, 1).line(96, 116, 126, 88, 1, { thick: true }).line(126, 88, 168, 148, 1, { thick: true }).line(96, 116, 142, 116, 1, { thick: true }).circle(134, 54, 26, 1)
  s.line(132, 68, 112, 98, 1, { thick: true }).line(130, 76, 156, 92, 1, { thick: true }).text(70, 236, 'momentum looks', { c: 2, anchor: 'start' }).text(70, 262, 'here', { c: 2, anchor: 'start' }).arrow(150, 218, 172, 184, 2, { thick: true })
  s.arrow(160, 62, 430, 250, 4, { bend: -46, dash: true, thick: true }).text(376, 74, 'Nesterov looks', { c: 4, anchor: 'start' }).text(376, 100, 'where it will be', { c: 4, anchor: 'start' })
  s.text(550, 130, 'wall', { c: 'bad' }).text(300, 318, 'Look ahead, and you brake in time.', { size: 21 })
})
draw('o1_two', 430, 'Two number lines for the steep weight y, with the floor at 0. Momentum measures the slope at 0.2, gets plus 4 and lands at minus 0.68. Nesterov measures at minus 0.52, gets minus 10.4 and lands at minus 0.104.', (s) => {
  const X = (y) => 440 + y * 480
  const row = (y, name, c, at, slope, land, landed) => {
    s.text(24, y - 92, name, { anchor: 'start', size: 23, bold: true, c })
    s.line(40, y, 590, y, 0).line(X(0), y - 50, X(0), y + 12, 3, { dash: true }).text(X(0), y - 60, 'floor, 0', { c: 3 })
    s.circle(X(.2), y, 18, 0).text(X(.2) - 4, y + 36, 'now, 0.2')
    if (at !== .2) s.box(X(at) - 10, y - 10, 20, 20, 2, [], { r: 2 })
    s.circle(X(land), y, 20, c)
    s.text(X(at) + (at === .2 ? -10 : 0), y - (at === .2 ? 30 : 24), slope, { c: 2, anchor: at === .2 ? 'middle' : 'middle' }).text(X(land) + landed[1], y + 36, landed[0], { c })
  }
  row(128, 'momentum', 1, .2, '', -.68, ['lands at −0.68', 20]); s.text(300, 100, 'slope now: +4, so go on', { c: 2 })
  s.arrow(X(.2) - 12, 136, X(-.68) + 14, 136, 1, { bend: 22, dash: true })
  s.line(20, 196, 580, 196, 0, { dash: true })
  row(322, 'Nesterov', 4, -.52, 'measures at −0.52: −10.4', -.104, ['lands at −0.104', -54]); s.arrow(X(-.52) + 16, 330, X(-.104) - 14, 330, 2, { thick: true })
  s.text(300, 412, 'The slope there pushes it back to the floor.', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F)); console.log(Object.keys(F).length, 'sketches')

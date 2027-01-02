// Whiteboard sketches of Part 3. Usage: node code/papers/deepseek-v4/sketches_3.mjs   (writes results/sketches_3.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk3_stairs', 400, 'Left: one staircase past each floor, the plain shortcut. Right: four staircases with doors between them, hyper-connections.', (s) => {
  s.text(150, 34, 'plain shortcut', { size: 23, bold: true, c: 1 }).text(450, 34, 'hyper-connections', { size: 23, bold: true, c: 4 }).line(300, 14, 300, 386, 0, { dash: true })
  s.line(70, 330, 70, 64, 1, { thick: true }).head(70, 64, -Math.PI / 2, 1)
  for (const y of [90, 210]) { s.box(140, y, 130, 64, 0, ['layer']).arrow(74, y + 50, 134, y + 50, 0).arrow(136, y + 16, 76, y + 16, 0) }
  for (let i = 0; i < 4; i++) s.line(336 + i * 26, 330, 336 + i * 26, 64, 4, { thick: true }).head(336 + i * 26, 64, -Math.PI / 2, 4)
  for (const y of [90, 210]) { s.box(470, y, 116, 64, 0, ['layer']).arrow(418, y + 50, 464, y + 50, 0).arrow(466, y + 16, 420, y + 16, 0); s.line(336, y + 78, 414, y + 94, 2).line(336, y + 94, 414, y + 78, 2) }
  s.text(150, 366, 'one copy goes up', { size: 20 }).text(450, 366, 'four copies, and they mix', { size: 20 })
})
draw('rk3_jugs', 356, 'Two jugs of water. Each jug is shared out completely, and each new jug takes shares that add up to one. No water appears and none is lost.', (s) => {
  const jug = (x, y, lev, c, t) => { s.box(x, y, 90, 110, 0, [], { r: 8 }); s.box(x + 5, y + 105 - lev, 80, lev, c, [], { r: 4, hatch: true }); s.text(x + 45, y - 12, t, { size: 21, bold: true, c }) }
  jug(40, 60, 92, 1, '10'); jug(40, 220, 22, 2, '2')
  jug(470, 60, 78, 1, '8.4'); jug(470, 220, 34, 2, '3.6')
  s.arrow(138, 104, 462, 104, 1, { thick: true }).text(300, 92, '80%', { size: 20, c: 1 })
  s.arrow(138, 130, 462, 262, 1).text(244, 158, '20%', { size: 20, c: 1 })
  s.arrow(138, 262, 462, 136, 2).text(244, 246, '20%', { size: 20, c: 2 })
  s.arrow(138, 290, 462, 290, 2, { thick: true }).text(300, 316, '80%', { size: 20, c: 2 })
  s.text(300, 24, '12 before, 12 after', { size: 22, bold: true, c: 3 })
})
fs.writeFileSync(new URL('./results/sketches_3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

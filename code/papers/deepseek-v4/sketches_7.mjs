// Whiteboard sketches of Part 7. Usage: node code/papers/deepseek-v4/sketches_7.mjs   (writes results/sketches_7.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk7_choir', 320, 'A choir before and after. Before, two singers are very loud and four are almost silent. After the conductor, all six are about equally loud.', (s) => {
  const row = (x0, v, c) => v.forEach((h, i) => { s.circle(x0 + i * 42, 236, 24, c).box(x0 - 12 + i * 42, 212 - h, 24, h, c, [], { r: 3, hatch: true }) })
  s.text(140, 34, 'the raw change', { size: 22, bold: true, c: 2 }).text(460, 34, 'after Muon', { size: 22, bold: true, c: 3 })
  row(36, [140, 96, 14, 9, 6, 4], 2); row(356, [84, 84, 84, 84, 84, 84], 3)
  s.arrow(270, 150, 330, 150, 0, { thick: true })
  s.text(140, 290, 'two voices drown the rest', { size: 20 }).text(460, 290, 'every direction is heard', { size: 20 })
})
draw('rk7_stretch', 320, 'What a matrix does: it turns a circle of radius 1 into a long thin ellipse. The longest and the shortest distance from the centre to the edge are its singular values, here 3 and 0.5. Muon brings both close to 1, so the circle stays almost a circle and is only turned.', (s) => {
  s.circle(90, 130, 120, 0).text(90, 226, 'radius 1', { size: 20 })
  s.arrow(162, 112, 226, 92, 2, { thick: true }).arrow(162, 150, 226, 226, 3, { thick: true })
  s.curve([[240, 110], [300, 56], [440, 34], [560, 48], [500, 96], [360, 122], [240, 110]], 2)
  s.text(400, 84, 'from centre: 3 and 0.5', { size: 20, c: 2 }).text(400, 150, 'the raw change', { size: 20 })
  s.circle(310, 236, 110, 3).line(310, 236, 352, 202, 3, { thick: true })
  s.text(480, 232, 'both near 1:', { size: 20, c: 3 }).text(480, 260, 'almost only turned', { size: 20, c: 3 })
})
draw('rk7_bins', 290, 'Packing whole matrices onto two GPUs. Sizes 5, 4, 3, 3 and 3. The first GPU gets 5 and 4, the second gets 3, 3 and 3. Both hold 9.', (s) => {
  s.text(20, 40, 'five matrices: 5, 4, 3, 3, 3', { size: 21, bold: true, anchor: 'start' })
  s.text(70, 102, 'GPU 1', { size: 21 }).text(70, 182, 'GPU 2', { size: 21 })
  s.box(130, 70, 240, 54, 1, ['5']).box(376, 70, 192, 54, 2, ['4'])
  for (let i = 0; i < 3; i++) s.box(130 + i * 148, 150, 142, 54, 3, ['3'])
  s.text(350, 246, 'both hold 9, and no matrix is cut', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_7.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

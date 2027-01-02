// Whiteboard sketches of Part 7. Usage: node code/papers/deepseek-v41/sketches_7.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk7_wait', 330, 'In V4, the mix for block 5 needs the recipe from the same streams, and the recipe is ready only at the end of the walk. In V4.1, block 5 uses the recipe of block 4.', (s) => {
  const row = (y, t, bad) => {
    s.text(72, y + 34, t, { size: 22, bold: true }); s.box(130, y, 170, 62, 1, ['*walk over X', 'block 5'], { size: 20 }); s.box(440, y, 140, 62, bad ? 2 : 3, bad ? ['*mix', 'second walk'] : ['*mix', 'same walk'], { size: 20 })
  }
  row(54, 'V4', true); s.arrow(304, 84, 434, 84, 'bad').text(368, 66, 'wait', { size: 20, c: 'bad' }); s.text(360, 142, 'the recipe is ready only at the end', { size: 20 })
  row(212, 'V4.1', false); s.arrow(304, 242, 434, 242, 3).text(368, 224, 'at once', { size: 20, c: 3 }); s.text(360, 306, 'the recipe of block 4 is already here', { size: 20 })
})
draw('rk7_tiles', 260, 'The streams of a token as a long shelf, cut into tiles. Each tile is taken once, and three jobs are done with it before it goes back.', (s) => {
  for (let i = 0; i < 7; i++) s.box(30 + i * 78, 30, 70, 56, i === 2 ? 2 : 0, [], { hatch: i === 2 })
  s.arrow(221, 92, 221, 140, 2); ['update', 'mix', 'count'].forEach((t, i) => s.box(60 + i * 170, 146, 140, 54, 3, [`*${t}`]))
  s.text(300, 240, 'one trip to the shelf, three jobs', { size: 22 })
})
fs.writeFileSync(new URL('./results/sketches_7.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

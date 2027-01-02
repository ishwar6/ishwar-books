// Whiteboard sketches of Part 1. Usage: node code/papers/deepseek-v4/sketches_1.mjs   (writes results/sketches_1.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk1_cards', 482, 'Two kinds of layer, one above the other, each with its own row of pages. In a CSA layer, every 4 pages give one green card. Each card after the first also uses the 4 pages before. In an HCA layer, each full group of 128 pages gives one violet card of the same size. Dots stand for the pages that are not drawn. Both layers also keep the newest pages in full.', (s) => {
  const row = (y, gap = []) => { for (let i = 0; i < 12; i++) if (!gap.includes(i)) s.box(16 + i * 34, y, 27, 40, i > 8 ? 1 : 0, [], { r: 3, hatch: i > 8 })
    s.text(510, y + 18, 'newest pages:', { size: 20, c: 1 }).text(510, y + 43, 'also in full', { size: 20, c: 1 }) }
  const mid = (g) => 80 + g * 136
  s.text(16, 34, 'in a CSA layer', { size: 22, bold: true, c: 3, anchor: 'start' }); row(50)
  for (let g = 0; g < 3; g++) { s.arrow(mid(g), 96, mid(g), 146, 3, { thick: true }); if (g) s.arrow(mid(g - 1) + 26, 96, mid(g) - 32, 146, 3)
    s.box(mid(g) - 44, 152, 88, 44, 3, ['card'], { r: 6 }) }
  s.text(16, 226, 'first card: 4 pages. Then one every 4, made from 8', { size: 20, anchor: 'start', c: 3 })
  s.line(16, 246, 584, 246, 0, { dash: true })
  s.text(16, 284, 'in an HCA layer', { size: 22, bold: true, c: 4, anchor: 'start' }); row(300, [3, 4, 5]); s.text(166, 328, '. . .', { size: 26, bold: true })
  s.arrow(166, 346, 166, 388, 4, { thick: true }).box(122, 394, 88, 44, 4, ['card'], { r: 6 })
  s.text(16, 468, 'one card from each full group of 128 pages', { size: 20, anchor: 'start', c: 4 })
})
draw('rk1_active', 330, 'The model as a grid of 32 squares. Only one square is coloured: about 3 percent of the weights work on one token.', (s) => {
  s.text(160, 34, 'V4-Pro: 1,600 billion', { size: 21, bold: true })
  for (let r = 0; r < 4; r++) for (let k = 0; k < 8; k++) { const on = r === 1 && k === 5; s.box(20 + k * 36, 56 + r * 48, 30, 40, on ? 2 : 0, [], { r: 4, hatch: on }) }
  s.arrow(390, 124, 238, 124, 2, { thick: true })
  s.lines(482, 124, ['*49 billion', 'work on one token'], { size: 21, c: 2 })
  s.text(160, 276, 'about 1 part in 33', { size: 21 })
  s.text(300, 316, 'The next token may use another part.', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

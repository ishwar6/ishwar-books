// Whiteboard sketches of Part 8. Usage: node code/papers/deepseek-v4/sketches_8.mjs   (writes results/sketches_8.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk8_kitchen', 330, 'Two kitchens. The slow one waits for all orders, then cooks everything, then carries all plates out. The fast one cooks the first table while the orders of the second come in.', (s) => {
  s.text(20, 34, 'wait for everything', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.box(20, 50, 110, 48, 1, ['orders']).box(138, 50, 230, 48, 2, ['cook']).box(376, 50, 190, 48, 3, ['carry out'])
  s.text(20, 142, 'table by table', { size: 21, bold: true, anchor: 'start', c: 3 })
  for (let i = 0; i < 4; i++) { s.box(20 + i * 74, 158, 40, 40, 1, [], { r: 4 }); s.box(66 + i * 74, 206, 68, 40, 2, [String(i + 1)], { r: 4 }); s.box(140 + i * 74, 254, 64, 40, 3, [], { r: 4 }) }
  s.text(440, 184, 'orders', { size: 20, anchor: 'start', c: 1 }).text(440, 232, 'cook, no gaps', { size: 20, anchor: 'start', c: 2 }).text(440, 280, 'carry out', { size: 20, anchor: 'start', c: 3 })
})
draw('rk8_order', 300, 'The same three numbers in two orders, with 64-bit numbers. First 0.1 plus 0.2, then 0.3, gives a sum with a tiny rest at the end. First 0.2 plus 0.3, then 0.1, gives 0.6.', (s) => {
  const tree = (x, a, b, c, mid, end, col) => { s.box(x, 40, 64, 44, 0, [a]).box(x + 76, 40, 64, 44, 0, [b]).box(x + 176, 40, 64, 44, 0, [c]); s.arrow(x + 32, 88, x + 62, 122, 0).arrow(x + 108, 88, x + 78, 122, 0); s.box(x + 26, 126, 88, 44, col, [mid]); s.arrow(x + 74, 174, x + 112, 210, 0).arrow(x + 208, 88, x + 136, 210, 0); s.box(x - 6, 214, 262, 44, col, [end], { size: 20 }) }
  tree(24, '0.1', '0.2', '0.3', '0.3…04', '0.6000000000000001', 2); tree(330, '0.2', '0.3', '0.1', '0.5', '0.6', 3)
})
fs.writeFileSync(new URL('./results/sketches_8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

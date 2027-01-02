// The hand-drawn picture of Part 4. Writes results/sketches_4.json. Usage: node sketches_4.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // what an eigenvector is: the same arrow before and after three small matrices
  const s = new Sketch(330, 'Three small panels. Copy: the arrow (1, 1) comes out as (3, 3), same way, three times as long. Swap: the arrow (1, -1) comes out as (-1, 1), backwards. Turn: the arrow (1, 0) comes out as (0, 1), on another line.')
  const P = [['copy', [1, 1], [3, 3], '3 times v', 3, 22], ['swap', [1, -1], [-1, 1], '−1 times v', 'bad', 52], ['turn', [1, 0], [0, 1], 'a new line', 4, 60]]
  P.forEach(([name, v, w, say, c, u], i) => {
    const x = 8 + i * 198, cx = x + 94, cy = 150
    s.box(x, 10, 188, 306, 0, [], { r: 8 }).text(cx, 42, name, { bold: true, size: 23 })
    s.line(x + 14, cy, x + 174, cy, 0, { dash: true }).line(cx, 62, cx, 238, 0, { dash: true })
    s.arrow(cx, cy, cx + w[0] * u, cy - w[1] * u, c, { thick: true })
    s.arrow(cx, cy, cx + v[0] * u, cy - v[1] * u, 1, { thick: true })
    s.text(cx, 268, `(${v}) → (${w})`.replaceAll(',', ', ').replaceAll('-', '−'), { size: 19.5 }).text(cx, 300, say, { bold: true, c })
  })
  F.rk4_eigen = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_4.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

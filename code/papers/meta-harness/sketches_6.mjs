// The hand-drawn figure of Part 6. Run: node sketches_6.mjs   (writes results/sketches_6.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{
  const s = new Sketch(250, 'Ten proposals: five ran, three were copies, two crashed.')
  for (let i = 0; i < 10; i++) { const c = i < 5 ? 3 : i < 8 ? 2 : 'bad', x = 16 + i * 57; s.box(x, 60, 50, 64, c, [], { r: 4 }); i < 5 ? s.tick(x + 25, 92, 9) : i < 8 ? s.text(x + 25, 100, '=', { bold: true, size: 26 }) : s.cross(x + 25, 92, 9) }
  s.text(300, 36, 'ten proposals', { bold: true }).text(155, 158, '5 ran', { bold: true, c: 3 }).text(155, 186, 'best score 48.0%')
  s.text(384, 158, '3 copies', { bold: true, c: 2 }).text(384, 186, 'of old code').text(528, 158, '2 crashed', { bold: true, c: 'bad' }).text(528, 186, 'in the check')
  s.text(300, 232, 'one of the 5 that ran holds a bug that helped', { c: 'q', size: 19.5 })
  F.rk6_ten = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F))

// The hand-drawn picture of the Background, page "The modern encoders". Writes results/sketches_b.json. Usage: node sketches_b.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // alternating attention: what one token may look at in six layers
  const s = new Sketch(448, 'Six layers of ModernBERT and one token in the middle of a long text. In layers 1 and 4 the token sees the whole text. In layers 2, 3, 5 and 6 it sees only a small window around itself.')
  s.text(352, 30, 'a text of 8,192 tokens', { size: 20 })
  for (let i = 0; i < 6; i++) {
    const y = 48 + i * 52, g = i % 3 === 0
    s.text(10, y + 27, `layer ${i + 1}`, { anchor: 'start', bold: g })
    s.box(110, y, 480, 38, 0, [], { r: 6 })
    if (g) s.box(114, y + 4, 472, 30, 2, [], { r: 5, hatch: true })
    else s.box(330, y + 4, 44, 30, 1, [], { r: 5, hatch: true })
    s.circle(352, y + 19, 12, 4)
  }
  s.box(40, 376, 24, 24, 2, [], { r: 4, hatch: true }).text(74, 395, 'sees all tokens: 8 of 22 layers', { anchor: 'start' })
  s.box(40, 410, 24, 24, 1, [], { r: 4, hatch: true }).text(74, 429, 'sees 128 tokens: 14 of 22 layers', { anchor: 'start' })
  F.rkb_window = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

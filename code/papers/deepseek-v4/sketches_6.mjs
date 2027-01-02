// Whiteboard sketches of Part 6. Usage: node code/papers/deepseek-v4/sketches_6.mjs   (writes results/sketches_6.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk6_card', 250, 'One card in bytes: 448 bytes of content, 128 bytes of position, 7 scales of 1 byte and 1 empty byte. Together 584.', (s) => {
  s.text(300, 32, 'one card: 584 bytes', { size: 23, bold: true })
  s.box(20, 56, 400, 74, 3, ['*448 bytes', 'content, 8 bits each'], { size: 21 }).box(428, 56, 118, 74, 4, ['*128 bytes'], { size: 20 }).box(554, 56, 24, 74, 2, [])
  s.text(486, 158, 'position,', { size: 20, c: 4 }).text(486, 184, '16 bits each', { size: 20, c: 4 })
  s.arrow(566, 222, 566, 136, 2).text(440, 236, '7 scales + 1 empty byte', { size: 20, c: 2 })
})
draw('rk6_cabinet', 372, 'Two places. A small tray of fixed size for each visitor holds the newest tokens and what the next card needs: the unfinished block and, in CSA, the 4 tokens before it. A cabinet that grows holds the finished cards. Each drawer is for 128 tokens, with 32 cards for each CSA layer and 1 card for each HCA layer.', (s) => {
  s.text(140, 34, 'the tray', { size: 23, bold: true, c: 1 }).text(440, 34, 'the cabinet', { size: 23, bold: true, c: 3 }).line(276, 14, 276, 356, 0, { dash: true })
  s.box(30, 58, 220, 92, 1, ['newest 128', 'tokens, in full']).box(30, 166, 220, 92, 2, ['unfinished block', '(CSA: + 4 before)'])
  s.text(140, 300, 'fixed size', { size: 21 }).text(140, 330, 'one for each visitor', { size: 20 })
  for (let i = 0; i < 3; i++) { s.box(306, 58 + i * 72, 270, 58, 3, [], { r: 6 }); s.text(441, 82 + i * 72, `drawer ${i + 1}: 128 tokens`, { size: 20, bold: true }).text(441, 106 + i * 72, '32 cards (CSA) or 1 (HCA)', { size: 20 }) }
  s.text(440, 300, 'grows with the text', { size: 21 }).text(440, 330, 'and can go to disk', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

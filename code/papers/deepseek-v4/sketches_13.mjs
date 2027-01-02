// Whiteboard sketches of Part 13. Usage: node code/papers/deepseek-v4/sketches_13.mjs   (writes results/sketches_13.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk13_margin', 250, 'Two scores with wide error bars. 90.1 and 90.5 lie almost at the same place, and their bars overlap from 86.4 to 94.3.', (s) => {
  const x = (v) => 60 + (v - 85) * 48
  s.arrow(40, 190, 570, 190, 0); for (const v of [86, 88, 90, 92, 94]) s.text(x(v), 222, String(v), { size: 20 })
  for (const [n, v, m, y, c] of [['V4-Pro', 90.1, 4.2, 70, 1], ['K2.6', 90.5, 4.1, 140, 2]]) { s.box(x(v - m), y - 9, 2 * m * 48, 18, c, [], { r: 4 }); s.box(x(v) - 7, y - 19, 14, 38, c, [], { r: 3 }); s.text(x(v), y - 30, `${n}: ${v}`, { size: 20, c }) }
})
draw('rk13_tries', 250, 'Ten cards in a row. Three wrong ones, then a right one. The cards after it are not used. The points are those of people who also failed three times first.', (s) => {
  s.text(20, 34, 'ten tries, in a random order', { size: 21, bold: true, anchor: 'start' })
  for (let i = 0; i < 10; i++) s.box(20 + i * 56, 60, 48, 60, i < 3 ? 'bad' : i === 3 ? 3 : 0, [i < 3 ? '✗' : i === 3 ? '✓' : ''], { size: 26 })
  s.text(96, 156, '3 wrong tries', { size: 20, c: 'bad' }).text(212, 156, 'solved', { size: 20, c: 3 }).text(420, 156, 'not used any more', { size: 20 })
  s.text(300, 214, 'points: like people who failed 3 times first', { size: 20, c: 1 })
})
fs.writeFileSync(new URL('./results/sketches_13.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

// Whiteboard sketches of Part 12. Usage: node code/papers/deepseek-v4/sketches_12.mjs   (writes results/sketches_12.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk12_ruler', 250, 'Two rulers. The upper one is fine. The lower one has only the marks 0, 1, 2, 3, 4 and 6 and two halves.', (s) => {
  const x = (v) => 40 + v * 84
  s.text(20, 34, 'full numbers: any place', { size: 21, bold: true, anchor: 'start', c: 1 }); s.arrow(40, 70, 560, 70, 1)
  s.text(20, 128, 'FP4: eight marks', { size: 21, bold: true, anchor: 'start', c: 2 }); s.arrow(40, 180, 560, 180, 2)
  for (const v of [0, .5, 1, 1.5, 2, 3, 4, 6]) { s.box(x(v) - 4, 166, 8, 28, 2, [], { r: 2 }); if (v % 1 === 0) s.text(x(v), 222, String(v), { size: 20, c: 2 }) }
  s.arrow(x(3.6), 76, x(4) - 3, 160, 'bad').text(x(3.6) + 50, 110, '3.6 goes to 4', { size: 20, anchor: 'start', c: 'bad' })
})
draw('rk12_log', 300, 'A page with four written words. The power goes off. With a logbook the writer goes on with the fifth word. Without it, the page is empty and a fresh, shorter text is begun.', (s) => {
  for (const [i, t] of ['One', 'day', 'a', 'fox'].entries()) s.box(30 + i * 82, 30, 74, 46, 1, [t], { size: 21 })
  s.text(440, 60, 'power off!', { size: 22, bold: true, c: 'bad' })
  s.text(20, 130, 'with a log', { size: 21, bold: true, anchor: 'start', c: 3 }); for (const [i, t] of ['One', 'day', 'a', 'fox', 'came'].entries()) s.box(30 + i * 82, 144, 74, 46, i < 4 ? 1 : 3, [t], { size: 21 })
  s.text(20, 236, 'a fresh answer', { size: 21, bold: true, anchor: 'start', c: 2 }); for (const [i, t] of ['The', 'end'].entries()) s.box(30 + i * 82, 248, 74, 46, 2, [t], { size: 21 }); s.text(230, 278, 'short texts win more often', { size: 20, anchor: 'start', c: 2 })
})
fs.writeFileSync(new URL('./results/sketches_12.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

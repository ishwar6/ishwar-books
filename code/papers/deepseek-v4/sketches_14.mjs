// Whiteboard sketches of Part 14. Usage: node code/papers/deepseek-v4/sketches_14.mjs   (writes results/sketches_14.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk14_blind', 270, 'A blind test. Two answers without names, A and B, go to a judge. The judge says A wins, a tie, or B wins.', (s) => {
  s.box(40, 60, 130, 76, 1, ['answer A'], { size: 21 }).box(40, 166, 130, 76, 2, ['answer B'], { size: 21 }); s.text(105, 34, 'no names!', { size: 21, bold: true })
  s.circle(300, 150, 96, 0); s.text(300, 157, 'judge', { size: 21 }); s.arrow(176, 98, 250, 134, 1).arrow(176, 204, 250, 168, 2)
  for (const [i, t] of ['A wins', 'a tie', 'B wins'].entries()) { s.box(440, 50 + i * 70, 130, 50, [1, 0, 2][i], [t], { size: 21 }); s.arrow(352, 150, 434, 75 + i * 70, [1, 0, 2][i]) }
})
draw('rk14_coin', 240, 'Left, 27 tosses of a coin can easily give 16 to 11. Right, 3,067 tosses almost never give 1,986 to 1,081.', (s) => {
  s.text(150, 36, '27 decisions', { size: 22, bold: true }).text(450, 36, '3,067 decisions', { size: 22, bold: true })
  s.box(50, 60, 119, 52, 1, ['16']).box(169, 60, 81, 52, 2, ['11']); s.box(350, 60, 130, 52, 1, ['1,986']).box(480, 60, 70, 52, 2, ['1,081'], { size: 20 })
  s.text(150, 156, 'a coin does this often', { size: 21, c: 'bad' }).text(450, 156, 'a coin: almost never', { size: 21, c: 3 })
  s.text(300, 212, 'the shares look alike, the evidence does not', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_14.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

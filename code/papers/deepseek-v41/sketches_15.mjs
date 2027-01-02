// Whiteboard sketches of Part 15. Usage: node code/papers/deepseek-v41/sketches_15.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk15_team', 340, 'A lead and three helpers. All see the same files and the same task board, and they send each other letters.', (s) => {
  s.box(210, 20, 180, 56, 2, ['*lead']).arrow(250, 80, 120, 120, 0).arrow(300, 80, 300, 120, 0).arrow(350, 80, 480, 120, 0)
  s.box(30, 126, 160, 56, 1, ['parser']).box(220, 126, 160, 56, 1, ['reports']).box(410, 126, 160, 56, 1, ['tests'])
  s.box(60, 226, 220, 56, 3, ['one shared folder']).box(320, 226, 220, 56, 4, ['one task board']); s.text(300, 322, 'the lead checks everything at the end', { size: 21 })
})
draw('rk15_edges', 300, 'What was tested is inside the circle. Outside are rare cases that nobody has tried yet.', (s) => {
  s.box(60, 50, 280, 180, 3, ['*tested', 'no systematic', 'harm was seen']); s.text(470, 90, 'a rare choice?', { size: 21, c: 2 }).text(470, 140, 'a strange restart?', { size: 21, c: 2 }).text(470, 190, 'a new kind of text?', { size: 21, c: 2 }); s.text(300, 272, 'no list of tests covers everything', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_15.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

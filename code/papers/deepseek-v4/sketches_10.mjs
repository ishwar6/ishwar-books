// Whiteboard sketches of Part 10. Usage: node code/papers/deepseek-v4/sketches_10.mjs   (writes results/sketches_10.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk10_notes', 320, 'Two desks. On the chat desk the rough notes go to the bin and only the answers stay. On the work desk all notes stay in the pile.', (s) => {
  s.text(150, 34, 'a chat', { size: 22, bold: true, c: 1 }).text(450, 34, 'work with tools', { size: 22, bold: true, c: 3 })
  s.box(60, 60, 180, 42, 1, ['answer 1']).box(60, 110, 180, 42, 1, ['answer 2']).box(60, 210, 180, 50, 'bad', ['rough notes']); s.text(150, 292, 'thrown away', { size: 20, c: 'bad' })
  s.box(360, 60, 180, 36, 3, ['notes 1']).box(360, 102, 180, 36, 3, ['result 1']).box(360, 144, 180, 36, 3, ['notes 2']).box(360, 186, 180, 36, 3, ['result 2']).box(360, 228, 180, 36, 3, ['answer']); s.text(450, 292, 'everything stays', { size: 20, c: 3 })
})
draw('rk10_side', 250, 'One long chat in the memory. Three small questions hang on its end: search the web, which topic, what to search for.', (s) => {
  s.box(20, 90, 300, 62, 1, ['the chat, already read']); const q = [['search the web?', 30, 2], ['which topic?', 98, 3], ['what to search for?', 166, 4]]
  for (const [t, y, c] of q) { s.arrow(324, 121, 366, y + 24, c); s.box(370, y, 210, 48, c, [t], { size: 20 }) }
  s.text(170, 190, 'read once', { size: 21, c: 1 })
})
fs.writeFileSync(new URL('./results/sketches_10.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

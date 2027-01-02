// Whiteboard sketches of Part 14. Usage: node code/papers/deepseek-v41/sketches_14.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk14_guess', 300, 'Bits for each byte. The model reads a text and must be told each next letter. A good guesser needs little help.', (s) => {
  s.text(300, 34, 'the archive is op_', { size: 26, bold: true })
  s.box(40, 70, 240, 90, 3, ['*good guesser', 'e! (nearly sure)']).box(320, 70, 240, 90, 2, ['*poor guesser', 'e? i? a? (no idea)'])
  s.text(160, 194, 'needs 0.4 bits', { size: 22, c: 3 }).text(440, 194, 'needs 2 bits', { size: 22, c: 2 }); s.text(300, 258, 'fewer bits: the text is less of a surprise', { size: 21 })
})
draw('rk14_exam', 300, 'Three questions to ask about each table: who made the test, what stood around the model, and how many tries.', (s) => {
  s.box(20, 40, 170, 110, 2, ['*who?', 'own test or', 'outside test']).box(215, 40, 170, 110, 1, ['*with what?', 'the program', 'around it']).box(410, 40, 170, 110, 3, ['*how often?', 'chance makes', 'scores shake'])
  s.text(300, 214, 'three questions for each table', { size: 23 }).text(300, 252, 'then look for the largest number', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_14.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

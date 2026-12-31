// The sketches of Part 4 (speculative decoding). Every number and every guessed word is on the page.
// Usage: node code/inference/p4.mjs   (writes results/sketches_p4.json; then run p4_assemble.py)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s4_round', 462, 'One round. The small model guesses four words: food, cold, by, utilizing. The big model checks all four in one pass. It keeps food and cold, corrects by to through, and drops utilizing. The result is three words from one pass.', (s) => {
  const x = [16, 162, 308, 454], w = 130
  s.text(16, 32, '1  the small model guesses, word by word', { size: 21, bold: true, anchor: 'start', c: 2 })
  ;['food', 'cold', 'by', 'utilizing'].forEach((t, i) => { s.box(x[i], 50, w, 54, 2, [`*${t}`]); s.arrow(x[i] + 65, 110, x[i] + 65, 162, 2) })
  s.box(16, 168, 568, 86, 1, ['*2  the big model checks all four', 'one pass'], { size: 21 })
  x.forEach((a, i) => { const y = 290; if (i < 2) s.tick(a + 65, y, 11); else if (i === 2) s.cross(a + 65, y, 10); else s.line(a + 50, y, a + 80, y, 0, { thick: true }) })
  s.box(x[0], 322, w, 54, 3, ['*food'], { hatch: true }).box(x[1], 322, w, 54, 3, ['*cold'], { hatch: true }).box(x[2], 322, w, 54, 1, ['*through'], { hatch: true }).box(x[3], 322, w, 54, 0, ['~utilizing'], { dash: true })
  s.text(x[0] + 65, 404, 'kept').text(x[1] + 65, 404, 'kept').text(x[2] + 65, 404, 'corrected', { c: 1 }).text(x[3] + 65, 404, 'dropped', { c: 'q', size: 19.5 })
  s.text(16, 446, '3  three new words, for one pass', { size: 21, bold: true, anchor: 'start', c: 3 })
})
draw('s4_same', 420, 'A guessed word meets one question: would the big model pick it? If yes, the guess goes into the text. If no, the word of the big model goes in. Every word in the text is the choice of the big model.', (s) => {
  s.box(16, 116, 120, 76, 2, ['*a guess', '~small model'])
  s.arrow(142, 154, 184, 154, 2)
  s.shape([[190, 154], [300, 70], [410, 154], [300, 238]], 1).lines(300, 154, ['*would the', '*big model', '*pick it?'])
  s.arrow(364, 98, 408, 66, 3).text(376, 68, 'yes', { bold: true, c: 3, anchor: 'end' })
  s.arrow(364, 210, 408, 242, 'bad').text(376, 256, 'no', { bold: true, c: 'bad', anchor: 'end' })
  s.box(414, 24, 152, 76, 3, ['*the guess', 'goes in']).box(414, 208, 152, 76, 1, ['*its own word', 'goes in'])
  s.box(16, 326, 570, 74, 1, ['*every word in the text', 'is the big model\'s choice'], { hatch: true })
  s.arrow(491, 290, 491, 320, 1)
  s.line(570, 62, 582, 62, 3).line(582, 62, 582, 300, 3).arrow(582, 300, 582, 320, 3)
})
draw('s4_when', 420, 'It helps with easy text such as code, a GPU with spare time and a cheap drafter: 1.89 times faster on code. It hurts with open text such as a story, a busy GPU and a costly drafter: 0.72 times on the story.', (s) => {
  s.box(14, 14, 278, 392, 3).box(308, 14, 278, 392, 'bad')
  s.text(153, 50, 'it helps', { size: 24, bold: true, c: 3 }).text(447, 50, 'it hurts', { size: 24, bold: true, c: 'bad' })
  ;[['easy text:', 'code, copying'], ['a quiet GPU:', 'compute to spare'], ['a drafter that is', 'cheap to run']].forEach((t, i) => { s.tick(42, 98 + i * 66); s.text(66, 94 + i * 66, t[0], { anchor: 'start' }).text(66, 118 + i * 66, t[1], { anchor: 'start' }) })
  ;[['open text:', 'an original story'], ['a busy GPU:', 'a large batch'], ['a drafter that is', 'costly to run']].forEach((t, i) => { s.cross(336, 98 + i * 66, 8); s.text(360, 94 + i * 66, t[0], { anchor: 'start' }).text(360, 118 + i * 66, t[1], { anchor: 'start' }) })
  s.box(34, 300, 238, 86, 3, ['*1.89×', 'on code'], { hatch: true, size: 22 }).box(328, 300, 238, 86, 'bad', ['*0.72×', 'on a story'], { hatch: true, size: 22 })
})
fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches of part 4')

// Whiteboard sketches of Part 9. Usage: node code/papers/deepseek-v32/sketches_9.mjs   (writes results/sketches_9.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk9_search', 440, 'The search question pipeline. A rare thing becomes a question with an answer. Several agents try to answer. A checker keeps the question only if the written answer is right and every try is wrong.', (s) => {
  s.box(16, 20, 250, 76, 1, ['*a rare thing', 'found on the web'], { size: 20 }).arrow(272, 58, 326, 58, 1, { thick: true })
  s.box(334, 20, 250, 76, 1, ['*question + answer', 'written by an agent'], { size: 20 })
  s.arrow(460, 102, 460, 140, 1, { thick: true })
  const t = ['try 1', 'try 2', 'try 3', 'try 4']
  t.forEach((x, i) => { s.box(16 + i * 145, 148, 130, 48, 2, [x], { size: 20 }); s.cross(81 + i * 145, 220, 9) })
  s.box(66, 250, 468, 84, 3, ['*the checker searches too', 'answer right, all 4 example tries wrong?'], { size: 20 })
  s.arrow(190, 340, 150, 380, 3, { thick: true }).text(150, 410, 'yes: keep it', { size: 21, bold: true, c: 3 })
  s.arrow(410, 340, 450, 380, 'bad', { thick: true }).text(450, 410, 'no: throw it away', { size: 21, bold: true, c: 'bad' })
})
draw('rk9_tests', 400, 'Three tests before and after two patches. Before: the new test fails, two old tests pass. The gold patch makes all three pass, so it is kept. The bad patch fixes the new test but breaks an old one, so it is rejected.', (s) => {
  const col = [300, 410, 525]
  ;[['before', 0], ['gold', 3], ['bad', 'bad']].forEach(([t, c], i) => s.text(col[i], 36, t, { size: 21, bold: true, c: c || undefined }))
  const rows = [['the new test', [0, 1, 1]], ['plain sum', [1, 1, 1]], ['with a coupon', [1, 1, 0]]]
  rows.forEach(([t, v], r) => {
    s.box(16, 56 + r * 76, 200, 56, r ? 0 : 1, [t], { size: 20 })
    v.forEach((ok, i) => ok ? s.tick(col[i], 84 + r * 76, 13) : s.cross(col[i], 84 + r * 76, 12))
  })
  s.text(20, 318, 'fail → pass: this test now passes', { size: 20, anchor: 'start', c: 3 }).text(20, 346, 'pass → fail: this test is now broken', { size: 20, anchor: 'start', c: 'bad' })
  s.text(20, 382, 'Keep: at least one of the first, none of the second.', { size: 20, anchor: 'start', bold: true })
})
draw('rk9_lock', 380, 'A bunch of keys and one lock. Finding the right key among 37,251 takes long. Turning one key in the lock takes a moment.', (s) => {
  s.text(150, 36, 'to find', { size: 23, bold: true, c: 2 }).text(450, 36, 'to check', { size: 23, bold: true, c: 3 }).line(300, 14, 300, 300, 0, { dash: true })
  const key = (x, y, c) => s.circle(x, y, 24, c).line(x + 12, y, x + 46, y, c, { thick: true }).line(x + 38, y, x + 38, y + 10, c, { thick: true }).line(x + 46, y, x + 46, y + 10, c, { thick: true })
  for (let r = 0; r < 5; r++) for (let k = 0; k < 4; k++) key(36 + k * 64, 74 + r * 36, r === 3 && k === 2 ? 3 : 0)
  s.box(390, 96, 120, 110, 3, [], { hatch: true }).circle(450, 142, 26, 0).line(450, 155, 450, 180, 0, { thick: true })
  s.text(150, 276, '1 key in 37,251 fits', { size: 20.5, bold: true }).text(450, 276, 'turn one key', { size: 20.5, bold: true })
  s.text(300, 332, 'A task like this is good for practice: hard', { size: 20 }).text(300, 360, 'for the student, easy for the examiner.', { size: 20 })
})
draw('rk9_mix', 400, 'Two sets of 10 tasks, both with a score of 50 percent on one try. In the first set every task is a coin flip, and two tries solve 75 percent. In the second, half are always solved and half never, and two tries still solve 50 percent.', (s) => {
  s.text(150, 34, 'ten coin flips', { size: 22, bold: true, c: 1 }).text(450, 34, 'five easy, five hard', { size: 22, bold: true, c: 2 }).line(300, 14, 300, 322, 0, { dash: true })
  for (let i = 0; i < 10; i++) {
    const r = Math.floor(i / 5), k = i % 5
    s.circle(38 + k * 56, 90 + r * 62, 42, 1, '½', 21)
    s.circle(338 + k * 56, 90 + r * 62, 42, r ? 'bad' : 3, r ? '0' : '1', 21)
  }
  s.text(150, 224, 'one try: 50%', { size: 20.5 }).text(450, 224, 'one try: 50%', { size: 20.5 })
  s.text(150, 256, 'two tries: 75%', { size: 21, bold: true, c: 1 }).text(450, 256, 'two tries: 50%', { size: 21, bold: true, c: 2 })
  s.text(150, 288, 'four tries: 94%', { size: 21, bold: true, c: 1 }).text(450, 288, 'four tries: 50%', { size: 21, bold: true, c: 2 })
  s.text(300, 352, 'The same score on one try, but very', { size: 20 }).text(300, 380, 'different gains from more tries.', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_9.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

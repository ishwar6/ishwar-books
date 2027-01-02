// Whiteboard sketches of Part 12. Usage: node code/papers/deepseek-v41/sketches_12.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk12_groups', 330, 'One question, asked at two settings. Answers are compared only inside their own group.', (s) => {
  s.box(210, 20, 180, 50, 4, ['*one question']).arrow(250, 74, 160, 110, 0).arrow(350, 74, 440, 110, 0)
  s.box(30, 116, 240, 130, 2, ['*effort 25', 'each token is dear', 'extra tokens cost']).box(330, 116, 240, 130, 3, ['*effort 100', 'tokens are cheap', 'long ones may win'])
  s.text(300, 192, '|', { size: 30 }).text(300, 290, 'never compared across the wall', { size: 21 })
})
draw('rk12_stop', 290, 'When to stop thinking. Each further minute helps less. Stop when it helps less than it costs.', (s) => {
  s.line(60, 230, 560, 230, 0).line(60, 230, 60, 40, 0)
  const h = [150, 105, 74, 52, 36, 25]; h.forEach((v, i) => s.box(76 + i * 78, 230 - v, 56, v - 2, i < 4 ? 3 : 0, []))
  s.line(60, 190, 560, 190, 2, { dash: true }).text(480, 168, 'price of a token', { size: 20, c: 2 }).text(330, 70, 'what one more token adds', { size: 21, c: 3 }); s.text(420, 262, 'stop here', { size: 21 }).text(190, 262, 'go on thinking', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_12.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

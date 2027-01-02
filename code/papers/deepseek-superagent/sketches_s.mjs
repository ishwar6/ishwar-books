// The pictures of the one-page summary: one new sketch of the whole system, and sketches of the parts that it shows again.
// Usage: node code/papers/deepseek-superagent/sketches_s.mjs   (run sketches.mjs first)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const here = (p) => new URL(p, import.meta.url), F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rks_whole', 790, 'The whole system. Messages from people and events from GitHub reach gate one, which is code, and gate two, a model. New ones go to the Router. It answers people and opens Workers. Later events go straight to the Worker that follows the Thread. Workers use real machines through daemons and report to the Router. A database keeps every history, and a Watchdog looks in from outside.', (s) => {
  s.box(20, 20, 250, 60, 0, ['*people in the chat']).box(330, 20, 250, 60, 0, ['*GitHub: tests, reviews'], { size: 20 })
  s.arrow(190, 84, 190, 126, 0).arrow(420, 84, 340, 126, 0)
  s.box(130, 130, 300, 56, 3, ['*gate 1: code']).arrow(230, 190, 230, 222, 3).box(130, 226, 200, 56, 3, ['*gate 2: model'])
  s.arrow(230, 286, 230, 330, 0).text(242, 314, 'new', { size: 20, anchor: 'start' })
  s.box(70, 334, 260, 84, 4, ['*Router', 'talks, hands out'])
  s.arrow(92, 330, 62, 86, 4, { bend: -22 }).text(74, 112, 'answers', { size: 20, c: 4, anchor: 'start' })
  s.arrow(400, 190, 440, 484, 1, { bend: -40, thick: true }).lines(526, 300, ['later events:', 'straight to', 'the Worker'], { size: 20, c: 1 })
  s.arrow(170, 422, 170, 484, 4).text(158, 460, 'task', { size: 20, anchor: 'end' }).arrow(250, 484, 250, 422, 1, { dash: true }).text(262, 460, 'report', { size: 20, anchor: 'start' })
  ;[['*Worker 1', 'fonts'], ['*Worker 2', 'rename bug'], ['*Worker 3', 'blank page']].forEach((t, i) => { const x = 20 + i * 166; s.box(x, 490, 150, 74, 1, t); s.arrow(x + 75, 568, x + 75, 604, 1) })
  s.box(20, 608, 482, 60, 2, ['*real machines, a daemon on each'])
  s.box(20, 706, 482, 60, 0, ['*database: keeps every history'], { dash: true })
  s.box(524, 490, 66, 276, 'bad', [], { dash: true }); s.out.push('<g transform="rotate(90 557 628)">'); s.text(557, 635, 'Watchdog, outside', { size: 21, bold: true }); s.out.push('</g>')
})
for (const [file, key] of [['2', 'rk2_three'], ['3', 'rk3_mail'], ['5', 'rk5_oven'], ['6', 'rk6_house']]) F[key] = JSON.parse(fs.readFileSync(here(`./results/sketches_${file}.json`), 'utf8'))[key]
fs.writeFileSync(here('./results/sketches_s.json'), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

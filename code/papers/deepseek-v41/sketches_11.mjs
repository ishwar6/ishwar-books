// Whiteboard sketches of Part 11. Usage: node code/papers/deepseek-v41/sketches_11.mjs
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk11_task', 300, 'A practice task has three parts: a problem, a world to work in, and a judge. If one is broken, the lesson is wrong.', (s) => {
  s.box(20, 50, 170, 90, 2, ['*problem', 'what to do']).box(215, 50, 170, 90, 1, ['*world', 'files and tools']).box(410, 50, 170, 90, 3, ['*judge', 'did it work?'])
  s.arrow(105, 146, 260, 196, 0).arrow(300, 146, 300, 196, 0).arrow(495, 146, 340, 196, 0); s.box(210, 202, 180, 50, 4, ['*one lesson']); s.text(300, 284, 'hard enough, and no mistakes inside', { size: 21 })
})
draw('rk11_split', 320, 'Three separate places. The sandbox runs the tools. The worker writes the diary. The trainer holds the model and may be stopped at any time.', (s) => {
  s.box(20, 60, 160, 100, 2, ['*sandbox', 'tools, files']).box(220, 60, 160, 100, 1, ['*worker', 'keeps the', 'diary']).box(420, 60, 160, 100, 3, ['*trainer', 'GPUs'], {})
  s.arrow(184, 96, 216, 96, 0).arrow(216, 128, 184, 128, 0).arrow(384, 96, 416, 96, 0).arrow(416, 128, 384, 128, 0)
  s.text(200, 214, 'these live for hours', { size: 21 }).text(500, 214, 'may be stopped', { size: 21 }).line(400, 40, 400, 236, 0, { dash: true }); s.text(300, 280, 'if the trainer stops, the session is only put to sleep', { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_11.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

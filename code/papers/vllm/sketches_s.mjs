// The hand-drawn figures of the summary page. Run: node sketches_s.mjs   (writes results/sketches_s.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // the whole system, one step as a circle
  const s = new Sketch(640, 'The whole system. Requests wait in a queue. The scheduler picks who runs. The cache manager keeps the block tables and the free blocks. The GPUs run the model and follow the tables. One new token for each request goes back to the scheduler. When no block is free, the newest request leaves and waits again.')
  s.box(12, 40, 132, 120, 0, ['*new', '*requests', 'wait here'])
  s.arrow(148, 100, 196, 100)
  s.box(200, 40, 200, 120, 1, ['*1. scheduler', 'who runs in', 'this step?'])
  s.box(424, 20, 168, 160, 'bad', ['*no free block?', 'the newest one', 'gives back all,', 'waits, returns'], { dash: true })
  s.arrow(404, 100, 422, 100, 'bad')
  s.arrow(300, 164, 300, 216, 1)
  s.box(60, 220, 480, 176, 2)
  s.text(300, 250, '2. cache manager: a block for each token', { bold: true })
  s.text(150, 284, 'table A').text(150, 342, 'table B')
  const row = (x, y, c, n) => n.forEach((v, i) => s.box(x + i * 48, y, 44, 34, c, [`*${v}`], { r: 4 }))
  row(200, 262, 1, [7, 1, 3]); row(200, 320, 3, [7, 5])
  s.text(450, 300, 'block 7').text(450, 326, 'is shared').text(300, 384, 'free: 0, 2, 4, 6, 8')
  s.arrow(300, 400, 300, 440, 2)
  s.box(60, 444, 480, 130, 4)
  s.text(300, 474, '3. GPUs: attention follows the tables', { bold: true })
  const own = { 7: 2, 1: 1, 3: 1, 5: 3 }
  for (let i = 0; i < 9; i++) s.box(84 + i * 48, 490, 44, 40, own[i] ?? 0, [`${i}`], { r: 4, hatch: own[i] !== undefined })
  s.text(300, 560, 'one memory, nine blocks')
  s.curve([[56, 510], [22, 420], [22, 260], [60, 190], [196, 140]], 3, { thick: true }).head(196, 140, -0.35, 3)
  s.text(300, 618, '4. one new token for each request, then again', { bold: true, c: 3 })
  F.rks_system = s.svg()
}
{ // requests at once: 7.00, 9.81, 13.62, 30.42
  const s = new Sketch(420, 'Requests that run at once in the same memory, OPT-13B on ShareGPT. Orca Max 7.00, Orca Pow2 9.81, Orca Oracle 13.62, vLLM 30.42.')
  s.text(300, 30, 'requests at once, same GPU, same memory', { bold: true })
  const rows = [['Orca (Max)', 7.0, 0], ['Orca (Pow2)', 9.81, 0], ['Orca (Oracle)', 13.62, 2], ['vLLM', 30.42, 3]]
  let y = 62
  for (const [n, v, c] of rows) {
    const k = Math.round(v), h = k > 15 ? 2 : 1
    s.text(12, y + 24, n, { anchor: 'start', bold: c === 3 })
    for (let i = 0; i < k; i++) s.circle(172 + (i % 15) * 23.5, y + 17 + Math.floor(i / 15) * 26, 19, c)
    s.text(590, y + 24, v.toFixed(2), { anchor: 'end', bold: true, c: c || undefined })
    y += h * 26 + 50
  }
  s.text(300, 402, 'each dot is one running request', { c: 'q' })
  F.rks_result = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(' '))

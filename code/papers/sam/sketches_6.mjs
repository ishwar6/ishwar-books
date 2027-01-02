// The hand-drawn figure of Part 6. Run: node sketches_6.mjs   (writes results/sketches_6.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{ // which tool for which job
  const s = new Sketch(430, 'A list of five jobs with a tool for each. One click and a good mask: SAM. The name of the thing: SAM plus a partner that knows names. A perfect edge after many clicks: a special tool. Live video: SAM 2. Cells or scans: a tool of that field.')
  const row = (y, c, job, tool) => { s.box(16, y, 300, 62, 0, [job]); s.arrow(322, y + 31, 356, y + 31, c); s.box(362, y, 222, 62, c, [`*${tool}`]) }
  s.text(166, 32, 'the job', { bold: true }).text(473, 32, 'the tool', { bold: true })
  row(48, 3, 'one click, a good mask', 'SAM')
  row(124, 4, 'masks with names', 'SAM + a partner')
  row(200, 2, 'many clicks, exact edge', 'a special tool')
  row(276, 2, 'live video', 'SAM 2')
  row(352, 2, 'cells, scans', 'a field tool')
  F.rk6_tools = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

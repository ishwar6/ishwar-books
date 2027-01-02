// The large drawing of the summary page. Run: node sketches_s.mjs   (writes results/sketches_s.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{
  const s = new Sketch(560, 'The whole system. A folder holds code, scores and traces of every earlier harness. A coding agent reads it and writes a new harness. A quick check drops broken files. The harness wraps a frozen model and runs on the search tasks. All logs go back to the folder. The test tasks are used once at the end.')
  s.box(16, 20, 232, 176, 3).text(132, 50, 'the folder', { bold: true, size: 23 })
  for (const [i, t] of ['code', 'scores', 'full traces'].entries()) s.box(36, 64 + i * 42, 192, 36, 0, [t], { r: 5 })
  s.box(352, 20, 232, 176, 4, ['*the agent', '(proposer)', 'reads what it wants,', 'writes new code'])
  s.arrow(252, 84, 346, 84, 4, { thick: true }).text(299, 70, 'reads', { c: 4, bold: true })
  s.arrow(468, 200, 468, 250, 4, { thick: true }).box(352, 254, 232, 56, 2, ['*quick check'])
  s.arrow(468, 314, 468, 356, 2, { thick: true })
  s.box(300, 360, 284, 112, 1).text(442, 388, 'the new harness', { bold: true }).box(352, 402, 180, 54, 0, ['frozen model'], { hatch: false })
  s.box(16, 372, 176, 88, 2, ['*search tasks', 'give the score']).arrow(196, 416, 294, 416, 2, { thick: true })
  s.curve([[104, 368], [84, 300], [110, 204]], 3, { thick: true }).head(110, 204, -1.35, 3).lines(196, 290, ['store', 'everything'], { c: 3 })
  s.box(16, 492, 568, 56, 0, ['text and math: new test tasks, used once at the end'], { dash: true })
  F.rks_system = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))

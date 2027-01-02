// The hand-drawn figure of the Background. Run: node sketches_b.mjs   (writes results/sketches_b.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{
  const s = new Sketch(330, 'ACE. The Generator answers a task. The Reflector writes a lesson. The Curator adds one item to the playbook. The playbook goes into the next prompt.')
  s.box(16, 24, 164, 76, 1, ['*Generator', 'answers']).box(218, 24, 164, 76, 2, ['*Reflector', 'finds a lesson']).box(420, 24, 164, 76, 4, ['*Curator', 'adds one item'])
  s.arrow(184, 62, 214, 62).arrow(386, 62, 416, 62).arrow(502, 104, 502, 166, 4)
  s.box(300, 170, 284, 144, 3, ['*the playbook', '1. read the label list', '2. check the date', '3. new lesson'])
  s.arrow(296, 242, 98, 106, 3, { bend: -50 }).lines(128, 262, ['goes into the', 'next prompt'], { c: 3 })
  F.rkb_ace = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F))

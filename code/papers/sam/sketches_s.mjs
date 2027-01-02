// The two new drawings of the one-page summary. Every number is on that page.
// Run: node sketches_s.mjs   (writes results/sketches_s.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
{ // the whole system
  const s = new Sketch(742, 'The whole system. A photo goes once through the image encoder, 637 million weights, and becomes an embedding of 64 by 64 by 256 numbers. A click, a box or a mask goes through the prompt encoder. The mask decoder, 4.06 million weights, gives three masks with scores for each prompt. Below, the data engine: people with SAM, then SAM with people, then SAM alone make the dataset SA-1B, and the dataset trains SAM.')
  s.text(150, 30, 'once for each photo', { bold: true, c: 1 }).text(448, 30, 'for each click', { bold: true, c: 2 })
  s.box(30, 46, 240, 50, 0, ['a photo']).arrow(150, 100, 150, 126, 1)
  s.box(30, 130, 240, 84, 1, ['*image encoder', '637M weights'], { hatch: true }).arrow(150, 218, 150, 244, 1)
  s.box(30, 248, 240, 84, 1, ['*embedding', '64 × 64 × 256'])
  s.box(328, 46, 240, 50, 0, ['click, box or mask']).arrow(448, 100, 448, 126, 2)
  s.box(328, 130, 240, 84, 2, ['*prompt encoder', '6,476 weights']).arrow(448, 218, 448, 244, 2)
  s.box(328, 248, 240, 84, 2, ['*mask decoder', '4.06M weights']).arrow(274, 290, 322, 290, 1)
  s.arrow(448, 336, 448, 362, 3).box(328, 366, 240, 84, 3, ['*3 masks', '+ 3 scores'])
  s.line(16, 474, 584, 474, 0, { dash: true }).text(300, 506, 'the data engine', { bold: true })
  s.box(16, 524, 172, 84, 4, ['people', '+ SAM helps']).arrow(192, 566, 210, 566, 4)
  s.box(214, 524, 172, 84, 4, ['SAM', '+ people help']).arrow(390, 566, 408, 566, 4)
  s.box(412, 524, 172, 84, 4, ['SAM alone,', '1,024 clicks'])
  s.arrow(498, 612, 498, 642, 3).box(304, 646, 280, 80, 3, ['*SA-1B', '11M photos, 1.1B masks'])
  s.arrow(298, 686, 170, 686, 3).box(16, 656, 148, 60, 1, ['trains SAM'])
  s.line(16, 686, 6, 686, 1).line(6, 686, 6, 172, 1).arrow(6, 172, 28, 172, 1)
  F.rks_system = s.svg()
}
{ // on how many of 23 datasets is SAM ahead?
  const s = new Sketch(330, 'Twenty-three squares for 23 datasets, two times. With the mask that SAM ranks first, 16 squares are won. With the best of its three masks, all 23 are won.')
  const row = (y, n, title) => { s.text(20, y, title, { anchor: 'start', bold: true }); for (let i = 0; i < 23; i++) s.box(20 + (i % 12) * 47, y + 16 + Math.floor(i / 12) * 46, 38, 38, i < n ? 3 : 0, [], { r: 4, hatch: i < n }) }
  row(34, 16, 'SAM’s first mask: ahead on 16 of 23')
  row(198, 23, 'best of its three: ahead on all 23')
  F.rks_wins = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches')

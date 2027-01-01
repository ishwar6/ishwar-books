// The picture at the top of /history and in its box on the home page: one road, and the three threads beside it.
// run: node code/history/section.mjs   (writes src/data/history-sketch.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'

const s = new Sketch(420, 'A road of four steps: 1943 a neuron as a switch, 1986 networks learn, 2012 they see, 2017 the Transformer. Below it three threads: learning from tables, learning from reward, and the models of today.')
s.text(4, 26, 'the main story', { bold: true, size: 21, anchor: 'start' })
s.text(596, 26, 'Parts 1 to 14', { c: 'q', size: 20, anchor: 'end' })
;[['*1943', '~one neuron', 1], ['*1986', '~it learns', 2], ['*2012', '~it sees', 4], ['*2017', '~it reads', 3]].forEach(([a, b, c], i) => {
  s.box(4 + i * 152, 44, 136, 84, c, [a, b], { hatch: i === 3 })
  if (i < 3) s.arrow(142 + i * 152, 86, 154 + i * 152, 86, 0)
})
s.text(300, 164, 'two winters on the way, and two Nobel Prizes in 2024', { c: 'q', size: 20 })
s.line(4, 192, 596, 192, 'q')
s.text(4, 226, 'three more threads', { bold: true, size: 21, anchor: 'start' })
;[['*from tables', '~a lost planet', 1, '15 to 17'], ['*from reward', '~a hungry cat', 2, '18 to 21'], ['*from text', '~models of today', 3, '22 to 28']].forEach(([a, b, c, t], i) => {
  s.box(4 + i * 202, 244, 188, 84, c, [a, b]); s.text(98 + i * 202, 358, t, { c: 'q', size: 20 })
})
s.text(300, 402, 'who had the idea, and what was stuck?', { size: 20, c: 'q' })
fs.writeFileSync('src/data/history-sketch.json', JSON.stringify({ svg: s.svg() }))

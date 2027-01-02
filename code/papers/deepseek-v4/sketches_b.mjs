// Whiteboard sketches of the background page. Usage: node code/papers/deepseek-v4/sketches_b.mjs   (writes results/sketches_b.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rkb_road', 590, 'A road from top to bottom. 1 December 2025: V3.2. 31 December 2025: the mHC paper. 24 April 2026: V4 preview. 31 July 2026: V4-Flash final. 13 August 2026: V4-Pro final. 10 September 2026: V4.1-Flash.', (s) => {
  const stops = [['1 Dec 2025', 'V3.2', 'reads few in full, stores all', 2], ['31 Dec 2025', 'the mHC paper', 'safer shortcuts between layers', 4], ['24 Apr 2026', 'V4 preview', 'this series: a million tokens', 3], ['31 Jul 2026', 'V4-Flash, final', 'same main design, one extra module', 1], ['13 Aug 2026', 'V4-Pro, final', 'the large one', 1], ['10 Sep 2026', 'V4.1-Flash', 'an even smaller memory', 0]]
  s.line(176, 40, 176, 552, 0, { thick: true })
  stops.forEach(([d, n, t, c], i) => { const y = 42 + i * 100
    s.circle(176, y, 26, c).text(150, y + 7, d, { size: 20, anchor: 'end' })
    s.text(208, y + 1, n, { size: 24, bold: true, anchor: 'start', c: c || undefined }).text(208, y + 30, t, { size: 20, anchor: 'start' }) })
})
draw('rkb_diary', 400, 'Two ways to live with a long diary. V3.2 keeps every page on the desk and reads only a few in full. V4 keeps short cards, and beside them the newest pages in full.', (s) => {
  s.text(150, 34, 'V3.2', { size: 25, bold: true, c: 2 }).text(450, 34, 'V4', { size: 25, bold: true, c: 3 }).line(300, 14, 300, 386, 0, { dash: true })
  for (let r = 0; r < 4; r++) for (let k = 0; k < 7; k++) { const on = [3, 12, 20].includes(r * 7 + k); s.box(26 + k * 36, 58 + r * 54, 29, 44, on ? 2 : 0, [], { r: 3, hatch: on }) }
  s.text(150, 312, 'every page is on the desk', { size: 20 }).text(150, 340, 'few are read in full', { size: 20, c: 2 }).text(150, 374, 'the desk fills up', { size: 20, c: 'bad' })
  for (let k = 0; k < 5; k++) s.box(326 + k * 50, 58, 42, 40, 3, [], { r: 3, hatch: k === 1 || k === 3 })
  s.text(450, 128, 'cards: a few pages each', { size: 20 })
  s.box(326, 150, 42, 40, 4, [], { r: 3, hatch: true }).text(384, 177, 'card: many pages', { size: 20, anchor: 'start' })
  for (let k = 0; k < 7; k++) s.box(326 + k * 36, 220, 29, 44, 1, [], { r: 3, hatch: true })
  s.text(450, 312, 'and the newest pages in full', { size: 20, c: 1 }).text(450, 374, 'the desk stays tidy', { size: 20, c: 3 })
})
fs.writeFileSync(new URL('./results/sketches_b.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

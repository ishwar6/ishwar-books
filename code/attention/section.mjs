// The picture at the top of /attention: one look back, and the step that each part makes cheaper.
// run: node code/attention/section.mjs   (writes src/data/attention-sketch.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'

const s = new Sketch(500, 'The word it asks a question. Every earlier word is compared with it, cat matches best, and the answer is a mix that is mostly cat. Later parts keep smaller notes, look at fewer words, or keep one page of notes that never grows.')
const words = ['the', 'cat', 'sat', 'because', 'it'], w = [70, 78, 78, 134, 62], x = []
let at = 4
for (const k of w) { x.push(at); at += k + 14 }
words.forEach((t, i) => s.box(x[i], 104, w[i], 52, i === 4 ? 2 : i === 1 ? 3 : 1, ['*' + t], { hatch: i === 1 }))
const mid = (i) => x[i] + w[i] / 2
s.arrow(mid(4) - 6, 98, mid(1) + 6, 98, 3, { bend: 62, thick: true })
s.arrow(mid(4) - 14, 98, mid(3) + 4, 98, 0, { bend: 22, dash: true })
s.text(396, 40, 'who is "it"?', { size: 23, bold: true, c: 2, anchor: 'start' })
s.text(4, 192, 'every word looks back and takes what it needs', { size: 20, anchor: 'start' })
s.line(4, 220, 596, 220, 0)
s.text(4, 256, 'the same look back, cheaper', { bold: true, size: 21, anchor: 'start' })
const col = (cx, n, a, b) => s.text(cx, 416, n, { size: 21, bold: true }).text(cx, 446, a, { size: 20 }).text(cx, 472, b, { size: 20 })
for (let k = 0; k < 4; k++) { s.box(24 + k * 40, 290, 30, 80, 0, [], { r: 5, dash: true }); s.box(24 + k * 40, 340, 30, 30, 4, [], { r: 5, hatch: true }) }
col(98, 'store less', 'smaller notes', 'for each word')
for (let k = 0; k < 6; k++) s.box(212 + k * 30, 316, 24, 44, k > 3 || k === 1 ? 3 : 0, [], { r: 5, dash: !(k > 3 || k === 1), hatch: k > 3 || k === 1 })
col(300, 'look at less', 'skip most', 'of the words')
s.box(452, 284, 104, 92, 1, ['*one page'], { r: 6 })
col(504, 'stop growing', 'a memory of', 'fixed size')
fs.writeFileSync('src/data/attention-sketch.json', JSON.stringify({ svg: s.svg() }))

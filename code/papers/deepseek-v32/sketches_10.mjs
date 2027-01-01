// Whiteboard sketches of Part 10. Usage: node code/papers/deepseek-v32/sketches_10.mjs   (writes results/sketches_10.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk10_exam', 330, 'Two exam papers with 30 questions each. Mira has 28 right, 93.3 percent. Her brother has 27 right, 90 percent. One question is worth 3.3 points.', (s) => {
  const sheet = (x, name, right, pct, c) => {
    s.text(x + 130, 34, name, { size: 22, bold: true, c })
    for (let i = 0; i < 30; i++) {
      const X = x + 4 + (i % 10) * 26, Y = 56 + Math.floor(i / 10) * 40
      if (i < right) s.box(X, Y, 20, 30, c, [], { r: 3 }); else s.box(X, Y, 20, 30, 'bad', [], { r: 3, hatch: true })
    }
    s.text(x + 130, 210, `${right} of 30`, { size: 22 }).text(x + 130, 244, pct, { size: 26, bold: true, c })
  }
  sheet(16, 'Mira', 28, '93.3%', 1); sheet(322, 'her brother', 27, '90.0%', 4)
  s.text(300, 304, 'one question = 3.3 points', { size: 23, bold: true, c: 2 })
})
draw('rk10_wrap', 426, 'The same model gets different scores in different wrappings. Terminal Bench without thinking: 39.3 in one framework and 37.1 in another. HLE: 25.1 with their template and 23.9 with the official one. BrowseComp: 51.4 without notes and 67.6 with context management.', (s) => {
  s.text(16, 34, 'same model, other conditions', { size: 23, bold: true, anchor: 'start' })
  const rows = [['Terminal Bench 2.0', 'other framework', '37.1', 'Terminus', '39.3', '+2.2'], ['HLE', 'official words', '23.9', 'their words', '25.1', '+1.2'], ['BrowseComp', 'plain', '51.4', 'tidies its memory', '67.6', '+16.2']]
  rows.forEach(([n, a, x, b, y, d], i) => {
    const Y = 62 + i * 122
    s.text(16, Y + 14, n, { size: 20, bold: true, anchor: 'start', c: 'q' })
    s.box(16, Y + 26, 186, 70, 0, [`*${x}`, a]); s.arrow(208, Y + 61, 254, Y + 61, 1, { thick: true })
    s.box(262, Y + 26, 206, 70, 1, [`*${y}`, b], { hatch: i === 2 }); s.text(534, Y + 70, d, { size: 27, bold: true, c: 2 })
  })
})
draw('rk10_tau', 330, 'Three tests, one average. Airline 63.8, retail 81.1, telecom 96.2. The plain average is 80.4.', (s) => {
  const b = [['airline', 63.8, 2], ['retail', 81.1, 4], ['telecom', 96.2, 3]]
  s.line(16, 270, 410, 270)
  b.forEach(([n, v, c], i) => { const h = v * 2.1, x = 34 + i * 128; s.box(x, 270 - h, 92, h, c, [], { r: 3 }).text(x + 46, 302, n, { size: 20 }).text(x + 46, 270 - h - 12, String(v), { size: 23, bold: true, c }) })
  s.line(16, 270 - 80.37 * 2.1, 424, 270 - 80.37 * 2.1, 1, { dash: true, thick: true })
  s.text(510, 90, 'average', { size: 21 }).text(510, 124, '80.4', { size: 31, bold: true, c: 1 }).text(510, 180, 'hides a gap', { size: 20 }).text(510, 208, 'of 32 points', { size: 20 })
})
fs.writeFileSync(new URL('./results/sketches_10.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

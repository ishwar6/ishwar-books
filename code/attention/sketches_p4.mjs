// The whiteboard sketches of Part 4 (memories of fixed size). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p4.mjs   (writes results/sketches_p4.json; build.sh runs it before the assembler)
// Colours: orange = queries or the newest word, blue = keys, violet = values, green = the fixed memory or the gain, red = the cost or a mistake.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a4_map', 520, 'The path of the page. One: from a list to one memory. Two: the memory gets confused. Three: write by correcting. Four: forget on purpose. Five: keep a few layers of normal attention. Then: a rate for each channel, gated attention, and three small models.', (s) => {
  const row = (i, title, sub) => {
    const y = 12 + i * 80
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(204, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(204, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 53, 28, y + 88, 0)
    return y
  }
  let y = row(0, 'From a list to one memory', 'take softmax away')
  for (let k = 0; k < 3; k++) s.box(62 + k * 16, y + 16, 12, 28, 1, [], { r: 3 })
  s.arrow(112, y + 30, 138, y + 30, 0).box(144, y + 12, 38, 38, 3, [], { r: 6 })
  y = row(1, 'The memory gets confused', 'facts blur into each other')
  s.box(96, y + 8, 46, 46, 'bad', ['*?'], { r: 6 })
  y = row(2, 'Write by correcting', 'the delta rule')
  s.box(62, y + 12, 44, 38, 0, ['1'], { r: 6 }).arrow(110, y + 31, 138, y + 31, 3).box(142, y + 12, 44, 38, 3, ['*5'], { r: 6 })
  y = row(3, 'Forget on purpose', 'a gate fades old facts')
  ;[34, 24, 14, 6].forEach((h, k) => s.box(68 + k * 30, y + 50 - h, 22, h, 4, [], { r: 3 }))
  y = row(4, 'Keep a few normal layers', 'the hybrid models of today')
  for (let k = 0; k < 4; k++) s.box(66 + k * 30, y + 14, 24, 36, k === 3 ? 2 : 3, [], { r: 4 })
  s.line(10, 418, 590, 418, 0, { dash: true })
  s.text(10, 448, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 462, 186, 48, 1, ['*finer forgetting']).box(207, 462, 186, 48, 1, ['*gated attention']).box(404, 462, 186, 48, 1, ['*a training test'])
})

draw('a4_brackets', 420, 'Top: queries times keys gives a grid as large as the text squared, and then the values are mixed. Bottom: keys times values gives one small memory first, and every query reads it.', (s) => {
  s.text(14, 30, 'softmax: queries × keys first', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.box(14, 78, 40, 100, 2, ['*Q']).text(68, 136, '×', { size: 24 }).box(82, 108, 92, 40, 1, ['*K\u1d40']).arrow(178, 128, 200, 128, 0)
  s.box(204, 48, 152, 152, 'bad', ['*every pair', '~grows with the', '~square'], { hatch: true, size: 20 }).arrow(362, 128, 406, 128, 0).box(414, 78, 44, 100, 4, ['*V'])
  s.line(14, 224, 586, 224, 0, { dash: true })
  s.text(14, 260, 'no softmax: keys × values first', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 318, 92, 40, 1, ['*K\u1d40']).text(120, 346, '×', { size: 24 }).box(134, 288, 40, 100, 4, ['*V']).arrow(178, 338, 200, 338, 0)
  s.box(204, 294, 88, 88, 3, ['*S'], { hatch: true, size: 26 }).text(304, 330, 'one small memory,', { size: 20, anchor: 'start' }).text(304, 356, 'always the same size', { size: 20, anchor: 'start' })
  s.box(540, 288, 44, 100, 2, ['*Q']).arrow(536, 306, 300, 304, 2)
})

draw('a4_confused', 400, 'Two facts are written into one memory. Reading the first gives 13 and not 10, because the second key points partly in the same direction and adds 3.', (s) => {
  s.box(14, 30, 220, 60, 1, ['*fact A = 10']).box(14, 116, 220, 60, 4, ['*fact B = 5'])
  s.arrow(240, 62, 322, 92, 1).arrow(240, 146, 322, 118, 4)
  s.box(330, 58, 150, 94, 3, ['*one', '*memory'], { hatch: true })
  s.text(14, 222, 'ask for A:', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 240, 150, 62, 1, ['*10', '~what you want']).text(188, 278, '+', { size: 28, bold: true }).box(212, 240, 150, 62, 'bad', ['*3', '~a bit of B']).text(386, 278, '=', { size: 28, bold: true }).box(410, 240, 150, 62, 'bad', ['*13'], { size: 24, hatch: true })
  s.text(300, 346, 'The keys of A and B overlap by 0.6,', { size: 20.5 }).text(300, 374, 'so 0.6 × 5 = 3 leaks in.', { size: 20.5, bold: true })
})

draw('a4_delta', 380, 'The memory says x is 1 and the text now says x is 5. Adding gives 6. Correcting adds only the difference, 4, and gives 5.', (s) => {
  s.box(14, 20, 262, 56, 0, ['*the memory says x = 1']).box(324, 20, 262, 56, 2, ['*the text says x = 5'])
  s.line(300, 96, 300, 360, 0, { dash: true })
  s.text(145, 126, 'add', { size: 23, bold: true, c: 'bad' }).text(455, 126, 'correct', { size: 23, bold: true, c: 3 })
  s.box(40, 146, 210, 50, 0, ['write 5 on top']).arrow(145, 200, 145, 296, 0).box(75, 302, 140, 56, 'bad', ['*1 + 5 = 6'], { hatch: true })
  s.box(332, 146, 246, 50, 0, ['the gap is 5 − 1 = 4']).arrow(455, 200, 455, 222, 0).box(332, 226, 246, 48, 0, ['write only the gap']).arrow(455, 278, 455, 298, 0).box(385, 302, 140, 56, 3, ['*1 + 4 = 5'], { hatch: true })
})

draw('a4_gdn', 440, 'One step of Gated DeltaNet, with numbers. The memory holds 4 for a key. Forget half: 2. Look: the new value is 10, so the gap is 8. Correct half of the gap: 2 + 4 = 6. Read: 6.', (s) => {
  const row = (i, a, b, c, v) => { const y = 14 + i * 106; s.circle(30, y + 38, 40, 0, String(i + 1)).text(66, y + 32, a, { size: 22, bold: true, anchor: 'start', c }).text(66, y + 62, b, { size: 20, anchor: 'start', c: 'q' }).box(446, y + 8, 140, 62, c, [`*${v}`], { size: 23, hatch: i === 3 }); if (i < 3) s.arrow(516, y + 74, 516, y + 108, 0) }
  row(0, 'forget', 'keep half of everything', 4, '4 → 2')
  row(1, 'look', 'the new value is 10', 1, 'gap 8')
  row(2, 'correct', 'write half of the gap', 2, '2 + 4')
  row(3, 'read', 'ask with the query', 3, '6')
})

draw('a4_hybrid', 400, 'Qwen3-Next repeats a group of four layers twelve times: three layers with a fixed memory and one layer of normal attention. At 262,144 tokens the 36 memories take 36 MiB and the 12 attention layers take 6 GiB.', (s) => {
  s.text(14, 30, 'Qwen3-Next: this group, 12 times', { size: 22, bold: true, anchor: 'start' })
  for (let k = 0; k < 3; k++) s.box(14 + k * 118, 50, 106, 96, 3, ['*memory', '~fixed'], { size: 20 }).arrow(121 + k * 118, 98, 131 + k * 118, 98, 0)
  s.box(372, 50, 214, 96, 2, ['*normal attention', '~a list that grows'], { size: 20 })
  s.text(190, 182, 'the story so far', { size: 20, c: 3, bold: true }).text(479, 182, 'the exact detail', { size: 20, c: 2, bold: true })
  s.line(14, 206, 586, 206, 0, { dash: true })
  s.text(14, 240, 'after 262,144 tokens', { size: 21, bold: true, anchor: 'start' })
  s.box(14, 258, 6, 44, 3, [], { r: 3 }).text(38, 288, '36 memory layers: 36 MiB', { size: 20.5, anchor: 'start' })
  s.box(14, 324, 572, 52, 2, ['*12 attention layers: 6 GiB'], { hatch: true })
})

draw('a4_gate', 400, 'Attention gives a head two numbers, 4 and minus 2. The gates are 0.95 and 0.05. The first number passes almost whole and becomes 3.8. The second is almost silenced and becomes minus 0.1.', (s) => {
  s.text(14, 30, 'each number has its own gate', { size: 22, bold: true, anchor: 'start' })
  ;[['attention', 14], ['gate', 226], ['output', 438]].forEach(([t, x]) => s.text(x + 74, 74, t, { size: 20, c: 'q' }))
  ;[['4', '0.95', '3.8', 3], ['\u22122', '0.05', '\u22120.1', 0]].forEach(([a, g, z, c], k) => {
    const y = 90 + k * 92
    s.box(14, y, 148, 66, 1, [`*${a}`], { size: 24 }).text(194, y + 42, '\u00d7', { size: 26, bold: true }).box(226, y, 148, 66, 2, [`*${g}`], { size: 24 }).text(406, y + 42, '=', { size: 26, bold: true }).box(438, y, 148, 66, c, [`*${z}`], { size: 24, hatch: c === 3, dash: c !== 3 })
  })
  s.text(14, 306, 'gate near 1: the number passes', { size: 21, bold: true, anchor: 'start', c: 3 }).text(14, 340, 'gate near 0: almost silent', { size: 21, bold: true, anchor: 'start', c: 2 })
  s.text(14, 382, 'A head with nothing to say closes them all.', { size: 20.5, anchor: 'start' })
})

fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

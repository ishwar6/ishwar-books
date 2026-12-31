// The whiteboard sketches of DeepSeek Part 1 (every model, and what is open). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p1.mjs   (writes results/sketches_p1.json; build.sh runs it before the assembler)
// Eight sketches, eight kinds: a path, a timeline, a label taken apart, a grid, a before and after, a balance, a zoom-in, bars to scale.
// Page 1 has the map, the line, the grid and the license; page 2 the name and the zoom; page 3 the bars and the balance.
// Colours: blue = a model or a public thing, green = the answer, orange = the thing that changed, red = kept in-house.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a path: the five stops of the main idea, then the reference half
draw('d1_map', 520, 'The path of the page. One: the main line of models in seven steps. Two: every model has two sizes. Three: what open can mean. Four: the license change of January 2025. Five: what you can download, run and rebuild. Then the next two pages: every release in order, and the open code, the data and the API.', (s) => {
  const stops = [['The main line', 'seven steps, 2024 to 2026'], ['Two sizes for one model', 'stored, and used for a token'], ['What "open" can mean', 'weights, code, data'], ['The license change', 'January 2025'], ['Download, run, rebuild', 'what you can and cannot do']]
  stops.forEach(([title, sub], i) => {
    const y = 12 + i * 80
    s.circle(34, y + 30, 40, i === 4 ? 3 : 1, String(i + 1)).text(72, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(72, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(34, y + 54, 34, y + 86, 0)
  })
  s.line(10, 414, 590, 414, 0, { dash: true })
  s.text(10, 446, 'the next two pages', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 460, 284, 48, 1, ['*every release, in order']).box(306, 460, 284, 48, 1, ['*open code, data, the API'])
})

// 2. a timeline: seven steps on one line
draw('d1_line', 400, 'A line from 2024 to 2026 with seven dots. V2: experts. V3: 671B. R1: reasoning. V3.1: one switch. V3.2: sparse reading. V4: one million tokens. V4.1: two halves. V3 is the base of the three steps after it: R1, V3.1 and V3.2.', (s) => {
  s.text(300, 30, 'the main line', { size: 22, bold: true })
  const X = (i) => 46 + i * 84.5, Y = 196
  s.line(20, Y, 580, Y, 0, { thick: true })
  const steps = [['V2', 'experts'], ['V3', '671B'], ['R1', 'reasoning'], ['V3.1', 'one switch'], ['V3.2', 'sparse reading'], ['V4', '1M tokens'], ['V4.1', 'two halves']]
  steps.forEach(([name, tag], i) => {
    const up = i % 2 === 0, x = X(i), green = i >= 1 && i <= 4, c = green ? 3 : 1
    s.circle(x, Y, i === 1 ? 30 : 22, c)
    s.text(x, up ? Y - 30 : Y + 46, name, { size: 22, bold: true, c: green ? 3 : undefined })
    s.text(Math.min(Math.max(x, 70), 524), up ? Y - 60 : Y + 74, tag, { size: 19.5, c: 'q' })
  })
  s.text(300, 72, 'green: V3 and the three steps built on it', { size: 19.5, c: 3, bold: true })
  // the years
  ;[[0, 1, '2024'], [2, 4, '2025'], [5, 6, '2026']].forEach(([a, b, year]) => {
    s.line(X(a) - 26, 316, X(b) + 26, 316, 0).line(X(a) - 26, 316, X(a) - 26, 306, 0).line(X(b) + 26, 316, X(b) + 26, 306, 0)
    s.text((X(a) + X(b)) / 2, 346, year, { size: 21, bold: true })
  })
  s.text(300, 386, 'each step keeps the last one and changes one thing', { size: 19.5 })
})

// 3. a label taken apart: the four pieces of a model name
draw('d1_name', 372, 'The name DeepSeek-V4.1-Flash-1214 in four pieces. DeepSeek: the lab. V4.1: the generation. Flash: the small size. 1214: the date of the update, 14 December. A second example: R1-0528 is the R1 update of 28 May.', (s) => {
  s.text(300, 30, 'one name, four pieces', { size: 22, bold: true })
  const parts = [[10, 150, 'DeepSeek', 0, ['the lab']], [170, 106, 'V4.1', 1, ['the', 'generation']], [286, 118, 'Flash', 4, ['the size:', 'small']], [414, 176, '1214', 2, ['the date:', '14 December']]]
  parts.forEach(([x, w, t, c, note], k) => {
    s.box(x, 52, w, 56, c, [`*${t}`], { size: 23, hatch: k === 3 })
    if (k < 3) s.text(x + w + 5, 88, '-', { size: 24, bold: true })
    s.arrow(x + w / 2, 114, x + w / 2, 150, c)
    s.lines(x + w / 2, note.length === 1 ? 172 : 184, note, { size: 20 })
  })
  s.line(10, 236, 590, 236, 0, { dash: true })
  s.text(14, 272, 'the same pattern, shorter:', { size: 20, anchor: 'start', c: 'q' })
  s.box(14, 292, 96, 52, 1, ['*R1']).text(121, 326, '-', { size: 24, bold: true }).box(138, 292, 116, 52, 2, ['*0528'])
  s.arrow(260, 318, 296, 318, 0).text(306, 325, 'the R1 update of 28 May', { size: 20, anchor: 'start' })
})

// 4. a grid: three models against six things that can be open
draw('d1_grid', 470, 'A grid. Columns: V3 of December 2024, R1 of January 2025, V4.1 of 2026. Weights, code to run and paper: yes for all three. Code to train and training data: no for all three. License: the DeepSeek License for V3, MIT for R1 and V4.1.', (s) => {
  const cols = [['V3', '2024'], ['R1', '2025'], ['V4.1', '2026']], CX = (j) => 280 + j * 124
  cols.forEach(([a, b], j) => s.text(CX(j), 28, a, { size: 22, bold: true }).text(CX(j), 54, b, { size: 19.5, c: 'q' }))
  const rows = [['weights', 1], ['code to run', 1], ['paper', 1], ['code to train', 0], ['training data', 0]]
  rows.forEach(([name, yes], i) => {
    const y = 70 + i * 58
    s.line(10, y, 590, y, 0, { dash: true })
    s.text(14, y + 37, name, { size: 21, anchor: 'start', bold: true, c: yes ? undefined : 'bad' })
    for (let j = 0; j < 3; j++) yes ? s.tick(CX(j) - 2, y + 30, 12) : s.cross(CX(j), y + 30, 10)
  })
  const y = 70 + 5 * 58
  s.line(10, y, 590, y, 0, { thick: true })
  s.text(14, y + 46, 'license', { size: 21, anchor: 'start', bold: true })
  s.box(CX(0) - 56, y + 12, 112, 60, 2, ['*DeepSeek', '~with rules'], { size: 19.5 })
  s.box(CX(1) - 56, y + 12, 112, 60, 3, ['*MIT'], { hatch: true }).box(CX(2) - 56, y + 12, 112, 60, 3, ['*MIT'], { hatch: true })
})

// 5. before and after: the same three questions under the two licenses
draw('d1_license', 420, 'Before, the DeepSeek License of October 2023: you may sell a product, there is a list of forbidden uses, and a student model trained on the answers keeps that list. After, MIT from R1 in January 2025: you may sell a product, there is no list, and the R1 model card allows distillation.', (s) => {
  s.text(150, 30, 'before', { size: 22, bold: true, c: 2 }).text(450, 30, 'after', { size: 22, bold: true, c: 3 })
  s.text(150, 58, 'DeepSeek License', { size: 19.5, c: 'q' }).text(450, 58, 'MIT, from R1', { size: 19.5, c: 'q' })
  s.line(300, 14, 300, 404, 0, { dash: true })
  const rows = [['sell a product?', 'yes', 'yes', 1, 1], ['forbidden uses?', 'a list', 'no list', 2, 3], ['a student model?', 'keeps the list', 'free to train', 'bad', 3]]
  rows.forEach(([q, a, b, ca, cb], i) => {
    const y = 84 + i * 110
    s.text(150, y + 24, q, { size: 20 }).text(450, y + 24, q, { size: 20 })
    s.box(34, y + 36, 232, 52, ca, [`*${a}`]).box(334, y + 36, 232, 52, cb, [`*${b}`], { hatch: i === 2 })
    s.arrow(270, y + 62, 328, y + 62, 0)
  })
})

// 6. a balance: what is public against what stays in-house
draw('d1_balance', 430, 'A balance. On the public side: weights, code to run, papers, kernels and systems. On the side kept in-house: training data, code to train, the reinforcement learning code of R1. The result: open weights, not open source.', (s) => {
  s.text(150, 30, 'public', { size: 22, bold: true, c: 3 }).text(450, 30, 'kept in-house', { size: 22, bold: true, c: 'bad' })
  ;['weights', 'code to run', 'papers', 'kernels, systems'].forEach((t, k) => s.box(40, 46 + k * 50, 220, 42, 1, [t]))
  ;['training data', 'code to train', 'the RL code of R1'].forEach((t, k) => s.box(340, 96 + k * 50, 220, 42, 'bad', [t]))
  // the pans and the beam
  s.line(26, 252, 274, 252, 0, { thick: true }).line(326, 252, 574, 252, 0, { thick: true })
  s.line(150, 252, 150, 284, 0).line(450, 252, 450, 284, 0).line(150, 284, 450, 284, 0, { thick: true })
  s.shape([[300, 284], [270, 334], [330, 334]], 0)
  s.text(150, 322, 'use it, change it', { size: 20, c: 3, bold: true }).text(450, 322, 'make it again', { size: 20, c: 'bad', bold: true })
  s.box(110, 362, 380, 54, 3, ['*open weights, not open source'], { hatch: true })
})

// 7. a zoom-in: the whole cost of V3 and the one piece that the famous number covers
draw('d1_zoom', 400, 'On the left, the whole cost of building V3: the GPUs the lab owns, the trial runs, the salaries, the data work, and the final run. On the right, the final run enlarged: 2.788M GPU hours at 2 dollars each is 5.576M dollars. Only this piece is in the famous number.', (s) => {
  s.text(132, 30, 'the whole cost of V3', { size: 21, bold: true })
  s.box(10, 46, 244, 300, 0, [])
  ;['GPUs the lab owns', 'trial runs', 'salaries', 'data work'].forEach((t, k) => s.box(24, 60 + k * 54, 216, 44, 1, [t]))
  s.box(24, 282, 216, 50, 3, ['*the final run'], { hatch: true })
  s.line(240, 282, 330, 96, 3, { dash: true }).line(240, 332, 330, 296, 3, { dash: true })
  s.box(330, 96, 260, 200, 3, [])
  s.text(460, 134, 'the final run', { size: 21, bold: true, c: 3 })
  s.text(460, 176, '2.788M GPU hours', { size: 20 }).text(460, 206, 'x $2 an hour', { size: 20 })
  s.line(360, 222, 560, 222, 0)
  s.text(460, 262, '= $5.576M', { size: 24, bold: true })
  s.text(460, 56, 'the famous number', { size: 19.5, c: 'q' }).text(460, 80, 'covers only this:', { size: 19.5, c: 'q' })
  s.text(300, 384, 'the paper itself excludes trial runs', { size: 19.5 })
})

// 8. bars to scale: the tokens each main model was pre-trained on
draw('d1_bars', 400, 'Five bars to scale, the tokens each model was pre-trained on. DeepSeek LLM 67B: 2 trillion. V2: 8.1 trillion. V3: 14.8 trillion. V4: more than 32 trillion. V4.1-Flash: 45 trillion, text and images. The data itself was never released.', (s) => {
  s.text(14, 30, 'tokens of pre-training data', { size: 22, bold: true, anchor: 'start' })
  const K = 400 / 45
  ;[['LLM 67B', 2, '2T'], ['V2', 8.1, '8.1T'], ['V3', 14.8, '14.8T'], ['V4', 32, 'over 32T'], ['V4.1', 45, '45T']].forEach(([name, t, label], k) => {
    const y = 52 + k * 58, w = Math.round(t * K)
    s.text(100, y + 31, name, { size: 20, bold: true, anchor: 'end' })
    s.box(112, y + 6, w, 38, k === 4 ? 3 : 1, [], { r: 5, hatch: k === 4 })
    if (w > 200) s.text(112 + w - 12, y + 32, label, { size: 20, bold: true, anchor: 'end' })
    else s.text(112 + w + 10, y + 32, label, { size: 20, bold: true, anchor: 'start' })
  })
  s.text(300, 378, 'described in the papers, never released', { size: 20, c: 'bad', bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p1.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

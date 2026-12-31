// The whiteboard sketches of DeepSeek Part 8 (the specialised models). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p8.mjs   (writes results/sketches_p8.json; build.sh runs it before the assembler)
// Seven kinds: a fan-out tree, the path of the page, a grid with marked cells, a loop, a dial, a zoom-in, a number line.
// Colours: green = the answer or what is right, blue = a model, red = what fails, plain = the rest.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('d8_tree', 440, 'A fan-out. The side models each tested one idea. DeepSeekMath gave GRPO, which later trained R1 and V4. Coder-V2 was merged into V2.5. Math-V2 gave self-checking, used for V3.2-Speciale and V4. The idea of the vision line, image tokens, is in V4.1, which reads images with a new encoder.', (s) => {
  s.box(10, 170, 172, 96, 0, ['*side models', '~one idea each'])
  const leaves = [
    ['*DeepSeekMath: GRPO', '~later trained R1 and V4', 3, true],
    ['*Coder-V2: code skill', '~merged into V2.5', 1],
    ['*Math-V2: self-checking', '~for V3.2-Speciale and V4', 1],
    ['*Vision line: image tokens', '~V4.1 reads images, new encoder', 0],
  ]
  leaves.forEach(([a, b, c, hatch], i) => {
    const y = 12 + i * 106
    s.arrow(186, 200 + i * 12, 232, y + 44, c, { dash: i === 3 })
    s.box(238, y, 352, 88, c, [a, b], { hatch, dash: i === 3 })
  })
})

draw('d8_map', 520, 'The path of the page. One: why side models. Two: code. Three: maths data from the web. Four: GRPO. Five: Pass at K and Maj at K. The next two pages are about proofs and about vision.', (s) => {
  const rows = [
    ['Why side models', 'answers that a program can check'],
    ['Code', 'whole repositories, then fill the gap'],
    ['Maths data', 'a small classifier mines the web'],
    ['GRPO', 'a group of answers is its own baseline'],
    ['Pass@K and Maj@K', 'what the RL added, and what it did not'],
  ]
  rows.forEach(([a, b], i) => {
    const y = 10 + i * 70
    s.circle(30, y + 30, 38, 0, String(i + 1)).text(64, y + 25, a, { size: 22, bold: true, anchor: 'start' }).text(64, y + 51, b, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(30, y + 52, 30, y + 78, 0)
  })
  s.line(10, 368, 590, 368, 0, { dash: true })
  s.text(10, 402, 'the next two pages', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 418, 284, 84, 1, ['*proofs', '~a checker as the reward']).box(306, 418, 284, 84, 1, ['*vision and OCR', '~an image as tokens'])
})

draw('d8_dial', 330, 'A dial with three stops: 0 means wrong, 0.5 means the proof has gaps, 1 means complete. The expert gave 0.5 and the verifier gave 1. The distance is 0.5, so the score reward is 1 minus 0.5, which is 0.5.', (s) => {
  s.text(300, 28, 'the score of one proof', { size: 21, bold: true })
  s.line(80, 110, 520, 110, 0, { thick: true })
  ;[[80, '0', 'wrong'], [300, '0.5', 'has gaps'], [520, '1', 'complete']].forEach(([x, a, b]) => s.circle(x, 110, 22, 0).text(x, 150, a, { size: 22, bold: true }).text(x, 176, b, { size: 19.5, c: 'q' }))
  s.arrow(300, 62, 300, 94, 1, { thick: true }).text(300, 56, 'expert', { size: 20, bold: true, c: 1 })
  s.arrow(520, 62, 520, 94, 2, { thick: true }).text(520, 56, 'verifier', { size: 20, bold: true, c: 2 })
  s.arrow(312, 206, 508, 206, 'bad').arrow(508, 206, 312, 206, 'bad').text(410, 236, '0.5 apart', { size: 20, c: 'bad', bold: true })
  s.box(110, 258, 380, 56, 3, ['*score reward = 1 - 0.5 = 0.5'], { hatch: true })
})

draw('d8_zoom', 430, 'A zoom-in. A 1920 by 1080 screenshot is cut into a grid of 4 by 2 tiles. One tile is enlarged: it is 384 by 384 pixels with 27 by 27 patches. These are padded to 28 by 28 and squeezed 2 by 2 into 14 by 14, that is 196 tokens.', (s) => {
  s.text(150, 28, '1920 x 1080 screenshot', { size: 21, bold: true })
  for (let r = 0; r < 2; r++) for (let q = 0; q < 4; q++) s.box(14 + q * 68, 48 + r * 68, 62, 62, r === 0 && q === 3 ? 2 : 0, [], { r: 6 })
  s.text(150, 216, '4 x 2 tiles', { size: 21 }).text(150, 244, 'of 384 pixels', { size: 19.5, c: 'q' })
  s.line(280, 48, 356, 40, 2, { dash: true }).line(280, 110, 356, 236, 2, { dash: true })
  s.box(360, 40, 230, 196, 2, ['*one tile', '384 x 384 pixels', '~27 x 27 patches'])
  s.arrow(475, 242, 475, 316, 3, { thick: true }).text(376, 270, 'pad to 28 x 28,', { size: 19.5, c: 'q' }).text(376, 296, 'squeeze 2 x 2', { size: 19.5, c: 'q' })
  s.box(330, 322, 260, 86, 3, ['*14 x 14', '*= 196 tokens'], { hatch: true })
})

draw('d8_votes', 396, 'A grid for three samples, each right with chance 0.6. Three right: 0.216. Two right: 0.432. One right: 0.288. None right: 0.064. At least one is right in the first three rows, total 0.936. The vote is right only in the first two rows, total 0.648.', (s) => {
  s.text(14, 28, '3 samples, each right with chance 0.6', { size: 21, bold: true, anchor: 'start' })
  s.text(14, 68, 'right answers', { size: 20, anchor: 'start', c: 'q' }).text(290, 68, 'chance', { size: 20, c: 'q' }).text(408, 68, 'any right?', { size: 20, c: 'q' }).text(530, 68, 'vote right?', { size: 20, c: 'q' })
  ;[['3 of 3', '0.216', 1, 1], ['2 of 3', '0.432', 1, 1], ['1 of 3', '0.288', 1, 0], ['0 of 3', '0.064', 0, 0]].forEach(([a, p, any, vote], i) => {
    const y = 82 + i * 56
    s.box(14, y, 200, 46, vote ? 3 : 0, [a]).box(232, y, 116, 46, vote ? 3 : 0, [p])
    any ? s.tick(404, y + 22) : s.cross(408, y + 23)
    vote ? s.tick(526, y + 22) : s.cross(530, y + 23)
  })
  s.line(14, 314, 586, 314, 0, { dash: true })
  s.text(14, 356, 'total chance', { size: 21, bold: true, anchor: 'start' })
  s.box(350, 328, 116, 50, 1, ['*0.936']).box(472, 328, 116, 50, 3, ['*0.648'], { hatch: true })
})

draw('d8_loop', 420, 'A loop. The prover writes a group of proofs. Lean checks each proof. The reward is 1 for a complete proof, else 0. A GRPO update pushes the prover toward the complete proofs, and the loop starts again.', (s) => {
  s.box(190, 12, 220, 70, 1, ['*prover writes', 'a group of proofs'])
  s.box(384, 170, 206, 72, 3, ['*Lean checks', 'each proof'], { hatch: true })
  s.box(180, 332, 240, 70, 0, ['*reward', '1 if complete, else 0'])
  s.box(10, 170, 206, 72, 1, ['*GRPO update', '~toward complete'])
  s.arrow(414, 52, 490, 164, 0, { bend: -26, thick: true }).arrow(490, 248, 416, 362, 0, { bend: -26, thick: true })
  s.arrow(186, 362, 112, 248, 0, { bend: -26, thick: true }).arrow(112, 164, 186, 52, 0, { bend: -26, thick: true })
  s.lines(300, 206, ['no partial', 'credit'])
})

draw('d8_line', 320, 'A number line of how many times smaller the page gets, from 0 to 20 times. With 64 vision tokens, a page at 10.5 times comes back 96.5 percent right on average, and a page at 19.7 times comes back 59.1 percent right on average.', (s) => {
  const X = (v) => 40 + (v / 20) * 520
  s.text(300, 28, 'how many times smaller is the page?', { size: 21, bold: true })
  s.line(40, 170, 560, 170, 0).line(40, 170, X(10), 170, 3, { thick: true })
  ;[5, 10, 15, 20].forEach((v) => s.line(X(v), 162, X(v), 178, 0).text(X(v), 204, `${v}x`, { size: 20 }))
  s.box(96, 50, 204, 66, 3, ['*96.5% right', '~at 10.5x'], { hatch: true }).arrow(270, 120, X(10.5) - 3, 160, 3)
  s.box(386, 50, 204, 66, 'bad', ['*59.1% right', '~at 19.7x']).arrow(520, 120, X(19.7), 160, 'bad')
  s.circle(X(10.5), 170, 16, 3).circle(X(19.7), 170, 16, 'bad')
  s.text(170, 250, 'under about 10x: mostly right', { size: 20, bold: true, c: 3 }).text(450, 250, 'past 15x: fades fast', { size: 20, bold: true, c: 'bad' })
  s.text(300, 300, 'group averages, each page read from 64 vision tokens', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

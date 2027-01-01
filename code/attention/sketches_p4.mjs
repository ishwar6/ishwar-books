// The whiteboard sketches of source 4 (memories of fixed size), seven pages. Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p4.mjs   (writes results/sketches_p4.json; build.sh runs it before the assembler)
// Colours: orange = queries or the newest word, blue = keys, violet = values, green = the fixed memory or the gain, red = the cost or a mistake.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a4_map', 560, 'The seven pages of this section. One: linear attention, a memory that never grows. Two: the delta rule and forget gates. Three: Gated DeltaNet and KDA. Four: hybrid models. Five: state-space models. Six: three small models. Seven: what models use now.', (s) => {
  const stops = [['Linear attention', 'a memory that never grows', 3], ['The delta rule', 'write by correcting, forget on purpose', 3], ['Gated DeltaNet and KDA', 'both repairs in one layer', 3],
    ['Hybrid models', 'keep a few layers of normal attention', 2], ['State-space models', 'the other road to a fixed memory', 1], ['Three small models', 'a test on this Mac', 0], ['What models use now', 'the map for 2026', 4]]
  stops.forEach(([t, sub, c], i) => {
    const y = 14 + i * 78
    s.circle(30, y + 30, 40, c, String(i + 1)).text(70, y + 24, t, { size: 22, bold: true, anchor: 'start' }).text(70, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 6) s.arrow(30, y + 52, 30, y + 86, 0)
  })
  s.box(430, 20, 156, 60, 3, ['*you are here'], { size: 20, hatch: true }).arrow(426, 50, 300, 38, 3)
})

draw('a4_routes', 470, 'Three ways to avoid the grid of all pairs. Linformer shrinks the length: 512 keys become 128 mixtures. Performer replaces exp of q dot k by an average over m random directions. Linear attention uses a simple positive function, elu plus 1, and moves the brackets.', (s) => {
  const row = (i, name, what, c) => { const y = 14 + i * 150; s.text(14, y + 24, name, { size: 22, bold: true, anchor: 'start', c }).text(14, y + 52, what, { size: 19.5, c: 'q', anchor: 'start' }); return y }
  let y = row(0, 'Linformer: fewer keys', 'mix the 512 keys into 128', 1)
  for (let k = 0; k < 12; k++) s.box(14 + k * 18, y + 72, 12, 44, 1, [], { r: 3 })
  s.arrow(240, y + 94, 300, y + 94, 0)
  for (let k = 0; k < 3; k++) s.box(310 + k * 22, y + 72, 16, 44, 1, [], { r: 3, hatch: true })
  s.text(392, y + 100, 'n = 512 → k = 128', { size: 20, anchor: 'start' })
  y = row(1, 'Performer: random directions', 'exp(q·k) ≈ average over m directions ω', 4)
  ;[[-30, 1], [10, 0], [50, 1], [95, 0]].forEach(([a, c], k) => s.arrow(120, y + 120, 120 + 90 * Math.cos(a * Math.PI / 180), y + 120 - 50 * Math.sin(a * Math.PI / 180) - 10, c ? 4 : 0))
  s.text(300, y + 104, 'more directions,', { size: 20, anchor: 'start' }).text(300, y + 130, 'smaller error', { size: 20, anchor: 'start', bold: true })
  y = row(2, 'Linear attention: one simple φ', 'φ(x) = elu(x) + 1, then move the brackets', 3)
  s.box(14, y + 74, 120, 50, 0, ['*2 → 3']).box(150, y + 74, 160, 50, 0, ['*−2 → 0.14']).arrow(320, y + 99, 380, y + 99, 0).box(390, y + 66, 66, 66, 3, ['*S'], { hatch: true })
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
  s.text(190, 182, 'the story so far', { size: 20, c: 3, bold: true }).text(479, 182, 'every token kept', { size: 20, c: 2, bold: true })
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

draw('a4_forget', 380, 'A forget gate multiplies the whole memory at every token. With alpha 0.9, a fact keeps 0.9, then 0.81, and after 10 tokens 0.35 of its strength. After 50 tokens almost nothing is left.', (s) => {
  s.text(14, 30, 'every token: memory × α, here α = 0.9', { size: 22, bold: true, anchor: 'start' })
  const hs = [[0, 1], [1, 0.9], [2, 0.81], [10, 0.35], [50, 0.005]]
  hs.forEach(([t, v], k) => {
    const x = 30 + k * 114, h = 200 * v
    s.box(x, 290 - Math.max(h, 3), 70, Math.max(h, 3), k === 0 ? 4 : 3, [], { r: 4, hatch: k === 3 })
    s.text(x + 35, 284 - Math.max(h, 3), String(v), { size: 20, bold: true }).text(x + 35, 320, `${t} tokens`, { size: 19.5 })
  })
  s.line(14, 292, 586, 292, 0)
  s.text(300, 362, 'what is left after n tokens: α to the power n', { size: 20.5 })
})

draw('a4_parallel', 470, 'The delta rule for three tokens, all at once. Each corrected value u depends only on the ones before it. u1 is 10. u2 is 5 minus 0.6 times 10, which is minus 1. u3 is 7 minus 10 minus 0.6 times minus 1, which is minus 2.4. Together they make the memory (7, minus 0.8).', (s) => {
  s.text(14, 30, 'keys A = (1, 0), B = (0.6, 0.8), then A again', { size: 21, bold: true, anchor: 'start' })
  const rows = [['u₁ = 10', '= 10', 4], ['u₂ = 5 − 0.6 × u₁', '= −1', 4], ['u₃ = 7 − 1 × u₁ − 0.6 × u₂', '= −2.4', 4]]
  rows.forEach(([a, b, c], i) => { const y = 56 + i * 80; s.box(14, y, 400, 60, c, [`*${a}`], { size: 21 }).text(430, y + 38, b, { size: 23, bold: true, anchor: 'start' }) })
  s.arrow(120, 116, 120, 136, 0).arrow(220, 196, 220, 216, 0)
  s.text(14, 332, 'each row needs only the rows above it:', { size: 20.5, anchor: 'start' }).text(14, 360, 'one triangle, solved at once', { size: 20.5, bold: true, anchor: 'start', c: 3 })
  s.box(14, 384, 572, 66, 3, ['*S = 10·A − 1·B − 2.4·A = (7, −0.8)'], { size: 22, hatch: true })
})

draw('a4_kda', 430, 'Two columns of one head both hold 10. Gated DeltaNet has one gate for the head, 0.5, so both become 5. KDA has one gate per column, 0.9 and 0.1, so they become 9 and 1: one keeps a long-lived fact, the other is a scratch pad.', (s) => {
  s.text(150, 32, 'one gate per head', { size: 21, bold: true }).text(450, 32, 'one gate per channel', { size: 21, bold: true, c: 3 })
  s.line(300, 14, 300, 386, 0, { dash: true })
  const col = (x, v, g, c) => { s.box(x, 120, 60, 180, 0, [], { dash: true, r: 4 }).box(x, 300 - v * 18, 60, v * 18, c, [], { r: 4 }).text(x + 30, 292 - v * 18, String(v), { size: 21, bold: true }).text(x + 30, 330, `× ${g}`, { size: 20 }) }
  col(60, 5, 0.5, 4); col(180, 5, 0.5, 4); col(360, 9, 0.9, 3); col(480, 1, 0.1, 2)
  s.text(300, 414, 'dashed outline: the 10 before the gate', { size: 19.5, c: 'q' })
  s.text(150, 372, '10 and 10 → 5 and 5', { size: 20 }).text(450, 372, '10 and 10 → 9 and 1', { size: 20, bold: true })
})

draw('a4_breakeven', 380, 'One attention layer of Qwen3-Next adds 2,048 bytes for every token. One memory layer takes 1 MiB, whatever the length. At 512 tokens both are 1 MiB; after that the list is larger.', (s) => {
  s.line(60, 320, 580, 320, 0).line(60, 320, 60, 30, 0)
  s.text(500, 356, 'tokens read', { size: 20 }).text(20, 24, 'bytes', { size: 20, anchor: 'start' })
  s.line(60, 180, 580, 180, 3, { thick: true }).text(580, 168, 'memory layer: 1 MiB, fixed', { size: 20, anchor: 'end', c: 3, bold: true })
  s.line(60, 320, 480, 40, 2, { thick: true }).text(300, 90, 'attention layer:', { size: 20, anchor: 'end', c: 2, bold: true }).text(300, 116, '2,048 bytes per token', { size: 20, anchor: 'end', c: 2 })
  s.circle(270, 180, 20, 0, '').line(270, 190, 270, 320, 0, { dash: true }).text(270, 342, '512', { size: 21, bold: true })
})

draw('a4_minimax', 440, 'The path of MiniMax. MiniMax-01 and M1: seven lightning-attention layers, then one softmax layer. M2, October 2025: full attention in all 62 layers. M3, 2026: sparse attention.', (s) => {
  const step = (y, name, c, pat, note) => {
    s.text(14, y, name, { size: 22, bold: true, anchor: 'start' }).text(14, y + 28, note, { size: 19.5, c: 'q', anchor: 'start' })
    pat.forEach((k, i) => s.box(300 + i * 34, y - 24, 28, 50, k, [], { r: 4, hatch: k === 2 && c }))
  }
  step(40, 'MiniMax-01, M1', 1, [3, 3, 3, 3, 3, 3, 3, 2], '7 lightning : 1 softmax')
  s.arrow(120, 86, 120, 150, 0)
  step(180, 'MiniMax-M2', 0, [2, 2, 2, 2, 2, 2, 2, 2], 'back to full attention')
  s.arrow(120, 226, 120, 290, 0)
  step(320, 'MiniMax-M3', 0, [4, 4, 4, 4, 4, 4, 4, 4], 'sparse: 16 blocks of 128')
  s.text(14, 410, 'green: fixed memory, orange: full, violet: sparse', { size: 19.5, anchor: 'start' })
})

draw('a4_discrete', 420, 'The continuous rule x prime equals minus 0.5 x plus u becomes a step rule. With a step of 1, the old state is multiplied by e to the minus 0.5, which is 0.61, and the input by 0.79. An input of 4 gives the state 3.15; then it fades to 1.91 and 1.16.', (s) => {
  s.box(14, 20, 260, 64, 0, ['*x′ = −0.5 x + u', '~changes all the time'], { size: 21 }).arrow(280, 52, 322, 52, 0).box(326, 20, 260, 64, 3, ['*x = 0.61 x + 0.79 u', '~one step per token'], { size: 21 })
  s.line(40, 330, 580, 330, 0)
  const xs = [3.15, 1.91, 1.16, 2.28]
  xs.forEach((v, i) => { const x = 80 + i * 130, h = v * 60; s.box(x, 330 - h, 60, h, 3, [], { r: 4 }).text(x + 30, 322 - h, String(v), { size: 21, bold: true }).text(x + 30, 360, `u = ${[4, 0, 0, 2][i]}`, { size: 20 }) })
  s.text(300, 400, 'no input: the state fades by 0.61 each step', { size: 20.5 })
})

draw('a4_conv', 400, 'With a fixed step, the state rule can be unrolled. The output is the input now times CB, plus the input before times CAB, plus the one before that times CA squared B. These weights form one filter K that slides over the text, so training can use a convolution.', (s) => {
  s.text(14, 30, 'unroll the steps: one fixed filter', { size: 22, bold: true, anchor: 'start' })
  ;['u₁', 'u₂', 'u₃'].forEach((u, i) => s.box(40 + i * 180, 60, 130, 56, 1, [`*${u}`], { size: 22 }))
  ;['× CA²B', '× CAB', '× CB'].forEach((k, i) => { s.arrow(105 + i * 180, 120, 300, 228, 4).text(105 + i * 180, 152, k, { size: 20, bold: true }) })
  s.box(230, 232, 140, 56, 3, ['*y₃'], { size: 22, hatch: true })
  s.text(300, 330, 'K = (CB, CAB, CA²B, …)', { size: 21, bold: true }).text(300, 362, 'A and B: the rule after the step', { size: 20 })
})

draw('a4_select', 420, 'Mamba makes the step size depend on the token. A large step resets the state and takes in the new token. A small step keeps the state and ignores the token. In the example the state keeps 4 across three small steps and then jumps to 8.42 at the 9.', (s) => {
  s.text(150, 30, 'large step Δ', { size: 22, bold: true, c: 2 }).text(450, 30, 'small step Δ', { size: 22, bold: true, c: 3 })
  s.line(300, 14, 300, 300, 0, { dash: true })
  s.box(40, 60, 220, 56, 0, ['old state: forget it']).arrow(150, 120, 150, 150, 0).box(40, 154, 220, 56, 2, ['*take the new token'], { hatch: true })
  s.box(340, 60, 220, 56, 3, ['*old state: keep it'], { hatch: true }).arrow(450, 120, 450, 150, 0).box(340, 154, 220, 56, 0, ['new token: ignore it'])
  s.text(14, 260, 'tokens 4, 0, 0, 2, 9', { size: 20.5, bold: true, anchor: 'start' })
  ;[3.6, 3.42, 3.25, 3.19, 8.42].forEach((v, i) => { const x = 60 + i * 106, h = v * 11; s.box(x, 400 - h, 50, h, i === 4 || i === 0 ? 2 : 3, [], { r: 4 }).text(x + 25, 394 - h, String(v), { size: 19.5, bold: true }) })
})

draw('a4_recall', 360, 'The recall test. The model reads x = 5 and y = 7. Then it is asked for y and for x, and must answer 7 and 5.', (s) => {
  s.text(14, 30, 'first the facts, then the questions', { size: 22, bold: true, anchor: 'start' })
  ;[['x = 5', 1], ['y = 7', 1], ['y ?', 2], ['x ?', 2]].forEach(([t, c], i) => s.box(14 + i * 146, 60, 130, 64, c, [`*${t}`], { size: 23 }))
  s.arrow(379, 130, 379, 200, 3).arrow(525, 130, 525, 200, 3)
  s.box(314, 206, 130, 64, 3, ['*7'], { size: 24, hatch: true }).box(460, 206, 130, 64, 3, ['*5'], { size: 24, hatch: true })
  s.text(14, 322, 'up to 256 facts, 1,024 keys, 256 values', { size: 20.5, anchor: 'start' })
})

draw('a4_onediff', 380, 'Three small models that are the same in every part but one: the layer that mixes the tokens. Softmax attention with RoPE, the same with an output gate, or linear attention with elu plus 1.', (s) => {
  const col = (x, name, c) => {
    s.box(x, 20, 176, 56, 0, ['embedding']).box(x, 96, 176, 80, c, ['*' + name], { size: 20, hatch: true }).box(x, 196, 176, 56, 0, ['MLP']).text(x + 88, 282, '× 4 layers', { size: 20 })
    s.box(x, 300, 176, 56, 0, ['next byte'])
  }
  col(14, 'softmax', 2); col(212, 'softmax + gate', 4); col(410, 'linear, elu + 1', 3)
})

draw('a4_trend', 460, 'How the open models changed. In 2024 most kept every token in every layer, with fewer key and value heads. In 2025 windows, compressed notes and the first linear hybrids spread. In 2026 the largest open models mix linear layers with sparse or compressed attention, and the memory per token fell from hundreds of thousands of bytes to a few thousand.', (s) => {
  const yr = (y, year, text1, text2, c, w) => { s.text(14, y + 30, year, { size: 24, bold: true, anchor: 'start' }).box(110, y, w, 60, c, [], { r: 6, hatch: c === 3 }).text(110, y + 86, text1, { size: 20, anchor: 'start' }).text(110, y + 112, text2, { size: 19.5, anchor: 'start', c: 'q' }) }
  yr(20, '2024', 'every layer keeps every token', 'Llama 3.3 70B: 327,680 bytes per token', 2, 470)
  yr(170, '2025', 'windows, MLA, first linear hybrids', 'gpt-oss-120b: 36,864; Qwen3-Next: 24,576', 4, 200)
  yr(320, '2026', 'linear + sparse, compressed caches', 'Qwen4-35B-A3B: 20,480; V4.1-Flash: 890', 3, 60)
})

draw('a4_choose', 460, 'How to choose, in four questions. Short texts: plain grouped-query attention is fine. Long texts on one GPU: windows or compressed keys. Very long texts with many users: a linear hybrid or sparse attention. Exact lookups far back: keep some full layers.', (s) => {
  const q = [['short texts?', 'GQA or MLA', 2], ['long texts, little memory?', 'windows + global', 4], ['1M tokens, many users?', 'linear + sparse', 1], ['exact details far back?', 'keep full layers', 2]]
  q.forEach(([a, b, c], i) => { const y = 14 + i * 110; s.box(14, y, 290, 70, 0, [a], { size: 20 }).arrow(310, y + 35, 336, y + 35, 0).box(342, y, 244, 70, c, ['*' + b], { size: 20 }); if (i < 3) s.arrow(159, y + 74, 159, y + 106, 0, { dash: true }) })
})

draw('a4_attnres', 400, 'A normal residual adds the outputs of all earlier layers with weight 1. Attention Residuals let each layer choose: a softmax over the earlier outputs, scored by one learned query per layer. In the example the weights are 0.1, 0.2 and 0.7.', (s) => {
  s.text(150, 30, 'normal residual', { size: 22, bold: true }).text(450, 30, 'Attention Residuals', { size: 22, bold: true, c: 3 })
  s.line(300, 14, 300, 386, 0, { dash: true })
  for (let i = 0; i < 3; i++) { s.box(30, 60 + i * 70, 100, 50, 1, [`layer ${i + 1}`]).arrow(134, 85 + i * 70, 196, 300, 0).text(160, 72 + i * 70, '× 1', { size: 20, anchor: 'start' }) }
  s.box(180, 304, 100, 56, 0, ['*sum'], { size: 21 })
  ;[0.1, 0.2, 0.7].forEach((w, i) => { s.box(330, 60 + i * 70, 100, 50, 1, [`layer ${i + 1}`]).arrow(434, 85 + i * 70, 496, 300, 3, { thick: i === 2 }).text(460, 72 + i * 70, `× ${w}`, { size: 20, bold: i === 2, anchor: 'start' }) })
  s.box(480, 304, 100, 56, 3, ['*mix'], { size: 21, hatch: true })
})

fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

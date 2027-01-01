// The whiteboard sketches of source 3 (windows and sparse attention, six pages). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p3.mjs   (writes results/sketches_p3.json; build.sh runs it before the assembler)
// Colours: orange = the word that looks, blue = words it looks at, violet = the first words (sinks), green = the gain, red = the cost or a failure.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a3_map', 424, 'Four ways to look at fewer words. Everyone looks at everyone, and the cost grows with the square. Only the last words, a window. Keep the first words too. Mix short and long layers. Let the model choose.', (s) => {
  const row = (i, title, sub, on, c = 1) => {
    const y = 12 + i * 80
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(222, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(222, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 53, 28, y + 88, 0)
    for (let k = 0; k < 8; k++) s.box(62 + k * 18, y + 18, 14, 26, k === 7 ? 2 : on(k) ? c : 0, [], { r: 3, dash: !on(k) && k !== 7 })
  }
  row(0, 'Everyone looks at everyone', 'the cost grows with the square', () => true)
  row(1, 'Only the last words', 'a sliding window', (k) => k > 3)
  row(2, 'Keep the first words too', 'or a normal model breaks', (k) => k === 0 || k > 4)
  row(3, 'Mix short and long layers', 'many models of today do this', (k) => k > 4)
  row(4, 'Let the model choose', 'a small helper picks the words', (k) => [0, 2, 6].includes(k), 3)
})

draw('a3_window', 400, 'Two grids of 8 words. Full attention fills the whole triangle: 36 looks. A window of 3 fills a thin band: 21 looks.', (s) => {
  const grid = (x0, title, ok, c, sum) => {
    s.text(x0 + 124, 30, title, { size: 22, bold: true })
    for (let i = 0; i < 8; i++) for (let j = 0; j <= i; j++) s.box(x0 + j * 31, 48 + i * 31, 27, 27, ok(i, j) ? (i === j ? 2 : c) : 0, [], { r: 4, dash: !ok(i, j) })
    s.text(x0 + 124, 330, sum, { size: 21, bold: true, c })
  }
  grid(30, 'everyone', () => true, 'bad', '36 looks')
  grid(326, 'the last 3 words', (i, j) => i - j < 3, 3, '21 looks')
  s.text(300, 378, 'Text twice as long: 136 looks against 45.', { size: 20.5, bold: true })
})

draw('a3_reach', 400, 'With a window of 3, the last word of layer 3 reads 3 words of layer 2. Those read 5 words of layer 1, and those read 7 words of the text.', (s) => {
  const n = 9, x = (k) => 150 + k * 50, y = (l) => 300 - l * 84
  for (let l = 0; l < 4; l++) {
    const reach = l === 3 ? 1 : 1 + (3 - l) * 2
    s.text(14, y(l) + 27, l ? `layer ${l}` : 'the text', { size: 20, anchor: 'start', bold: true })
    for (let k = 0; k < n; k++) { const on = k >= n - reach; s.box(x(k), y(l), 38, 38, on ? (l === 3 ? 2 : 1) : 0, [], { r: 6, dash: !on }) }
    if (l) for (let k = n - reach; k < n; k++) for (let b = 0; b < 3; b++) s.line(x(k) + 19, y(l) + 40, x(k - b) + 19, y(l - 1) - 2, l === 3 ? 2 : 1)
  }
  s.text(300, 378, 'Three layers, a window of 3: it reaches 7 words.', { size: 21, bold: true })
})

draw('a3_sinks', 400, 'A normal model scores 17.4. With a window of the last 1,024 tokens it scores 509. With the first 4 tokens kept and the last 1,020 tokens it scores 17.8.', (s) => {
  const row = (y, title, parts, score, c) => {
    s.text(14, y, title, { size: 21, bold: true, anchor: 'start' })
    s.box(14, y + 16, 400, 40, 0, [], { r: 5, dash: true })
    parts.forEach(([x, w, k]) => s.box(14 + x, y + 16, w, 40, k, [], { r: 3 }))
    s.box(440, y + 8, 146, 54, c, [`*${score}`], { size: 24, hatch: c === 'bad' })
  }
  s.text(513, 26, 'perplexity', { size: 19.5, c: 'q' })
  row(34, 'look at everything', [[0, 400, 1]], '17.4', 0)
  row(136, 'only the last 1,024', [[200, 200, 1]], '509', 'bad')
  row(238, 'the first 4 and the last 1,020', [[0, 6, 4], [206, 194, 1]], '17.8', 3)
  s.arrow(17, 328, 17, 300, 4).text(32, 336, 'the first 4: only 0.4% of the window', { size: 20, anchor: 'start', c: 4 })
  s.text(300, 380, 'Lower is better. Four words make the difference.', { size: 20.5, bold: true })
})

draw('a3_mix', 400, 'Six layers of Gemma 3. Five are local: each word sees the last 1,024 tokens. One is global: each word sees everything. The pattern then repeats.', (s) => {
  for (let l = 0; l < 6; l++) {
    const y = 14 + (5 - l) * 48, global = l === 5
    s.box(14, y, 400, 36, 0, [], { r: 8 })
    global ? s.box(20, y + 5, 388, 26, 2, [], { r: 6, hatch: true }) : s.box(330, y + 5, 78, 26, 1, [], { r: 6 })
    s.text(432, y + 25, global ? 'global: all' : l === 2 ? 'local: 1,024' : '', { size: 20.5, bold: true, anchor: 'start', c: global ? 2 : 1 })
  }
  s.text(14, 336, 'Most layers read a little. One layer in six', { size: 20.5, anchor: 'start' }).text(14, 364, 'can still look up any old word.', { size: 20.5, anchor: 'start' }).text(14, 392, '128K tokens: 62 GiB becomes 10.4 GiB', { size: 20.5, bold: true, anchor: 'start', c: 3 })
})

draw('a3_scout', 420, 'A small scout scores three words: A gets 2, B gets 0.5 and C gets 4. Only the best two, A and C, are kept. The large attention reads those two and shares its attention 0.4 and 0.6.', (s) => {
  const X = [170, 310, 450], w = ['A', 'B', 'C'], v = [2, 0.5, 4], on = [true, false, true]
  w.forEach((t, k) => s.text(X[k] + 50, 28, `word ${t}`, { size: 21, bold: true, c: on[k] ? 3 : 'q' }))
  s.text(12, 92, '1  scout', { size: 21, bold: true, anchor: 'start' }).text(12, 118, 'quick score', { size: 19.5, anchor: 'start', c: 'q' })
  v.forEach((n, k) => s.box(X[k], 136 - n * 21, 100, n * 21, on[k] ? 3 : 0, [], { r: 4 }).text(X[k] + 50, 162, String(n), { size: 21, bold: true }))
  s.text(12, 214, '2  keep', { size: 21, bold: true, anchor: 'start' }).text(12, 240, 'the best 2', { size: 19.5, anchor: 'start', c: 'q' })
  w.forEach((t, k) => s.box(X[k], 190, 100, 56, on[k] ? 3 : 0, [on[k] ? '*' + t : 'left out'], { dash: !on[k], hatch: on[k] }))
  s.arrow(220, 252, 220, 290, 3, { thick: true }).arrow(500, 252, 500, 290, 3, { thick: true })
  s.text(12, 322, '3  read', { size: 21, bold: true, anchor: 'start' }).text(12, 348, 'large heads', { size: 19.5, anchor: 'start', c: 'q' })
  s.box(170, 296, 100, 62, 2, ['*0.4']).box(450, 296, 100, 62, 2, ['*0.6'])
  s.text(300, 402, 'The large attention never reads word B.', { size: 21, bold: true })
})

// ---- page 1: the first token ----
draw('a3_push', 372, 'A head with nothing to say. With the first word, it gives that word 90 percent and the other words share 10 percent. A window cuts the first word off, and the same other words must share 100 percent: each one gets ten times more.', (s) => {
  s.text(14, 30, 'a head with nothing to say', { size: 21, bold: true, anchor: 'start' })
  s.box(14, 50, 400, 54, 4, ['*first word: 90%'], { hatch: true }).box(420, 50, 166, 54, 1, ['*others: 10%'])
  s.arrow(300, 114, 300, 158, 'bad', { thick: true }).text(318, 144, 'the window cuts it off', { size: 20, anchor: 'start', c: 'bad' })
  s.box(14, 172, 572, 54, 1, ['*the same others: 100%'])
  s.text(300, 268, 'Each of them is now ten times larger.', { size: 21, bold: true, c: 'bad' })
  s.text(300, 314, 'The head wanted to say nothing.', { size: 20.5 }).text(300, 344, 'Now it shouts.', { size: 20.5 })
})

draw('a3_empty', 372, 'What the first token gets and what it gives, as a mean over all heads of Qwen2.5-0.5B. It gets 44 percent of the attention. It gives 20 percent of the summed length of what is handed over.', (s) => {
  const bar = (y, title, v, c) => { s.text(14, y, title, { size: 21, bold: true, anchor: 'start' }); s.box(14, y + 14, 572, 46, 0, [], { r: 6, dash: true }); s.box(14, y + 14, 5.72 * v, 46, c, [`*${v}%`], { r: 6, hatch: c === 4 }) }
  bar(34, 'attention that the first token gets', 44, 4)
  bar(146, 'how much it hands over', 20, 1)
  s.text(14, 268, 'If all words got equal shares: 6%', { size: 20, c: 'q', anchor: 'start' })
  s.text(300, 320, 'It is a place to put attention,', { size: 21, bold: true }).text(300, 350, 'more than a word to read.', { size: 21, bold: true })
})

// ---- page 2: reach and ring ----
draw('a3_dilated', 424, 'The reach of three layers with three looks each. With a normal window they reach 7 words. With steps of 1, 2 and 4 they reach 15 words.', (s) => {
  const tower = (y0, title, steps, n, c) => {
    s.text(14, y0, title, { size: 21, bold: true, anchor: 'start', c })
    const w = 34, x = (k) => 590 - (k + 1) * w, y = (l) => y0 + 132 - l * 40
    let on = new Set([0])
    for (let l = 3; l >= 0; l--) {
      for (let k = 0; k < 15; k++) s.box(x(k) + 4, y(l), 24, 20, on.has(k) ? (l === 3 ? 2 : c) : 0, [], { r: 4, dash: !on.has(k) })
      if (!l) break
      const next = new Set()
      for (const k of on) for (let b = 0; b < 3; b++) { next.add(k + b * steps[l - 1]); s.line(x(k) + 16, y(l) + 21, x(k + b * steps[l - 1]) + 16, y(l - 1) - 1, l === 3 ? 2 : c) }
      on = next
    }
  }
  tower(28, 'steps 1, 1, 1: reaches 7 words', [1, 1, 1], 7, 1)
  tower(214, 'steps 1, 2, 4: reaches 15 words', [1, 2, 4], 15, 3)
  s.text(300, 408, 'The same nine looks, but twice as far.', { size: 20.5, bold: true })
})

draw('a3_ring', 330, 'A ring with four places. Word 9 goes to place 1, because 9 divided by 4 leaves a remainder of 1. It replaces word 5, which is four steps old.', (s) => {
  const X = (k) => 22 + k * 142
  const cells = [['word 8', 1], ['word 5', 0], ['word 6', 1], ['word 7', 1]]
  s.text(14, 30, 'four places, and word 9 arrives', { size: 21, bold: true, anchor: 'start' })
  cells.forEach(([t, c], k) => { s.box(X(k), 56, 128, 54, c, [k === 1 ? t : '*' + t], { dash: k === 1 }).text(X(k) + 64, 136, `place ${k}`, { size: 19.5, c: 'q' }) })
  s.line(X(1) + 20, 96, X(1) + 108, 70, 'bad', { thick: true })
  s.box(X(1), 190, 128, 54, 2, ['*word 9']).arrow(X(1) + 64, 186, X(1) + 64, 148, 2, { thick: true })
  s.text(X(2) - 4, 212, '9 = 2 × 4 + 1', { size: 21, bold: true, anchor: 'start' }).text(X(2) - 4, 240, 'remainder 1: place 1', { size: 20, anchor: 'start' })
  s.text(300, 304, 'Word 5 is four steps old. Nobody needs it now.', { size: 20.5, bold: true })
})

// ---- page 3: local and global ----
draw('a3_clock', 380, 'Two clocks, one for each base. With base 10,000 the slowest hand makes a full turn in 54,000 tokens, so a text of 128K tokens goes round more than twice. With base 1,000,000 a full turn takes 5 million tokens, and the same text moves the hand only a little.', (s) => {
  const clock = (cx, title, full, c, turns) => {
    s.text(cx, 30, title, { size: 21, bold: true })
    s.circle(cx, 142, 170, 0)
    const a = -Math.PI / 2, e = a + turns * 2 * Math.PI, pts = []
    for (let t = 0; t <= 1.0001; t += 0.02) { const r = turns > 1 ? 30 + t * 40 : 62, g = a + t * turns * 2 * Math.PI; pts.push([cx + r * Math.cos(g), 142 + r * Math.sin(g)]) }
    s.curve(pts, c, { thick: true }).line(cx, 142, cx + 74 * Math.cos(e), 142 + 74 * Math.sin(e), c, { thick: true })
    s.text(cx, 262, full, { size: 20.5, bold: true, c })
  }
  clock(150, 'base 10,000', '54,000 tokens a turn', 'bad', 2.41)
  clock(450, 'base 1,000,000', '5 million a turn', 3, 0.026)
  s.text(150, 292, '128K: round twice', { size: 20 }).text(450, 292, '128K: a small step', { size: 20 })
  s.text(300, 350, 'The hand is the slowest pair of numbers in a key.', { size: 20.5, bold: true })
})

draw('a3_forced', 400, 'A 9B model trained with full attention, tested on finding things in 128K tokens. Full attention scores 75. A window in chosen layers scores 54. A window in every second layer scores 6.5.', (s) => {
  const row = (y, title, sub, v, c) => {
    s.text(14, y, title, { size: 21, bold: true, anchor: 'start' }).text(586, y, sub, { size: 19.5, c: 'q', anchor: 'end' })
    s.box(14, y + 14, 480, 44, 0, [], { r: 6, dash: true }).box(14, y + 14, 4.8 * v, 44, c, [], { r: 6, hatch: c === 'bad' })
    s.text(542, y + 44, String(v), { size: 23, bold: true, c })
  }
  row(32, 'full attention', 'as trained', 75.3, 1)
  row(134, 'window in chosen layers', 'nothing trained again', 54, 2)
  row(236, 'window in every second layer', 'nothing trained again', 6.5, 'bad')
  s.text(300, 340, 'Mixing works when the model is trained with it.', { size: 20.5, bold: true }).text(300, 372, 'GLM-9B, score on RULER at 128K tokens', { size: 19.5, c: 'q' })
})

draw('a3_onevec', 400, 'What one token costs in one layer of Gemma 4 31B. A local layer keeps 16,384 bytes, but only for 1,024 tokens. A global layer uses one shared vector as key and value, and keeps 5,120 bytes for every token.', (s) => {
  s.text(150, 30, 'local layer', { size: 22, bold: true, c: 1 }).text(450, 30, 'global layer', { size: 22, bold: true, c: 2 })
  s.box(30, 50, 240, 56, 1, ['*keys: 16 × 256']).box(30, 114, 240, 56, 1, ['*values: the same'])
  s.box(330, 50, 240, 56, 2, ['*one list: 4 × 512'], { hatch: true }).box(330, 114, 72, 56, 2, ['+ 1/4']).text(414, 149, 'the turned part', { size: 19.5, anchor: 'start', c: 'q' })
  s.text(150, 206, '16,384 bytes', { size: 22, bold: true }).text(450, 206, '5,120 bytes', { size: 22, bold: true })
  s.text(150, 236, 'for each token', { size: 20 }).text(450, 236, 'for each token', { size: 20 })
  s.line(300, 20, 300, 250, 0, { dash: true })
  s.box(30, 262, 240, 62, 1, ['the last 1,024 only']).box(330, 262, 240, 62, 2, ['all 262,144'])
  s.text(300, 368, 'The layers that grow are made small.', { size: 21, bold: true })
})

// ---- page 4: DSA ----
draw('a3_touch', 372, 'What one pair of words costs. The large attention needs 73,728 multiplications for a pair. The scout needs 8,192, which is nine times less.', (s) => {
  s.text(14, 32, 'one pair of words, multiplications', { size: 21, bold: true, anchor: 'start' })
  s.box(14, 52, 572, 60, 2, ['*large attention: 73,728'], { hatch: true })
  s.box(14, 130, 64, 60, 3).text(94, 167, 'the scout: 8,192', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.text(14, 240, 'The scout touches every pair.', { size: 20.5, anchor: 'start' })
  s.text(14, 272, 'The large attention touches 2,048 for each word.', { size: 20.5, anchor: 'start' })
  s.text(300, 334, '128K tokens: about 7 times less in total', { size: 21, bold: true, c: 3 })
})

draw('a3_stages', 400, 'Two stages. In stage one the model is frozen and reads everything, and the scout copies where it looks. In stage two the scout picks the words, and the whole model learns to work with them.', (s) => {
  const col = (x, n, title, model, mc, scout) => {
    s.circle(x + 20, 30, 38, 0, n).text(x + 48, 37, title, { size: 22, bold: true, anchor: 'start' })
    s.box(x, 66, 268, 70, mc, ['*the model', model]).box(x, 196, 268, 70, 3, ['*the scout', scout])
  }
  col(14, '1', 'warm-up', 'frozen, reads all', 0, 'learns')
  col(318, '2', 'sparse training', 'learns', 2, 'picks, and learns')
  function put(x1, y1, x2, y2, t, c) { s.arrow(x1, y1, x2, y2, c, { thick: true }).text(x1 + 14, (y1 + y2) / 2 + 7, t, { size: 19.5, anchor: 'start', c }) }
  put(110, 140, 110, 192, 'where it looks', 0)
  put(414, 192, 414, 140, '2,048 words', 3)
  s.text(148, 304, '1,000 steps', { size: 20.5, bold: true }).text(452, 304, '15,000 steps', { size: 20.5, bold: true })
  s.text(300, 364, 'First copy the model. Then change it.', { size: 21, bold: true })
})

draw('a3_lend', 372, 'Four layers in a row. The first one runs the scout and makes a list of words. The next three use the same list and run no scout.', (s) => {
  s.box(14, 24, 130, 92, 3, ['*layer 1', 'scout'], { hatch: true })
  for (let k = 1; k < 4; k++) s.box(14 + k * 148, 24, 130, 92, 0, [`*layer ${k + 1}`, 'no scout'])
  s.box(14, 190, 574, 56, 3, ['*one list of 2,048 words'])
  s.arrow(79, 120, 79, 186, 3, { thick: true })
  for (let k = 1; k < 4; k++) s.arrow(79 + k * 148, 186, 79 + k * 148, 122, 1, { thick: true })
  s.text(300, 296, 'Neighbour layers choose nearly the same words.', { size: 20.5, bold: true })
  s.text(300, 332, 'GLM-5.2: 21 of its 78 layers run a scout', { size: 20, c: 'q' })
})

// ---- page 5: the trained indexer ----
draw('a3_setup', 384, 'The setup. Qwen is frozen and shows where it looks. Each of its 24 layers gets a small indexer with 8 percent of the weights of the attention layer. It trains on Sherlock Holmes and is tested on Pride and Prejudice.', (s) => {
  s.box(14, 20, 250, 110, 0, ['*Qwen2.5-0.5B', '24 layers, frozen'])
  s.arrow(270, 75, 340, 75, 0, { thick: true }).text(305, 58, 'copy', { size: 20 })
  s.box(346, 20, 240, 110, 3, ['*24 indexers', '8% of the size'], { hatch: true })
  s.box(14, 176, 250, 84, 1, ['*train on', 'Sherlock Holmes']).box(346, 176, 240, 84, 2, ['*test on', 'Pride and Prejudice'])
  s.arrow(270, 218, 340, 218, 0)
  s.text(300, 312, 'Does a scout that read one book', { size: 20.5, bold: true }).text(300, 342, 'find the right words in another?', { size: 20.5, bold: true })
})

draw('a3_caught', 356, 'Three words get the shares 0.5, 0.3 and 0.2 of the real attention. The scout picks the first and the third. It caught 0.7.', (s) => {
  const w = [['A', 0.5, 1], ['B', 0.3, 0], ['C', 0.2, 1]]
  let x = 14
  s.text(14, 30, 'where the model really looks', { size: 21, bold: true, anchor: 'start' })
  for (const [n, v, on] of w) { s.box(x, 48, 572 * v - 6, 62, on ? 3 : 0, [`*${n}: ${v}`], { dash: !on, hatch: !!on }); on ? s.tick(x + 572 * v / 2, 140) : s.cross(x + 572 * v / 2, 140); x += 572 * v }
  s.text(14, 200, 'The scout picks A and C:', { size: 20.5, anchor: 'start' })
  s.text(300, 250, '0.5 + 0.2 = 0.7', { size: 25, bold: true, c: 3 })
  s.text(300, 304, 'It caught 70% of the attention.', { size: 21, bold: true }).text(300, 334, 'B was missed.', { size: 20, c: 'q' })
})

draw('a3_dead', 372, 'A dead indexer. When every match is negative, ReLU turns all of them into zero. All words get the same score, and no signal comes back to change it.', (s) => {
  const v = [-3, -1, -6, -2]
  s.text(14, 62, 'match', { size: 20.5, bold: true, anchor: 'start' }).text(14, 172, 'score', { size: 20.5, bold: true, anchor: 'start' })
  v.forEach((n, k) => { const x = 116 + k * 120; s.box(x, 28, 100, 54, 0, ['*' + String(n).replace('-', '−')]).arrow(x + 50, 88, x + 50, 132, 'bad').box(x, 138, 100, 54, 'bad', ['*0']) })
  s.text(14, 118, 'ReLU', { size: 20, c: 'q', anchor: 'start' })
  s.text(300, 240, 'All words look the same to this scout.', { size: 21, bold: true })
  s.text(300, 282, 'The slope of ReLU is zero here,', { size: 20 }).text(300, 310, 'so training cannot wake it up.', { size: 20 })
})

// ---- page 6: the family ----
draw('a3_child', 400, 'Word 14 reads its last 4 words, and every fourth word before it: 14, 10, 6 and 2. Word 3 is not among them. But word 11 is, and word 11 reads word 3.', (s) => {
  const x = (k) => 10 + k * 36.5
  const row = (y, at, on) => { for (let k = 0; k < 16; k++) s.box(x(k), y, 32, 34, k === at ? 2 : on(k) ? 1 : 0, [], { r: 5, dash: !(on(k) || k === at) }) }
  s.text(14, 28, 'step 1: word 14 reads the last 4', { size: 20.5, bold: true, anchor: 'start' })
  row(44, 14, (k) => k > 10 && k < 14)
  s.text(14, 146, 'step 2: word 11 reads every 4th', { size: 20.5, bold: true, anchor: 'start' })
  row(162, 11, (k) => k < 11 && (11 - k) % 4 === 0)
  s.arrow(x(11) + 16, 82, x(11) + 16, 158, 3, { thick: true })
  s.arrow(x(3) + 16, 240, x(3) + 16, 202, 3, { thick: true }).text(x(3) + 16, 266, 'word 3', { size: 20.5, bold: true, c: 3 }).text(x(11) + 16, 226, 'word 11', { size: 20, c: 2 }).text(x(14) + 10, 104, 'word 14', { size: 20, c: 2 })
  s.text(300, 322, '14 − 3 = 11 = 3 + 2 × 4', { size: 22, bold: true })
  s.text(300, 364, 'A short step, then a long step: it reaches any word.', { size: 20.5, bold: true })
})

draw('a3_shortcut', 424, 'Two rings of words. In the first one every word is linked only to its neighbours, and it takes 86 steps on average. In the second one a few random links cross the ring, and it takes 4.', (s) => {
  const ring = (cx, links, c) => {
    const at = (k) => [cx + 100 * Math.cos(k / 16 * 2 * Math.PI - Math.PI / 2), 146 + 100 * Math.sin(k / 16 * 2 * Math.PI - Math.PI / 2)]
    for (let k = 0; k < 16; k++) s.line(...at(k), ...at(k + 1), 0)
    links.forEach(([a, b]) => s.line(...at(a), ...at(b), c, { thick: true }))
    for (let k = 0; k < 16; k++) s.circle(...at(k), 20, k === 0 || k === 8 ? 2 : 1)
  }
  s.text(150, 24, 'only neighbours', { size: 21, bold: true }).text(450, 24, 'and random links', { size: 21, bold: true })
  ring(150, [], 0)
  ring(450, [[0, 6], [2, 11], [4, 13], [7, 15], [1, 9], [5, 10], [3, 12]], 3)
  s.text(150, 292, '86 steps', { size: 25, bold: true, c: 'bad' }).text(450, 292, '4 steps', { size: 25, bold: true, c: 3 })
  s.text(300, 340, 'mean way between two of 1,024 words', { size: 20, c: 'q' })
  s.text(300, 390, 'Two random links for each word are enough.', { size: 20.5, bold: true })
})

draw('a3_hash', 400, 'The hash in a plane with four buckets. The vectors x and y point almost the same way and fall into bucket 1. The vector z points elsewhere and falls into bucket 2.', (s) => {
  const O = [230, 210], u = 42, P = (a, b) => [O[0] + a * u, O[1] - b * u]
  // the borders of the four buckets for the matrix on the page: a + 2b = b - a, and a + 2b = a - b
  const L = (a, b) => { const n = Math.hypot(a, b); s.line(...P(-4.3 * a / n, -4.3 * b / n), ...P(4.3 * a / n, 4.3 * b / n), 0, { dash: true }) }
  L(1, -2); L(1, 0)
  s.arrow(...O, ...P(3, 1), 1, { thick: true }).arrow(...O, ...P(2, 1), 1, { thick: true }).arrow(...O, ...P(-2, 1), 2, { thick: true })
  s.text(...[P(3, 1)[0] + 16, P(3, 1)[1] + 2], 'x', { size: 23, bold: true, c: 1 }).text(P(2, 1)[0] + 2, P(2, 1)[1] - 12, 'y', { size: 23, bold: true, c: 1 }).text(P(-2, 1)[0] - 12, P(-2, 1)[1] - 4, 'z', { size: 23, bold: true, c: 2 })
  s.text(442, 130, 'bucket 1', { size: 21, bold: true, anchor: 'start', c: 1 }).text(442, 158, 'x and y meet', { size: 20, anchor: 'start' })
  s.text(442, 226, 'bucket 2', { size: 21, bold: true, anchor: 'start', c: 2 }).text(442, 254, 'z is elsewhere', { size: 20, anchor: 'start' })
  s.text(300, 386, 'Nobody compared x with z.', { size: 20.5, bold: true })
})

draw('a3_moba', 424, 'Choosing a block by its mean key. Block 1 scores 3, block 2 scores 1 and block 3 scores 0. But in block 3 one key would score 6, and its opposite minus 6, and the mean hides both.', (s) => {
  const B = [['block 1', '1 and 5', 3, '5'], ['block 2', '2 and 0', 1, '2'], ['block 3', '6 and −6', 0, '6']]
  s.text(14, 92, 'its two', { size: 19.5, anchor: 'start' }).text(14, 116, 'words', { size: 19.5, anchor: 'start' }).text(14, 186, 'by mean', { size: 20.5, bold: true, anchor: 'start' }).text(14, 272, 'by the best', { size: 20.5, bold: true, anchor: 'start' })
  B.forEach(([n, keys, mean, max], k) => {
    const x = 142 + k * 152
    s.text(x + 68, 32, n, { size: 21, bold: true }).box(x, 72, 138, 56, 0, [keys])
    s.box(x, 152, 138, 56, k === 0 ? 3 : 0, [`*${mean}`], { size: 23, hatch: k === 0, dash: k !== 0 }).box(x, 238, 138, 56, k === 2 ? 3 : 0, [`*${max}`], { size: 23, hatch: k === 2, dash: k !== 2 })
  })
  s.text(300, 346, 'The mean picks block 1. The best word is in block 3.', { size: 20.5, bold: true })
  s.text(300, 384, 'One number for a block is cheap, and it can hide a word.', { size: 20 })
})

draw('a3_back', 424, 'Seven years in one line. 2019 to 2021: fixed patterns and hashing. 2022: FlashAttention makes exact attention fast. 2023 and 2024: windows with a few global layers. 2025 and 2026: the model chooses, in blocks or with a scout.', (s) => {
  s.line(30, 20, 30, 380, 0, { thick: true })
  const row = (y, year, title, sub, c) => s.circle(30, y, 22, c).text(60, y + 7, year, { size: 21, bold: true, anchor: 'start' }).text(190, y + 3, title, { size: 21, bold: true, anchor: 'start', c }).text(190, y + 30, sub, { size: 19.5, c: 'q', anchor: 'start' })
  row(40, '2019–21', 'fixed patterns, hashing', 'fewer looks, often no real speed', 1)
  row(132, '2022', 'exact attention gets fast', 'FlashAttention', 2)
  row(224, '2023–24', 'windows and global layers', 'simple, and it saves memory', 4)
  row(316, '2025–26', 'the model chooses', 'blocks, notes, a scout', 3)
  s.text(300, 404, 'The idea came back when texts became long.', { size: 20.5, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p3.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

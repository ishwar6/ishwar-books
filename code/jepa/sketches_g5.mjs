// Whiteboard sketches of group 5 (V-JEPA, V-JEPA 2, V-JEPA 2.1, physics). Usage: node code/jepa/sketches_g5.mjs   (writes results/sketches_g5.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const masks = JSON.parse(fs.readFileSync(new URL('./results/g5_masks.json', import.meta.url)))
/** small squares without the wobble, so many of them stay light */
const cells = (s, x0, y0, d, rows, cols, kind) => { for (let i = 0; i < rows * cols; i++) { const c = kind(Math.floor(i / cols), i % cols); if (c !== null) s.out.push(`<rect class="sk-f${c}" x="${x0 + (i % cols) * d}" y="${y0 + Math.floor(i / cols) * d}" width="${d - 2}" height="${d - 2}" style="fill-opacity:${c ? 0.62 : 0.16}"/>`) } }

// ---- jepa-v-jepa
draw('g5_leak', 372, 'Three frames of a clip with a cup on a table. Top row: each frame has its own holes. The cup is hidden in frame 2 but visible in frame 1, so the place is given away. Bottom row: the hole is at the same place in all frames, a tube, and no frame shows the cup.', (s) => {
  const X = [150, 300, 450], W = 128, H = 104
  const cup = (x, y) => s.box(x + 46, y + 40, 36, 40, 0, ['cup'], { size: 20, r: 6 })
  const row = (y, holes, name, c) => {
    s.lines(66, y + H / 2, name, { c })
    X.forEach((x, i) => { s.box(x, y, W, H, 0, []); cup(x, y); holes[i].forEach(([a, b, w, h]) => s.box(x + a, y + b, w, h, 1, [], { hatch: true })) })
  }
  row(44, [[[8, 8, 32, 30], [90, 66, 30, 30]], [[40, 34, 48, 52]], [[8, 62, 34, 34], [88, 10, 32, 30]]], ['*own holes', '*per frame'], 'bad')
  row(220, [[[40, 34, 48, 52]], [[40, 34, 48, 52]], [[40, 34, 48, 52]]], ['*one tube', '*for all'], 3)
  X.forEach((x, i) => s.text(x + W / 2, 30, `frame ${i + 1}`))
  s.arrow(238, 118, 336, 110, 'bad', { thick: true, bend: -26 }).text(364, 180, `shown by another frame: ${Math.round(100 * masks.seen_90.independent)}% of the holes`, { c: 'bad' })
  s.text(364, 356, 'no frame shows it: 0%', { c: 3, bold: true })
})

draw('g5_median', 330, 'A line from 0 to 10. The hidden value is 0 in two cases and 10 in one. The best guess for the absolute error is 0, which is the median. The best guess for the squared error is 3.33, the mean, a value that never occurs.', (s) => {
  const X = (v) => 60 + v * 48, y = 190
  s.line(X(0) - 20, y, X(10) + 24, y, 0, { thick: true })
  for (const v of [0, 5, 10]) s.line(X(v), y - 6, X(v), y + 6, 0).text(X(v), y + 32, String(v))
  s.circle(X(0), y - 24, 30, 3).circle(X(0), y - 58, 30, 3).circle(X(10), y - 24, 30, 3)
  s.text(X(0) + 26, y - 74, 'two times 0', { anchor: 'start', c: 3 }).text(X(10), y - 52, 'once 10', { c: 3 })
  s.arrow(X(0), 268, X(0), y + 42, 2, { thick: true }).text(X(0) - 30, 294, 'median 0', { c: 2, bold: true, anchor: 'start' }).text(X(0) - 30, 320, 'best for L1', { c: 2, anchor: 'start' })
  s.arrow(X(3.33), 268, X(3.33), y + 8, 'bad', { thick: true }).text(X(3.33) + 4, 294, 'mean 3.33', { c: 'bad', bold: true }).text(X(3.33) + 4, 320, 'best for L2', { c: 'bad' })
  s.text(290, 294, '← a value that', { c: 'bad', anchor: 'start' }).text(322, 320, 'never happens', { c: 'bad', anchor: 'start' }).text(300, 36, 'What do you guess for a hidden value?', { bold: true, size: 22 })
})

draw('g5_probe', 346, 'The attentive probe. A frozen encoder gives 1,568 embeddings for a clip. One learned question looks at all of them and gives each a weight. The weighted sum goes into a small classifier. Everything after the encoder is trained with labels.', (s) => {
  s.box(10, 104, 88, 84, 0, ['*clip']).arrow(102, 146, 126, 146, 0, { thick: true }).box(130, 104, 112, 84, 1, ['*encoder', 'frozen'])
  const w = [0.08, 0.5, 0.1, 0.28, 0.04]
  w.forEach((v, i) => { s.box(276, 40 + i * 46, 62, 34, 1, [], {}); s.arrow(342, 57 + i * 46, 400, 146, 2, { thick: v > 0.2 }); s.text(307, 64 + i * 46, v.toFixed(2)) })
  s.arrow(246, 146, 270, 146, 1, { thick: true }).box(404, 104, 78, 84, 2, ['*sum']).arrow(486, 146, 506, 146, 2, { thick: true }).box(510, 104, 82, 84, 2, ['*small', '*head'])
  s.text(443, 46, 'a learned question', { c: 2 }).text(443, 72, 'sets the weights', { c: 2 })
  s.text(307, 306, 'embeddings and their weights', {}).text(300, 336, 'blue stays as it is, orange is trained with labels', { bold: true })
})

// ---- jepa-v-jepa-2
draw('g5_stairs', 372, 'Four steps from V-JEPA to V-JEPA 2, as the average of six tests. 84.2 at the start, 85.2 with more data, 86.7 with a larger model, 87.5 with longer training, 88.2 with more pixels.', (s) => {
  const v = [['start', 84.2, ['2M videos', 'ViT-L']], ['data', 85.2, ['22M', 'samples']], ['model', 86.7, ['300M to', '1 billion']], ['time', 87.5, ['90k to', '252k steps']], ['clip', 88.2, ['384 px', '64 frames']]]
  v.forEach(([n, a, small], i) => {
    const x = 16 + i * 116, h = 34 + (a - 84.2) * 42, y = 276 - h
    s.box(x, y, 104, h, i ? 3 : 1, []).text(x + 52, y - 12, a.toFixed(1), { bold: true, size: 22, c: i ? 3 : 1 })
    s.text(x + 52, 302, n, { bold: true }).lines(x + 52, 336, small.map((t) => t), {})
    if (i) s.text(x + 52, y + 26, '+' + (a - v[i - 1][1]).toFixed(1))
  })
})

draw('g5_cool', 330, 'The training in two phases. 240,000 steps with clips of 4 seconds at 256 pixels, 2,048 tokens each. Then 12,000 steps with clips of 16 seconds at 384 pixels, 18,432 tokens each, nine times as many.', (s) => {
  s.box(14, 64, 372, 120, 1, ['*240,000 steps', '4 seconds, 256 × 256 pixels', '8 × 16 × 16 = 2,048 tokens'])
  s.arrow(392, 124, 420, 124, 0, { thick: true }).box(426, 44, 162, 160, 2, ['*12,000 steps', '16 s, 384 px', '32 × 24 × 24', '= 18,432'])
  s.text(200, 42, 'cheap and long', { c: 1, bold: true }).text(507, 26, 'dear and short', { c: 2, bold: true })
  s.curve([[20, 290], [60, 236], [200, 236], [384, 236]], 0, { thick: true }).curve([[384, 236], [430, 236], [520, 268], [586, 292]], 0, { thick: true })
  s.text(200, 272, 'learning rate: up, then constant').text(470, 318, 'down to almost 0')
})

// ---- jepa-v-jepa-2-1
draw('g5_dense', 360, 'Two kinds of questions. One answer for the whole photo: a dog. One answer for each patch: dog, dog, grass. The second kind needs dense features.', (s) => {
  const dog = (r, c) => (r >= 2 && r <= 4 && c >= 2 && c <= 5) || (r === 1 && c === 5) || (r === 5 && (c === 2 || c === 5))
  cells(s, 30, 60, 30, 7, 7, (r, c) => (dog(r, c) ? 1 : 0))
  cells(s, 360, 60, 30, 7, 7, (r, c) => (dog(r, c) ? 2 : 3))
  s.text(135, 36, 'one answer', { bold: true }).text(465, 36, '49 answers', { bold: true })
  s.text(135, 304, '“a dog on grass”').text(465, 304, 'dog, dog, grass, ...').text(135, 340, 'global', { c: 1, bold: true, size: 22 }).text(465, 340, 'dense', { c: 3, bold: true, size: 22 })
  s.arrow(252, 165, 346, 165, 0, { thick: true }).text(299, 146, 'harder')
})

draw('g5_levels', 372, 'The encoder of V-JEPA 2.1 has 48 blocks. Its output is taken after block 12, 24, 36 and 48. A small network fuses the four. The predictor gives four guesses, one for each depth, and each is checked against the slow copy at the same depth.', (s) => {
  const B = [12, 24, 36, 48]
  s.text(92, 30, 'encoder', { c: 1, bold: true }).text(508, 30, 'slow copy', { c: 3, bold: true })
  B.forEach((b, i) => {
    const y = 276 - i * 74
    s.box(24, y, 136, 52, 1, [`block ${b}`]).box(440, y, 136, 52, 3, [`block ${b}`])
    s.arrow(164, y + 26, 196, y + 26, 1, { thick: true }).arrow(374, y + 26, 434, y + 26, 2, { thick: true, dash: true })
  })
  s.box(200, 54, 54, 274, 0, ['*fuse'], {}).arrow(258, 190, 282, 190, 0, { thick: true }).box(286, 54, 84, 274, 2, ['*pre-', '*dictor'])
  s.text(300, 360, 'four guesses, four checks', { bold: true })
})

// ---- jepa-intuitive-physics
draw('g5_voe', 400, 'Two clips. In the first, a ball rolls behind a box and comes out. In the second it does not come out. The model guesses what comes next. The distance between guess and film is the surprise: 1 for the possible clip, 6 for the impossible one.', (s) => {
  const row = (y, ok) => {
    s.line(20, y + 76, 340, y + 76, 0, { thick: true }).box(140, y, 84, 74, 0, ['box'])
    s.circle(62, y + 54, 38, 1).arrow(88, y + 54, 130, y + 54, 1)
    if (ok) s.circle(292, y + 54, 38, 3); else s.text(292, y + 64, '?', { size: 34, c: 'bad', bold: true })
    s.arrow(350, y + 42, 384, y + 42, 0, { thick: true })
  }
  s.text(150, 30, 'what the film shows', { bold: true }).text(490, 30, 'surprise', { bold: true })
  row(56, true); row(218, false)
  s.box(392, 66, 196, 74, 3, ['0 + 1 + 0', '*= 1']).box(392, 228, 196, 74, 'bad', ['1 + 2 + 3', '*= 6'])
  s.text(300, 352, 'the guess is (1, 2, 0) in both cases', { c: 2, bold: true }).text(300, 384, 'point for the model if the second number is larger')
})

draw('g5_clue', 340, 'A time line of a spliced clip. The screen stands up and the object is hidden. At 3.1 seconds the film is changed and the noise of the wall switches. At about 6 seconds the screen falls and the missing object can be seen. The detector fires at the switch, long before the physics is visible.', (s) => {
  const X = (t) => 40 + t * 80
  s.line(X(0), 150, X(6.7), 150, 0, { thick: true })
  s.box(X(0), 70, X(3.1) - X(0) - 2, 62, 1, ['first film']).box(X(3.1) + 2, 70, X(6.7) - X(3.1) - 2, 62, 2, ['second film'])
  s.line(X(3.1), 44, X(3.1), 214, 'bad', { thick: true }).text(X(3.1), 34, 'the cut', { c: 'bad', bold: true })
  s.text(X(3.1), 240, 'noise changes', { c: 'bad', bold: true }).text(X(3.1), 268, 'the detector knows', { c: 'bad' })
  s.line(X(6), 150, X(6), 214, 3, { thick: true }).text(X(6) - 10, 240, 'screen falls', { c: 3, bold: true }).text(X(6) - 10, 268, 'physics shows', { c: 3 })
  s.text(X(0), 180, '0 s', { anchor: 'start' }).text(300, 320, 'the clue comes about three seconds too early', { bold: true })
})
fs.writeFileSync(new URL('./results/sketches_g5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

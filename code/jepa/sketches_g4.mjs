// Whiteboard sketches of group 4 (I-JEPA, its results, train your own). Usage: node code/jepa/sketches_g4.mjs   (writes results/sketches_g4.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }
const read = (name) => JSON.parse(fs.readFileSync(new URL(`./results/${name}.json`, import.meta.url)))
const masks = read('g4_masks')
/** small squares without the wobble, so 196 of them stay light */
const cells = (s, x0, y0, d, n, kind) => { for (let i = 0; i < n * n; i++) { const c = kind(Math.floor(i / n), i % n); if (c !== null) s.out.push(`<rect class="sk-f${c}" x="${x0 + (i % n) * d}" y="${y0 + Math.floor(i / n) * d}" width="${d - 2}" height="${d - 2}" style="fill-opacity:${c ? 0.62 : 0.16}"/>`) } }

draw('g4_flow', 470, 'The three networks of I-JEPA. The visible patches go into the context encoder and then into the predictor, which makes a guess for each hidden patch. The whole photo goes into the slow copy, and only the hidden patches are kept from its output. The loss compares guess and target.', (s) => {
  s.box(14, 60, 130, 76, 1, ['*visible', '*patches']).arrow(150, 98, 180, 98, 1, { thick: true })
  s.box(186, 60, 128, 76, 1, ['*context', '*encoder']).arrow(320, 98, 350, 98, 1, { thick: true })
  s.box(356, 60, 112, 76, 2, ['*predictor']).arrow(474, 98, 500, 98, 2, { thick: true }).box(504, 66, 84, 64, 2, ['guess'])
  s.text(412, 32, 'where? row and column', { c: 2 }).arrow(412, 40, 412, 56, 2)
  s.box(14, 300, 130, 76, 3, ['*the whole', '*photo']).arrow(150, 338, 180, 338, 3, { thick: true })
  s.box(186, 300, 128, 76, 3, ['*target', '*encoder']).arrow(320, 338, 350, 338, 3, { thick: true })
  s.box(356, 300, 112, 76, 3, ['keep only', 'the holes']).arrow(474, 338, 500, 338, 3, { thick: true }).box(504, 306, 84, 64, 3, ['target'])
  s.arrow(250, 142, 250, 294, 0, { dash: true, thick: true }).text(262, 212, 'slow copy', { anchor: 'start', bold: true }).text(262, 240, 'at first 0.4% new per step', { anchor: 'start' })
  s.line(546, 136, 546, 300, 'bad', { thick: true }).text(534, 190, 'loss', { c: 'bad', bold: true, anchor: 'end' })
  s.text(300, 424, 'gradient: only through the top row', { bold: true, size: 21 }).text(300, 454, 'the bottom row is never trained', { c: 3 })
})

draw('g4_block', 372, 'A block by hand. 196 patches times 0.15 gives 29. With aspect ratio 0.75 the height is the root of 29 times 0.75, which is 4.66, rounded to 5. The width is the root of 29 divided by 0.75, which is 6.22, rounded to 6.', (s) => {
  cells(s, 20, 52, 19, 14, (r, c) => (r >= 4 && r < 9 && c >= 3 && c < 9 ? 3 : 0))
  s.text(153, 34, '14 × 14 = 196 patches', { bold: true }).text(153, 346, 'one target block: 5 × 6', { c: 3, bold: true })
  const t = [['area 0.15', 0], ['196 × 0.15 = 29', 0], ['aspect 0.75', 0], ['height √(29 × 0.75) = 4.66', 3], ['so 5 rows', 3], ['width √(29 ÷ 0.75) = 6.22', 3], ['so 6 columns', 3]]
  t.forEach(([x, c], i) => s.text(312, 74 + i * 38 + (i > 1 ? 10 : 0), x, { anchor: 'start', c: c || undefined, bold: i === 4 || i === 6 }))
})

draw('g4_cut', 400, 'What is left for the context encoder. The 13 by 13 square starts with 169 patches. Without the four target blocks 54 remain in this example. On average 42 percent of the photo remains, and after the cut to the shortest list of the batch 26 percent.', (s) => {
  const { blocks, h, w } = masks.example, [run] = masks.runs, pc = (x) => Math.round((100 * x) / 196) + '%'
  const hid = (r, c) => blocks.some(([a, b]) => r >= a && r < a + h && c >= b && c < b + w)
  cells(s, 14, 50, 17, 14, (r, c) => (hid(r, c) ? 3 : r < 13 && c < 13 ? 1 : 0))
  s.text(132, 34, 'our example', { bold: true }).text(132, 320, `${masks.example.context} blue patches left`, { c: 1, bold: true })
  const bar = (y, part, t, c) => s.box(282, y, 300 * part, 34, c).text(282, y - 10, t, { anchor: 'start' })
  bar(82, 169 / 196, 'context square: 169 of 196', 0)
  bar(168, run.before / 196, `without the targets: ${pc(run.before)}`, 1)
  bar(254, run.after / 196, `after the batch cut: ${pc(run.after)}`, 1)
  s.text(300, 372, 'averages over 12,800 pictures, batch of 128', { size: 20 })
})

draw('g4_common', 400, 'How to read the paintings. One prediction goes to a painter several times, each time with new noise. Three paintings of the back of a bird come out. What is the same in all of them, the pose, was in the prediction. What changes, the colour and the background, was not.', (s) => {
  s.box(14, 130, 120, 84, 2, ['*one guess', 'for a hole']).arrow(140, 172, 170, 172, 2, { thick: true }).box(176, 130, 112, 84, 0, ['*painter', 'new noise'])
  const bird = (y, c) => { s.arrow(294, 172, 346, y + 46, 0).box(352, y, 128, 92, 0)
    s.curve([[366, y + 74], [392, y + 42], [430, y + 24], [466, y + 20]], c, { thick: true }).curve([[366, y + 74], [404, y + 78], [440, y + 62], [466, y + 20]], c, { thick: true }) }
  bird(14, 1); bird(124, 4); bird(234, 2)
  s.text(490, 160, 'same', { anchor: 'start' }).text(490, 186, 'curve', { anchor: 'start', bold: true })
  s.text(300, 360, 'same in all: it was in the guess', { c: 3, bold: true }).text(300, 388, 'different each time: the painter made it up', { c: 'bad', bold: true })
})

draw('g4_exam', 380, 'Two exams for a frozen encoder. Linear probe: one layer of weights is trained on the embeddings. k-NN probe: nothing is trained, the nearest training pictures vote.', (s) => {
  s.box(14, 150, 110, 76, 0, ['a photo']).arrow(130, 188, 160, 188, 0, { thick: true }).box(166, 140, 140, 96, 1, ['*encoder', 'frozen'], { hatch: false })
  s.arrow(312, 168, 352, 104, 1, { thick: true }).arrow(312, 208, 352, 272, 1, { thick: true })
  s.box(358, 46, 228, 104, 2, ['*linear probe', 'train one layer', 'with labels']).box(358, 222, 228, 104, 3, ['*k-NN probe', 'train nothing, ask', 'the 20 nearest'])
  s.text(472, 184, 'two exams', { bold: true }).text(160, 360, 'the encoder never changes', { c: 1, bold: true })
})
draw('g4_arms', 418, 'Three ways to train the same networks. The real recipe: the target comes from a slow copy and gets no gradient. The broken one: the target comes from the encoder itself and the gradient flows through it. The third: the same, with a price for a cloud that is not round.', (s) => {
  const row = (y, c, name, target, tc, back, note, nc) => {
    s.text(14, y - 50, name, { anchor: 'start', bold: true }).box(14, y - 34, 124, 68, 1, ['encoder']).arrow(144, y, 176, y, 1).box(182, y - 34, 118, 68, 2, ['predictor']).arrow(306, y, 338, y, 2)
    s.box(344, y - 34, 72, 68, 'bad', ['loss']).box(462, y - 34, 124, 68, tc, target)
    back ? s.arrow(420, y + 12, 456, y + 12, 'bad', { thick: true }).arrow(456, y - 12, 420, y - 12, tc) : s.arrow(456, y, 420, y, tc)
    s.text(586, y - 50, note, { anchor: 'end', c: nc, bold: true })
  }
  row(88, 3, 'ijepa', ['slow copy'], 3, false, 'no gradient back', 3)
  row(222, 1, 'collapse', ['same', 'encoder'], 1, true, 'gradient flows back', 'bad')
  row(356, 1, 'sigreg', ['same', 'encoder'], 1, true, '+ keep the cloud round', 4)
})

draw('g4_meters', 330, 'Four meters for a training run. The loss can be low for a dead model. The spread of the embeddings shows a collapse at once. The effective rank shows how many directions are used. The probe shows if the embeddings are useful, but it can hide a tiny spread.', (s) => {
  const m = [['loss', 'bad', ['falls also when', 'the model dies']], ['spread', 3, ['near zero:', 'collapse']], ['rank', 1, ['how many', 'directions']], ['probe', 2, ['useful? but it', 'enlarges dust']]]
  m.forEach(([t, c, note], i) => { const x = 78 + i * 148; s.circle(x, 124, 108, c).line(x, 128, x + [-34, 30, 12, 26][i], 128 - [18, 26, 40, 30][i], c, { thick: true }); s.text(x, 48, t, { bold: true, size: 22 }); s.lines(x, 222, note) })
  s.text(300, 300, 'read all four, and never the loss alone', { bold: true, size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_g4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

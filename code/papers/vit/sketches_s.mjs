// The hand-drawn figures of the summary page. Run: node sketches_s.mjs   (writes results/sketches_s.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // the whole system, from the photo to the class, and the two trainings below
  const s = new Sketch(820, 'The whole system. A photo of 224 by 224 pixels is cut into 196 patches. One matrix turns each patch into 768 numbers. The class token joins in front and positions are added: 197 tokens. Twelve equal layers follow: attention, then the MLP, each with a path around it. The class token goes to the head, and the head says Egyptian cat. Below: first a long training on up to 303 million pictures, then a new head and a short training on your pictures.')
  s.text(100, 28, 'a photo', { bold: true }).box(30, 42, 140, 140, 0, [], { r: 3 })
  for (let i = 1; i < 4; i++) s.line(30 + 35 * i, 42, 30 + 35 * i, 182, 1).line(30, 42 + 35 * i, 170, 42 + 35 * i, 1)
  s.text(100, 210, '196 patches', { c: 1 })
  s.arrow(178, 112, 222, 112).box(226, 76, 104, 72, 1, ['*matrix E'], {}).text(272, 176, '768 numbers in,').text(272, 202, '768 numbers out')
  s.arrow(334, 112, 378, 112).text(480, 28, '197 tokens', { bold: true })
  const c = [2, 1, 1, 1, 1]; for (let i = 0; i < 5; i++) s.box(384 + i * 40, 62, 32, 76, c[i], [], { r: 4 })
  s.text(480, 166, '+ a position for each', { c: 4 }).text(408, 198, '[class]', { c: 2, bold: true })
  s.arrow(480, 210, 480, 244)
  s.box(30, 248, 556, 222, 0, [], { r: 14 }).text(308, 280, 'one layer, 12 times', { bold: true })
  s.box(330, 306, 220, 96, 2, ['*attention', 'who listens to whom?']).box(66, 306, 200, 96, 3, ['*MLP', 'each token alone'])
  s.arrow(326, 354, 272, 354).text(308, 448, 'around each box, the input is added back')
  s.curve([[546, 406], [440, 430], [334, 406]], 0, { dash: true }).curve([[262, 406], [166, 430], [70, 406]], 0, { dash: true })
  s.arrow(112, 474, 112, 520).text(214, 504, 'only [class]', { c: 2, bold: true })
  s.box(50, 524, 124, 64, 4, ['*head']).arrow(178, 556, 226, 556).box(230, 524, 220, 64, 3, ['*Egyptian cat', '0.937'])
  s.line(20, 616, 580, 616, 0, { dash: true })
  s.box(20, 640, 262, 160, 1, ['*first: a long training', 'up to 303 million', 'pictures, one old head', 'with many classes'])
  s.arrow(286, 720, 318, 720, 0, { thick: true })
  s.box(322, 640, 262, 160, 2, ['*then: a short training', 'your pictures, a new', 'head of zeros, often', 'larger pictures'])
  F.rks_system = s.svg()
}
{ // the key result: the lines cross
  const B = [77.91, 83.97, 84.15], L = [76.53, 85.15, 87.12], x = [150, 340, 530], y = (v) => 330 - (v - 76) * 23
  const s = new Sketch(450, 'Accuracy on ImageNet of a base and a large ViT. After 1.3 million pictures: 77.91 and 76.53. After 14 million: 83.97 and 85.15. After 303 million: 84.15 and 87.12. The large model starts lower and ends higher.')
  s.line(84, 40, 84, 346).line(84, 346, 590, 346)
  for (const v of [76, 80, 84, 88]) s.text(74, y(v) + 7, `${v}`, { anchor: 'end' }).line(80, y(v), 90, y(v))
  for (const [v, c] of [[B, 1], [L, 2]]) { for (let i = 0; i < 2; i++) s.line(x[i], y(v[i]), x[i + 1], y(v[i + 1]), c, { thick: true }); v.forEach((a, i) => s.circle(x[i], y(a), 14, c)) }
  s.text(138, y(B[0]) - 18, '77.91', { c: 1 }).text(192, y(L[0]) + 16, '76.53', { c: 2 }).text(340, y(B[1]) + 32, '83.97', { c: 1 }).text(340, y(L[1]) - 18, '85.15', { c: 2 }).text(530, y(B[2]) + 32, '84.15', { c: 1 }).text(530, y(L[2]) - 18, '87.12', { c: 2 })
  ;[['1.3 million', 'ImageNet'], ['14 million', 'ImageNet-21k'], ['303 million', 'JFT-300M']].forEach((t, i) => s.text(x[i], 376, t[0], { bold: true }).text(x[i], 402, t[1]))
  s.text(430, 438, 'pictures in the first training').text(206, 46, 'large model (L/16)', { c: 2, bold: true }).text(204, 74, 'base model (B/16)', { c: 1, bold: true })
  F.rks_cross = s.svg()
}
fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))

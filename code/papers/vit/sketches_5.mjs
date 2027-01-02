// The hand-drawn figures of Part 5. Run: node sketches_5.mjs   (writes results/sketches_5.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // where the work of one reading goes: a long loaf of bread, cut by share
  const s = new Sketch(250, 'The 17.56 billion multiply-adds of ViT-B/16 as one long bar. The MLP takes 63.5%, questions, keys, values and mixing take 31.8%, comparing all pairs takes 4.1% and the first projection 0.7%.')
  s.text(300, 30, '17.56 billion multiply-adds', { bold: true })
  s.box(20, 62, 352, 76, 1, ['*MLP', '63.5%'], { hatch: true }).box(376, 62, 174, 76, 3, ['*Q, K, V, mix', '31.8%'])
  s.box(554, 62, 26, 76, 2, [], { r: 5 })
  s.arrow(470, 196, 562, 146, 2, { bend: -14 }).lines(312, 196, ['*every patch meets every patch', '~only 4.1%'], { c: 2 })
  s.text(290, 244, 'first projection: 0.7%, not drawn', { size: 19.5, c: 'q' })
  F.rk5_bill = s.svg()
}
{ // training wheels
  const s = new Sketch(300, 'Two bicycles. The small one, ViT-B/32, rides on training wheels called ResNet and gains 1.77 points. The large one, ViT-L/16, gains 0.05 points: it has learned to ride.')
  const bike = (x, y, d, c) => { const r = d / 2, w = d * 0.72; s.circle(x - w, y, d, c).circle(x + w, y, d, c); s.line(x - w, y, x - r * 0.25, y - r * 1.3, 0, { thick: true }).line(x - r * 0.25, y - r * 1.3, x + w * 0.75, y - r * 1.3, 0, { thick: true }).line(x + w, y, x + w * 0.7, y - r * 1.8, 0, { thick: true }).line(x - w, y, x + w * 0.05, y, 0, { thick: true }).line(x + w * 0.05, y, x + w * 0.75, y - r * 1.3, 0, { thick: true }).line(x - r * 0.55, y - r * 1.55, x + r * 0.05, y - r * 1.55, 0, { thick: true }) }
  bike(140, 160, 70, 1); s.circle(64, 184, 26, 2).circle(116, 184, 26, 2).line(90, 162, 66, 182, 2).line(90, 162, 114, 182, 2)
  s.arrow(66, 244, 84, 206, 2).text(74, 268, 'ResNet wheels', { c: 2 }).lines(206, 30, ['*ViT-B/32: +1.77'])
  bike(440, 142, 104, 1); s.lines(440, 268, ['~wheels make no difference']).text(470, 30, 'ViT-L/16: +0.05', { bold: true })
  s.line(14, 199, 586, 199)
  F.rk5_crutch = s.svg()
}
{ // the two scales of axial attention
  const s = new Sketch(330, 'Two balances. Pairs: one plain block has 38,416 and two axial blocks have 5,488. Whole work: one plain block counts as 1, two axial blocks as 1.92.')
  const scale = (x, title, l, r, tilt) => {
    s.text(x, 28, title, { bold: true }).line(x, 78, x, 218, 0, { thick: true }).line(x - 42, 218, x + 42, 218, 0, { thick: true }).line(x - 92, 92 + tilt, x + 92, 92 - tilt, 0, { thick: true })
    for (const [k, b, c] of [[-92, l, 1], [92, r, 2]]) { const y = 92 + (k < 0 ? tilt : -tilt); s.line(x + k, y, x + k - 32, y + 50, c).line(x + k, y, x + k + 32, y + 50, c).curve([[x + k - 42, y + 50], [x + k, y + 66], [x + k + 42, y + 50]], c, { thick: true }).text(x + k, y + 92, b, { bold: true, c }) }
  }
  scale(150, 'Pairs', '38,416', '5,488', 26); scale(450, 'Whole work', '1', '1.92', -18)
  s.box(40, 262, 230, 52, 1, ['one plain block'], { size: 20 }).box(310, 262, 260, 52, 2, ['a row + a column block'], { size: 20 })
  F.rk5_axial = s.svg()
}
{ // four ways to say where a patch is
  const s = new Sketch(330, 'Four tickets for the same seat. Bag of patches: no seat. 1-D: seat 31. 2-D: row 3, column 3. Relative: three places before me.')
  const t = (x, y, c, a, lines, acc) => { s.box(x, y, 270, 136, c); s.line(x + 192, y + 8, x + 192, y + 128, c, { dash: true }); s.lines(x + 97, y + 68, [`*${a}`, ...lines]); s.lines(x + 231, y + 68, ['~top-1', `*${acc}`]) }
  t(16, 16, 0, 'No seat', ['a bag'], '61.4'); t(314, 16, 1, 'One number', ['seat 31'], '64.2')
  t(16, 176, 3, 'Two numbers', ['row 3,', 'column 3'], '64.0'); t(314, 176, 4, 'From me', ['3 places', 'before me'], '64.0')
  F.rk5_seats = s.svg()
}
{ // shuffled tiles
  const s = new Sketch(330, 'A picture of a house in nine tiles, in order and shuffled. With positions accuracy falls from 80% to 14%. Without positions both give the same answer.')
  const D = 46, part = (k, x, y) => { // the nine tiles of a little house
    s.box(x, y, D - 3, D - 3, k > 5 ? 3 : 0, [], { r: 3 })
    if (k === 1) s.shape([[x + 2, y + 40], [x + 21, y + 6], [x + 40, y + 40]], 2); if (k === 0) s.circle(x + 20, y + 20, 22, 2)
    if (k === 3) s.line(x + 24, y + 2, x + 42, y + 2, 2); if (k === 4) s.box(x + 3, y + 1, 37, 40, 1, [], { r: 2 }); if (k === 7) s.box(x + 13, y + 1, 18, 28, 1, [], { r: 2 })
    if (k === 2) s.curve([[x + 5, y + 24], [x + 15, y + 12], [x + 25, y + 20], [x + 38, y + 14]], 0)
  }
  const at = (X, order) => order.forEach((k, i) => part(k, X + (i % 3) * D, 40 + Math.floor(i / 3) * D))
  at(70, [0, 1, 2, 3, 4, 5, 6, 7, 8]); at(390, [7, 2, 4, 0, 8, 1, 5, 6, 3])
  s.text(138, 26, 'in order', { bold: true }).text(458, 26, 'shuffled', { bold: true }).arrow(232, 108, 368, 108, 0, { bend: 20 })
  s.box(20, 200, 560, 52, 1, ['with positions:   80%   →   14%']).box(20, 264, 560, 52, 2, ['without positions:   18%   =   18%'])
  F.rk5_shuffle = s.svg()
}
{ // visitors in a museum: near and far heads
  const s = new Sketch(320, 'Two visitors in front of a large painting. One stands close and sees a small circle. The other stands far back and sees all of it.')
  s.box(390, 24, 186, 196, 0, [], { r: 4 }).curve([[400, 170], [440, 110], [480, 150], [520, 90], [566, 160]], 3, { thick: true }).circle(540, 58, 34, 2)
  const man = (x, y, c, h) => s.circle(x, y, 26, c).line(x, y + 14, x, y + h * 0.6, c, { thick: true }).line(x, y + h * 0.6, x - 13, y + h, c, { thick: true }).line(x, y + h * 0.6, x + 13, y + h, c, { thick: true }).line(x, y + 26, x + 20, y + 20, c, { thick: true })
  man(338, 146, 2, 92); man(70, 146, 1, 92)
  s.circle(416, 142, 44, 2).line(352, 142, 394, 126, 2, { dash: true }).line(352, 148, 394, 156, 2, { dash: true })
  s.line(86, 136, 388, 28, 1, { dash: true }).line(86, 152, 388, 218, 1, { dash: true }).line(14, 240, 586, 240)
  s.lines(104, 284, ['*a far head', '~118.2 pixels'], { c: 1 }).lines(366, 284, ['*a near head', '~25.7 pixels'], { c: 2 })
  F.rk5_visitors = s.svg()
}
{ // the hiding test
  const s = new Sketch(290, 'The same dog twice. On the left the dog is covered and the model says: a fence? 32.5% right. On the right the background is covered and the model says: a dog. 71.5% right.')
  const dog = (x, y) => s.circle(x + 62, y - 20, 48, 2).shape([[x + 44, y - 38], [x + 34, y - 62], [x + 60, y - 46]], 2).box(x - 44, y - 8, 96, 46, 2, [], { r: 20 }).line(x - 28, y + 38, x - 30, y + 66, 2, { thick: true }).line(x + 34, y + 38, x + 36, y + 66, 2, { thick: true }).curve([[x - 44, y + 6], [x - 66, y - 8], [x - 68, y - 30]], 2, { thick: true })
  s.box(16, 16, 262, 180, 3, [], { r: 4 }).box(322, 16, 262, 180, 3, [], { r: 4 })
  dog(446, 104)
  for (let i = 0; i < 9; i++) s.line(30 + i * 29, 150, 30 + i * 29, 190, 3)
  s.line(20, 164, 274, 164, 3)
  s.box(64, 34, 186, 142, 0, ['*?'], { hatch: true, r: 4, size: 44 })
  for (const [x, y, w, h] of [[326, 20, 254, 20], [326, 174, 254, 18], [326, 44, 44, 126], [540, 44, 40, 126]]) s.box(x, y, w, h, 0, [], { hatch: true, r: 3 })
  s.lines(147, 240, ['*bright half hidden', '32.5% right'], { c: 'bad' }).lines(453, 240, ['*dark half hidden', '71.5% right'], { c: 3 })
  F.rk5_hidetest = s.svg()
}
{ // what happens to ten chosen patches
  const s = new Sketch(330, 'Ten chosen patches. Eight are replaced by the same mask tile, one is replaced by a patch from elsewhere, and one stays as it was. The model must name the mean colour of all ten.')
  s.text(300, 30, 'ten chosen patches', { bold: true })
  for (let i = 0; i < 10; i++) s.box(22 + i * 56, 50, 48, 48, i < 8 ? 4 : i === 8 ? 2 : 3, [i < 8 ? '*?' : i === 8 ? '*B' : '*A'], { r: 5, size: 24 })
  s.curve([[24, 112], [60, 126], [240, 126], [420, 126], [462, 112]], 4).lines(240, 158, ['*8: the learned [mask] tile'], { c: 4 })
  s.arrow(430, 204, 490, 108, 2, { bend: 10 }).lines(330, 222, ['*1: another patch'], { c: 2 })
  s.arrow(548, 244, 550, 108, 3).lines(520, 268, ['*1: unchanged'], { c: 3 })
  s.text(300, 318, 'the question is the same for all ten: which mean colour?')
  F.rk5_damage = s.svg()
}
{ // a paint box with 512 pots
  const s = new Sketch(300, 'The mean colour of a patch, red 200, green 120, blue 40. Each channel falls on one of eight steps: 6, 3 and 1. Together they name pot number 409 of 512.')
  const row = (y, name, v, k, c) => { s.text(44, y + 23, name, { c, bold: true }).text(112, y + 23, String(v)); for (let i = 0; i < 8; i++) s.box(150 + i * 35, y, 31, 34, i === k ? c : 0, i === k ? [`*${k}`] : [], { r: 4, hatch: false }) }
  row(44, 'red', 200, 6, 'bad'); row(102, 'green', 120, 3, 3); row(160, 'blue', 40, 1, 1)
  s.text(290, 28, 'eight steps for each colour', { size: 19.5, c: 'q' })
  s.arrow(440, 62, 478, 104, 0).arrow(440, 120, 474, 120, 0).arrow(440, 178, 478, 138, 0).box(482, 82, 104, 78, 2, ['*pot', '*409'], { size: 24 })
  s.lines(300, 246, ['6 × 64 + 3 × 8 + 1 = 409', '~8 × 8 × 8 = 512 pots in the box'])
  F.rk5_pots = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_5.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

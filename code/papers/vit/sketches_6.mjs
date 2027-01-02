// The hand-drawn figures of Part 6. Run: node sketches_6.mjs   (writes results/sketches_6.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // open doors
  const s = new Sketch(320, 'Four open doors. Less data: DeiT. Many things in one picture: Swin. No labels: BEiT, MAE, DINO and CLIP. Larger: ViT-22B.')
  const door = (x, c, top, who) => { s.box(x, 70, 104, 168, 0, [], { r: 2 }); s.shape([[x, 70], [x + 66, 88], [x + 66, 256], [x, 238]], c); s.circle(x + 54, 172, 9, 0); s.lines(x + 54, 32, top); s.lines(x + 54, 284, who, { c }) }
  door(26, 1, ['*less', '*data'], ['*DeiT']); door(174, 2, ['*many things', '*at once'], ['*Swin']); door(322, 3, ['*no', '*labels'], ['*BEiT, MAE,', '*DINO, CLIP']); door(470, 4, ['*larger', '*models'], ['*ViT-22B'])
  F.rk6_doors = s.svg()
}
{ // two voices
  const s = new Sketch(290, 'A student listens to two voices. The label says cat, the teacher says dog. Each voice counts one half. The loss is 0.908.')
  s.box(16, 24, 176, 82, 1, ['the label:', '*cat']).box(16, 170, 176, 82, 2, ['the teacher:', '*dog'])
  s.circle(316, 138, 92, 3, 'student', 20)
  s.arrow(196, 66, 270, 116, 1, { bend: -10 }).text(250, 70, '½', { bold: true, size: 26, c: 1 }).arrow(196, 210, 270, 162, 2, { bend: 10 }).text(250, 222, '½', { bold: true, size: 26, c: 2 })
  s.arrow(366, 138, 398, 138).box(402, 74, 184, 128, 0, ['cat   0.665', 'dog   0.245', 'fox   0.090'])
  s.text(494, 54, 'its shares', { bold: true }).text(494, 236, 'loss 0.908', { bold: true, c: 'bad' })
  F.rk6_voices = s.svg()
}
{ // four games
  const s = new Sketch(470, 'Four games. BEiT names the dictionary entry of a hidden patch. MAE paints the hidden patches. DINO compares two views of one thing. CLIP joins pictures and sentences.')
  s.box(12, 12, 280, 216, 1).box(308, 12, 280, 216, 2).box(12, 242, 280, 216, 3).box(308, 242, 280, 216, 4)
  s.text(152, 44, 'BEiT', { bold: true, size: 23 }).text(448, 44, 'MAE', { bold: true, size: 23 }).text(152, 274, 'DINO', { bold: true, size: 23 }).text(448, 274, 'CLIP', { bold: true, size: 23 })
  for (let i = 0; i < 9; i++) s.box(38 + (i % 3) * 36, 64 + Math.floor(i / 3) * 36, 32, 32, [2, 4, 5, 8].includes(i) ? 0 : 1, [2, 4, 5, 8].includes(i) ? ['?'] : [], { r: 3 })
  s.arrow(154, 118, 186, 118).box(190, 90, 86, 56, 0, ['*no. 371']).text(152, 206, 'name the entry')
  for (let i = 0; i < 16; i++) { const on = [1, 7, 8, 14].includes(i), q = (X) => s.box(X + (i % 4) * 25, 66 + Math.floor(i / 4) * 25, 22, 22, on || X > 400 ? 2 : 0, [], { r: 2, hatch: !on && X > 400 }); q(326); q(470) }
  s.arrow(432, 116, 464, 116).text(448, 206, 'paint what is hidden')
  s.circle(74, 342, 78, 0).circle(228, 342, 78, 0).shape([[52, 358], [72, 318], [94, 358]], 3).shape([[204, 332], [240, 326], [226, 366]], 3)
  s.arrow(118, 334, 184, 334, 3).arrow(184, 352, 118, 352, 3).text(152, 322, '=', { bold: true, size: 24 }).text(152, 436, 'two views, one answer')
  s.circle(354, 314, 40, 2).shape([[336, 388], [354, 350], [374, 388]], 3).box(440, 294, 134, 40, 0, ['a red ball'], { r: 6 }).box(440, 350, 134, 40, 0, ['a green tent'], { r: 6 })
  s.line(378, 314, 436, 314, 4, { thick: true }).line(378, 371, 436, 371, 4, { thick: true }).text(448, 436, 'find the right pairs')
  F.rk6_four = s.svg()
}
{ // the slow teacher
  const s = new Sketch(320, 'DINO. Two views of one picture go to a student and to a teacher. The student learns to give the same shares. The teacher follows the student slowly: 0.996 old and 0.004 new.')
  s.box(12, 110, 88, 84, 0, ['one', 'picture']).arrow(104, 134, 142, 78).arrow(104, 170, 142, 228)
  s.box(146, 42, 84, 60, 0, ['view 1']).box(146, 202, 84, 60, 0, ['view 2']).arrow(234, 72, 272, 72).arrow(234, 232, 272, 232)
  s.box(276, 34, 120, 76, 2, ['*teacher'], { hatch: true }).box(276, 194, 120, 76, 1, ['*student'])
  s.arrow(336, 190, 336, 116, 3, { dash: true, thick: true }).lines(428, 152, ['a little of the', 'student: 0.004'], { c: 3 })
  s.arrow(400, 72, 444, 72).arrow(400, 232, 444, 232).box(448, 42, 138, 60, 2, ['0.9 | 0.1']).box(448, 202, 138, 60, 1, ['0.6 | 0.4'])
  s.arrow(560, 198, 560, 108, 1).text(300, 308, 'loss 0.551: the student must come closer', { bold: true })
  F.rk6_dino = s.svg()
}
{ // noise and a list without "nothing"
  const s = new Sketch(290, 'A square of noise goes into the model. Three doors say tray, wool and dog. There is no door that says nothing.')
  s.box(16, 78, 110, 110, 0, [], { r: 3 })
  let z = 5; const dice = (n) => (z = (z * 16807) % 2147483647) % n
  for (let i = 0; i < 90; i++) { const x = 22 + dice(92), y = 84 + dice(96); s.line(x, y, x + dice(9) - 2, y + dice(9) - 4, dice(5)) }
  s.text(71, 216, 'noise').arrow(130, 133, 168, 133).box(172, 98, 92, 70, 1, ['*ViT'])
  for (const [y, n, c] of [[14, 'tray', 2], [84, 'wool', 0], [154, 'dog', 0]]) { s.arrow(268, 133, 334, y + 27, c, { dash: c === 0 }); s.box(338, y, 120, 54, c, [`*${n}`]) }
  s.text(524, 48, 'the most', { bold: true, c: 2 }).text(524, 118, 'a little').text(524, 188, 'a little')
  s.box(338, 224, 120, 54, 0, ['nothing'], { dash: true }).cross(484, 251, 12).text(546, 258, 'no door', { c: 'bad' })
  F.rk6_noise = s.svg()
}
{ // the method in one line, as a small comic strip
  const s = new Sketch(400, 'The method in six steps: a picture, cut into 196 patches, each becomes 768 numbers with a position, a [class] token joins in front, twelve layers of looking and thinking, and the answer is read from the [class] token.')
  const P = (i) => [14 + (i % 3) * 196, 12 + Math.floor(i / 3) * 196], cap = ['a picture', '196 patches', '768 numbers', '+ [class]', '12 layers', 'read [class]']
  for (let i = 0; i < 6; i++) { const [x, y] = P(i); s.box(x, y, 180, 180, 0, [], { r: 6 }).text(x + 90, y + 166, `${i + 1}. ${cap[i]}`, { bold: i === 5 }) }
  let [x, y] = P(0); s.shape([[x + 30, y + 120], [x + 74, y + 50], [x + 118, y + 120]], 3).circle(x + 138, y + 44, 34, 2).line(x + 16, y + 122, x + 164, y + 122)
  ;[x, y] = P(1); for (let i = 0; i < 16; i++) s.box(x + 34 + (i % 4) * 29, y + 18 + Math.floor(i / 4) * 29, 24, 24, [5, 6, 9, 10, 13, 14].includes(i) ? 3 : i === 3 ? 2 : 0, [], { r: 2 })
  ;[x, y] = P(2); for (let i = 0; i < 5; i++) s.box(x + 20 + i * 30, y + 28, 22, 88, [3, 0, 2, 3, 0][i], [], { r: 4, hatch: true }); s.text(x + 90, y + 138, '+ where it was', { size: 19.5, c: 'q' })
  ;[x, y] = P(3); for (let i = 0; i < 5; i++) s.box(x + 20 + i * 30, y + 34, 22, 88, i ? [3, 0, 2, 3, 0][i] : 4, [], { r: 4, hatch: !i })
  ;[x, y] = P(4); for (let k = 0; k < 3; k++) s.box(x + 22, y + 96 - k * 38, 136, 32, 1, [k % 2 ? 'think' : 'look'], { r: 6 }); s.arrow(x + 168, y + 126, x + 168, y + 22, 1)
  ;[x, y] = P(5); s.box(x + 18, y + 34, 24, 88, 4, [], { r: 4, hatch: true }).arrow(x + 48, y + 78, x + 76, y + 78, 4).box(x + 80, y + 50, 88, 56, 2, ['*a tent'])
  F.rk6_page = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_6.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

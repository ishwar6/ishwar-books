// The whiteboard sketches of DeepSeek Part 4 (R1 and reasoning by RL). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p4.mjs   (writes results/sketches_p4.json; build.sh runs it before the assembler)
// Colours: green = good or the gain, red = bad or the cost, blue = the model, orange = the reward, violet = the reference.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// 1. a path: the three stops of this page, and the three pages after it
draw('d4_map', 516, 'The path of the page. One: learn from a score, with no worked examples. Two: the group is the baseline, which is GRPO. Three: a reward that a program checks. Then the next pages: the clip and the leash; then R1-Zero and R1; then the small copies, the cost and what came after R1.', (s) => {
  const rows = [
    ['Learn from a score', 'no worked examples', 0],
    ['The group is the baseline', 'this is GRPO', 3],
    ['A reward a program checks', 'right answer + right format', 0],
  ]
  rows.forEach(([title, sub, c], i) => {
    const y = 10 + i * 76
    s.circle(34, y + 30, 40, c, String(i + 1)).text(72, y + 25, title, { size: 22, bold: true, anchor: 'start', c: c || undefined }).text(72, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 2) s.arrow(34, y + 54, 34, y + 84, 0)
  })
  s.line(10, 246, 590, 246, 0, { dash: true })
  s.text(10, 280, 'the next pages', { size: 21, bold: true, anchor: 'start' })
  ;[['*a clip and a leash', '~the whole loss, by hand and in code'], ['*R1-Zero and R1', '~15.6% to 77.9% on AIME 2024'], ['*small copies, the cost, after R1', '~distillation, V3.2, V4 and V4.1']].forEach((l, k) => s.box(10, 296 + k * 70, 580, 60, 1, l))
})

// a small table: old probability times ratio is the new probability
draw('d4_ratio', 296, 'A table with two rows. The answer 56 has the old probability 0.25, times the ratio 1.6, which gives the new probability 0.4. The answer 54 has the old probability 0.75, times the ratio 0.8, which gives the new probability 0.6.', (s) => {
  ;[['old model', 172], ['ratio', 340], ['new model', 508]].forEach(([l, x]) => s.text(x, 32, l, { size: 21, bold: true }))
  ;[['56', '0.25', '1.6', '0.4', 2], ['54', '0.75', '0.8', '0.6', 1]].forEach(([a, o, q, n, c], i) => {
    const y = 52 + i * 92
    s.text(40, y + 44, a, { size: 25, bold: true, c })
    s.box(108, y, 128, 70, 0, [o]).text(260, y + 42, '×', { size: 26 }).box(284, y, 112, 70, 3, ['*' + q]).text(420, y + 42, '=', { size: 26 }).box(444, y, 128, 70, c, ['*' + n], { hatch: true })
  })
  s.text(300, 268, 'above 1: count it more. below 1: count it less.', { size: 20, c: 'q' })
})

// 2. a number line: four rewards, their mean, and the two advantages that are not zero
draw('d4_line', 426, 'A number line of rewards from 0 to 2. Answer 4 is at 0, answers 2 and 3 are at 1, answer 1 is at 2. The mean is 1 and the spread is 0.707. Answer 1 is one point above the mean, so its advantage is plus 1.414. Answer 4 is one point below, so its advantage is minus 1.414.', (s) => {
  const X = (r) => 90 + r * 210
  s.text(300, 30, 'four rewards on one line', { size: 22, bold: true })
  s.line(60, 190, 540, 190, 0, { thick: true })
  ;[0, 1, 2].forEach((r) => s.line(X(r), 180, X(r), 200, 0).text(X(r), 228, String(r), { size: 21, bold: true }))
  s.text(60, 254, 'reward', { size: 19.5, c: 'q', anchor: 'start' })
  s.circle(X(0), 160, 44, 'bad', 'o4').circle(X(1), 160, 44, 0, 'o2').circle(X(1), 110, 44, 0, 'o3').circle(X(2), 160, 44, 3, 'o1')
  s.line(X(1), 62, X(1), 84, 2, { thick: true }).text(X(1), 56, 'mean = 1', { size: 20, bold: true, c: 2 })
  s.arrow(X(1) + 30, 92, X(2) - 12, 128, 3, { bend: -14 }).text(X(1) + 118, 88, '1 above', { size: 19.5, c: 3 })
  s.arrow(X(1) - 30, 92, X(0) + 12, 128, 'bad', { bend: 14 }).text(X(1) - 118, 88, '1 below', { size: 19.5, c: 'bad' })
  s.text(300, 272, 'divide by the spread, 0.707', { size: 20 })
  s.box(40, 296, 230, 84, 'bad', ['*o4: \u22121.414', '~make it less likely'], { size: 22, hatch: true })
  s.box(330, 296, 230, 84, 3, ['*o1: +1.414', '~make it more likely'], { size: 22, hatch: true })
  s.text(300, 410, 'o2 and o3 sit on the mean: 0', { size: 19.5, c: 'q' })
})

// 3. a slider: how strong the leash is
draw('d4_leash', 380, 'A slider for the strength of the KL leash, beta. At the left end, zero: no leash, which V3.2 found can be best for mathematics. In the middle, 0.001: R1-Zero. At the right, 0.04: DeepSeekMath. A weak leash lets the model travel far. A strong leash keeps it near the reference.', (s) => {
  s.text(300, 30, 'how strong is the leash?', { size: 22, bold: true })
  s.line(70, 104, 530, 104, 0, { thick: true })
  ;[[90, '0', 'V3.2, maths', 0], [300, '0.001', 'R1-Zero', 3], [510, '0.04', 'DeepSeekMath', 0]].forEach(([x, a, b, c]) => {
    s.circle(x, 104, c ? 34 : 24, c).text(x, 70, a, { size: 22, bold: true, c: c || undefined }).text(x, 152, b, { size: 19.5, c: 'q' })
  })
  s.line(14, 184, 586, 184, 0, { dash: true })
  // the model on a rope from the reference
  s.box(14, 214, 150, 56, 4, ['*reference']).box(436, 214, 150, 56, 1, ['*model'])
  s.curve([[164, 242], [230, 268], [300, 252], [370, 268], [436, 242]], 2, { thick: true })
  s.text(300, 228, 'the KL term', { size: 19.5, c: 2 })
  s.arrow(120, 316, 40, 316, 0).text(132, 323, 'weak: free to travel far', { size: 20, anchor: 'start' })
  s.arrow(480, 354, 560, 354, 0).text(468, 361, 'strong: stays near the reference', { size: 20, anchor: 'end' })
})

// 4. before and after: what the reward did to R1-Zero
draw('d4_grow', 420, 'Before and after. At the start R1-Zero writes short answers and scores 15.6% on AIME 2024. After training with only a reward for the right answer and the right format, it writes long answers that say wait and check themselves, and scores 77.9%.', (s) => {
  const page = (x, y, w, h, n, c, wait) => {
    s.box(x, y, w, h, c, [], { r: 6 })
    for (let k = 0; k < n; k++) {
      const yy = y + 18 + k * 17, isWait = k === wait
      s.line(x + 12, yy, x + w - (k % 3 === 2 ? 40 : 14), yy, isWait ? 2 : 0, isWait ? { thick: true } : {})
    }
  }
  s.text(120, 30, 'before', { size: 22, bold: true }).text(470, 30, 'after', { size: 22, bold: true, c: 3 })
  page(60, 190, 120, 74, 3, 0, -1)
  page(410, 50, 120, 214, 11, 0, 6)
  s.text(396, 158, '"wait"', { size: 20, bold: true, c: 2, anchor: 'end' }).arrow(398, 152, 418, 168, 2)
  s.arrow(196, 226, 388, 226, 0, { thick: true })
  s.text(292, 186, 'only a reward:', { size: 19.5, c: 'q' }).text(292, 210, 'right answer + format', { size: 19.5, c: 'q' })
  s.text(120, 290, 'short answers', { size: 20 }).text(470, 290, 'long, checks itself', { size: 20 })
  s.box(40, 326, 160, 70, 0, ['*15.6%'], { size: 24 }).box(390, 326, 160, 70, 3, ['*77.9%'], { size: 24, hatch: true })
  s.text(295, 368, 'AIME 2024', { size: 20, bold: true })
})

// 5. a balance: the same 32B model, trained two ways
draw('d4_scale', 400, 'A balance for one 32B model on AIME 2024. On the left, its own reinforcement learning: 47.0. On the right, copying the answers of R1: 72.6. The right side is heavier.', (s) => {
  s.text(300, 30, 'one 32B model, two ways to train it', { size: 22, bold: true })
  s.shape([[300, 110], [270, 300], [330, 300]], 0)
  s.line(90, 96, 510, 148, 0, { thick: true }).circle(300, 122, 18, 0)
  s.line(90, 96, 90, 130, 0).line(510, 148, 510, 200, 0)
  s.box(14, 130, 200, 84, 0, ['*its own RL', '47.0'], { size: 22 })
  s.box(386, 200, 200, 84, 3, ['*copy R1', '72.6'], { size: 22, hatch: true })
  s.line(220, 300, 380, 300, 0, { thick: true })
  s.text(300, 340, 'score on AIME 2024', { size: 20, bold: true })
  s.text(300, 374, 'to spread a skill, copying wins', { size: 20, c: 3, bold: true })
})

// 6. a funnel: stage 3 of R1
draw('d4_funnel', 430, 'A funnel. At the top, many answers written by the Dev2 checkpoint. The funnel keeps only the correct and readable ones: about 600K reasoning samples. About 200K samples without reasoning join them. The result, about 800K samples, trains a fresh V3-Base.', (s) => {
  s.text(300, 30, 'many answers from Dev2', { size: 22, bold: true })
  s.shape([[90, 48], [510, 48], [372, 180], [228, 180]], 0)
  s.text(300, 96, 'keep: correct', { size: 20 }).text(300, 124, 'drop: mixed languages,', { size: 19.5, c: 'bad' }).text(300, 150, 'messy text', { size: 19.5, c: 'bad' })
  s.arrow(300, 184, 300, 214, 0, { thick: true })
  s.box(120, 220, 230, 62, 1, ['*about 600K', '~with reasoning']).text(372, 258, '+', { size: 28, bold: true }).box(394, 220, 196, 62, 4, ['*about 200K', '~no reasoning'])
  s.arrow(300, 288, 300, 318, 0, { thick: true })
  s.box(150, 324, 300, 86, 3, ['*about 800K samples', '~SFT on a fresh V3-Base'], { size: 22, hatch: true })
})

// 7. a fan: many teachers, one student
draw('d4_fan', 400, 'A fan. On the left, specialist teachers for maths, code, logic and agents, and more: more than ten in all, each trained with GRPO. Arrows from all of them meet in one student on the right, which writes its own answers.', (s) => {
  s.text(120, 30, 'teachers', { size: 22, bold: true }).text(480, 30, 'one student', { size: 22, bold: true, c: 3 })
  ;['maths', 'code', 'logic', 'agents', '\u2026'].forEach((t, k) => {
    const y = 50 + k * 62
    s.box(30, y, 180, 48, 1, [t]).arrow(214, y + 24, 384, 190 + (k - 2) * 9, 0)
  })
  s.box(390, 140, 190, 100, 3, ['*student', '~writes its own', '~answers'], { hatch: true })
  s.text(120, 384, 'more than ten, each made with GRPO', { size: 19.5, c: 'q', anchor: 'start' })
})

// 8. bars to scale: the share of post-training
draw('d4_budget', 360, 'Three bars drawn to scale: post-training as a share of the pre-training cost. V3: under 0.2%, a bar too thin to see. R1 on top of V3: about 5.5%. V3.2: more than 10%, the longest bar.', (s) => {
  const X0 = 150, PER = 38   // 38 units for one percent
  s.text(300, 30, 'post-training, as a share of pre-training', { size: 21, bold: true })
  ;[['V3', 0.2, 'under 0.2%', 0], ['R1', 5, 'about 5.5%', 1], ['V3.2', 10, 'more than 10%', 3]].forEach(([name, v, label, c], k) => {
    const y = 62 + k * 84
    s.text(X0 - 14, y + 34, name, { size: 22, bold: true, anchor: 'end' })
    s.box(X0, y + 8, Math.max(8, v * PER), 44, c, [], { r: 5, hatch: c === 3 })
    s.text(k === 2 ? X0 + 190 : X0 + Math.max(8, v * PER) + 14, k === 2 ? y + 80 : y + 37, label, { size: 20, bold: true, anchor: k === 2 ? 'middle' : 'start', c: c === 3 ? 3 : undefined })
  })
  s.arrow(X0 + 386, 256, X0 + 424, 256, 3)
  s.line(X0, 56, X0, 300, 0)
  s.text(300, 344, 'the V3.2 paper gives only "exceeding 10%"', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

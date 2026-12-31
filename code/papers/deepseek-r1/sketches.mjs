// The whiteboard sketches of the DeepSeek-R1 series: three for each page, each of a different kind inside one page.
// Every number is on the page the sketch is in.
// Usage: node code/papers/deepseek-r1/sketches.mjs   (writes results/figs_sketch.json; then run assemble.py)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// ------------------------------------------------------------------ background
draw('skb_loop', 400, 'The loop of reinforcement learning: the model writes an answer, a rule scores it, the update makes the good tries more likely, and the loop runs again. No worked answer is shown.', (s) => {
  s.box(170, 16, 260, 84, 1, ['*1  try', 'the model writes'])
  s.box(322, 236, 268, 84, 2, ['*2  score', 'right: 1, wrong: 0'])
  s.box(10, 236, 268, 84, 3, ['*3  update', 'more of the good tries'], { hatch: true })
  s.arrow(434, 66, 500, 230, 1, { bend: -40, thick: true })
  s.arrow(318, 278, 284, 278, 2, { thick: true })
  s.arrow(100, 230, 166, 66, 3, { bend: -40, thick: true })
  s.text(300, 160, 'no worked answer', { size: 20 }).text(300, 186, 'is ever shown', { size: 20 })
  s.text(300, 372, 'Thousands of rounds, one score each.', { size: 20 })
})
draw('skb_line', 430, 'The same game with 5 added to every reward. Without a baseline, a wrong answer has weight 5 and a right one 6, so both are pushed up. With a baseline of 5.14, the wrong answer has weight minus 0.14 and the right one plus 0.86.', (s) => {
  s.text(16, 32, 'every reward + 5', { size: 23, bold: true, anchor: 'start' })
  s.text(16, 72, 'no baseline', { bold: true, anchor: 'start', c: 2 }).text(584, 72, 'weight = reward', { size: 19.5, anchor: 'end', c: 'q' })
  s.line(40, 140, 566, 140, 0).head(572, 140, 0, 0)
  ;[0, 5, 6].forEach((v) => { const x = 60 + v * 80; s.line(x, 132, x, 148, 0); s.text(x, 172, String(v)) })
  s.circle(460, 140, 18, 'bad').circle(540, 140, 18, 3)
  s.text(452, 112, 'wrong +5', { size: 19.5, c: 'bad', anchor: 'end' }).text(548, 112, '+6', { size: 19.5, c: 3, anchor: 'start', bold: true })
  s.text(200, 112, 'both are pushed up', { size: 19.5 })
  s.line(16, 200, 584, 200, 0, { dash: true })
  s.text(16, 236, 'with a baseline', { bold: true, anchor: 'start', c: 3 }).text(584, 236, 'weight = reward − 5.14', { size: 19.5, anchor: 'end', c: 'q' })
  s.line(60, 320, 546, 320, 0)
  s.line(100, 312, 100, 328, 0).line(500, 312, 500, 328, 0).text(100, 354, '5').text(500, 354, '6')
  s.line(157, 286, 157, 366, 4, { dash: true }).text(157, 390, 'baseline 5.14', { size: 19.5, c: 4, anchor: 'start' })
  s.circle(100, 320, 18, 'bad').circle(500, 320, 18, 3)
  s.arrow(160, 300, 494, 300, 3, { thick: true }).text(330, 286, 'right: +0.86', { c: 3, bold: true })
  s.arrow(153, 300, 106, 300, 'bad').text(100, 286, '−0.14', { c: 'bad', size: 19.5 })
  s.text(584, 418, 'Now only the right answer goes up.', { size: 20, anchor: 'end' })
})
draw('skb_skip', 440, 'The classic recipe has four stages: pre-training, supervised fine-tuning, a reward model, and PPO with a critic. R1-Zero keeps pre-training, skips supervised fine-tuning, uses a rule for the reward and uses GRPO with no critic.', (s) => {
  const x = [14, 161, 308, 455], w = 131
  s.text(16, 32, 'the classic recipe, 2022 to 2024', { size: 22, bold: true, anchor: 'start' })
  ;[['*pre-train', '~read text'], ['*SFT', '~examples'], ['*reward', '~model'], ['*PPO', '~+ critic']].forEach((t, i) => { s.box(x[i], 52, w, 84, 0, t); if (i) s.arrow(x[i - 1] + w + 2, 94, x[i] - 3, 94, 0) })
  s.line(16, 178, 584, 178, 0, { dash: true })
  s.text(16, 222, 'R1-Zero', { size: 22, bold: true, anchor: 'start', c: 1 })
  s.box(x[0], 242, w, 84, 0, ['*pre-train', '~read text'])
  s.box(x[1], 242, w, 84, 'bad', ['*SFT', '~skipped'], { dash: true })
  s.box(x[2], 242, w, 84, 1, ['*rules', '~no model'], { hatch: true })
  s.box(x[3], 242, w, 84, 1, ['*GRPO', '~no critic'], { hatch: true })
  s.arrow(x[0] + w + 2, 284, x[1] - 3, 284, 0, { dash: true }).arrow(x[1] + w + 2, 284, x[2] - 3, 284, 0, { dash: true }).arrow(x[2] + w + 2, 284, x[3] - 3, 284, 1)
  s.text(300, 372, 'No worked answers, no learned judge, no critic.', { size: 20 })
  s.text(300, 410, 'Does it still learn to think?', { size: 21, bold: true })
})

// ------------------------------------------------------------------ part 1
draw('sk1_ways', 420, 'Two ways to teach. Supervised fine-tuning shows the worked steps and the model copies them. Reinforcement learning lets the model try, and gives a reward of 1 only when the final answer is right.', (s) => {
  s.box(14, 14, 278, 316, 0).box(308, 14, 278, 316, 1)
  s.text(153, 50, 'show the steps', { size: 23, bold: true }).text(447, 50, 'mark the result', { size: 23, bold: true, c: 1 })
  s.text(153, 78, 'supervised fine-tuning', { size: 19.5, c: 'q' }).text(447, 78, 'reinforcement learning', { size: 19.5, c: 'q' })
  s.box(34, 100, 238, 84, 0, ['16 − 3 − 4 = 9', '9 × 2 = 18'], { dash: true })
  s.arrow(153, 190, 153, 222, 0).text(153, 252, 'the model copies').text(153, 278, 'this working')
  s.box(328, 100, 238, 84, 1, ['the model tries', 'its own way'], { dash: true })
  s.arrow(447, 190, 447, 222, 1).box(352, 228, 190, 76, 3, ['*answer 18', 'reward 1'], { hatch: true })
  s.text(300, 372, 'R1-Zero got only the right side.', { size: 21, bold: true })
  s.text(300, 402, 'The steps had to come by themselves.', { size: 20 })
})
draw('sk1_time', 350, 'A timeline. 2022: chain of thought shows that written steps help. September 2024: o1 thinks for long, and its training method is secret. January 2025: R1 thinks for long, and its training method is published.', (s) => {
  const x = [102, 300, 498]
  s.line(20, 70, 572, 70, 0, { thick: true }).head(582, 70, 0, 0)
  ;['2022', 'Sept 2024', 'Jan 2025'].forEach((t, i) => { s.circle(x[i], 70, 20, [0, 2, 1][i]); s.text(x[i], 40, t, { bold: true }); s.line(x[i], 82, x[i], 112, 0) })
  s.box(10, 116, 184, 130, 0, ['*steps help', '~chain of', '~thought'])
  s.box(208, 116, 184, 130, 2, ['*o1', '~long thinking', '~method: secret'])
  s.box(406, 116, 184, 130, 1, ['*R1', '~long thinking', '~method: open'], { hatch: true })
  s.text(300, 292, 'Everyone knew that long thinking works.', { size: 20 })
  s.text(300, 322, 'R1 showed how to train it.', { size: 21, bold: true })
})
draw('sk1_vote', 470, 'One question goes to the model eight times. Four samples answer 2220 and four run out of tokens with no answer. Pass at 1 is 4 of 8, and the vote of the answers that exist says 2220.', (s) => {
  const got = [0, 0, 1, 0, 1, 1, 0, 1]
  s.box(10, 176, 122, 80, 0, ['*one', '*question'])
  got.forEach((g, i) => {
    const y = 16 + i * 50
    s.arrow(136, 216, 196, y + 20, 0)
    s.box(202, y, 168, 40, g ? 3 : 0, [g ? '2220' : 'no answer'], { dash: !g, size: g ? 20 : 19.5 })
    if (g) s.arrow(374, y + 20, 434, 216, 3)
  })
  s.box(440, 162, 150, 108, 3, ['*the vote', '2220', '~4 votes'], { hatch: true })
  s.text(300, 446, 'pass@1 = 4/8, and the vote is still right.', { size: 20, bold: true })
})

// ------------------------------------------------------------------ part 2
draw('sk2_parts', 380, 'Equation 1 cut into its four pieces. The expectation and the sum sample a group. The ratio times the advantage raises good answers and lowers bad ones. The clip and the min keep each step small. The KL term keeps the model near the reference.', (s) => {
  const x = [14, 157, 300, 443], w = 143, c = [1, 3, 2, 4]
  s.text(300, 30, 'Equation 1, piece by piece', { size: 22, bold: true })
  ;['E , 1/G Σ', 'ratio × A', 'clip , min', '− β · KL'].forEach((t, i) => { s.box(x[i], 50, w, 62, c[i], [`*${t}`], { r: 6 }); s.arrow(x[i] + w / 2, 116, x[i] + w / 2, 150, c[i]) })
  ;[['sample', 'a group', 'of G'], ['good: up', 'bad: down'], ['small', 'steps'], ['stay near', 'the start']].forEach((t, i) => t.forEach((l, k) => s.text(x[i] + w / 2, 178 + k * 26, l, { size: 20 })))
  s.box(14, 272, 572, 86, 0, ['*J: the number that training raises', '~one average over questions, answers and tokens'], { hatch: true })
})
draw('sk2_bars', 400, 'Advantages when one answer of four is right, drawn to scale. The right answer gets plus 1.732. Each of the three wrong answers gets minus 0.577. The pushes add up to zero.', (s) => {
  const x = [96, 226, 356, 486], base = 236, k = 100
  s.text(584, 32, 'rewards 1, 0, 0, 0', { size: 22, bold: true, anchor: 'end' })
  s.line(60, base, 584, base, 0, { thick: true }).text(54, base + 7, '0', { anchor: 'end' })
  s.box(x[0], base - 1.732 * k, 84, 1.732 * k, 3, [], { hatch: true, r: 6 }).text(x[0] + 42, base - 1.732 * k - 12, '+1.732', { bold: true, c: 3 })
  ;[1, 2, 3].forEach((i) => { s.box(x[i], base, 84, 0.577 * k, 'bad', [], { r: 6 }); s.text(x[i] + 42, base + 0.577 * k + 26, '−0.577', { c: 'bad' }) })
  s.text(x[0] + 42, base + 26, 'right', { size: 19.5, c: 'q' })
  ;[1, 2, 3].forEach((i) => s.text(x[i] + 42, base - 12, 'wrong', { size: 19.5, c: 'q' }))
  s.text(300, 372, 'One rare success gets the biggest push.', { size: 20 })
})
draw('sk2_scale', 400, 'A balance. On the left, two right answers with an advantage of plus 1.62 each. On the right, six wrong answers with minus 0.54 each. Two times 1.620 equals six times 0.540, so the beam is level.', (s) => {
  s.text(300, 30, 'in a group, the pushes balance', { size: 22, bold: true })
  s.line(60, 110, 540, 110, 0, { thick: true })
  s.shape([[300, 112], [272, 300], [328, 300]], 0)
  s.line(120, 110, 120, 176, 0).line(462, 110, 462, 150, 0)
  s.text(120, 88, '2 right', { bold: true, c: 3 }).text(462, 88, '6 wrong', { bold: true, c: 'bad' })
  ;[26, 124].forEach((a) => s.box(a, 180, 90, 52, 3, ['+1.62']))
  ;[0, 1, 2].forEach((i) => [0, 1].forEach((j) => s.box(338 + i * 84, 154 + j * 52, 78, 44, 'bad', ['−0.54'])))
  s.box(110, 324, 380, 56, 0, ['*2 × 1.620 = 6 × 0.540'], { hatch: true, size: 22 })
})

// ------------------------------------------------------------------ part 3
draw('sk3_grid', 400, 'The reward of one output as a two by two grid. Right answer in the tags: 2. Right answer without tags: 1. Wrong answer in the tags: 1. Wrong answer without tags: 0.', (s) => {
  s.text(300, 40, 'answer right', { bold: true }).text(488, 40, 'answer wrong', { bold: true })
  s.text(196, 116, 'in the tags', { bold: true, anchor: 'end' }).text(196, 246, 'no tags', { bold: true, anchor: 'end' })
  s.box(210, 58, 180, 116, 3, [], { hatch: true }).text(300, 128, '2', { size: 40, bold: true })
  s.box(398, 58, 180, 116, 1).text(488, 128, '1', { size: 40, bold: true })
  s.box(210, 188, 180, 116, 1).text(300, 258, '1', { size: 40, bold: true })
  s.box(398, 188, 180, 116, 'bad').text(488, 258, '0', { size: 40, bold: true })
  s.text(300, 350, 'reward = accuracy + format', { size: 22, bold: true })
  s.text(300, 380, 'Each rule pays 1 point by itself.', { size: 20 })
})
draw('sk3_curve', 400, 'Two curves against how far RL has moved the model. The score of the learned reward keeps rising. The true quality rises, reaches a peak and then falls.', (s) => {
  s.line(50, 300, 572, 300, 0).head(580, 300, 0, 0).line(50, 300, 50, 30, 0).head(50, 22, -Math.PI / 2, 0)
  s.text(315, 332, 'how far RL has moved the model', { size: 19.5, c: 'q' })
  s.curve([[60, 284], [190, 206], [320, 146], [450, 100], [560, 66]], 2, { dash: true, thick: true })
  s.curve([[60, 284], [170, 216], [270, 176], [330, 168], [400, 180], [480, 222], [556, 280]], 3, { thick: true })
  s.circle(330, 168, 16, 3)
  s.text(300, 70, 'what the learned reward says', { c: 2, bold: true, size: 19.5 })
  s.text(330, 244, 'the true quality', { c: 3, bold: true })
  s.text(300, 378, 'After the peak, the reward rises and the model gets worse.', { size: 19.5 })
})
draw('sk3_funnel', 410, 'A funnel for the maths base model before any RL. Of 32 answers, 8 are right, and only 1 is right and in the strict format.', (s) => {
  s.text(300, 30, 'the maths base model, before any RL', { size: 21, bold: true })
  s.shape([[20, 52], [580, 52], [510, 132], [90, 132]], 0).text(300, 100, '32 answers', { size: 22, bold: true })
  s.shape([[100, 150], [500, 150], [430, 230], [170, 230]], 1).text(300, 198, '8 right', { size: 22, bold: true })
  s.shape([[180, 248], [420, 248], [384, 328], [216, 328]], 3).text(300, 284, '1 right', { size: 21, bold: true }).text(300, 310, 'and tidy', { size: 21, bold: true })
  s.text(300, 372, 'RL turns that one answer into a habit.', { size: 20 })
})

// ------------------------------------------------------------------ part 4
// Part 4 sketches: a fan-out (the vote), a timeline (the training run), a funnel (the four roots).
draw('sk4_vote', 420, 'One question with the right answer 5 is sampled four times: 5, 7, 9 and 7. Pass@1 is one in four. The vote picks 7, which is wrong.', (s) => {
  s.box(150, 12, 300, 62, 0, ['*question B', '~right answer: 5'])
  const xs = [18, 166, 314, 462], a = ['5', '7', '9', '7']
  xs.forEach((x, i) => {
    s.arrow(300 + (i - 1.5) * 40, 78, x + 60, 122, 0)
    s.box(x, 128, 120, 56, i === 0 ? 3 : 'bad', [`*${a[i]}`], { size: 24 })
    if (i === 0) s.tick(x + 58, 206, 9); else s.cross(x + 60, 206, 8)
  })
  s.text(300, 250, 'four sampled answers', { size: 20, c: 'q' })
  s.box(18, 268, 270, 84, 3, ['*pass@1 = 1/4', '~one of four is right'], { hatch: true })
  s.box(312, 268, 270, 84, 'bad', ['*vote = 7', '~two agree, but wrong'], { hatch: true })
  s.text(300, 394, 'A vote can lose when wrong answers agree.', { size: 20, bold: true })
})

draw('sk4_time', 360, 'A timeline of the R1-Zero training run in the later version. It starts at 15.6 percent. The word wait shows up between steps 4,000 and 7,000. At step 8,200 the length limit doubles from 32,768 to 65,536 tokens. It ends at step 10,400 with 77.9 percent.', (s) => {
  const X = (step) => 50 + (step / 10400) * 500
  s.text(300, 30, 'the R1-Zero run, step by step', { size: 22, bold: true })
  s.text(420, 72, 'step 8,200: limit doubles', { size: 20, bold: true, c: 2 })
  s.text(420, 98, '32,768 to 65,536 tokens', { size: 19.5, c: 'q' })
  s.arrow(X(8200), 108, X(8200), 150, 2)
  s.line(X(0), 160, X(10400), 160, 0, { thick: true })
  s.line(X(4000), 160, X(7000), 160, 4, { thick: true })
  s.circle(X(4000), 160, 12, 4).circle(X(7000), 160, 12, 4)
  s.circle(X(0), 160, 18, 0).circle(X(8200), 160, 18, 2).circle(X(10400), 160, 18, 3)
  s.line(X(0), 172, 70, 204, 0, { dash: true }).line((X(4000) + X(7000)) / 2, 168, 300, 204, 4, { dash: true }).line(X(10400), 172, 530, 204, 3, { dash: true })
  s.box(10, 208, 176, 84, 0, ['*15.6%', '~at step 0'])
  s.box(196, 208, 208, 84, 4, ['*"wait" shows up', '~4,000 to 7,000'])
  s.box(414, 208, 176, 84, 3, ['*77.9%', '~at step 10,400'], { hatch: true })
  s.text(300, 336, 'The v1 curve stops near step 8,000, at 71.0%.', { size: 20 })
})

draw('sk4_roots', 440, 'For a equal to 3 the quartic has four roots: 2.3028, 1, minus 1.3028 and minus 2. Only 1 passes the test in the first equation. The four roots sum to 0, but the sum of the real solutions is 1.', (s) => {
  s.text(300, 28, 'a = 3: four roots of the quartic', { size: 22, bold: true })
  const xs = [18, 166, 314, 462], r = ['2.3028', '1', '-1.3028', '-2']
  xs.forEach((x, i) => {
    s.box(x, 44, 120, 52, i === 1 ? 3 : 'bad', [i === 1 ? `*${r[i]}` : r[i]], { size: 21 })
    s.arrow(x + 60, 100, 180 + i * 80, 128, 0)
  })
  s.shape([[50, 134], [550, 134], [372, 232], [228, 232]], 0)
  s.text(300, 168, 'test each one in', { size: 20 }).text(300, 196, 'the first equation', { size: 20 })
  s.arrow(300, 236, 300, 268, 3, { thick: true })
  s.box(214, 274, 172, 58, 3, ['*x = 1'], { hatch: true, size: 23 })
  s.text(108, 300, 'three are', { size: 20, c: 'bad' }).text(108, 326, 'false', { size: 20, c: 'bad' })
  s.text(492, 300, 'only one', { size: 20, c: 3 }).text(492, 326, 'passes', { size: 20, c: 3 })
  s.text(300, 380, 'Sum of all four roots: 0 (the trap).', { size: 20 })
  s.text(300, 410, 'Sum of the real solutions: 1.', { size: 20, bold: true })
})

// ------------------------------------------------------------------ part 5
// Part 5 sketches: bars to scale (scores by stage), a number line (the language reward), a zoom-in (which judge reads what).
draw('sk5_bars', 410, 'Bars for five models: R1-Zero, Dev1, Dev2, Dev3 and R1. AIME 2024: 77.9, 59.0, 74.0, 78.1, 79.8. IF-Eval: 46.6, 71.7, 72.0, 78.1, 83.3.', (s) => {
  const names = ['Zero', 'Dev1', 'Dev2', 'Dev3', 'R1']
  const panel = (x0, title, sub, v) => {
    s.text(x0 + 140, 28, title, { size: 22, bold: true }).text(x0 + 140, 54, sub, { size: 19.5, c: 'q' })
    s.line(x0, 292, x0 + 280, 292, 0)
    v.forEach((n, i) => {
      const x = x0 + 6 + i * 56, top = 292 - n * 2.1
      s.box(x, top, 44, n * 2.1, i === 0 ? 0 : i === 4 ? 3 : 1, [], { r: 5, hatch: i === 4 })
      s.text(x + 22, top - 8, n.toFixed(1), { size: 19.5, bold: i === 4 || i === 1 })
      s.text(x + 22, 316, names[i], { size: 19.5 })
    })
  }
  panel(8, 'AIME 2024', 'reasoning', [77.9, 59.0, 74.0, 78.1, 79.8])
  panel(312, 'IF-Eval', 'following instructions', [46.6, 71.7, 72.0, 78.1, 83.3])
  s.text(300, 356, 'Dev1 follows instructions, but reasons less.', { size: 20 })
  s.text(300, 386, 'The later stages win the reasoning back.', { size: 20, bold: true })
})

draw('sk5_line', 320, 'A number line of the language reward from 0 to 1. Chinese question with English thinking: 0.000. English question that drifts into Chinese: 0.545. Chinese thinking with two English terms: 0.857. English question with English thinking: 1.000.', (s) => {
  const X = (v) => 60 + v * 480
  s.text(300, 28, 'language reward, from 0 to 1', { size: 22, bold: true })
  s.line(X(0), 130, X(1), 130, 0, { thick: true })
  s.circle(X(0), 130, 20, 'bad').circle(X(0.545), 130, 20, 2).circle(X(0.857), 130, 20, 1).circle(X(1), 130, 20, 3)
  s.text(X(0.545), 76, 'drifts into Chinese', { size: 19.5, c: 'q' }).text(X(0.545), 106, '0.545', { size: 21, bold: true })
  s.text(592, 76, 'all English', { size: 19.5, c: 'q', anchor: 'end' }).text(592, 106, '1.000', { size: 21, bold: true, anchor: 'end', c: 3 })
  s.text(10, 168, '0.000', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.text(10, 196, 'Chinese question,', { size: 19.5, c: 'q', anchor: 'start' }).text(10, 222, 'English thinking', { size: 19.5, c: 'q', anchor: 'start' })
  s.text(X(0.857), 168, '0.857', { size: 21, bold: true })
  s.text(X(0.857), 196, 'Chinese, two', { size: 19.5, c: 'q' }).text(X(0.857), 222, 'English terms', { size: 19.5, c: 'q' })
  s.text(300, 270, 'The reward is not "prefer English".', { size: 20 })
  s.text(300, 300, 'It is "use the language of the question".', { size: 20, bold: true })
})

draw('sk5_zoom', 380, 'One answer has a long thinking part and a short summary. The harmlessness judge reads all of it. The helpfulness judge reads only the summary, drawn enlarged.', (s) => {
  s.text(300, 26, 'harmlessness judge: reads all of it', { size: 21, bold: true, c: 2 })
  s.line(14, 40, 586, 40, 2, { thick: true }).line(14, 40, 14, 52, 2, { thick: true }).line(586, 40, 586, 52, 2, { thick: true })
  s.box(14, 58, 396, 74, 4, ['*thinking', '~long, with false starts'])
  s.box(418, 58, 168, 74, 3, ['*summary'])
  s.line(418, 136, 96, 196, 3, { dash: true }).line(586, 136, 586, 196, 3, { dash: true })
  s.box(96, 200, 490, 92, 3, ['*helpfulness judge', 'reads only the summary'], { hatch: true })
  s.text(300, 332, 'The thinking is checked only for safety,', { size: 20 })
  s.text(300, 360, 'never scored for style.', { size: 20, bold: true })
})

// ------------------------------------------------------------------ part 6
// Part 6 sketches. Every number is in the text of Part 6.
draw('sk6_zoom', 424, 'One training example of 957 tokens. The 85 prompt tokens give no loss. One response token, Okay, is enlarged: its loss is 12.07. The mean of the 872 response losses is 0.927.', (s) => {
  s.text(14, 30, 'one training example: 957 tokens', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 48, 52, 56, 0, [], { r: 6 }).box(70, 48, 516, 56, 1, ['response: 872 tokens'])
  s.box(516, 53, 18, 46, 2, [], { r: 3 })
  s.text(14, 136, 'prompt: 85 tokens', { size: 20, anchor: 'start' }).text(14, 162, 'no loss here', { size: 20, bold: true, c: 'bad', anchor: 'start' })
  s.line(516, 102, 252, 194, 2, { dash: true }).line(534, 102, 584, 194, 2, { dash: true })
  s.box(250, 196, 336, 112, 2, ['*one token: "Okay"', 'loss = \u2212log(its chance)', '= 12.07'])
  s.text(14, 246, 'zoom in on', { size: 20, anchor: 'start', c: 'q' }).text(14, 272, 'one token', { size: 20, anchor: 'start', c: 'q' }).arrow(130, 252, 240, 252, 0)
  s.arrow(418, 312, 340, 348, 0, { thick: true })
  s.box(100, 352, 400, 60, 3, ['*mean of the 872 losses: 0.927'], { hatch: true })
})

draw('sk6_line', 330, 'A number line of AIME 2024 scores from 0 to 100. The 1.5B student is at 28.9, the 7B at 55.5, the 14B at 69.7 and the 32B at 72.6. Each step adds less: 26.6, then 14.2, then 2.9 points.', (s) => {
  const X = (v) => 40 + v * 5.2
  s.text(300, 30, 'AIME 2024: bigger student, higher score', { size: 22, bold: true })
  s.line(X(0), 170, X(100), 170, 0, { thick: true })
  ;[0, 50, 100].forEach((v) => s.line(X(v), 162, X(v), 178, 0).text(X(v), 204, String(v), { size: 19.5, c: 'q' }))
  ;[['1.5B', 28.9, 0], ['7B', 55.5, 0], ['14B', 69.7, -12]].forEach(([n, v, dx]) => {
    s.circle(X(v), 170, 18, 1).text(X(v) + dx, 110, n, { size: 21, bold: true }).text(X(v) + dx, 138, String(v), { size: 20 })
  })
  s.circle(X(72.6), 170, 18, 3).text(X(72.6) + 34, 212, '32B', { size: 21, bold: true, c: 3 }).text(X(72.6) + 34, 240, '72.6', { size: 20, c: 3 })
  s.text(300, 284, 'each step up in size adds less:', { size: 20 })
  s.text(300, 314, '+26.6, then +14.2, then +2.9', { size: 21, bold: true })
})

draw('sk6_balance', 400, 'A balance. On the heavy side, the 32B model that copied the answers of R1: 72.6 on AIME 2024. On the light side, the same model trained with RL alone: 47.0.', (s) => {
  s.text(300, 30, 'the same 32B model, taught two ways', { size: 22, bold: true })
  s.line(120, 156, 480, 108, 0, { thick: true })
  s.line(300, 132, 300, 318, 0, { thick: true }).shape([[262, 348], [338, 348], [300, 314]], 0)
  s.line(120, 156, 50, 200, 0).line(120, 156, 190, 200, 0)
  s.box(14, 200, 220, 88, 3, ['*copy R1\u2019s answers', 'AIME 72.6'], { hatch: true })
  s.line(480, 108, 410, 152, 0).line(480, 108, 550, 152, 0)
  s.box(374, 152, 212, 88, 2, ['*RL on its own', 'AIME 47.0'])
  s.text(300, 384, 'copying wins on every test of Table 6', { size: 20, bold: true })
})

// ------------------------------------------------------------------ part 7
// Part 7 sketches. Every number is in the text of Part 7.
draw('sk7_pairs', 392, 'Five answers: A and B are right, x, y and z are wrong. A grid of the ten possible pairs. Seven pairs hold a right answer and three do not, so pass at 2 is 0.7.', (s) => {
  s.text(14, 30, '5 answers, 2 of them right', { size: 22, bold: true, anchor: 'start' })
  ;['A', 'B', 'x', 'y', 'z'].forEach((t, k) => s.circle(40 + k * 62, 72, 44, k < 2 ? 3 : 'bad', t))
  s.text(14, 134, 'every pair you could pick:', { size: 20, anchor: 'start' })
  const P = ['A B', 'A x', 'A y', 'A z', 'B x', 'B y', 'B z', 'x y', 'x z', 'y z']
  P.forEach((t, k) => { const bad = k > 6; s.box(16 + (k % 5) * 116, 150 + Math.floor(k / 5) * 64, 104, 52, bad ? 'bad' : 3, [t], { size: 22, r: 8 }) })
  s.box(70, 300, 460, 80, 3, ['*7 of 10 pairs hold a right answer', 'pass@2 = 0.7'], { hatch: true })
})

draw('sk7_v3r1', 420, 'Before and after, from the same base model. AIME: 39.2 for DeepSeek-V3, 79.8 for DeepSeek-R1. Codeforces percentile: 58.7, then 96.3. MMLU: 88.5, then 90.8. C-SimpleQA: 68.0, then 63.7.', (s) => {
  s.text(104, 30, 'before: V3', { size: 22, bold: true }).text(496, 30, 'after: R1', { size: 22, bold: true })
  s.text(300, 30, 'same base', { size: 19.5, c: 'q' })
  ;[['AIME 2024 (maths)', '39.2', '79.8', 3], ['Codeforces percentile', '58.7', '96.3', 3], ['MMLU (knowledge)', '88.5', '90.8', 3], ['C-SimpleQA (facts)', '68.0', '63.7', 'bad']].forEach(([n, a, b, c], k) => {
    const y = 48 + k * 82
    s.text(300, y + 22, n, { size: 20 })
    s.box(14, y + 30, 180, 46, 0, [`*${a}`]).box(406, y + 30, 180, 46, c, [`*${b}`], { hatch: k === 0 })
    s.arrow(204, y + 53, 396, y + 53, c, { thick: k < 2 })
  })
  s.text(300, 404, 'the big gains: where a program checks the answer', { size: 20, bold: true })
})

draw('sk7_loop', 440, 'A loop of four boxes. Search with MCTS, keep the answers found, train the writer and the value model, and the value model guides the next search. The value model is the weak link: it cannot judge half a solution.', (s) => {
  s.box(170, 14, 260, 60, 1, ['*1 search with MCTS'])
  s.box(366, 150, 220, 76, 1, ['*2 keep the', '*answers found'])
  s.box(150, 300, 300, 76, 1, ['*3 train the writer', '*and the value model'])
  s.box(14, 150, 220, 76, 'bad', ['*4 value model', 'guides the search'])
  s.arrow(434, 50, 490, 144, 0, { bend: -24 }).arrow(490, 232, 456, 330, 0, { bend: -20 })
  s.arrow(144, 330, 110, 232, 0, { bend: -20 }).arrow(110, 144, 164, 50, 'bad', { bend: -24, dash: true })
  s.cross(300, 188, 13)
  s.text(300, 228, 'the loop', { size: 20, c: 'q' }).text(300, 254, 'does not climb', { size: 20, c: 'q' })
  s.text(300, 406, 'it cannot judge half a solution', { size: 20, bold: true, c: 'bad' })
  s.text(300, 432, 'so the search gets poor advice', { size: 20 })
})

// ------------------------------------------------------------------ part 8
// Part 8: a number line (Eq. 3), a before and after (the two runs), bars to scale (our run and R1-Zero's).
draw('sk8_curve', 400, 'A number line of rewards from 0 to 2. Two answers sit at 0, one at 1 and one at 2. The group mean is 0.75. Answers right of the mean get a positive advantage, answers left of it a negative one.', (s) => {
  const X = (r) => 70 + r * 230, y = 200
  s.text(300, 30, 'one group of 4 answers, by reward', { size: 22, bold: true })
  s.line(40, y, 560, y, 0, { thick: true })
  ;[0, 1, 2].forEach((r) => { s.line(X(r), y - 9, X(r), y + 9, 0); s.text(X(r), y + 36, String(r), { size: 21 }) })
  s.text(300, y + 64, 'reward', { size: 19.5, c: 'q' })
  s.circle(X(0) - 17, y - 26, 30, 'bad').circle(X(0) + 17, y - 26, 30, 'bad').circle(X(1), y - 26, 30, 3).circle(X(2), y - 26, 30, 3)
  s.line(X(0.75), 76, X(0.75), y + 12, 4, { dash: true, thick: true }).text(X(0.75), 64, 'mean 0.75', { c: 4, bold: true })
  s.text(X(0), 118, '-0.78', { c: 'bad', bold: true, size: 21 }).text(X(0), 144, 'each', { size: 19.5, c: 'q' })
  s.text(X(1), 144, '+0.26', { c: 3, bold: true, size: 21 })
  s.text(X(2), 144, '+1.31', { c: 3, bold: true, size: 21 })
  s.arrow(X(0.75) - 12, 300, 60, 300, 'bad', { thick: true }).arrow(X(0.75) + 12, 300, 548, 300, 3, { thick: true })
  s.text(150, 332, 'less likely', { c: 'bad', bold: true }).text(396, 332, 'more likely', { c: 3, bold: true })
  s.text(300, 380, 'advantage = distance from the mean, divided by the spread', { size: 19.5 })
})
draw('sk8_two_runs', 430, 'Before and after training on 200 held-out questions. Base model: right shape 35.5% to 98.5%, right answer 10% to 4%. Instruct model: right shape 55% to 98%, right answer 16.5% to 39.0%.', (s) => {
  s.text(232, 34, 'before', { size: 22, bold: true }).text(470, 34, 'after', { size: 22, bold: true })
  const row = (y, name, steps, c, f0, f1, a0, a1, good) => {
    s.text(16, y + 40, name, { size: 22, bold: true, anchor: 'start', c }).text(16, y + 68, steps, { size: 19.5, anchor: 'start', c: 'q' })
    s.text(16, y + 110, 'right shape', { anchor: 'start', size: 19.5 }).text(16, y + 154, 'right answer', { anchor: 'start', size: 19.5 })
    s.box(160, y + 12, 144, 164, 0).box(398, y + 12, 144, 164, c, [], { hatch: good })
    s.text(232, y + 111, f0, { size: 22 }).text(232, y + 155, a0, { size: 22 })
    s.text(470, y + 111, f1, { size: 22, bold: true }).text(470, y + 155, a1, { size: 22, bold: true })
    s.arrow(312, y + 94, 390, y + 94, c, { thick: true })
    if (good) s.tick(566, y + 148, 9); else s.cross(566, y + 148, 8)
    s.tick(566, y + 104, 9)
  }
  row(40, 'base', '35 steps', 2, '35.5%', '98.5%', '10%', '4%', false)
  s.line(16, 236, 584, 236, 0, { dash: true })
  row(240, 'Instruct', '122 steps', 3, '55%', '98%', '16.5%', '39.0%', true)
})
draw('sk8_scale', 440, 'Three pairs of bars to scale. Steps: 10,400 for R1-Zero and 122 for our run. Answers in one rollout: 8,192 and 32. Token limit: 32,768 and 300. Each of our bars is a thin line.', (s) => {
  const x0 = 16, full = 400
  s.box(360, 6, 22, 22, 1).text(392, 24, 'R1-Zero', { anchor: 'start', size: 19.5 }).box(486, 6, 22, 22, 2).text(518, 24, 'ours', { anchor: 'start', size: 19.5 })
  const pair = (y, title, big, small, bl, sl) => {
    s.text(x0, y, title, { anchor: 'start', bold: true, size: 21 })
    s.box(x0, y + 14, full, 34, 1, [], { r: 4 }).text(x0 + full + 12, y + 38, bl, { anchor: 'start', size: 21 })
    const w = Math.max(2, (full * small) / big)
    s.box(x0, y + 58, w, 34, 2, [], { r: 1 }).text(x0 + w + 12, y + 82, sl, { anchor: 'start', size: 21, bold: true, c: 2 })
  }
  pair(60, 'training steps', 10400, 122, '10,400', '122')
  pair(188, 'answers in one rollout', 8192, 32, '8,192', '32')
  pair(316, 'most new tokens in one answer', 32768, 300, '32,768', '300')
  s.text(300, 430, 'Same method. A very different scale.', { size: 20 })
})

fs.writeFileSync(new URL('./results/figs_sketch.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).length, 'sketches written')

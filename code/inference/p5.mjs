// The sketches of Part 5 (SGLang and vLLM). Every number is on the page; hit rates and waits are simulated.
// Colours: 3 green = saved work that is reused, 2 orange = must be computed, 'bad' = lost or late, 1 blue = the shared text.
// Usage: node code/inference/p5.mjs   (writes results/sketches_p5.json; then run code/sglang/assemble.py)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s5_map', 640, 'The path of this page: save the work, what it saves, a tree finds it, memory fills up, blocks find it too, and the queue. Then the choice between the two engines, and three deeper topics.', (s) => {
  const row = (i, title, sub) => {
    const y = 10 + i * 80
    s.circle(28, y + 32, 38, 0, String(i + 1)).text(196, y + 27, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 54, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 5) s.arrow(28, y + 55, 28, y + 90, 0)
    return y
  }
  let y = row(0, 'Save the work', 'notes on the handbook, not answers')
  s.box(66, y + 14, 74, 38, 3, [], { r: 6, hatch: true }).box(146, y + 14, 30, 38, 2, [], { r: 6 })
  y = row(1, 'What that saves', 'the pause, not the writing')
  s.box(66, y + 12, 108, 16, 2, [], { r: 4 }).box(66, y + 38, 20, 16, 3, [], { r: 4 })
  y = row(2, 'A tree finds it', 'SGLang: token by token')
  s.line(66, y + 33, 112, y + 33, 3, { thick: true }).line(112, y + 33, 172, y + 13, 2, { thick: true }).line(112, y + 33, 172, y + 33, 2, { thick: true }).line(112, y + 33, 172, y + 53, 2, { thick: true })
  y = row(3, 'Memory fills up', 'what to throw away first')
  s.box(66, y + 12, 108, 42, 0, [], { r: 7 }); for (let k = 0; k < 4; k++) s.box(71 + k * 25, y + 17, 20, 32, k === 3 ? 'bad' : 3, [], { r: 4, dash: k === 3 })
  y = row(4, 'Blocks find it too', 'vLLM: one fingerprint each')
  for (let k = 0; k < 3; k++) { s.box(66 + k * 40, y + 20, 28, 28, 4, [], { r: 5 }); if (k < 2) s.line(94 + k * 40, y + 34, 106 + k * 40, y + 34, 0, { thick: true }) }
  y = row(5, 'The queue', 'who runs first, and who waits')
  for (let k = 0; k < 4; k++) s.circle(78 + k * 28, y + 33, 20, [1, 1, 3, 3][k])
  s.line(10, 500, 590, 500, 0, { dash: true })
  s.box(10, 516, 580, 48, 3, ['*7  SGLang or vLLM?'], { hatch: true })
  s.box(10, 576, 184, 50, 1, ['faster JSON']).box(208, 576, 184, 50, 1, ['no idle GPU']).box(406, 576, 184, 50, 1, ['try it'])
})
draw('s5_wait', 470, 'A saved handbook of 2,048 tokens cuts the reading from 100 to 13 milliseconds. For an answer of one token the whole request is 7.6 times faster. For an answer of 200 tokens, drawn to scale, the same 87 milliseconds are a thin slice of 2.6 seconds, and the request is 1.03 times faster.', (s) => {
  // two scales: 2.6 px per ms above, 0.17 px per ms below
  const A = 2.6, B = 0.17, one = [100.4, 13.15], write = 199 * 12.71
  s.text(16, 32, 'an answer of 1 token, zoomed in', { size: 22, bold: true, anchor: 'start' })
  s.text(16, 77, 'new', { anchor: 'start', size: 19.5 }).box(100, 50, one[0] * A, 40, 2, ['100 ms'])
  s.text(16, 129, 'saved', { anchor: 'start', size: 19.5 }).box(100, 102, one[1] * A, 40, 3, []).text(146, 129, '13 ms', { anchor: 'start' })
  s.box(420, 56, 166, 78, 3, ['*7.6x', 'faster'], { hatch: true, size: 22 })
  s.line(16, 170, 584, 170, 0, { dash: true })
  s.text(16, 212, 'an answer of 200 tokens, to scale', { size: 22, bold: true, anchor: 'start' })
  ;[['new', 232, one[0], 2], ['saved', 284, one[1], 3]].forEach(([name, y, ms, c]) => {
    s.text(16, y + 27, name, { anchor: 'start', size: 19.5 }).box(100, y, Math.max(3, ms * B), 40, c, [], { r: 2 }).box(100 + ms * B + 3, y, write * B, 40, 1, ['writing: 2.5 s'])
  })
  s.box(16, 350, 230, 78, 0, ['*1.03x', 'hard to notice'], { size: 22 })
  s.text(268, 382, 'Both answers save the same', { anchor: 'start' }).text(268, 410, '87 ms of reading.', { anchor: 'start' })
  s.text(300, 460, 'orange = read all of it, green = handbook is saved', { size: 19.5, c: 'q' })
})
draw('s5_hash', 450, 'Three blocks in a row. The fingerprint of each block is made from the block and the fingerprint before it. The second request has the same first two blocks, so two fingerprints are found in the table. The third is new, so that block is computed.', (s) => {
  const row = (y, name, third) => {
    s.text(16, y + 32, name, { anchor: 'start', bold: true })
    for (let k = 0; k < 3; k++) {
      const x = 138 + k * 156, c = third && k === 2 ? 2 : 1
      s.box(x, y, 136, 50, c, [k < 2 ? `block ${k + 1}` : third ? 'its question' : 'question'])
      s.arrow(x + 68, y + 54, x + 68, y + 82, 0)
      s.box(x + 28, y + 88, 80, 42, third ? (k < 2 ? 3 : 'bad') : 4, [`*${k < 2 ? 'f' + (k + 1) : third ? 'f9' : 'f3'}`], { r: 9, hatch: third && k < 2 })
      if (k < 2) s.arrow(x + 112, y + 109, x + 180, y + 109, 0)
    }
  }
  row(14, 'request 1'); s.text(16, 130, 'prints', { anchor: 'start', size: 19.5, c: 'q' })
  s.line(16, 172, 584, 172, 0, { dash: true })
  row(196, 'request 2', true); s.text(16, 312, 'prints', { anchor: 'start', size: 19.5, c: 'q' })
  s.text(284, 366, 'both found: reuse', { bold: true, c: 3 }).text(518, 366, 'new: compute', { bold: true, c: 'bad' })
  s.text(300, 424, 'f2 is made from block 2 and f1, so it stands for both.', { size: 20 })
})
draw('s5_reuse', 380, 'With the handbook first, the second request reuses it and computes only its question. With the question first, the second request must compute everything again.', (s) => {
  s.text(16, 32, 'handbook first', { size: 23, bold: true, anchor: 'start', c: 3 }).tick(206, 24, 10)
  s.text(16, 80, 'request 1', { anchor: 'start', size: 19.5 }).box(116, 50, 330, 48, 2, ['instructions + handbook']).box(454, 50, 132, 48, 2, ['question 1'])
  s.text(16, 146, 'request 2', { anchor: 'start', size: 19.5 }).box(116, 116, 330, 48, 3, ['*already saved'], { hatch: true }).box(454, 116, 132, 48, 2, ['question 2'])
  s.line(16, 192, 584, 192, 0, { dash: true })
  s.text(16, 232, 'question first', { size: 23, bold: true, anchor: 'start', c: 'bad' }).cross(206, 225, 9)
  s.text(16, 280, 'request 1', { anchor: 'start', size: 19.5 }).box(116, 250, 132, 48, 2, ['question 1']).box(256, 250, 330, 48, 2, ['instructions + handbook'])
  s.text(16, 346, 'request 2', { anchor: 'start', size: 19.5 }).box(116, 316, 132, 48, 2, ['question 2']).box(256, 316, 330, 48, 2, ['*all of it again'])
  s.text(584, 32, 'orange = compute', { size: 19.5, anchor: 'end', c: 2 })
})
draw('s5_tree', 470, 'A tree of prompts. The instructions, 512 tokens, are stored once at the top. Four handbook sections of 1,536 tokens hang below them, and 32 questions of 64 tokens hang below the sections. The total is 8,704 token slots, against 67,584 without sharing.', (s) => {
  s.box(180, 16, 240, 72, 1, ['*instructions', '512 tokens, once'])
  const x = [14, 162, 310, 458]
  x.forEach((a, i) => {
    s.arrow(222 + i * 52, 94, a + 64, 142, 0)
    s.box(a, 148, 128, 72, 1, [`*section ${i + 1}`, '1,536'])
    s.line(a + 64, 222, a + 64, 242, 0).line(a + 8, 242, a + 120, 242, 0)
    for (let k = 0; k < 8; k++) { const b = a + 8 + k * 16; s.line(b, 242, b, 260, 0); s.box(b - 6, 262, 12, 34, 2, [], { r: 4 }) }
  })
  s.text(300, 332, '32 questions, 64 tokens each', { c: 2 })
  s.box(14, 358, 278, 92, 'bad', ['a copy for everyone', '*67,584 slots']).box(308, 358, 278, 92, 3, ['one tree', '*8,704 slots'], { hatch: true })
})
draw('s5_evict', 500, 'An example: a handbook section of 1,536 saved tokens, and a new request that needs 128 slots. Whole-leaf eviction loses all 1,536 tokens. Dropping two blocks of 64 from the end keeps 1,408. Below, separate results of a simulation of 600 requests with room for 4,096 tokens: hit rate 52.5 percent for whole leaves and 57.0 percent for blocks of 64.', (s) => {
  const W = 24, x = (k) => 16 + k * W
  s.text(16, 32, 'example: a request needs 128 more slots', { size: 21, bold: true, anchor: 'start' })
  s.text(16, 74, 'drop the whole leaf (SGLang)', { anchor: 'start', bold: true, c: 'bad' })
  s.box(16, 88, W * 23.6, 46, 'bad', ['all 1,536 tokens of the section are lost'], { r: 6, dash: true })
  s.text(16, 174, 'drop blocks from the end (vLLM)', { anchor: 'start', bold: true, c: 3 })
  s.box(16, 188, W * 22 - 6, 46, 3, ['1,408 tokens are still there'], { r: 6 })
  for (const k of [22, 23]) { s.box(x(k), 188, W - 5, 46, 'bad', [], { r: 4, dash: true }); s.cross(x(k) + W / 2 - 2, 211, 6) }
  s.text(584, 262, '2 blocks of 64', { anchor: 'end', size: 19.5, c: 'q' })
  s.line(16, 290, 584, 290, 0, { dash: true })
  s.text(16, 328, 'simulated: 600 requests, room for 4,096', { size: 21, bold: true, anchor: 'start' })
  s.box(16, 346, 278, 82, 'bad', ['whole leaves', '*52.5% hit rate']).box(308, 346, 278, 82, 3, ['blocks of 64', '*57.0% hit rate'])
  s.text(300, 474, 'With room for 32,768, both reach 95% or more.', { size: 20 })
})
draw('s5_slots', 520, 'Ten slots of memory. The handbook always fills six. Questions 1 and 2 fill the other four. Question 3 takes the two slots of question 1, which was used least recently. Question 2 comes back and is found whole. Question 1 comes back too late and is computed again, in the slots of question 3.', (s) => {
  s.text(16, 34, 'room for ten tokens', { size: 22, bold: true, anchor: 'start' })
  ;[['question 1', ['20', '21'], null, 'n-'], ['question 2', ['20', '21'], ['30', '31'], '-n'], ['question 3', ['40', '41'], ['30', '31'], 'n-'], ['question 2 again', ['40', '41'], ['30', '31'], '-h'], ['question 1 again', ['20', '21'], ['30', '31'], 'n-']].forEach(([name, a, b, how], i) => {
    const y = 56 + i * 82
    s.text(16, y + 32, name, { anchor: 'start', size: 19.5, bold: true }).box(176, y, 176, 50, i ? 3 : 2, ['handbook: 6'])
    ;[a, b].forEach((q, j) => {
      const X = 360 + j * 116, now = how[j]
      if (!q) { s.box(X, y, 108, 50, 0, ['free'], { dash: true }); return }
      s.box(X, y, 108, 50, now === 'n' ? 2 : now === 'h' ? 3 : 0, [`${now === '-' ? '' : '*'}${q[0]}  ${q[1]}`])
    })
  })
  s.text(300, 500, 'orange = computed now, green = reused, grey = just kept', { size: 19.5, c: 'q' })
})
draw('s5_order', 510, 'Two simulated runs. First run, 32 questions that all wait: arrival order goes A, B, C, D and again, with a mean wait of 1,366 milliseconds; grouped order runs 8 of A, then 8 of B, C and D, with a mean wait of 421. Second run, 60 questions about A and one about D: in arrival order D runs after three A questions and waits 187 milliseconds; grouped, it runs after all 60 and waits 987. Both orders of the second run finish together.', (s) => {
  const row = (y, name, parts, right, c) => {
    let x = 104
    s.text(16, y + 31, name, { anchor: 'start' })
    for (const [t, w] of parts) { const k = { A: 1, B: 2, C: 3, D: 4 }[t[0]] ?? 0; if (k) s.box(x, y, w, 46, k, [`*${t}`], { r: 7 }); else s.text(x + w / 2, y + 31, t, { bold: true }); x += w + 6 }
    s.text(584, y + 31, right, { anchor: 'end', bold: true, size: 21, c })
  }
  s.text(16, 32, 'run 1: 32 questions wait', { size: 22, bold: true, anchor: 'start', c: 3 })
  row(48, 'arrival', [['A', 36], ['B', 36], ['C', 36], ['D', 36], ['A', 36], ['B', 36], ['...', 34]], '1,366 ms')
  row(108, 'grouped', [['A x8', 74], ['B x8', 74], ['C x8', 74], ['D x8', 74]], '421 ms', 3)
  s.text(584, 184, 'mean wait', { anchor: 'end', size: 19.5, c: 'q' })
  s.line(16, 206, 584, 206, 0, { dash: true })
  s.text(16, 246, 'run 2: 60 about A, one about D', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  row(262, 'arrival', [['A x3', 60], ['D', 40], ['A x57', 212]], '187 ms')
  row(322, 'grouped', [['A x60', 278], ['D', 40]], '987 ms', 'bad')
  s.text(584, 398, 'wait of D', { anchor: 'end', size: 19.5, c: 'q' })
  s.box(16, 420, 570, 70, 0, ['Run 2 finishes at the same time in both orders.', 'Only the waiting moves.'])
})
fs.writeFileSync(new URL('./results/sketches_p5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches of part 5')

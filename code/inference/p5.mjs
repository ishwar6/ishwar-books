// The sketches of Part 5 (SGLang and vLLM). Every number is on the page; hit rates and waits are simulated.
// Colours: 3 green = saved work that is reused, 2 orange = must be computed, 'bad' = lost or late, 1 blue = the shared text.
// Usage: node code/inference/p5.mjs   (writes results/sketches_p5.json; then run code/sglang/assemble.py)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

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
draw('s5_evict', 440, 'Memory is short and a long handbook section must make room. Whole-leaf eviction drops all of it, and the simulated hit rate is 52.5 percent. Dropping blocks from the end keeps the start, and the simulated hit rate is 58.0 percent.', (s) => {
  const row = (y, keep) => { for (let k = 0; k < 8; k++) { const a = 16 + k * 50; if (k < keep) s.box(a, y, 44, 50, 3, [], { r: 6, hatch: true }); else { s.box(a, y, 44, 50, 'bad', [], { r: 6, dash: true }); s.cross(a + 22, y + 25, 8) } } }
  s.text(16, 32, 'simulated: a handbook section must make room', { size: 21, bold: true, anchor: 'start' })
  s.text(16, 82, 'drop the whole leaf (SGLang)', { anchor: 'start', bold: true, c: 'bad' }); row(98, 0)
  s.text(16, 178, 'the start is lost too', { anchor: 'start', size: 19.5, c: 'q' })
  s.line(16, 208, 584, 208, 0, { dash: true })
  s.text(16, 248, 'drop blocks from the end (vLLM)', { anchor: 'start', bold: true, c: 3 }); row(264, 6)
  s.text(16, 344, 'the start is still there to reuse', { anchor: 'start', size: 19.5, c: 'q' })
  s.box(438, 82, 148, 82, 'bad', ['*52.5%', 'hit rate'], { size: 21 }).box(438, 248, 148, 82, 3, ['*58.0%', 'hit rate'], { size: 21 })
  s.box(16, 370, 570, 54, 0, ['with enough memory, both reach about 96%'])
})
draw('s5_order', 470, 'Two sides of cache-aware order. Gain: running questions about the same handbook together cuts the mean wait from 1,366 to 421 milliseconds. Price: one question about another handbook waits 987 milliseconds instead of 187.', (s) => {
  const q = (y, t) => [...t].forEach((l, i) => s.box(150 + i * 54, y, 46, 46, { A: 1, B: 2, C: 3, D: 4 }[l], [`*${l}`], { r: 7 }))
  s.text(16, 32, 'the gain: fewer rebuilds', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.text(16, 80, 'arrival', { anchor: 'start' }); q(50, 'ABCDAB'); s.text(584, 80, '1,366 ms', { anchor: 'end', bold: true, size: 21 })
  s.text(16, 140, 'grouped', { anchor: 'start' }); q(110, 'AABBCD'); s.text(584, 140, '421 ms', { anchor: 'end', bold: true, size: 21, c: 3 })
  s.text(584, 188, 'mean wait', { anchor: 'end', size: 19.5, c: 'q' })
  s.line(16, 212, 584, 212, 0, { dash: true })
  s.text(16, 252, 'the price: one request waits', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.text(16, 300, 'arrival', { anchor: 'start' }); q(270, 'AADAAA'); s.text(584, 300, '187 ms', { anchor: 'end', bold: true, size: 21 })
  s.text(16, 360, 'grouped', { anchor: 'start' }); q(330, 'AAAAAD'); s.text(584, 360, '987 ms', { anchor: 'end', bold: true, size: 21, c: 'bad' })
  s.text(584, 408, 'wait of D', { anchor: 'end', size: 19.5, c: 'q' })
  s.text(300, 452, 'Each letter is a question about that handbook.')
})
draw('s5_engines', 480, 'Both engines reuse shared beginnings by default. SGLang matches token by token, drops a whole leaf and can sort the queue by cached prefix. vLLM matches blocks of 16 tokens, drops blocks from the end and runs the queue by arrival or priority.', (s) => {
  s.box(14, 14, 572, 60, 3, ['*both reuse shared beginnings, by default'], { hatch: true, size: 21 })
  s.text(190, 114, 'SGLang', { size: 24, bold: true, c: 4 }).text(464, 114, 'vLLM', { size: 24, bold: true, c: 1 })
  ;[['finds', 'token by token', 'in a tree', 'blocks of 16', 'by their hash'], ['drops', 'a whole leaf', 'at once', 'one block at a time,', 'from the end'], ['orders', 'by arrival, or by', 'longest saved start', 'by arrival', 'or by priority']].forEach(([k, a, b, c, d], i) => {
    const y = 132 + i * 88
    s.box(92, y, 240, 76, 4, [a, b]).box(346, y, 240, 76, 1, [c, d]).text(14, y + 45, k, { anchor: 'start', bold: true })
  })
  s.box(14, 408, 572, 58, 2, ['*so: test both on your own requests'], { size: 21 })
})
fs.writeFileSync(new URL('./results/sketches_p5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches of part 5')

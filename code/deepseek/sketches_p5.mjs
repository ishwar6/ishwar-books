// The whiteboard sketches of DeepSeek Part 5 (sparse attention: NSA, DSA, V3.2). Every number is on the page the sketch is in.
// Usage: node code/deepseek/sketches_p5.mjs   (writes results/sketches_p5.json; build.sh runs it before the assembler)
// Colours: blue = the earlier tokens, orange = the indexer, green = what is kept or gained, violet = the 128 heads, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// kind: a path of the page
draw('d5_map', 540, 'The path of the page. One: why a long context costs so much. Two: most tokens hardly matter. Three: a small indexer scores every token. Four: only the best 2,048 are read. Five: what it saves. Then four deeper sections: NSA, the training of the indexer, our own test, and V3.2 with Speciale.', (s) => {
  const row = (i, title, sub) => {
    const y = 8 + i * 72
    s.circle(30, y + 30, 38, i === 3 ? 3 : 0, String(i + 1)).text(64, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(64, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(30, y + 52, 30, y + 80, 0)
  }
  row(0, 'Why a long context costs so much', 'the pairs grow with the square')
  row(1, 'Most tokens hardly matter', 'so do not read all of them')
  row(2, 'A small indexer scores every token', 'cheap, but it looks at everything')
  row(3, 'Only the best 2,048 are read', 'by all 128 heads')
  row(4, 'What it saves, and what it does not', 'work and reads, not storage')
  s.line(10, 376, 590, 376, 0, { dash: true })
  s.text(10, 408, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 422, 284, 48, 1, ['*NSA, the parent']).box(306, 422, 284, 48, 2, ['*teaching the indexer'])
  s.box(10, 480, 284, 48, 3, ['*our own test']).box(306, 480, 284, 48, 4, ['*V3.2 and Speciale'])
})

// kind: bars drawn to scale (520 units = 2,227 billion FLOPs)
draw('d5_bars', 350, 'Three bars to scale, for one new token at 128K tokens of context. Full attention: 2,227 billion FLOPs. Attention with DSA: 166 billion. The rest of the model: 74 billion.', (s) => {
  s.text(14, 30, 'one new token, at 128K of context', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 72, 'full attention', { size: 20, anchor: 'start' })
  s.box(14, 82, 520, 44, 'bad', ['*2,227 billion FLOPs'])
  s.text(14, 164, 'attention with DSA', { size: 20, anchor: 'start' })
  s.box(14, 174, 39, 44, 3, [], { hatch: true, r: 6 }).text(66, 203, '166 billion', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.text(14, 256, 'the rest of the model', { size: 20, anchor: 'start' })
  s.box(14, 266, 17, 44, 0, [], { r: 4 }).text(44, 295, '74 billion', { size: 21, bold: true, anchor: 'start' })
  s.text(586, 338, 'bars to scale', { size: 19.5, c: 'q', anchor: 'end' })
})

// kind: a grid with a few cells marked (the worked example of the index score)
draw('d5_votes', 390, 'The worked example as a grid. Head 1 with weight 2 gives token A 3, token B 0 and token C 1. Head 2 with weight 1 gives A 0 after ReLU, B 2 and C 1. The scores are 6, 2 and 3. With k = 2, tokens A and C are kept and B is dropped.', (s) => {
  const X = [262, 392, 522]
  s.text(14, 30, 'two heads vote, k = 2', { size: 22, bold: true, anchor: 'start' })
  ;['token A', 'token B', 'token C'].forEach((t, k) => s.text(X[k], 72, t, { size: 21, bold: true }))
  s.text(14, 112, 'head 1', { size: 20, anchor: 'start' }).text(14, 136, 'weight 2', { size: 19.5, c: 'q', anchor: 'start' })
  s.text(14, 180, 'head 2', { size: 20, anchor: 'start' }).text(14, 204, 'weight 1', { size: 19.5, c: 'q', anchor: 'start' })
  ;['3', '0', '1'].forEach((t, k) => s.box(X[k] - 56, 92, 112, 50, 1, [t]))
  ;['\u22121 \u2192 0', '2', '1'].forEach((t, k) => s.box(X[k] - 56, 160, 112, 50, 1, [t]))
  s.line(14, 228, 586, 228, 0, { dash: true })
  s.text(14, 272, 'score', { size: 21, bold: true, anchor: 'start' })
  ;['6', '2', '3'].forEach((t, k) => s.box(X[k] - 56, 242, 112, 50, k === 1 ? 0 : 3, [`*${t}`], { hatch: k !== 1 }))
  s.tick(X[0] - 4, 318).cross(X[1], 318).tick(X[2] - 4, 318)
  s.text(X[0], 358, 'kept', { size: 20, c: 3, bold: true }).text(X[1], 358, 'dropped', { size: 20, c: 'bad', bold: true }).text(X[2], 358, 'kept', { size: 20, c: 3, bold: true })
})

// kind: a funnel
draw('d5_funnel', 430, 'A funnel. At the top, 131,072 earlier tokens. The indexer gives each one a quick score. At the narrow end, the best 2,048 remain, 1.56% of the tokens, from any place in the text. The 128 heads read only these.', (s) => {
  s.box(30, 12, 540, 52, 1, ['*131,072 earlier tokens'])
  s.shape([[30, 78], [570, 78], [372, 236], [228, 236]], 2)
  s.text(300, 124, 'the indexer gives each one', { size: 21, bold: true }).text(300, 152, 'a quick score', { size: 21, bold: true })
  s.arrow(300, 240, 300, 268, 0, { thick: true })
  s.box(196, 272, 208, 56, 3, ['*the best 2,048'], { hatch: true })
  s.text(96, 292, 'from any place', { size: 19.5, c: 'q' }).text(96, 318, 'in the text', { size: 19.5, c: 'q' })
  s.text(504, 292, '1.56% of', { size: 19.5, c: 'q' }).text(504, 318, 'the tokens', { size: 19.5, c: 'q' })
  s.arrow(300, 332, 300, 360, 0, { thick: true })
  s.box(120, 364, 360, 54, 4, ['*128 heads read only these'])
})

// kind: a number line (0 to 12,000 tokens, 520 units)
draw('d5_line', 300, 'A number line of the position of a token in a prompt. Up to 2,048, which is k, there is nothing to select. By our count the masked full pass is cheaper up to 6,963 tokens and the sparse pass after it. From 8,704 tokens a token costs less than on V3.1-Terminus.', (s) => {
  const x = (L) => 30 + (L / 12000) * 520
  s.text(14, 30, 'one token of a prompt: which way is cheaper?', { size: 21, bold: true, anchor: 'start' })
  s.text((x(0) + x(6963)) / 2, 108, 'masked full pass', { size: 20, c: 1, bold: true }).text((x(6963) + 580) / 2, 108, 'sparse pass', { size: 20, c: 3, bold: true })
  s.line(x(0), 142, x(6963), 142, 1, { thick: true }).arrow(x(6963), 142, 580, 142, 3, { thick: true })
  ;[0, 2048, 6963, 8704].forEach((L) => s.line(x(L), 128, x(L), 156, 0, { thick: true }))
  s.text(x(0), 186, '0', { size: 20 }).text(x(2048), 186, '2,048', { size: 20, bold: true }).text(x(6963) - 10, 186, '6,963', { size: 20, bold: true }).text(x(8704) + 14, 186, '8,704', { size: 20, bold: true })
  s.text(x(2048), 212, 'this is k', { size: 19.5, c: 'q' }).text(x(6963) - 14, 212, 'switch', { size: 19.5, c: 'q' })
  s.arrow(x(8704) + 14, 196, x(8704) + 40, 240, 0).text(x(8704) + 40, 264, 'cheaper than V3.1 from here', { size: 19.5, c: 'q' })
})

// kind: before and after
draw('d5_swap', 350, 'Before and after, both in the FP8 format. Without the indexer the model stores 40,016 bytes for each token and reads 5,245 MB for one new token at 128K. With DSA it stores 48,068 bytes, 20% more, and reads 1,137 MB, 4.6 times less.', (s) => {
  s.text(250, 30, 'no indexer', { size: 21, bold: true }).text(470, 30, 'with DSA', { size: 21, bold: true })
  s.text(14, 84, 'stored for', { size: 20, anchor: 'start' }).text(14, 110, 'each token', { size: 20, anchor: 'start' })
  s.box(172, 56, 156, 68, 0, ['*40,016', '~bytes']).arrow(334, 90, 386, 90, 0).box(392, 56, 156, 68, 'bad', ['*48,068', '~bytes'])
  s.text(470, 150, '20% more', { size: 20, c: 'bad', bold: true })
  s.text(14, 204, 'read for one', { size: 20, anchor: 'start' }).text(14, 230, 'new token', { size: 20, anchor: 'start' }).text(14, 256, 'at 128K', { size: 20, anchor: 'start' })
  s.box(172, 190, 156, 68, 0, ['*5,245', '~MB']).arrow(334, 224, 386, 224, 0).box(392, 190, 156, 68, 3, ['*1,137', '~MB'], { hatch: true })
  s.text(470, 284, '4.6 times less', { size: 20, c: 3, bold: true })
  s.text(300, 332, 'Same FP8 format: less reading, more storage.', { size: 21, bold: true })
})

// kind: paired columns, to scale (200 units = a share of 1), with a push for each pair
draw('d5_teach', 400, 'Three pairs of columns to scale. Token 1: the teacher gives 0.7 and the indexer 0.5, so the score is pushed up. Token 2: 0.2 against 0.3, pushed down. Token 3: 0.1 against 0.2, pushed down.', (s) => {
  s.text(14, 30, 'the share of each token', { size: 22, bold: true, anchor: 'start' })
  s.box(330, 12, 26, 24, 4, [], { r: 4 }).text(364, 32, 'teacher', { size: 20, anchor: 'start' }).box(462, 12, 26, 24, 2, [], { r: 4 }).text(496, 32, 'indexer', { size: 20, anchor: 'start' })
  ;[[0.7, 0.5], [0.2, 0.3], [0.1, 0.2]].forEach(([p, q], k) => {
    const x = 34 + k * 192, y = 270, h = 240
    s.box(x, y - p * h, 62, p * h, 4, [], { r: 4 }).box(x + 72, y - q * h, 62, q * h, 2, [], { r: 4 })
    s.text(x + 31, y - p * h - 10, String(p), { size: 20, bold: true }).text(x + 103, y - q * h - 10, String(q), { size: 20, bold: true })
    s.text(x + 67, 300, `token ${k + 1}`, { size: 20 })
    const up = p > q
    s.arrow(x + 10, up ? 372 : 330, x + 10, up ? 330 : 372, up ? 3 : 'bad', { thick: true }).text(x + 26, 358, up ? 'push up' : 'push down', { size: 20, bold: true, c: up ? 3 : 'bad', anchor: 'start' })
  })
  s.line(14, 270, 586, 270, 0)
})

// kind: a tree, or fan-out (the three branches of NSA)
draw('d5_fan', 380, 'A fan-out. One query looks at the past through three branches: summaries of blocks, 16 whole blocks, and the last 512 tokens. Each branch has a gate between 0 and 1, and the gated outputs are added into one output.', (s) => {
  s.box(14, 150, 110, 64, 2, ['*query'])
  ;[['*summaries', '~of blocks', 1], ['*16 whole', '~blocks', 3], ['*the last', '~512 tokens', 4]].forEach(([a, b, c], k) => {
    const y = 30 + k * 118
    s.arrow(128, 182, 196, y + 34, 0).box(202, y, 170, 68, c, [a, b]).arrow(376, y + 34, 414, y + 34, 0).circle(440, y + 34, 44, 0, 'g').arrow(466, y + 34, 500, 182 + (k - 1) * 14, 0)
  })
  s.box(504, 150, 84, 64, 0, ['*one', '*output'], { hatch: true })
  s.text(440, 368, 'g: a gate, 0 to 1', { size: 19.5, c: 'q' })
})

// kind: a timeline
draw('d5_time', 300, 'A timeline. February 2025: the NSA paper. September 2025: V3.2-Exp, the first model with DSA. December 2025: V3.2 and Speciale. April 2026: V4, which still uses DSA.', (s) => {
  s.arrow(20, 150, 584, 150, 0, { thick: true })
  ;[[80, 'Feb 2025', 'NSA paper', '', 1, 0], [230, 'Sep 2025', 'V3.2-Exp', 'first DSA', 3, 1], [380, 'Dec 2025', 'V3.2 and', 'Speciale', 3, 0], [520, 'Apr 2026', 'V4 keeps', 'DSA', 4, 1]].forEach(([x, d, a, b, c, up]) => {
    s.circle(x, 150, 22, c)
    if (up) s.text(x, 60, d, { size: 20, bold: true }).text(x, 88, a, { size: 20 }).text(x, 114, b, { size: 20 })
    else s.text(x, 196, d, { size: 20, bold: true }).text(x, 224, a, { size: 20 }).text(x, 250, b, { size: 20 })
  })
  s.text(155, 136, '7 months', { size: 19.5, c: 'q' })
})

fs.writeFileSync(new URL('./results/sketches_p5.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

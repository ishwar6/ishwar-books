// The sketches of Part 4 (speculative decoding). Every number and every guessed word is on the page.
// Usage: node code/inference/p4.mjs   (writes results/sketches_p4.json; then run p4_assemble.py)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s4_map', 552, 'The path of the page: checking is cheap, draft then verify, what stays the same, how many guesses, what it buys. Then go deeper: prompt lookup, better drafters, vLLM settings.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 84
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 58, 28, y + 94, 0)
    return y
  }
  let y = row(0, 'Checking is cheap', 'many tokens in one pass')
  for (let k = 0; k < 4; k++) s.box(66 + k * 28, y + 22, 22, 24, 1, [], { r: 4 })
  y = row(1, 'Draft, then verify', 'small model guesses, big one checks')
  s.box(66, y + 18, 34, 34, 2, [], { r: 6 }).arrow(104, y + 35, 124, y + 35, 0).box(128, y + 8, 50, 52, 1, [], { r: 7 })
  y = row(2, 'What stays the same', 'the text, or the chance of each word')
  s.box(66, y + 22, 40, 26, 3, [], { r: 5 }).box(138, y + 22, 40, 26, 3, [], { r: 5 }).line(114, y + 30, 130, y + 30, 0, { thick: true }).line(114, y + 40, 130, y + 40, 0, { thick: true })
  y = row(3, 'How many guesses', 'when a round pays for itself')
  for (let k = 0; k < 5; k++) { const h = [14, 25, 32, 36, 38][k]; s.box(68 + k * 22, y + 56 - h, 16, h, 2, [], { r: 3 }) }
  y = row(4, 'What it buys', 'measured on four kinds of text')
  s.line(66, y + 58, 178, y + 58, 0).box(76, y + 14, 34, 42, 3, [], { r: 4 }).box(132, y + 38, 34, 18, 'bad', [], { r: 4 })
  s.line(10, 442, 590, 442, 0, { dash: true })
  s.text(10, 474, 'go deeper', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 488, 184, 54, 1, ['*prompt lookup']).box(208, 488, 184, 54, 1, ['*better drafters']).box(406, 488, 184, 54, 1, ['*vLLM settings'])
})
draw('s4_round', 462, 'One round. The small model guesses four words: food, cold, by, utilizing. The big model checks all four in one pass. It keeps food and cold, corrects by to through, and drops utilizing. The result is three words from one pass.', (s) => {
  const x = [16, 162, 308, 454], w = 130
  s.text(16, 32, '1  the small model guesses, word by word', { size: 21, bold: true, anchor: 'start', c: 2 })
  ;['food', 'cold', 'by', 'utilizing'].forEach((t, i) => { s.box(x[i], 50, w, 54, 2, [`*${t}`]); s.arrow(x[i] + 65, 110, x[i] + 65, 162, 2) })
  s.box(16, 168, 568, 86, 1, ['*2  the big model checks all four', 'one pass'], { size: 21 })
  x.forEach((a, i) => { const y = 290; if (i < 2) s.tick(a + 65, y, 11); else if (i === 2) s.cross(a + 65, y, 10); else s.line(a + 50, y, a + 80, y, 0, { thick: true }) })
  s.box(x[0], 322, w, 54, 3, ['*food'], { hatch: true }).box(x[1], 322, w, 54, 3, ['*cold'], { hatch: true }).box(x[2], 322, w, 54, 1, ['*through'], { hatch: true }).box(x[3], 322, w, 54, 0, ['~utilizing'], { dash: true })
  s.text(x[0] + 65, 404, 'kept').text(x[1] + 65, 404, 'kept').text(x[2] + 65, 404, 'corrected', { c: 1 }).text(x[3] + 65, 404, 'dropped', { c: 'q', size: 19.5 })
  s.text(16, 446, '3  three new words, for one pass', { size: 21, bold: true, anchor: 'start', c: 3 })
})
draw('s4_sample', 560, 'Six words. The draft proposes a, one and our too often: 0.15, 0.12 and 0.01 are cut, 0.28 together. It proposes the, this and my too rarely: 0.25, 0.02 and 0.01 are added, 0.28 together.', (s) => {
  const u = 700, x = 82, bar = (w, q, p, y) => {
    const keep = Math.min(p, q), d = Math.abs(p - q), h = 38, big = d > 0.05
    s.text(14, y + 27, w, { size: 22, bold: true, anchor: 'start' })
    s.box(x, y, keep * u, h, 3, keep > 0.07 ? [`*${keep.toFixed(2)}`] : [], { r: 5 })
    s.box(x + keep * u + 3, y, Math.max(8, d * u - 3), h, q > p ? 'bad' : 1, big ? [`*${d.toFixed(2)}`] : [], { r: big ? 5 : 3, hatch: w === 'the' })
    s.text(x + Math.max(p, q) * u + 16, y + 27, q > p ? `${big ? '' : d.toFixed(2) + ' '}cut` : `${big ? '' : d.toFixed(2) + ' '}added`, { anchor: 'start', bold: true, c: q > p ? 'bad' : 1 })
  }
  s.text(14, 30, 'proposed too often: cut', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  bar('a', .4, .25, 46); bar('one', .2, .08, 94); bar('our', .05, .04, 142)
  s.arrow(300, 190, 300, 218, 0).box(120, 224, 360, 62, 0, ['*0.15 + 0.12 + 0.01 = 0.28'], { size: 21 }).arrow(300, 292, 300, 320, 0)
  s.text(14, 350, 'proposed too rarely: filled up', { size: 21, bold: true, anchor: 'start', c: 1 })
  bar('the', .2, .45, 366); bar('this', .1, .12, 414); bar('my', .05, .06, 462)
  s.text(14, 540, 'green: kept as proposed', { anchor: 'start', c: 3, bold: true })
})
draw('s4_cost', 386, 'Time, to scale. Plain decoding: three steps of 30.9 ms. One round with four guesses: four draft steps of 9.9 ms and one check of 33.7 ms, 73.3 ms together, as long as 2.4 plain steps.', (s) => {
  const u = 5.9, x = 14
  s.text(x, 30, 'plain: one token each', { size: 22, bold: true, anchor: 'start', c: 1 })
  for (let k = 0; k < 3; k++) s.box(x + k * 30.9 * u, 48, 30.9 * u - 6, 62, 1, k < 2 ? ['*30.9 ms'] : [], { r: 7 })
  s.text(x, 160, 'one round: four guesses, one check', { size: 22, bold: true, anchor: 'start', c: 2 })
  for (let k = 0; k < 4; k++) s.box(x + k * 9.9 * u, 178, 9.9 * u - 5, 62, 2, ['*9.9'], { r: 7 })
  s.box(x + 39.6 * u, 178, 33.7 * u - 5, 62, 1, ['*33.7 ms'], { r: 7 })
  const end = x + 73.3 * u - 3
  s.line(end, 40, end, 262, 'bad', { dash: true })
  s.text(end + 8, 216, '73.3 ms', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  s.box(x, 286, 572, 84, 3, ['*as long as 2.4 plain steps:', 'it must give more than 2.4 tokens'], { size: 21, hatch: true })
})
draw('s4_lookup', 404, 'The answer has reached: the old harbour. The same words are in the prompt, followed by: town sleeps in winter. These four words become the guesses.', (s) => {
  s.text(16, 32, 'the prompt', { size: 21, bold: true, anchor: 'start' })
  s.box(16, 48, 130, 52, 1, ['*the old'], { r: 8 }).box(154, 48, 110, 52, 1, ['*harbour'], { r: 8 }).box(272, 48, 312, 52, 2, ['*town sleeps in winter'], { r: 8 })
  s.arrow(140, 194, 140, 108, 1, { thick: true }).text(156, 158, 'found here', { anchor: 'start', bold: true, c: 1 })
  s.text(16, 186, 'the answer', { size: 21, bold: true, anchor: 'start' })
  s.box(16, 202, 130, 52, 1, ['*the old'], { r: 8 }).box(154, 202, 110, 52, 1, ['*harbour'], { r: 8 }).box(272, 202, 312, 52, 2, ['*town sleeps in winter'], { r: 8, hatch: true })
  s.arrow(428, 106, 428, 194, 2, { thick: true }).text(444, 158, 'the guesses', { size: 19.5, anchor: 'start', bold: true, c: 2 })
  s.arrow(428, 260, 428, 300, 0)
  s.box(272, 306, 312, 76, 1, ['*the big model checks', 'all four in one pass'])
  s.text(16, 338, 'no second model,', { anchor: 'start' }).text(16, 364, 'only a search', { anchor: 'start' })
})
draw('s4_when', 356, 'Two bars against plain decoding at 1 times. Code, with 81 percent of the guesses kept, runs at 1.89 times. The story, with 23 percent kept, runs at 0.72 times. Same machine, same drafter, eight guesses.', (s) => {
  const u = 280, x = 14, base = x + u
  s.text(x, 32, 'code: 81% of the guesses kept', { size: 21, bold: true, anchor: 'start' })
  s.box(x, 48, 1.89 * u, 66, 3, [], { hatch: true }).text(x + 140, 89, '1.89×', { size: 24, bold: true })
  s.text(x, 166, 'a story: 23% kept', { size: 21, bold: true, anchor: 'start' })
  s.box(x, 182, 0.72 * u, 66, 'bad', ['*0.72×'], { size: 24, hatch: true })
  s.line(base, 48, base, 278, 0, { dash: true, thick: true })
  s.text(base, 306, 'plain decoding, 1×', { bold: true })
  s.text(base + 14, 222, 'slower than no guesses', { anchor: 'start', c: 'bad' })
  s.text(300, 342, 'same machine, same drafter, eight guesses', { c: 'q', size: 19.5 })
})
fs.writeFileSync(new URL('./results/sketches_p4.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches of part 4')

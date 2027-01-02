// The two pictures of the one-page summary. Writes results/sketches_s.json. Usage: node sketches_s.mjs
// The chart reads its numbers from results/part6.json, so it cannot drift from the saved runs.
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}

{ // the whole two-layer model: one stream, two layers of heads, the note of one head read by another
  const s = new Sketch(640, 'The two-layer model from top to bottom. The words enter a vertical stream. Layer 0 heads read the stream and add notes to it; one of them, head 0.3, writes: the token before me. Layer 1 heads read the stream with these notes; head 1.6 finds the note and copies the word it stands on. At the bottom the stream is turned into scores for the next word. The stream itself, straight down, is the direct path.')
  s.box(190, 10, 220, 58, 1, ['*words → vectors'])
  s.box(282, 72, 36, 480, 0, [], { r: 8 })
  s.text(300, 318, '', {})
  s.box(18, 130, 200, 118, 2, ['*head 0.3', 'writes: “the', 'token before me”'])
  s.arrow(280, 148, 222, 148, 2, { thick: true }).arrow(222, 226, 280, 226, 2, { thick: true })
  s.box(382, 330, 200, 130, 3, ['*head 1.6', 'finds the note,', 'copies the word'])
  s.arrow(320, 352, 378, 352, 3, { thick: true }).arrow(378, 438, 320, 438, 3, { thick: true })
  s.curve([[324, 232], [400, 250], [452, 284], [470, 318]], 2, { dash: true }).head(471, 324, 1.35, 2)
  s.text(476, 236, 'the note is', { c: 2 }).text(476, 262, 'its key', { c: 2 })
  s.text(118, 110, 'first layer', { bold: true }).text(482, 490, 'second layer', { bold: true })
  s.text(140, 352, 'the stream:', { bold: true }).text(140, 380, 'layers only add')
  s.arrow(218, 364, 276, 364, 0)
  s.text(140, 470, 'straight down =').text(140, 496, 'the direct path')
  s.box(170, 560, 260, 62, 4, ['*vector → next word'])
  F.rks_system = s.svg()
}

{ // loss on the second copy of random tokens
  const R = JSON.parse(fs.readFileSync(new URL('./results/part6.json', import.meta.url)))
  const two = R.rep['attn-only-2l'].second, one = R.rep['attn-only-1l'].second
  const A = Object.fromEntries(Object.entries(R.ablate).map(([k, v]) => [k, v.second ?? v[1]]))
  const rows = [['one layer', one, 2], ['two layers', two, 3], ['without head 0.3', A['0.3'], 'bad'], ['without head 1.6', A['1.6'], 'bad']]
  const s = new Sketch(330, 'Loss on the second copy of random tokens, in nats, lower is better. ' + rows.map(([n, v]) => `${n}: ${v.toFixed(2)}`).join('. ') + '. An even guess costs 10.78.')
  const x0 = 186, u = 23
  s.text(300, 30, 'loss on the second copy (lower is better)', { bold: true })
  rows.forEach(([n, v, c], i) => {
    const y = 56 + i * 54
    s.text(x0 - 10, y + 27, n, { anchor: 'end' }).box(x0, y, v * u, 38, c, [], { r: 5 }).text(x0 + v * u + 10, y + 27, v.toFixed(2), { anchor: 'start', bold: true })
  })
  const gx = x0 + Math.log(48262) * u
  s.line(gx, 46, gx, 278, 0, { dash: true, thick: true }).text(gx, 304, 'an even guess: 10.78')
  F.rks_result = s.svg()
}

fs.writeFileSync(new URL('./results/sketches_s.json', import.meta.url), JSON.stringify(F))
console.log(Object.keys(F).join(', '))

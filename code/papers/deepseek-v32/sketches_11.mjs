// Whiteboard sketches of Part 11. Usage: node code/papers/deepseek-v32/sketches_11.mjs   (writes results/sketches_11.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('rk11_funnel', 470, 'A funnel for one olympiad problem. 500 programs go in. Programs that fail the sample tests or are too long go out. Programs where the model says it gave up go out. Of the rest, the 50 with the longest thinking are sent in.', (s) => {
  s.shape([[30, 20], [400, 20], [368, 104], [62, 104]], 1).lines(215, 62, ['*500 programs', 'for one problem'], { size: 21 })
  s.shape([[68, 120], [362, 120], [330, 204], [100, 204]], 4).lines(215, 162, ['run the', 'sample tests'], { size: 20 })
  s.shape([[106, 220], [324, 220], [292, 304], [138, 304]], 2).lines(215, 262, ['*did it', '*give up?'], { size: 20 })
  s.shape([[144, 320], [286, 320], [262, 388], [168, 388]], 3).lines(215, 354, ['longest', 'thinking'], { size: 19.5 })
  s.arrow(215, 392, 215, 424, 3, { thick: true }).text(215, 456, '50 sent to the judge', { size: 22, bold: true, c: 3 })
  s.arrow(352, 162, 412, 162, 'bad').lines(504, 162, ['out: wrong on a', 'sample, or too long'], { size: 19.5 })
  s.arrow(314, 262, 412, 262, 'bad').lines(504, 262, ['out: "I cannot', 'solve this"'], { size: 19.5 })
  s.arrow(280, 354, 412, 354, 'bad').lines(504, 354, ['out: the ones that', 'thought less'], { size: 19.5 })
})

draw('rk11_loop', 420, 'A loop of three boxes: write a proof, mark it yourself, repair it, and back. When the own mark is perfect, or the limit of repairs is reached, the proof leaves the loop. For problem 6 of the IMO the own mark was 1.0 and the human mark was 0.', (s) => {
  s.box(20, 40, 160, 76, 1, ['*write', 'a proof'], { size: 21 }).box(220, 40, 170, 76, 2, ['*mark it', 'yourself'], { size: 21 }).box(220, 190, 170, 76, 4, ['*repair', 'the weak step'], { size: 21 })
  s.arrow(184, 78, 214, 78, 1, { thick: true }).arrow(276, 120, 276, 184, 2, { thick: true }).arrow(336, 186, 336, 122, 4, { thick: true })
  s.text(196, 158, 'not perfect yet', { size: 19.5 })
  s.arrow(394, 78, 444, 78, 3, { thick: true }).box(450, 40, 136, 76, 3, ['*perfect, or', '*repair limit?', 'hand it in'], { size: 19.5 })
  s.line(20, 296, 580, 296, 0, { dash: true })
  s.text(20, 334, 'The trap: IMO problem 6', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.text(20, 374, 'own mark: 1.0 of 1', { size: 21, anchor: 'start' }).text(310, 374, 'human mark: 0 of 7', { size: 21, anchor: 'start', bold: true })
  s.tick(246, 366).cross(550, 367)
})

draw('rk11_desks', 470, 'Three windows that are 80 percent full. Summary: a short summary stays. Discard-75%: the newest quarter of the results stays. Discard-all: only the question stays.', (s) => {
  const rows = [['Summary', 2, 'write a summary', 'keeps: what you thought mattered'], ['Discard-75%', 3, 'drop the oldest results', 'keeps: newest quarter'], ['Discard-all', 1, 'drop all results', 'keeps: only the question']]
  rows.forEach(([t, c, a, k], i) => {
    const y = 18 + i * 152
    s.box(14, y, 130, 104, 'bad', [], { hatch: false, r: 6 })
    for (let j = 0; j < 8; j++) s.box(22 + (j % 4) * 29, y + 10 + Math.floor(j / 4) * 44, 24, 36, 0, [], { r: 2 })
    s.arrow(152, y + 52, 196, y + 52, c, { thick: true })
    s.box(204, y, 130, 104, c, [], { r: 6 })
    if (i === 0) s.box(212, y + 10, 56, 36, 2, ['notes'], { r: 2, size: 19.5 })
    if (i === 1) for (let j = 0; j < 2; j++) s.box(212 + j * 29, y + 10, 24, 36, 0, [], { r: 2 })
    s.text(269, y + 88, i === 2 ? 'question' : '+ question', { size: 19.5 })
    s.text(350, y + 26, t, { size: 23, bold: true, anchor: 'start', c })
    s.lines(350, y + 62, [], {})
    s.text(350, y + 58, a, { size: 19.5, anchor: 'start' })
    const [p, q] = [k.slice(0, 6), k.slice(7)]
    s.text(350, y + 88, i === 0 ? 'keeps: the summary' : `${p} ${q}`, { size: 19.5, anchor: 'start' })
  })
})

draw('rk11_recap', 420, 'The whole paper in three rows. Read less: an indexer picks up to 2,048 tokens. Practise more: steadier reinforcement learning. Practise with tools: 1,827 small worlds. All lead to V3.2. Speciale is the branch that thinks longer.', (s) => {
  s.box(14, 18, 260, 84, 1, ['*read less', 'pick up to 2,048 tokens'], { size: 21 }).box(14, 122, 260, 84, 2, ['*practise more', 'repairs that keep it stable'], { size: 19.5 }).box(14, 226, 260, 84, 4, ['*practise with tools', '1,827 made-up worlds'], { size: 20 })
  s.arrow(280, 60, 356, 136, 1, { thick: true }).arrow(280, 164, 352, 164, 2, { thick: true }).arrow(280, 268, 356, 194, 4, { thick: true })
  s.box(360, 116, 226, 96, 3, ['*DeepSeek-V3.2', 'near GPT-5, cheaper'], { size: 21 })
  s.box(360, 300, 226, 96, 0, ['*Speciale', 'thinks longer,', 'no tools'], { size: 20 })
  s.text(140, 366, 'a smaller length penalty,', { size: 19.5 }).text(140, 392, 'and reasoning data only', { size: 19.5 }).arrow(262, 372, 354, 352, 0)
})
fs.writeFileSync(new URL('./results/sketches_11.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

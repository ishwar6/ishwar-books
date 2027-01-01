// The whiteboard sketches of source 2 (the KV cache and MQA, GQA, MLA, the position key, smaller caches). Every number is on the page the sketch is in.
// Usage: node code/attention/sketches_p2.mjs   (writes results/sketches_p2.json; build.sh runs it before the assembler)
// Colours: orange = queries, blue = keys, violet = values, green = the small shared note (latent) or the gain, red = the cost.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('a2_map', 440, 'Four designs. MHA: a key and a value for each head. MQA: one shared pair. GQA: a pair for each group. MLA: one compressed note. After these: share between layers, round, forget.', (s) => {
  const row = (i, title, sub) => {
    const y = 12 + i * 80
    s.circle(28, y + 30, 38, 0, String(i + 1)).text(206, y + 25, title, { size: 22, bold: true, anchor: 'start' }).text(206, y + 52, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(28, y + 53, 28, y + 88, 0)
    return y
  }
  const pairs = (y, n, w) => { for (let k = 0; k < n; k++) s.box(66 + k * (w + 4), y + 8, w, 20, 1, [], { r: 4 }).box(66 + k * (w + 4), y + 34, w, 20, 4, [], { r: 4 }) }
  pairs(row(0, 'MHA: a pair for each head', 'the largest store'), 8, 12)
  pairs(row(1, 'MQA: one pair for all', 'smallest, can lose quality'), 1, 124)
  pairs(row(2, 'GQA: a pair for each group', 'the usual choice today'), 2, 60)
  const y = row(3, 'MLA: one compressed note', 'every head keeps its own view')
  s.box(66, y + 16, 124, 30, 3, [], { r: 6, hatch: true })
  s.line(10, 336, 590, 336, 0, { dash: true })
  s.text(10, 368, 'then three more savings', { size: 21, bold: true, anchor: 'start' })
  s.box(10, 382, 184, 48, 0, ['*share layers']).box(208, 382, 184, 48, 0, ['*round']).box(406, 382, 184, 48, 0, ['*forget'])
})

draw('a2_notes', 400, 'The newest word brings a query, a key and a value. Its query is compared with all stored keys and then thrown away. Its key and value stay in memory for all later words.', (s) => {
  const w = ['The', 'cat', 'sat', 'on', 'the']
  s.text(14, 30, 'the notes that stay in memory', { size: 22, bold: true, anchor: 'start' })
  w.forEach((t, k) => {
    const x = 14 + k * 116, last = k === 4
    s.text(x + 52, 70, t, { size: 21, bold: last, c: last ? 2 : undefined })
    s.box(x, 86, 104, 46, 4, ['value']).box(x, 138, 104, 46, 1, ['key'])
  })
  s.box(456, 288, 126, 50, 2, ['*query'])
  for (let k = 0; k < 5; k++) s.arrow(500 + k * 7, 284, 72 + k * 114, 192, 2, { dash: k !== 4 })
  s.text(440, 308, 'used once,', { size: 20, anchor: 'end' }).text(440, 334, 'then thrown away', { size: 20, anchor: 'end', c: 'bad', bold: true })
  s.text(300, 384, 'So save on keys and values, not on queries.', { size: 21, bold: true })
})

draw('a2_dial', 440, 'A dial from MHA to MQA. With T5 XXL: MHA scores 47.2 in 1.51 s, GQA 47.1 in 0.28 s, MQA 46.6 in 0.24 s.', (s) => {
  s.text(300, 30, 'how many key/value heads?', { size: 22, bold: true })
  s.line(70, 92, 530, 92, 0, { thick: true })
  ;[[96, 'MHA', '64 pairs'], [300, 'GQA', '8 pairs'], [504, 'MQA', '1 pair']].forEach(([x, a, b], k) => {
    s.circle(x, 92, k === 1 ? 34 : 24, k === 1 ? 3 : 0).text(x, 140, a, { size: 22, bold: true, c: k === 1 ? 3 : undefined }).text(x, 166, b, { size: 19.5, c: 'q' })
  })
  s.line(14, 192, 586, 192, 0, { dash: true })
  s.text(14, 226, 'score', { size: 20, bold: true, anchor: 'start' }).text(14, 312, 'seconds each', { size: 20, bold: true, anchor: 'start' })
  ;[[96, '47.2', '1.51 s', 0], [300, '47.1', '0.28 s', 3], [504, '46.6', '0.24 s', 0]].forEach(([x, a, b, c]) => s.box(x - 76, 238, 152, 46, c, [`*${a}`], { hatch: c === 3 }).box(x - 76, 324, 152, 46, c, [`*${b}`], { hatch: c === 3 }))
  s.text(300, 420, 'GQA: nearly all of the score, most of the speed', { size: 20, bold: true })
})

draw('a2_zip', 440, 'Plain attention stores a key and a value for every head. MLA stores one short note of 512 numbers and a position key of 64. Each head opens the note in its own way.', (s) => {
  s.box(14, 150, 96, 70, 0, ['*word']).arrow(114, 185, 166, 185, 0, { thick: true })
  s.shape([[170, 130], [226, 160], [226, 210], [170, 240]], 0).text(198, 268, 'squeeze', { size: 20 })
  s.arrow(230, 185, 257, 185, 0, { thick: true }).box(262, 112, 138, 78, 3, ['*note', '~512 numbers'], { hatch: true }).box(262, 200, 138, 66, 2, ['*place', '~64 numbers'])
  s.text(332, 60, 'only this', { size: 20, bold: true, c: 3 }).text(332, 86, 'is stored:', { size: 20, bold: true, c: 3 })
  ;['head 1', 'head 2', '\u2026', 'head 128'].forEach((t, k) => { const y = 34 + k * 74; s.arrow(400, 150 + k * 6, 446, y + 28, 0).box(452, y, 134, 56, 1, [t]) })
  s.text(300, 362, 'Every head reads the same note', { size: 20 }).text(300, 390, 'through its own matrix.', { size: 20 }).text(300, 424, '576 numbers instead of 40,960', { size: 21, bold: true })
})

draw('a2_absorb', 420, 'Slow: rebuild the key of every stored word, thousands of times at each step. Fast: move the matrix to the one new query, once, and compare with the short notes directly.', (s) => {
  s.text(14, 30, 'slow: open every note', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  for (let k = 0; k < 6; k++) s.box(14 + k * 62, 48, 50, 34, 3, [], { r: 6 }).arrow(39 + k * 62, 86, 39 + k * 62, 108, 'bad').box(14 + k * 62, 114, 50, 52, 1, [], { r: 6 })
  s.box(456, 86, 130, 54, 2, ['*query']).arrow(452, 114, 392, 136, 2)
  s.text(14, 200, 'the matrix is used for every stored word', { size: 20, anchor: 'start', c: 'q' })
  s.line(14, 222, 586, 222, 0, { dash: true })
  s.text(14, 264, 'fast: change the question once', { size: 22, bold: true, anchor: 'start', c: 3 })
  for (let k = 0; k < 6; k++) s.box(14 + k * 62, 306, 50, 34, 3, [], { r: 6, hatch: true })
  s.box(456, 250, 130, 54, 2, ['*query']).arrow(521, 308, 521, 336, 3, { thick: true }).box(436, 342, 150, 54, 2, ['*new query']).arrow(432, 366, 388, 330, 2)
  s.text(14, 378, 'the matrix is used one time', { size: 20, anchor: 'start' }).text(14, 406, 'same score', { size: 20, bold: true, anchor: 'start', c: 3 })
})

draw('a2_split', 360, 'Without a split, a turn that is different at every place sits between the two matrices and blocks the shortcut. With a split, the note holds the meaning, a small separate key holds the place, and the two scores are added.', (s) => {
  s.text(14, 30, 'a turn in the middle blocks the way', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  s.box(14, 50, 130, 56, 2, ['query']).box(168, 50, 178, 56, 'bad', ['*turn', '~new at each place'], { size: 20 }).box(370, 50, 98, 56, 1, ['matrix']).box(492, 50, 94, 56, 3, ['note'])
  s.line(14, 138, 586, 138, 0, { dash: true })
  s.text(14, 178, 'so split the job', { size: 22, bold: true, anchor: 'start', c: 3 })
  s.box(14, 200, 232, 62, 3, ['*what is it?', '~score with the note'], { hatch: false }).text(278, 240, '+', { size: 30, bold: true }).box(310, 200, 276, 62, 2, ['*where is it?', '~score with the turned key'])
  s.arrow(130, 268, 230, 300, 0).arrow(446, 268, 370, 300, 0).box(190, 304, 220, 46, 0, ['*one score'])
})

draw('a2_bill', 372, 'What one step reads, for Llama 2 7B. With one chat: 14 GB of weights and 2.1 GB of cache. With thirty chats: 14 GB of weights and 64.4 GB of cache.', (s) => {
  const k = 7
  s.text(14, 30, 'what the GPU reads to write one token', { size: 22, bold: true, anchor: 'start' })
  s.text(14, 76, 'one chat', { size: 21, bold: true, anchor: 'start' })
  s.box(14, 90, 14 * k, 64, 0, ['*14 GB']).box(14 + 14 * k + 4, 90, 2.1 * k, 64, 1, [], { r: 4 })
  s.text(140, 130, '2.1 GB of cache', { size: 20, anchor: 'start', c: 1 })
  s.text(14, 206, 'thirty chats', { size: 21, bold: true, anchor: 'start' })
  s.box(14, 220, 14 * k, 64, 0, ['*14 GB']).box(14 + 14 * k + 4, 220, 64.4 * k, 64, 1, ['*64.4 GB of cache'], { hatch: false })
  s.text(63, 312, 'weights', { size: 20, c: 'q' })
  s.text(300, 354, 'The weights are read once. The cache grows.', { size: 21, bold: true })
})

draw('a2_index', 388, 'Multi-query attention. Eight query heads, each with its own question, all look into one shared store with one key and one value for each word.', (s) => {
  s.text(300, 30, 'eight questions', { size: 22, bold: true, c: 2 })
  for (let h = 0; h < 8; h++) { const x = 20 + h * 72; s.box(x, 46, 56, 46, 2, ['*Q' + (h + 1)]); s.arrow(x + 28, 96, 212 + h * 25, 156, 2) }
  s.box(180, 162, 240, 128, 0, [], { dash: true })
  s.box(200, 176, 200, 44, 1, ['*one key']).box(200, 232, 200, 44, 4, ['*one value'])
  s.text(14, 216, 'for each word,', { size: 20, anchor: 'start' }).text(14, 242, 'in each layer', { size: 20, anchor: 'start' })
  s.text(300, 330, 'Every head still asks its own question,', { size: 20 }).text(300, 360, 'but all of them read the same card.', { size: 20, bold: true })
})

draw('a2_groups', 396, 'Grouped-query attention. Heads 0 to 3 use pair 0, heads 4 to 7 use pair 1. To find the pair, divide the number of the head by 4 and drop the rest.', (s) => {
  s.text(14, 30, 'eight query heads, counted from 0', { size: 21, bold: true, anchor: 'start' })
  for (let h = 0; h < 8; h++) { const x = 14 + h * 72 + (h > 3 ? 8 : 0); s.box(x, 46, 58, 48, 2, ['*' + h]); s.arrow(x + 29, 98, h < 4 ? 110 + h * 18 : 406 + (h - 4) * 18, 150, 2) }
  s.box(50, 156, 212, 92, 1, ['*pair 0', '~a key and a value']).box(346, 156, 212, 92, 1, ['*pair 1', '~a key and a value'])
  s.line(14, 276, 586, 276, 0, { dash: true })
  s.text(300, 314, 'Which pair does head 6 use?', { size: 21, bold: true })
  s.text(300, 346, '6 ÷ 4 = 1, and the rest is dropped: pair 1', { size: 20.5 })
  s.text(300, 380, 'stored: 2 pairs instead of 8', { size: 20, c: 3, bold: true })
})

draw('a2_average', 392, 'Two finished heads have the numbers 0.2 and 0.6 in the same place. Their shared matrix starts with the average, 0.4. That breaks the model a little, and more training repairs it.', (s) => {
  s.box(14, 44, 140, 66, 1, ['*0.2', '~head 1']).box(14, 134, 140, 66, 1, ['*0.6', '~head 2'])
  s.arrow(160, 78, 222, 112, 1).arrow(160, 166, 222, 132, 1)
  s.box(228, 84, 148, 76, 3, ['*0.4', '~shared'], { hatch: true })
  s.arrow(382, 122, 426, 122, 0, { thick: true }).box(432, 84, 154, 76, 0, ['*train more', '~to repair it'])
  s.text(300, 30, 'start from the average', { size: 22, bold: true })
  s.line(14, 226, 586, 226, 0, { dash: true })
  s.text(14, 264, 'the total squared change, for each start:', { size: 20, bold: true, anchor: 'start' })
  ;[['keep 0.2', '0.16', 0], ['average 0.4', '0.08', 3], ['keep 0.6', '0.16', 0]].forEach(([a, b, c], k) => s.box(14 + k * 196, 282, 180, 76, c, [`*${b}`, `~${a}`]))
  s.text(300, 384, 'The average changes the old heads least.', { size: 20, bold: true })
})

draw('a2_mix', 380, 'Mix the closed notes first, with the shares 0.5 and 0.5: from 2, 1 and 0, 3 comes 1, 2. Then use the value matrix one time, on the mix.', (s) => {
  s.text(14, 30, 'first mix the closed notes', { size: 22, bold: true, anchor: 'start' })
  s.box(14, 50, 150, 58, 3, ['*[2, 1]']).box(14, 128, 150, 58, 3, ['*[0, 3]'])
  s.arrow(170, 80, 268, 110, 0).arrow(170, 156, 268, 128, 0)
  s.text(226, 76, '0.5', { size: 20, bold: true, c: 2 }).text(226, 176, '0.5', { size: 20, bold: true, c: 2 })
  s.box(274, 90, 130, 58, 3, ['*[1, 2]'], { hatch: true })
  s.arrow(410, 119, 440, 119, 0, { thick: true }).box(446, 84, 140, 70, 4, ['*value', '*matrix'])
  s.text(516, 184, 'used once', { size: 20, bold: true, c: 3 })
  s.line(14, 216, 586, 216, 0, { dash: true })
  s.text(14, 254, 'not: open every note, then mix', { size: 22, bold: true, anchor: 'start', c: 'bad' })
  for (let k = 0; k < 6; k++) s.box(14 + k * 96, 272, 42, 34, 3, [], { r: 6 }).arrow(38 + k * 96 + 20, 289, 38 + k * 96 + 38, 289, 'bad')
  s.text(300, 350, 'The sum is the same. The work is not.', { size: 21, bold: true })
})

draw('a2_convert', 384, 'From GQA to MLA. Put the keys and values of all groups side by side: that is one long note. Each head reads its own slice of it. Then squeeze the note.', (s) => {
  s.text(14, 30, 'a GQA store is already a note', { size: 22, bold: true, anchor: 'start' })
  ;['key 1', 'key 2', 'value 1', 'value 2'].forEach((t, k) => s.box(14 + k * 145, 48, 137, 50, k < 2 ? 1 : 4, [t]))
  s.arrow(300, 104, 300, 136, 0, { thick: true }).text(320, 128, 'put them side by side', { size: 20, anchor: 'start' })
  s.box(14, 144, 572, 52, 3, ['*one long note: every head reads its own slice'])
  s.arrow(300, 202, 300, 234, 0, { thick: true }).text(320, 226, 'squeeze, then train a little', { size: 20, anchor: 'start' })
  s.box(150, 242, 300, 56, 3, ['*a short note'], { hatch: true })
  s.text(300, 336, 'The first step changes nothing.', { size: 20.5 }).text(300, 366, 'The second step saves the memory.', { size: 20.5, bold: true })
})

draw('a2_turns', 424, 'Without turns, one changed query, 2 and 3, serves every note. With a turn of 90 degrees for each step of distance, the changed query is different for each note: 2, 3, then minus 1, 1, then minus 2, minus 3.', (s) => {
  s.text(14, 30, 'no turn: one new query for all notes', { size: 21, bold: true, anchor: 'start', c: 3 })
  s.box(14, 52, 150, 54, 2, ['*[2, 3]'])
  for (let k = 0; k < 3; k++) s.box(262 + k * 112, 52, 96, 54, 3, ['note']).arrow(170, 70 + k * 8, 256, 70 + k * 8, 2)
  s.line(14, 134, 586, 134, 0, { dash: true })
  s.text(14, 172, 'with a turn: a new query for each note', { size: 21, bold: true, anchor: 'start', c: 'bad' })
  ;[['same place', '[2, 3]'], ['1 step back', '[\u22121, 1]'], ['2 steps back', '[\u22122, \u22123]']].forEach(([a, b], k) => {
    const y = 190 + k * 62
    s.text(14, y + 32, a, { size: 20, anchor: 'start' }).box(170, y, 150, 50, 2, [`*${b}`]).arrow(326, y + 25, 450, y + 25, 2).box(456, y, 130, 50, 3, ['note'])
  })
  s.text(300, 408, 'With 4,096 notes: 4,096 new queries.', { size: 21, bold: true })
})

draw('a2_finish', 440, 'The example in four steps. Scores: 5 plus 1 and 9 plus 1, divided by 2, are 3 and 5. Shares: 0.12 and 0.88. The mixed note is 0.24, 2.76. The output is 5.76.', (s) => {
  const row = (i, a, b, c) => { const y = 12 + i * 92; s.circle(30, y + 34, 40, 0, String(i + 1)).text(66, y + 42, a, { size: 21, bold: true, anchor: 'start' }); s.box(196, y, 390, 68, c, b, { hatch: i === 3 }); if (i < 3) s.arrow(391, y + 70, 391, y + 90, 0) }
  row(0, 'score', ['(5 + 1) ÷ 2 = 3', '(9 + 1) ÷ 2 = 5'], 2)
  row(1, 'share', ['*0.12 and 0.88'], 0)
  row(2, 'mix notes', ['0.12 × [2, 1] + 0.88 × [0, 3]', '*= [0.24, 2.76]'], 3)
  row(3, 'open once', ['*5.76'], 4)
  s.text(300, 412, 'content score + place score, then as always', { size: 20.5, bold: true })
})

draw('a2_dials', 420, 'The bytes of a chat are a product of four numbers: layers that store, numbers stored in each layer, bits for each number, and tokens that are kept. Each idea turns one of them down.', (s) => {
  s.text(300, 30, 'the bytes of one chat are a product', { size: 22, bold: true })
  ;[['layers that store', 'share between layers', 1], ['numbers in each layer', 'GQA, MQA, MLA', 0], ['bits for each number', 'round', 4], ['tokens that stay', 'forget', 2]].forEach(([a, b, c], k) => {
    const y = 48 + k * 86
    s.box(14, y, 270, 60, 0, [`*${a}`]).arrow(290, y + 30, 340, y + 30, c).box(346, y, 240, 60, c, [b])
    if (k < 3) s.text(149, y + 81, '×', { size: 24, bold: true })
  })
  s.text(300, 402, 'Different lines multiply. The same line does not.', { size: 20.5, bold: true })
})

draw('a2_layers', 426, 'Left: six layers, each with its own store. Middle: two neighbours share, so three stores. Right, Gemma 4 E2B: 15 layers store, and the last 20 read the stores of layer 13 and layer 14.', (s) => {
  const col = (x, t, sub) => s.text(x, 30, t, { size: 21, bold: true }).text(x, 56, sub, { size: 19.5, c: 'q' })
  col(96, 'every layer', '6 stores'); col(290, 'pairs share', '3 stores'); col(490, 'Gemma 4 E2B', '15 stores, 35 layers')
  for (let k = 0; k < 6; k++) {
    const y = 322 - k * 50
    s.box(14, y, 62, 38, 1, [], { r: 6 }).arrow(80, y + 19, 102, y + 19, 1).box(106, y, 74, 38, 0, [String(k)], { r: 6 })
    s.box(300, y, 74, 38, 0, [String(k)], { r: 6 })
    if (k % 2 === 0) s.box(206, y - 25, 62, 38, 1, [], { r: 6 }).arrow(272, y - 2, 296, y + 14, 1).arrow(272, y - 12, 296, y - 30, 1)
  }
  s.box(410, 212, 176, 148, 1, ['*layers 0 to 14', '~own stores']).box(410, 72, 176, 104, 3, ['*layers 15 to 34', '~no store'], { hatch: true })
  s.arrow(498, 208, 498, 182, 1, { thick: true })
  s.text(300, 408, 'A layer without a store brings only its question.', { size: 20.5, bold: true })
})

draw('a2_round', 470, 'Four keys with three numbers each. Exact, the second and third numbers are small but different. With one step for each token, all four tokens lose the difference. With one step for each place, it stays.', (s) => {
  const M = [[8, 0.4, 1.2], [9, 1.2, 0], [7, 0, 0.9], [6, 0.8, 0.4]], T = [[8, 0.4, 0.4], [9, 0, 0], [7, 0, 0], [6, 0.4, 0.4]], P = [[8, 0.4, 1.2], [9, 1.2, 0], [7, 0, 0.8], [6, 0.8, 0.4]]
  const grid = (x, y, m, c, title, sub) => {
    s.text(x + 84, y - 38, title, { size: 21, bold: true, c }).text(x + 84, y - 13, sub, { size: 19.5, c: 'q' })
    m.forEach((r, i) => r.forEach((v, j) => s.box(x + j * 57, y + i * 45, 53, 41, j === 0 ? 0 : c === 'bad' ? 'bad' : 1, [String(v)], { r: 5 })))
  }
  grid(14, 72, M, 1, 'the keys', '4 tokens, 3 places')
  grid(214, 72, T, 'bad', 'step per token', 'differences lost')
  grid(414, 72, P, 3, 'step per place', 'differences kept')
  s.line(14, 274, 586, 274, 0, { dash: true })
  s.text(14, 308, 'score: second number minus third number', { size: 20, anchor: 'start', bold: true })
  ;[[14, ['\u22120.8', '1.2', '\u22120.9', '0.4'], 0], [214, ['0', '0', '0', '0'], 'bad'], [414, ['\u22120.8', '1.2', '\u22120.8', '0.4'], 3]].forEach(([x, v, c]) => v.forEach((t, k) => s.box(x + (k % 2) * 86, 324 + (k >> 1) * 48, 80, 42, c, [`*${t}`], { r: 6 })))
  s.text(300, 452, 'One big number must not set the step for small ones.', { size: 20, bold: true })
})

draw('a2_forget', 430, 'Twelve tokens and room for six. A window keeps the first and the newest. H2O keeps the tokens that were read most, and the newest. SnapKV lets the last tokens, with the question, vote.', (s) => {
  const row = (y, title, sub, keep, c) => {
    s.text(14, y, title, { size: 21, bold: true, anchor: 'start' }).text(586, y, sub, { size: 19.5, c: 'q', anchor: 'end' })
    for (let k = 0; k < 12; k++) s.box(14 + k * 48, y + 14, 42, 42, keep.includes(k) ? c : 0, [], { r: 6, hatch: keep.includes(k) && c === 3, dash: !keep.includes(k) })
    s.text(14 + 4 * 48 + 21, y + 42, '★', { size: 20, bold: true })
  }
  row(32, 'window', 'the first, and the newest', [0, 7, 8, 9, 10, 11], 1)
  row(130, 'H2O', 'the most read, and the newest', [0, 2, 6, 9, 10, 11], 2)
  row(228, 'SnapKV', 'the last tokens vote', [0, 3, 4, 5, 10, 11], 3)
  s.text(300, 342, '★ is the fact that the question will need.', { size: 20.5 })
  s.text(300, 372, 'Only the rule that has seen the question', { size: 20.5, bold: true }).text(300, 402, 'knows that it must stay.', { size: 20.5, bold: true })
})

fs.writeFileSync(new URL('./results/sketches_p2.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches')

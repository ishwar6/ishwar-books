// The hand-drawn sketches of Part 8 (vLLM on a free GPU). The numbers are read from the saved Colab run, as on the page.
// Colours: 1 blue = KV cache, 2 orange = weights and the user's side, 3 green = the server at work, 4 violet = vLLM, 'bad' red = too slow.
// Usage: node code/inference/p8.mjs   (writes results/sketches_p8.json)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const R = JSON.parse(fs.readFileSync(new URL('../vllm-colab/results/colab_run.json', import.meta.url)))
const B = (k, v) => R.bench[k][v], n0 = (v) => Math.round(v).toLocaleString('en-US')
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s8_path', 370, 'One Colab machine. The notebook sends a question to the vLLM server on port 8000. The server runs the model on the T4 GPU and streams the answer back token by token.', (s) => {
  s.box(12, 46, 576, 308, 0, [], { r: 18, dash: true }).text(300, 30, 'one free Colab machine', { size: 23, bold: true })
  s.box(34, 72, 186, 116, 2, ['*your notebook', '~plays the users,', '~times the answers'], { size: 21 })
  s.box(380, 72, 186, 116, 4, ['*vLLM server', '~port 8000'], { size: 21 })
  s.arrow(226, 104, 374, 104, 2, { thick: true }).text(300, 92, 'question', { size: 20 })
  s.arrow(374, 158, 226, 158, 3, { thick: true }).text(300, 184, 'answer,', { size: 20 }).text(300, 208, 'token by token', { size: 20 })
  s.arrow(448, 194, 448, 248, 4, { thick: true }).arrow(500, 248, 500, 194, 3, { thick: true })
  s.text(180, 288, 'Each GPU step writes', { size: 20 }).text(180, 314, 'one token per user.', { size: 20 })
  s.box(330, 254, 236, 82, 3, ['*T4 GPU', '~weights + KV cache'], { hatch: true, size: 21 })
})

const st = R.starts[0], total = R.gpu.memory_gib, budget = total * R.gpu_memory_utilization
const w = st.weights_gib_and_load_s[0], kv = st.kv_cache_memory_gib, work = budget - w - kv, out = total - budget
draw('s8_memory', 450, `The memory of the T4 as one column of ${total} GiB: weights ${w}, working memory ${work.toFixed(2)}, KV cache ${kv}, and ${out.toFixed(2)} outside vLLM's share.`, (s) => {
  s.text(150, 30, `T4: ${total.toFixed(0)} GiB`, { size: 23, bold: true })
  const k = 25.6; let y = 46
  ;[[out, 0, ['~not for vLLM'], out.toFixed(2)], [kv, 1, ['*KV cache'], kv.toFixed(2)], [work, 0, ['working memory'], work.toFixed(2)], [w, 2, ['*weights'], w.toFixed(2)]].forEach(([v, c, t, n], i) => {
    const h = v * k
    s.box(50, y + 2, 200, h - 4, c, t, { hatch: i === 1, dash: !i, r: 8, size: i === 1 ? 24 : 20 })
    s.text(264, y + h / 2 + 7, `${n} GiB`, { anchor: 'start', bold: true, size: 21 })
    if (i === 1) s.text(264, y + h / 2 + 36, `= ${n0(st.kv_cache_tokens)} tokens`, { anchor: 'start', size: 20, c: 1 })
    y += h
  })
  const a = 46 + out * k, b = y
  s.line(486, a + 4, 486, b - 4, 4, { thick: true }).line(474, a + 4, 486, a + 4, 4).line(474, b - 4, 486, b - 4, 4)
  s.lines(542, (a + b) / 2, ['*85%', 'for vLLM'], { size: 20, c: 4 })
})

draw('s8_lunch', 470, 'Tokens per second for the whole server and for each user. 1 user: 61 and 64. 8 users: 307 and 48. 128 users: 668 and 6.', (s) => {
  const C = [1, 8, 128], x = [30, 222, 414], thr = C.map((c) => B(`conc_${c}`, 'output_throughput')), per = C.map((c) => 1000 / B(`conc_${c}`, 'median_tpot_ms'))
  s.text(16, 30, 'the whole server, tokens per second', { size: 21, bold: true, anchor: 'start', c: 3 })
  thr.forEach((v, i) => { const h = v * 0.2; s.box(x[i] + 20, 204 - h, 116, h, 3, [], { r: 6, hatch: i === 1 }).text(x[i] + 78, 194 - h, n0(v), { size: 23, bold: true }) })
  s.line(16, 206, 584, 206, 0)
  C.forEach((c, i) => s.text(x[i] + 78, 240, c === 1 ? '1 user' : `${c} users`, { size: 22, bold: true }))
  s.text(16, 288, 'each user, tokens per second', { size: 21, bold: true, anchor: 'start', c: 2 })
  per.forEach((v, i) => { const h = v * 1.7; s.box(x[i] + 20, 442 - h, 116, h, i === 2 ? 'bad' : 2, [], { r: Math.min(6, h / 2), hatch: i === 1 }).text(x[i] + 78, 432 - h, n0(v), { size: 23, bold: true, c: i === 2 ? 'bad' : undefined }) })
  s.line(16, 444, 584, 444, 0)
})

const run = Math.max(...R.overload_timeline.map((p) => p.running)), wait = Math.max(...R.overload_timeline.map((p) => p.waiting))
draw('s8_overload', 456, `At 25 percent load the batch is small and a token takes ${n0(B('rate_0.25', 'median_tpot_ms'))} milliseconds. At 120 percent load the batch fills up to ${run} requests, the queue stays at ${wait} or fewer, and a token takes ${n0(B('rate_1.2', 'median_tpot_ms'))} milliseconds.`, (s) => {
  const row = (y, title, n, q, tpot, c, note) => {
    s.text(16, y, title, { size: 22, bold: true, anchor: 'start' })
    s.text(66, y + 36, q > 1 ? 'queue' : 'arriving', { size: 19.5, c: 'q' }).text(290, y + 36, 'the batch', { size: 19.5, c: 'q' })
    s.box(150, y + 48, 280, 104, c, [], { r: 14 })
    for (let i = 0; i < n; i++) s.circle(172 + (i % 10) * 26.2, y + 66 + Math.floor(i / 10) * 23, 17, c)
    for (let i = 0; i < q; i++) s.circle(92 - i * 26, y + 100, 17, 0)
    s.arrow(108, y + 100, 144, y + 100, 0)
    s.text(514, y + 92, `${tpot} ms`, { size: 26, bold: true, c }).text(514, y + 120, 'per token', { size: 20 })
    s.text(290, y + 180, note, { size: 20 })
  }
  row(32, '25% load', 4, 1, n0(B('rate_0.25', 'median_tpot_ms')), 3, 'few requests, short steps')
  s.line(16, 230, 584, 230, 0, { dash: true })
  row(258, '120% load', 40, 3, n0(B('rate_1.2', 'median_tpot_ms')), 'bad', `full at ${run} requests, long steps`)
})

draw('s8_preempt', 440, 'Two servers with 32 requests each. Normal cache: room for all, first token after 1.27 seconds, 41.5 milliseconds per token. Small cache: room for about 6, first token after 35.82 seconds, 22.6 milliseconds per token.', (s) => {
  ;[['normal cache', 'preempt_baseline', 32, 'room for all 32', 14], ['small cache', 'preempt_small_kv', 6, 'room for about 6', 308]].forEach(([t, k, n, note, x], p) => {
    const m = x + 139
    s.box(x, 14, 278, 412, 0).text(m, 48, t, { size: 23, bold: true })
    for (let i = 0; i < 32; i++) s.circle(x + 34 + (i % 8) * 30, 82 + Math.floor(i / 8) * 28, 21, i < n ? 3 : 0)
    s.text(m, 208, note, { size: 20 })
    s.box(x + 16, 228, 246, 86, p ? 'bad' : 3, ['~first token after', `*${(B(k, 'median_ttft_ms') / 1000).toFixed(2)} s`], { size: 25, hatch: !!p })
    s.box(x + 16, 326, 246, 86, p ? 3 : 0, ['~then, per token', `*${B(k, 'median_tpot_ms').toFixed(1)} ms`], { size: 25 })
  })
})

fs.writeFileSync(new URL('./results/sketches_p8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

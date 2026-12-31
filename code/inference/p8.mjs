// The hand-drawn sketches of Part 8 (vLLM on a free GPU). The numbers are read from the saved Colab run, as on the page.
// Colours: 1 blue = KV cache, 2 orange = weights and the user's side, 3 green = the server at work, 4 violet = vLLM, 'bad' red = too slow.
// Usage: node code/inference/p8.mjs   (writes results/sketches_p8.json, and src/three/infer/serverLoad.json and sharedPrefix.json for the 3D scenes)
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const R = JSON.parse(fs.readFileSync(new URL('../vllm-colab/results/colab_run.json', import.meta.url)))
const B = (k, v) => R.bench[k][v], n0 = (v) => Math.round(v).toLocaleString('en-US')
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

// the running, waiting and cache readings of two open-loop runs: 75% from the server log (a line every 10 s), 120% from the notebook (every 0.5 s)
const LOG = fs.readFileSync(new URL('../vllm-colab/results/run/vllm_logs/default.log', import.meta.url), 'utf8').split('\n')
  .map((l) => l.match(/ ([0-9:]{8}) .*Avg prompt throughput: ([0-9.]+).*Running: ([0-9]+) reqs, Waiting: ([0-9]+) reqs, GPU KV cache usage: ([0-9.]+)%/)).filter(Boolean)
const a75 = LOG.filter((m) => m[1] >= '09:17:03' && m[1] <= '09:18:13'), read = a75.reduce((n, m) => n + 10 * m[2], 0)
if (Math.abs(read / (B('rate_0.75', 'completed') * 512) - 1) > 0.02) throw new Error('these log lines are not the 75% run')
const live = R.overload_timeline.slice(R.overload_timeline.findIndex((p) => p.running > 0))
fs.writeFileSync(new URL('../../src/three/infer/serverLoad.json', import.meta.url), JSON.stringify({
  75: { t: a75.map((_, i) => i * 10), running: a75.map((m) => +m[3]), waiting: a75.map((m) => +m[4]), kv: a75.map((m) => +m[5] / 100), tpot: +B('rate_0.75', 'median_tpot_ms').toFixed(1), good: B('rate_0.75', 'completed') },
  120: { t: live.map((p) => +(p.t - live[0].t).toFixed(1)), running: live.map((p) => p.running), waiting: live.map((p) => p.waiting), kv: live.map((p) => +p.kv_usage.toFixed(3)), tpot: +B('rate_1.2', 'median_tpot_ms').toFixed(1), good: B('rate_1.2', 'request_goodput') },
}))

// the prefix-caching test: lengths from its settings, medians from its result
const on = R.bench.prefix_on, BLOCK = 16
if (on.prefix_len !== 2048 || on.input_len !== 128 || on.max_concurrency < 8) throw new Error('the prefix test changed')
fs.writeFileSync(new URL('../../src/three/infer/sharedPrefix.json', import.meta.url), JSON.stringify({ shared: on.prefix_len, own: on.input_len, block: BLOCK, waitOff: Math.round(B('prefix_off', 'median_ttft_ms')), waitOn: Math.round(on.median_ttft_ms) }))

draw('s8_map', 560, 'The path of the page: start the server, one user, more users, past capacity. Then the parts: memory, shared prompts, too little memory, failures, start time, and how to run it.', (s) => {
  const row = (i, title, sub) => {
    const y = 14 + i * 92
    s.circle(28, y + 34, 38, 0, String(i + 1)).text(196, y + 28, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 55, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 3) s.arrow(28, y + 58, 28, y + 102, 0)
    return y
  }
  let y = row(0, 'Start the server', 'its log says what fits')
  s.box(66, y + 8, 112, 54, 0, [], { r: 7 }); for (let k = 0; k < 3; k++) s.line(78, y + 22 + k * 13, 78 + [86, 60, 74][k], y + 22 + k * 13, k === 1 ? 1 : 0, { thick: k === 1 })
  y = row(1, 'One user', 'fast, one token for each step')
  s.circle(82, y + 34, 18, 3).arrow(98, y + 34, 176, y + 34, 3, { thick: true })
  y = row(2, 'More users', 'almost free, up to a point')
  for (let k = 0; k < 4; k++) s.circle(76, y + 10 + k * 17, 12, 3).arrow(88, y + 10 + k * 17, 172, y + 10 + k * 17, 3)
  y = row(3, 'Past capacity', 'every stream slows down')
  s.box(108, y + 2, 68, 66, 'bad', [], { r: 9 }); for (let k = 0; k < 9; k++) s.circle(122 + (k % 3) * 20, y + 16 + Math.floor(k / 3) * 19, 12, 'bad')
  s.circle(68, y + 34, 12, 0).arrow(80, y + 34, 104, y + 34, 0)
  s.line(10, 392, 590, 392, 0, { dash: true }).text(10, 424, 'one part at a time', { size: 21, bold: true, anchor: 'start' })
  ;[['*check the memory', 1], ['*shared prompts', 1], ['*a cache too small', 'bad'], ['*break it', 'bad'], ['*start time', 0], ['*run it yourself', 3]].forEach(([t, c], i) => s.box(10 + (i % 2) * 296, 438 + Math.floor(i / 2) * 40, 284, 34, c, [t], { r: 8, size: 20 }))
})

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

const memLine = fs.readFileSync(new URL('../vllm-colab/results/run/vllm_logs/default.log', import.meta.url), 'utf8').match(/Free memory on device \([\d.]+\/([\d.]+) GiB\).*?utilization is \([\d.]+, ([\d.]+) GiB\)/)
const st = R.starts[0], total = +memLine[1], budget = +memLine[2]     // GiB, as vLLM sees them in its startup log
const w = st.weights_gib_and_load_s[0], kv = st.kv_cache_memory_gib, work = budget - w - kv, out = total - budget
draw('s8_memory', 450, `The memory of the T4 as one column of ${total} GiB: weights ${w}, working memory ${work.toFixed(2)}, KV cache ${kv}, and ${out.toFixed(2)} outside vLLM's share.`, (s) => {
  s.text(150, 30, `T4: ${total} GiB`, { size: 23, bold: true })
  const k = 25.6; let y = 46
  ;[[out, 0, ['~not for vLLM'], out.toFixed(2)], [kv, 1, ['*KV cache'], kv.toFixed(2)], [work, 0, [], work.toFixed(2) + ' GiB working'], [w, 2, ['*weights'], w.toFixed(2)]].forEach(([v, c, t, n], i) => {
    const h = v * k
    s.box(50, y + 2, 200, h - 4, c, t, { hatch: i === 1, dash: !i, r: 8, size: i === 1 ? 24 : 20 })
    s.text(264, y + h / 2 + 7, n.includes('GiB') ? n : `${n} GiB`, { anchor: 'start', bold: true, size: 21 })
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

// how many of the 32 requests ran at once on the small cache, while all 32 were in the server
const small = fs.readFileSync(new URL('../vllm-colab/results/run/vllm_logs/small_kv.log', import.meta.url), 'utf8').split('\n').map((l) => l.match(/Running: (\d+) reqs, Waiting: (\d+) reqs/)).filter((m) => m && +m[1] + +m[2] === 32).map((m) => +m[1])
const least = Math.min(...small), most = Math.max(...small)
draw('s8_preempt', 440, 'Two servers with 32 requests each. Normal cache: room for all, first token after 1.27 seconds, 41.5 milliseconds per token. Small cache: 5 to 11 run at a time, first token after 35.82 seconds, 22.6 milliseconds per token.', (s) => {
  ;[['normal cache', 'preempt_baseline', 32, 'all 32 run', 14], ['small cache', 'preempt_small_kv', least, `${least} to ${most} run at a time`, 308]].forEach(([t, k, n, note, x], p) => {
    const m = x + 139
    s.box(x, 14, 278, 412, 0).text(m, 48, t, { size: 23, bold: true })
    for (let i = 0; i < 32; i++) s.circle(x + 34 + (i % 8) * 30, 82 + Math.floor(i / 8) * 28, 21, i < n ? 3 : p && i < most ? 2 : 0)
    s.text(m, 208, note, { size: 20 })
    s.box(x + 16, 228, 246, 86, p ? 'bad' : 3, ['~first token after', `*${(B(k, 'median_ttft_ms') / 1000).toFixed(2)} s`], { size: 25, hatch: !!p })
    s.box(x + 16, 326, 246, 86, p ? 3 : 0, ['~then, per token', `*${B(k, 'median_tpot_ms').toFixed(1)} ms`], { size: 25 })
  })
})

const K = R.kv_math, perReq = 640 * K.bytes_per_token / 2 ** 20
draw('s8_bytes', 500, `One token leaves 2 heads times 128 numbers, twice, for the key and the value, in each of 28 layers: 28 KiB. A request of 640 tokens needs ${perReq} MiB. The cache of ${kv} GiB has room for ${Math.floor(K.log_tokens / 640)} of them, but the scheduler runs only 256 at once. Requests of 4,096 tokens would be limited to ${Math.floor(K.log_tokens / 4096)} by the cache.`, (s) => {
  s.text(16, 30, 'one token', { size: 22, bold: true, anchor: 'start' })
  s.box(24, 62, 150, 70, 1, ['*key, value', '~2 heads x 128'], { r: 7, size: 20 })
  for (let i = 1; i < 6; i++) s.line(174 + i * 8, 68 + i * 8, 174 + i * 8, 132 + i * 8, 1).line(30 + i * 8, 132 + i * 8, 174 + i * 8, 132 + i * 8, 1)
  s.text(252, 92, 'in each of', { size: 20, anchor: 'start' }).text(252, 118, `${K.layers} layers`, { size: 22, bold: true, anchor: 'start' })
  s.arrow(364, 104, 420, 104, 0, { thick: true }).box(430, 66, 156, 76, 1, [`*${K.bytes_per_token / 1024} KiB`], { size: 25 })
  s.line(16, 206, 584, 206, 0, { dash: true })
  s.text(16, 242, 'one request, 640 tokens', { size: 22, bold: true, anchor: 'start' }).box(430, 218, 156, 60, 1, [`*${perReq} MiB`], { size: 23 })
  s.line(16, 296, 584, 296, 0, { dash: true })
  s.text(16, 332, 'how many at once?', { size: 22, bold: true, anchor: 'start' })
  ;[['room, at 640 tokens each', Math.floor(K.log_tokens / 640), 1], ['the scheduler limit', 256, 4], ['room, at 4,096 tokens each', Math.floor(K.log_tokens / 4096), 1]].forEach(([t, v, c], i) => {
    const y = 350 + i * 48, w = v * 0.5
    s.box(16, y, w, 36, c, [], { r: 6, hatch: i !== 1 }).text(26 + w, y + 25, n0(v), { size: 23, bold: true, anchor: 'start' }).text(586, y + 25, t, { size: 20, anchor: 'end' })
  })
})

draw('s8_prefix', 430, `Without the cache three requests each read 2,048 shared tokens and 128 of their own, and wait ${(B('prefix_off', 'median_ttft_ms') / 1000).toFixed(2)} seconds. With the cache only the first reads the shared part, and the wait is ${n0(B('prefix_on', 'median_ttft_ms'))} milliseconds.`, (s) => {
  const side = (y, title, wait, c, on) => {
    s.text(16, y, title, { size: 22, bold: true, anchor: 'start' })
    for (let r = 0; r < 3; r++) {
      const Y = y + 18 + r * 44, saved = on && r > 0
      s.box(16, Y, 300, 36, saved ? 0 : 2, [saved ? '~already in the cache' : 'shared: 2,048'], { r: 7, dash: saved, size: 20 }).box(324, Y, 66, 36, 3, ['128'], { r: 7, size: 20 })
    }
    s.box(430, y + 30, 156, 92, c, ['~first token after', `*${wait}`], { size: 25, hatch: true })
  }
  side(30, 'cache off', `${(B('prefix_off', 'median_ttft_ms') / 1000).toFixed(2)} s`, 'bad', false)
  s.line(16, 200, 584, 200, 0, { dash: true })
  side(238, 'cache on', `${n0(B('prefix_on', 'median_ttft_ms'))} ms`, 3, true)
  s.text(300, 418, 'Orange is read again. Green is new.', { size: 20 })
})

fs.writeFileSync(new URL('./results/sketches_p8.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

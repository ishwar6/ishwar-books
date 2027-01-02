// The sketches of Part 6, serving in production. Every number is on the page. Writes results/sketches_p6.json.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); F[key] = s.svg() }

draw('s6_tail', 400, 'Two servers with the same average wait. On server A every request waits the same time. On server B four requests are quick and one waits very long.', (s) => {
  s.text(300, 30, 'same average, different servers', { size: 23, bold: true })
  const base = 270, mean = 66
  ;[['server A', 20, [66, 66, 66, 66, 66]], ['server B', 320, [40, 40, 40, 40, 170]]].forEach(([n, x, v]) => {
    v.forEach((h, i) => s.box(x + 8 + i * 50, base - h, 36, h, h > 100 ? 'bad' : 3, [], { r: 5, hatch: h > 100 }))
    s.line(x - 4, base + 2, x + 262, base + 2)
    s.line(x - 6, base - mean, x + (n === 'server B' ? 200 : 262), base - mean, 1, { dash: true })
    s.text(x + 128, 304, n, { size: 21, bold: true })
  })
  s.text(20, 192, 'the average', { size: 20, bold: true, c: 1, anchor: 'start' }).text(320, 192, 'the average', { size: 20, bold: true, c: 1, anchor: 'start' })
  s.text(148, 332, 'five equal waits', { size: 20, c: 'q' }).text(448, 332, 'one very unhappy user', { size: 20, c: 'q' })
  s.text(300, 382, 'The average does not show the red one.', { size: 21, bold: true, c: 'bad' })
})

draw('s6_road', 430, 'A motorway at three loads. At 50 percent full a 100 ms job takes 200 ms, at 90 percent 1 second, and at 99 percent 10 seconds.', (s) => {
  s.text(300, 30, 'how long does a 100 ms job take?', { size: 23, bold: true })
  ;[['50% busy', [0, 2, 5, 6, 9], 3, '200 ms', '2 times'], ['90% busy', [0, 1, 2, 3, 5, 6, 7, 8, 9], 2, '1 s', '10 times'], ['99% busy', [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 'bad', '10 s', '100 times']].forEach(([n, cars, c, t, k], r) => {
    const y = 92 + r * 112
    s.text(16, y - 14, n, { size: 21, bold: true, anchor: 'start', c })
    s.line(14, y, 430, y).line(14, y + 58, 430, y + 58)
    for (const i of cars) s.box(22 + i * 41, y + 16, 32, 26, c, [], { r: 7 })
    s.box(452, y - 18, 134, 84, c, [`*${t}`, `~${k}`], { size: 25, hatch: r === 2 })
  })
  s.text(300, 414, 'The last 10% costs more than the first 90%.', { size: 20 })
})

draw('s6_plan', 500, 'Capacity planning in five steps: 408,000 tokens fit on one GPU, 800 requests are in flight, the arithmetic needs 1.44 GPUs, one GPU serves 30 requests per second in time, so 100 requests per second need 6 GPUs.', (s) => {
  s.text(300, 30, '100 requests per second. How many GPUs?', { size: 23, bold: true })
  ;[['What fits on one GPU?', 'weights first, then KV cache', '408,000', 'tokens', 1], ['How much is in flight?', "Little's law: 100 × 8 s", '800', 'requests', 1], ['How much arithmetic?', 'to read all the prompts', '1.44', 'GPUs, or more', 2], ['How much fits in the SLO?', 'the simulator, one GPU', '30', 'per second', 4], ['How many GPUs?', '100 ÷ (0.7 × 30), + 1 spare', '6', 'GPUs', 3]].forEach(([q, d, a, u, c], i) => {
    const y = 52 + i * 88
    if (i < 4) s.line(40, y + 64, 40, y + 100, 0)
    s.circle(40, y + 38, 46, c, String(i + 1), 22)
    s.text(78, y + 34, q, { size: 21, bold: true, anchor: 'start' }).text(78, y + 60, d, { size: 19.5, anchor: 'start', c: 'q' })
    s.box(412, y, 174, 76, c, [`*${a}`, `~${u}`], { size: 24, hatch: i === 4 })
  })
})

draw('s6_levers', 440, 'Four ways to pay less. Bigger batches: 4,524 to 114 microseconds per token. Fewer bits: 6 GPUs to 3. Reused prefixes: 462.3 to 22.3 milliseconds of prefill. Fewer idle hours: 30 percent busy costs 3.3 times more.', (s) => {
  s.text(300, 30, 'four ways to pay less for a token', { size: 23, bold: true })
  ;[['bigger batches', '4,524 µs per token', 1, '114 µs', 114 / 4524], ['fewer bits', '6 GPUs in BF16', 4, '3 GPUs in FP8', 0.5], ['reused prefixes', '462.3 ms prefill', 2, '22.3 ms', 22.3 / 462.3], ['fewer idle hours', '30% busy: 3.3 ×', 3, '100% busy: 1 ×', 1 / 3.3]].forEach(([t, a, c, b, f], i) => {
    const x = 14 + (i % 2) * 294, y = 50 + (i >> 1) * 194
    s.box(x, y, 278, 180, c)
    s.text(x + 139, y + 34, t, { size: 22, bold: true, c })
    s.text(x + 20, y + 66, a, { size: 19.5, anchor: 'start' }).box(x + 20, y + 76, 238, 22, 0, [], { r: 5 })
    s.text(x + 20, y + 128, b, { size: 20, bold: true, anchor: 'start' }).box(x + 20, y + 138, Math.max(6, 238 * f), 22, c, [], { r: Math.min(5, Math.max(6, 238 * f) / 2.2), hatch: f > 0.1 })
  })
})

draw('s6_retry', 470, 'A retry storm as a loop. A 10-second freeze makes a long queue. Requests time out, clients send them again, and the server works on both copies, so the queue grows. Refusing new work when the queue is long cuts the loop.', (s) => {
  s.box(14, 14, 250, 48, 'bad', ['*a 10-second freeze'], { size: 20 }).arrow(139, 66, 139, 98, 'bad', { dash: true })
  s.text(282, 45, 'gone soon, but the loop goes on', { size: 19.5, anchor: 'start', c: 'q' })
  s.box(14, 104, 250, 76, 2, ['*long queue', '~everybody waits']).box(336, 104, 250, 76, 2, ['*requests time out', '~after 10 seconds'])
  s.box(336, 252, 250, 76, 2, ['*clients retry', '~the same question again']).box(14, 252, 250, 76, 2, ['*double work', '~old copy and new copy'])
  s.arrow(270, 142, 329, 142, 2, { thick: true }).arrow(461, 186, 461, 245, 2, { thick: true }).arrow(329, 290, 270, 290, 2, { thick: true }).arrow(139, 246, 139, 187, 2, { thick: true })
  s.cross(139, 218, 12)
  s.text(166, 212, 'cut it here: refuse', { size: 20, bold: true, anchor: 'start', c: 3 }).text(166, 236, 'when the queue is long', { size: 20, bold: true, anchor: 'start', c: 3 })
  s.text(300, 366, 'users who got an answer', { size: 20, bold: true })
  s.box(14, 382, 278, 74, 'bad', ['*18.7%', '~retries, no cancelling'], { size: 24 }).box(308, 382, 278, 74, 3, ['*99.6%', '~cancel and refuse early'], { size: 24, hatch: true })
})

draw('s6_map', 560, 'The topics of the seven pages: what fast means, queues near full load, how many GPUs, what a token costs, what breaks. Then five tools: benchmarks, fewer bits, routing, many fine-tunes, autoscaling.', (s) => {
  const row = (i, title, sub) => {
    const y = 12 + i * 80
    s.circle(28, y + 32, 38, 0, String(i + 1)).text(196, y + 27, title, { size: 22, bold: true, anchor: 'start' }).text(196, y + 54, sub, { size: 19.5, c: 'q', anchor: 'start' })
    if (i < 4) s.arrow(28, y + 55, 28, y + 90, 0)
    return y
  }
  let y = row(0, 'What "fast" means', 'first word, gaps, and a promise')
  s.box(66, y + 22, 34, 22, 'bad', [], { r: 5 }); for (let k = 0; k < 4; k++) s.box(110 + k * 18, y + 22, 12, 22, 3, [], { r: 3 })
  y = row(1, 'Queues near full load', 'why the wait explodes')
  s.curve([[66, y + 58], [112, y + 55], [140, y + 46], [156, y + 28], [162, y + 6]], 'bad', { thick: true }).line(66, y + 62, 174, y + 62, 0)
  y = row(2, 'How many GPUs', 'five steps on paper')
  for (let k = 0; k < 6; k++) s.box(68 + (k % 3) * 36, y + 8 + (k > 2 ? 28 : 0), 30, 22, 1, [], { r: 4, hatch: k === 5 })
  y = row(3, 'What a token costs', 'reading is cheap, writing is not')
  s.box(68, y + 40, 24, 18, 1, [], { r: 4 }).box(104, y + 10, 62, 48, 2, [], { r: 4 })
  y = row(4, 'What breaks', 'failures that feed themselves')
  s.arrow(74, y + 22, 164, y + 22, 'bad', { bend: -14, thick: true }).arrow(164, y + 42, 74, y + 42, 'bad', { bend: -14, thick: true })
  s.line(10, 422, 590, 422, 0, { dash: true }).text(10, 454, 'go deeper, in any order', { size: 21, bold: true, anchor: 'start' })
  ;['honest tests', 'fewer bits', 'routing'].forEach((t, i) => s.box(10 + i * 196, 466, 186, 40, 4, [t], { r: 8 }))
  ;['many fine-tunes', 'autoscaling'].forEach((t, i) => s.box(10 + i * 294, 514, 284, 40, 4, [t], { r: 8 }))
})

draw('s6_ruler', 520, 'A 4-bit ruler for the weights 0.12, 0.03, 0.05 and 0.90. With one scale the marks are 0.129 apart, so 0.03 and 0.05 fall to 0. In a pair of its own, 0.03 goes to 0.034. The 0.05 shares a pair with 0.90 and is still lost.', (s) => {
  const ruler = (y, marks) => { s.line(30, y, 574, y, 0, { thick: true }); for (let k = 0; k <= marks; k++) s.line(30 + k * 544 / marks, y - 10, 30 + k * 544 / marks, y + 10, 0) }
  const X = (w, max) => 30 + 544 * w / max
  s.text(14, 30, 'one scale for all', { size: 22, bold: true, anchor: 'start', c: 'bad' }).text(586, 30, 'marks 0.129 apart', { size: 19.5, anchor: 'end', c: 'q' })
  ruler(154, 7)
  s.circle(46, 108, 16, 1).circle(66, 108, 16, 4).circle(X(0.12, 0.9) + 14, 108, 16, 3).circle(X(0.9, 0.9), 108, 16, 2)
  s.text(8, 84, '0.03, 0.05', { size: 19.5, anchor: 'start' }).text(X(0.12, 0.9) + 38, 84, '0.12', { size: 19.5 }).text(560, 84, '0.90', { size: 19.5, bold: true, c: 2 })
  s.arrow(44, 118, 32, 142, 'bad').arrow(62, 118, 38, 142, 'bad').arrow(X(0.12, 0.9) + 12, 118, X(0.1286, 0.9), 142, 0).arrow(X(0.9, 0.9), 118, X(0.9, 0.9), 142, 0)
  s.text(30, 194, '0', { size: 21, bold: true, c: 'bad' }).text(X(0.1286, 0.9) + 4, 194, '0.129', { size: 20, bold: true }).text(560, 194, '0.900', { size: 20, bold: true })
  s.text(300, 228, 'two small weights are lost', { size: 20, bold: true, c: 'bad' })
  s.line(14, 252, 586, 252, 0, { dash: true })
  s.text(14, 292, 'a scale for each pair', { size: 22, bold: true, anchor: 'start', c: 3 }).text(586, 292, 'first pair: 0.017 apart', { size: 19.5, anchor: 'end', c: 'q' })
  ruler(396, 7)
  s.circle(X(0.03, 0.12), 350, 16, 1).circle(X(0.12, 0.12), 350, 16, 3)
  s.text(X(0.03, 0.12), 330, '0.03', { size: 19.5 }).text(560, 330, '0.12', { size: 19.5 })
  s.arrow(X(0.03, 0.12), 361, X(0.0343, 0.12), 383, 3).arrow(X(0.12, 0.12), 361, X(0.12, 0.12), 383, 3)
  s.text(X(0.0343, 0.12), 436, '0.034', { size: 20, bold: true, c: 3 }).text(560, 436, '0.120', { size: 20, bold: true, c: 3 })
  s.text(300, 472, 'the 0.03 survives', { size: 20, bold: true, c: 3 }).text(300, 504, '0.05 is paired with 0.90: still lost', { size: 20, c: 'bad' })
})

draw('s6_route', 440, 'A router chooses between a warm server, which has the prompt in its cache but a longer queue, and a free server, which must read the prompt again.', (s) => {
  s.box(200, 12, 200, 56, 0, ['*new request'], { size: 21 }).arrow(300, 72, 300, 96, 0).box(214, 100, 172, 52, 4, ['*router'], { size: 22 })
  s.arrow(240, 156, 160, 204, 3, { thick: true }).arrow(360, 156, 440, 204, 0, { dash: true })
  s.box(14, 210, 278, 176, 3).box(308, 210, 278, 176, 0)
  s.text(153, 242, 'warm server', { size: 22, bold: true, c: 3 }).text(447, 242, 'free server', { size: 22, bold: true })
  s.box(34, 256, 238, 44, 3, ['has your prompt'], { size: 20, hatch: true }).box(328, 256, 238, 44, 'bad', ['must read it all'], { size: 20 })
  s.text(34, 340, 'queue', { size: 20, anchor: 'start' }).text(328, 340, 'queue', { size: 20, anchor: 'start' })
  for (let k = 0; k < 6; k++) s.box(100 + k * 28, 322, 21, 26, 2, [], { r: 4 })
  s.box(394, 322, 21, 26, 2, [], { r: 4 })
  s.text(153, 374, 'busy', { size: 19.5, c: 'q' }).text(447, 374, 'almost nobody', { size: 19.5, c: 'q' })
  s.text(300, 424, 'Go to the warm one, until its queue is too long.', { size: 20, bold: true })
})

draw('s6_lora', 410, 'Left: 100 full copies of the model take 1.61 TB. Right: one base model of 16.1 GB and 100 thin adapters of 80 MiB each, 24.4 GB in all.', (s) => {
  s.text(146, 30, 'a copy for each team', { size: 22, bold: true, c: 'bad' }).text(454, 30, 'one base, thin sheets', { size: 22, bold: true, c: 3 })
  s.line(300, 14, 300, 396, 0, { dash: true })
  for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) s.box(18 + k * 66, 56 + r * 72, 58, 62, 2, [], { r: 6 })
  s.text(146, 296, '... 100 of them', { size: 20 })
  s.box(56, 316, 180, 78, 'bad', ['*1.61 TB', '~for 100 copies'], { size: 24 })
  s.box(330, 176, 248, 90, 2, ['*the base model', '~16.1 GB, once'], { size: 21 })
  for (let k = 0; k < 6; k++) s.box(346 + (k % 2) * 6, 156 - k * 18, 212, 11, [3, 1, 4][k % 3], [], { r: 3 })
  s.text(454, 296, '80 MiB for each sheet', { size: 20 })
  s.box(364, 316, 180, 78, 3, ['*24.4 GB', '~with 100 sheets'], { size: 24, hatch: true })
})

fs.writeFileSync(new URL('./results/sketches_p6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

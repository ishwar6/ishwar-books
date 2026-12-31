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
  s.text(300, 382, 'Only the p99 can see the red one.', { size: 21, bold: true, c: 'bad' })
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

draw('s6_plan', 500, 'Capacity planning in five steps: 408,000 tokens fit on one GPU, 800 requests are in flight, the arithmetic needs 1.52 GPUs, one GPU serves 30 requests per second in time, so 100 requests per second need 6 GPUs.', (s) => {
  s.text(300, 30, '100 requests per second. How many GPUs?', { size: 23, bold: true })
  ;[['What fits on one GPU?', 'weights first, then KV cache', '408,000', 'tokens', 1], ['How much is in flight?', "Little's law: 100 × 8 s", '800', 'requests', 1], ['How much arithmetic?', 'to read all the prompts', '1.52', 'GPUs, or more', 2], ['How much fits in the SLO?', 'the simulator, one GPU', '30', 'per second', 4], ['How many GPUs?', '100 ÷ (0.7 × 30), + 1 spare', '6', 'GPUs', 3]].forEach(([q, d, a, u, c], i) => {
    const y = 52 + i * 88
    if (i < 4) s.line(40, y + 64, 40, y + 100, 0)
    s.circle(40, y + 38, 46, c, String(i + 1), 22)
    s.text(78, y + 34, q, { size: 21, bold: true, anchor: 'start' }).text(78, y + 60, d, { size: 19.5, anchor: 'start', c: 'q' })
    s.box(412, y, 174, 76, c, [`*${a}`, `~${u}`], { size: 24, hatch: i === 4 })
  })
})

draw('s6_levers', 440, 'Four ways to pay less. Bigger batches: 4,838 to 119 microseconds per token. Fewer bits: 6 GPUs to 3. Reused prefixes: 462.3 to 22.3 milliseconds of prefill. Fewer idle hours: 30 percent busy costs 3.3 times more.', (s) => {
  s.text(300, 30, 'four ways to pay less for a token', { size: 23, bold: true })
  ;[['bigger batches', '4,838 µs per token', 1, '119 µs', 119 / 4838], ['fewer bits', '6 GPUs in BF16', 4, '3 GPUs in FP8', 0.5], ['reused prefixes', '462.3 ms prefill', 2, '22.3 ms', 22.3 / 462.3], ['fewer idle hours', '30% busy: 3.3 ×', 3, '100% busy: 1 ×', 1 / 3.3]].forEach(([t, a, c, b, f], i) => {
    const x = 14 + (i % 2) * 294, y = 50 + (i >> 1) * 194
    s.box(x, y, 278, 180, c)
    s.text(x + 139, y + 34, t, { size: 22, bold: true, c })
    s.text(x + 20, y + 66, a, { size: 19.5, anchor: 'start' }).box(x + 20, y + 76, 238, 22, 0, [], { r: 5 })
    s.text(x + 20, y + 128, b, { size: 20, bold: true, anchor: 'start' }).box(x + 20, y + 138, Math.max(6, 238 * f), 22, c, [], { r: Math.min(5, Math.max(6, 238 * f) / 2.2), hatch: f > 0.1 })
  })
})

draw('s6_retry', 470, 'A retry storm as a loop. A 10-second freeze makes a long queue. Requests time out, clients send them again, and the server works on both copies, so the queue grows. Cancelling the old copy cuts the loop.', (s) => {
  s.box(14, 14, 250, 48, 'bad', ['*a 10-second freeze'], { size: 20 }).arrow(139, 66, 139, 98, 'bad', { dash: true })
  s.text(282, 45, 'gone soon, but the loop goes on', { size: 19.5, anchor: 'start', c: 'q' })
  s.box(14, 104, 250, 76, 2, ['*long queue', '~everybody waits']).box(336, 104, 250, 76, 2, ['*requests time out', '~after 10 seconds'])
  s.box(336, 252, 250, 76, 2, ['*clients retry', '~the same question again']).box(14, 252, 250, 76, 2, ['*double work', '~old copy and new copy'])
  s.arrow(270, 142, 329, 142, 2, { thick: true }).arrow(461, 186, 461, 245, 2, { thick: true }).arrow(329, 290, 270, 290, 2, { thick: true }).arrow(139, 246, 139, 187, 2, { thick: true })
  s.cross(139, 218, 12)
  s.text(166, 212, 'cut it here: cancel', { size: 20, bold: true, anchor: 'start', c: 3 }).text(166, 236, 'the old copy', { size: 20, bold: true, anchor: 'start', c: 3 })
  s.text(300, 366, 'users who got an answer in time', { size: 20, bold: true })
  s.box(14, 382, 278, 74, 'bad', ['*18.7%', '~retries, no cancelling'], { size: 24 }).box(308, 382, 278, 74, 3, ['*100%', '~retries, with cancelling'], { size: 24, hatch: true })
})

fs.writeFileSync(new URL('./results/sketches_p6.json', import.meta.url), JSON.stringify(F, null, 1))
console.log(Object.keys(F).length, 'sketches,', Math.round(Object.values(F).join('').length / 1024), 'KB')

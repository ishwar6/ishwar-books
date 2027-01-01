// Checks the sums behind the simulators and the scene attn_spread of the first two maths pages (src/three/attn/part6.ts).
// Usage: node code/attention/part6_labs_check.mjs
import fs from 'node:fs'
import { bell, DRAW, FIRST, INPUT, learn, MEASURED, pass, SIZES, softmax, spreadOf } from '../../src/three/attn/part6.ts'

let bad = 0
const ok = (name, good, note = '') => { if (!good) bad++; console.log(good ? 'PASS' : 'FAIL', name, note) }
const near = (a, b, e) => a.flat().every((x, i) => Math.abs(x - b.flat()[i]) <= e)

// 1. the page's example, to three decimals
const task = { out: [1, 1], extra: 0, alone: false }, p = pass(FIRST, task), E = 0.00101
const page = {
  A: [[0.670, 0.330], [0.5, 0.5]], Z: [[1.340, 1.321], [1, 2]], Y: [[2.660, 1.321], [3, 2]], dZ: [[1, 1], [0, 1]], dA: [[2, 4], [0, 4]], dG: [[-0.442, 0.442], [-1, 1]],
  dQ: [[-0.313, 0.313], [-0.707, 0.707]], dK: [[-1.020, -0.707], [1.020, 0.707]], dV: [[0.670, 1.170], [0.330, 0.830]],
}
for (const [k, v] of Object.entries(page)) ok(`page: ${k}`, near(p[k], v, E))
const W = { Q: [[-1.020, 1.020], [-0.707, 0.707]], K: [[0, 0], [1.020, 0.707]], V: [[1, 2], [0.330, 0.830]], O: [[1.340, 1], [1.321, 2]] }
for (const [k, v] of Object.entries(W)) ok(`page: signal of W_${k}`, near(p.d[k], v, E))
ok('page: loss 4.660, after one step 4.473', p.loss.toFixed(3) === '4.660' && pass(learn(FIRST, p.d), task).loss.toFixed(3) === '4.473')

// 2. every signal against a finite difference, over the range of the sliders, before and after training
const h = 1e-5
let worst = 0, count = 0, finite = true, falls = true
for (const a of [-1, -0.5, 0, 0.5, 1]) for (const b of [-1, 0, 1]) for (const extra of [-4, 0, 1.5, 4]) for (const alone of [false, true]) {
  const t = { out: [a, b], extra, alone }
  let w = FIRST, before = pass(w, t).loss
  for (let s = 0; s <= 30; s++) {
    const r = pass(w, t)
    finite &&= [r.Q, r.K, r.V, r.A, r.Z, r.Y, r.dA, r.dG, r.dQ, r.dK, [[r.loss]]].flat(2).every(Number.isFinite)
    if (s && r.loss > before + 1e-9) falls = false
    before = r.loss
    if (s === 0 || s === 30) for (const m of ['Q', 'K', 'V', 'O']) for (const i of [0, 1]) for (const j of [0, 1]) {
      const to = (d) => { const c = structuredClone(w); c[m][i][j] += d; return pass(c, t).loss }
      worst = Math.max(worst, Math.abs((to(h) - to(-h)) / (2 * h) - r.d[m][i][j]))
      count++
    }
    w = learn(w, r.d)
  }
}
ok(`${count} signals of the weights equal finite differences`, worst < 1e-6, `largest gap ${worst.toExponential(1)}`)
// The signals of scores, queries and keys: a second, separate forward pass from G, or from Q and K.
const head = (G, V, out) => { const Z = G.map(softmax).map((r) => V[0].map((_, j) => r[0] * V[0][j] + r[1] * V[1][j])), Y = Z.map((r) => [r[0] * FIRST.O[0][0] + r[1] * FIRST.O[1][0], r[0] * FIRST.O[0][1] + r[1] * FIRST.O[1][1]]); return out[0] * Y[0][0] + out[1] * Y[1][1] }
const grid = (Q, K, extra) => Q.map((q, i) => K.map((k, j) => (q[0] * k[0] + q[1] * k[1]) / Math.SQRT2 + (i === 0 && j === 1 ? extra : 0)))
worst = 0
for (const out of [[1, 1], [-1, 0.5]]) for (const extra of [0, 2]) {
  const r = pass(FIRST, { out, extra, alone: false }), slope = (m, f) => m.map((row, i) => row.map((_, j) => { const to = (d) => { const c = structuredClone(m); c[i][j] += d; return f(c) }; return (to(h) - to(-h)) / (2 * h) }))
  for (const [got, want] of [[r.dG, slope(r.G, (G) => head(G, r.V, out))], [r.dQ, slope(r.Q, (Q) => head(grid(Q, r.K, extra), r.V, out))], [r.dK, slope(r.K, (K) => head(grid(r.Q, K, extra), r.V, out))], [r.dV, slope(r.V, (V) => head(r.G, V, out))]])
    got.flat().forEach((x, i) => { worst = Math.max(worst, Math.abs(x - want.flat()[i])) })
}
ok('signals of scores, queries, keys and values equal finite differences', worst < 1e-6, `largest gap ${worst.toExponential(1)}`)
ok('30 steps from every setting: all numbers finite, and the loss never rises', finite && falls)
const alone = pass(FIRST, { out: [1, 1], extra: 0, alone: true })
ok('mask: the scores of word 1 get no signal', near(alone.dG, [[0, 0], [-1, 1]], 1e-12))
ok('input of the example', JSON.stringify(INPUT) === '[[1,0],[1,1]]')

// 3. the draw of attn_spread, and the measured table
const saved = JSON.parse(fs.readFileSync(new URL('./results/part6_check.json', import.meta.url))).results
const raw = saved['measured top shares without the division'].got, div = saved['measured top shares with it'].got
ok('table = saved measurement', SIZES.every((d, i) => Math.abs(MEASURED[d][0] - raw[i]) < 6e-4 && Math.abs(MEASURED[d][1] - div[i]) < 6e-4))
const miss = (z) => SIZES.reduce((t, d) => t + Math.abs(Math.max(...softmax(z.map((x) => x * Math.sqrt(d)))) - MEASURED[d][0]), 0) + 2 * Math.abs(Math.max(...softmax(z)) - 0.1076) + Math.abs(spreadOf(z) - 1)
const mine = miss(DRAW)
let better = 0
for (let s = 1; s <= 20000; s++) if (miss(bell(64, s)) < mine - 1e-12) better++
ok('no seed from 1 to 20,000 is closer to the averages', better === 0, `distance ${mine.toFixed(3)}`)
for (const d of SIZES) { const s = DRAW.map((z) => z * Math.sqrt(d)); console.log(`   d = ${d}: spread ${spreadOf(s).toFixed(1)}, top share ${(Math.max(...softmax(s)) * 100).toFixed(1)}%, divided ${(Math.max(...softmax(DRAW)) * 100).toFixed(1)}%`) }
console.log(bad ? `${bad} FAILED` : 'ALL PASS')
process.exit(bad ? 1 : 0)

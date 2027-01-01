/** The numbers of the three scenes of the maths pages. Checked by code/attention/part6_check.py. */
export type Heat = 'cold' | 'one' | 'hot'
export const SCORES = [2, 1, 0], TAU: Record<Heat, number> = { cold: 0.25, one: 1, hot: 5 }
export function shares(tau: number) {
  const e = SCORES.map((s) => Math.exp((s - SCORES[0]) / tau)), sum = e[0] + e[1] + e[2]
  return e.map((x) => x / sum)
}
/** e to the entropy: how many words the head really looks at. */
export const spread = (a: number[]) => Math.exp(-a.reduce((h, x) => h + (x > 0 ? x * Math.log(x) : 0), 0))

export type Mark = 'turn' | 'add'
export const PLACES = 12, STEP = Math.PI / 6, APART = 2
/** Query and key are both (1, 0). Turned by their places, or with the wave of their place added. */
export const score = (way: Mark, i: number, j: number) => Math.cos(STEP * (i - j)) + (way === 'add' ? 1 + Math.sin(STEP * i) + Math.sin(STEP * j) : 0)
export function onDiagonal(way: Mark) {
  const v = Array.from({ length: PLACES - APART }, (_, j) => score(way, j + APART, j))
  return [Math.min(...v), Math.max(...v)]
}

export type Beta = 'half' | 'one' | 'two'
export const BETA: Record<Beta, number> = { half: 0.5, one: 1, two: 2 }

// ---- attn_spread: 64 keys that mean nothing
export type Size = '16' | '64' | '256' | '1024'
export const SIZES: Size[] = ['16', '64', '256', '1024']
/** The table of the page: 10,000 random queries, 64 random keys each. Checked against results/part6_check.json by part6_labs_check.mjs. */
export const MEASURED: Record<Size, [number, number]> = { 16: [0.576, 0.107], 64: [0.796, 0.108], 256: [0.896, 0.107], 1024: [0.95, 0.108] }
/** `n` numbers from a bell curve (mean 0, variance 1), always the same ones for one seed. */
export function bell(n: number, seed: number) {
  let a = seed
  const next = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  return Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()))
}
/** One draw. Of the seeds 1 to 20,000, this one is closest to the measured averages at all four sizes. */
export const DRAW = bell(64, 3714)
export function softmax(s: number[]) {
  const top = Math.max(...s), e = s.map((x) => Math.exp(x - top)), sum = e.reduce((a, b) => a + b, 0)
  return e.map((x) => x / sum)
}
export const spreadOf = (s: number[]) => { const m = s.reduce((a, b) => a + b, 0) / s.length; return Math.sqrt(s.reduce((a, x) => a + (x - m) ** 2, 0) / s.length) }

// ---- attn_lab_backward: the hand example of the page, two words with two numbers each
export type M2 = number[][]
export interface Weights { Q: M2; K: M2; V: M2; O: M2 }
export const INPUT: M2 = [[1, 0], [1, 1]], RATE = 0.01
export const FIRST: Weights = { Q: [[1, 0], [0, 1]], K: [[1, 0], [-1, 1]], V: [[2, 0], [-2, 4]], O: [[1, 0], [1, 1]] }
const mul = (a: M2, b: M2): M2 => a.map((r) => b[0].map((_, j) => r.reduce((t, x, l) => t + x * b[l][j], 0)))
const turned = (a: M2): M2 => a[0].map((_, j) => a.map((r) => r[j]))
const times = (a: M2, f: number): M2 => a.map((r) => r.map((x) => x * f))
/** What the reader sets. `out`: the factors of the two outputs in the loss. `extra`: added to the score of word 1 for word 2. `alone`: word 1 may not see word 2. */
export interface Task { out: [number, number]; extra: number; alone: boolean }
/** Forward through one head, and the training signal (d...) of every table on the way back. */
export function pass(w: Weights, { out, extra, alone }: Task) {
  const Q = mul(INPUT, w.Q), K = mul(INPUT, w.K), V = mul(INPUT, w.V), root = Math.SQRT2
  const G = times(mul(Q, turned(K)), 1 / root)
  G[0][1] = alone ? -Infinity : G[0][1] + extra
  const A = G.map(softmax), Z = mul(A, V), Y = mul(Z, w.O)
  const dY = [[out[0], 0], [0, out[1]]], dZ = mul(dY, turned(w.O)), dA = mul(dZ, turned(V))
  const mean = A.map((r, i) => r.reduce((t, a, j) => t + a * dA[i][j], 0))
  const dG = A.map((r, i) => r.map((a, j) => a * (dA[i][j] - mean[i])))
  const dQ = times(mul(dG, K), 1 / root), dK = times(mul(turned(dG), Q), 1 / root), dV = mul(turned(A), dZ), back = turned(INPUT)
  const d: Weights = { Q: mul(back, dQ), K: mul(back, dK), V: mul(back, dV), O: mul(turned(Z), dY) }
  return { Q, K, V, G, A, Z, Y, loss: out[0] * Y[0][0] + out[1] * Y[1][1], dY, dZ, dA, mean, dG, dQ, dK, dV, d }
}
/** One training step: every weight moves against its slope. */
export function learn(w: Weights, d: Weights): Weights {
  const move = (a: M2, b: M2) => a.map((r, i) => r.map((x, j) => x - RATE * b[i][j]))
  return { Q: move(w.Q, d.Q), K: move(w.K, d.K), V: move(w.V, d.V), O: move(w.O, d.O) }
}

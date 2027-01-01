/** Scene attn_rank: made-up words of 3 numbers that lie near a plane, and the best plane and line for them. */
type V3 = [number, number, number]
export const POINTS = 46
export const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
/** A fixed list of random numbers (mulberry32), so every visit shows the same cloud. */
function random(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
/** The words: wide along one tilted direction, less wide along a second, thin along the third. The average is moved to the centre. */
export const CLOUD: V3[] = (() => {
  const next = random(6), bell = () => (next() + next() + next() + next() - 2) * Math.sqrt(3)   // mean 0, variance 1, never above 3.5
  const a = 0.42, b = -0.42, u: V3 = [Math.cos(a), Math.sin(a), 0], w: V3 = [-Math.sin(a) * Math.sin(b), Math.cos(a) * Math.sin(b), Math.cos(b)], n: V3 = [-Math.sin(a) * Math.cos(b), Math.cos(a) * Math.cos(b), -Math.sin(b)]
  const raw = Array.from({ length: POINTS }, () => { const p = bell() * 0.62, q = bell() * 0.36, r = bell() * 0.13; return [0, 1, 2].map((i) => p * u[i] + q * w[i] + r * n[i]) as V3 })
  const mean = [0, 1, 2].map((i) => raw.reduce((s, x) => s + x[i], 0) / POINTS)
  return raw.map((x) => x.map((v, i) => v - mean[i]) as V3)
})()
/** Eigenvectors of a symmetric 3 x 3 matrix by Jacobi turns: turn two axes until the entry between them is 0, and repeat. */
export function eigen(start: number[][]) {
  const m = start.map((r) => [...r]), v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  for (let round = 0; round < 30; round++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
    if (Math.abs(m[p][q]) < 1e-14) continue
    const a = 0.5 * Math.atan2(2 * m[p][q], m[q][q] - m[p][p]), c = Math.cos(a), s = Math.sin(a)
    for (let i = 0; i < 3; i++) { const x = m[i][p], y = m[i][q]; m[i][p] = c * x - s * y; m[i][q] = s * x + c * y }
    for (let i = 0; i < 3; i++) { const x = m[p][i], y = m[q][i]; m[p][i] = c * x - s * y; m[q][i] = s * x + c * y }
    for (let i = 0; i < 3; i++) { const x = v[i][p], y = v[i][q]; v[i][p] = c * x - s * y; v[i][q] = s * x + c * y }
  }
  return [0, 1, 2].map((k) => ({ size: m[k][k], dir: [v[0][k], v[1][k], v[2][k]] as V3 })).sort((a, b) => b.size - a.size)
}
/** The three directions of the cloud, from B^T B. `size` is the squared singular value: how much of the spread lies along `dir`. */
export const DIRS = eigen([0, 1, 2].map((i) => [0, 1, 2].map((j) => CLOUD.reduce((s, x) => s + x[i] * x[j], 0))))
const ALL = DIRS.reduce((s, d) => s + d.size, 0)
export const part = (k: number) => DIRS[k].size / ALL
export type Keep = '3' | '2' | '1'
export const kept = (k: Keep) => DIRS.slice(0, Number(k)).reduce((s, d) => s + d.size, 0) / ALL

/** Scene attn_stairs: which earlier words each word reads. Row r (from 0) is word r + 1, column j is the word it looks at. */
export const WINDOW = 3
export const sees = (r: number, j: number, windowed: boolean) => j <= r && (!windowed || r - j < WINDOW)
/** Pairs counted one by one in the first `rows` rows. */
export function pairs(rows: number, windowed: boolean) {
  let sum = 0
  for (let r = 0; r < rows; r++) for (let j = 0; j <= r; j++) if (sees(r, j, windowed)) sum++
  return sum
}

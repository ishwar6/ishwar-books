/** The small calculations behind the 3D scenes of JEPA page group 3. No three.js here: the panels read from it too. */

/** Repeatable normal numbers. */
function normals(seed: number) {
  let s = seed
  const u = () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
}

// ---------- the probe is a sheet on the cloud
export const LABELS = 12, DRAWS = 8, TRUE = 0.5, NOISE = 0.5
export type Cloud = 'round' | 'stretched'
/** the spread of the cloud along its two axes, as a standard deviation */
export const SPREAD: Record<Cloud, [number, number]> = { round: [1, 1], stretched: [Math.sqrt(1.9), Math.sqrt(0.1)] }
const base = (() => {       // 12 points with mean 0 and covariance exactly 1, 1, 0
  const g = normals(5), a = Array.from({ length: LABELS }, g), b = Array.from({ length: LABELS }, g)
  const fix = (v: number[]) => { const m = v.reduce((p, q) => p + q) / LABELS, c = v.map((x) => x - m), d = Math.sqrt(c.reduce((p, q) => p + q * q, 0) / LABELS); return c.map((x) => x / d) }
  const A = fix(a), dot = fix(b).reduce((p, q, i) => p + q * A[i], 0) / LABELS
  return [A, fix(fix(b).map((x, i) => x - dot * A[i]))]
})()
const noise = (() => { const g = normals(11); return Array.from({ length: DRAWS }, () => Array.from({ length: LABELS }, () => g() * NOISE)) })()
export const place = (m: Cloud, i: number): [number, number] => [base[0][i] * SPREAD[m][0], base[1][i] * SPREAD[m][1]]
export const answer = (m: Cloud, draw: number, i: number) => { const [a, b] = place(m, i); return TRUE * (a + b) + noise[draw][i] }
/** least squares; the two axes do not mix, because the covariance is diagonal */
export function probe(m: Cloud, draw: number): [number, number] {
  return [0, 1].map((k) => {
    let up = 0, down = 0
    for (let i = 0; i < LABELS; i++) { const z = place(m, i)[k]; up += z * answer(m, draw, i); down += z * z }
    return up / down
  }) as [number, number]
}

/** mean squared error of the prediction on new points of the same cloud, without label noise */
export const miss = (m: Cloud, draw: number) => probe(m, draw).reduce((a, w, k) => a + (w - TRUE) ** 2 * SPREAD[m][k] ** 2, 0)

// ---------- a cloud, a direction, a shadow
export const POINTS = 260, TURNS = 12, BINS = 15, EDGE = 3
export type Shape = 'round' | 'cross' | 'flat'
const cloud: Record<Shape, [number, number, number][]> = (() => {
  const g = normals(7), three = () => [g(), g(), g()] as [number, number, number]
  return {
    round: Array.from({ length: POINTS }, three),
    cross: Array.from({ length: POINTS }, (_, i) => { const [t, e, z] = three(); return [t, (i % 2 ? t : -t) + 0.1 * e, z] as [number, number, number] }),
    flat: Array.from({ length: POINTS }, () => { const [x, y, z] = three(); return [x, 0.25 * y, z] as [number, number, number] }),
  }
})()
export const points = (m: Shape) => cloud[m]
export const degrees = (step: number) => (step * 180) / TURNS
export function shadow(m: Shape, step: number): number[] {
  const r = (degrees(step) * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r)
  return cloud[m].map(([x, y]) => x * c + y * s)
}
/** height of each bar, in the units of the bell curve (the area of all bars is 1) */
export function bars(x: number[]): number[] {
  const w = (2 * EDGE) / BINS, n = new Array<number>(BINS).fill(0)
  for (const v of x) { const k = Math.floor((v + EDGE) / w); if (k >= 0 && k < BINS) n[k]++ }
  return n.map((k) => k / (x.length * w))
}
export const bell = (x: number) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI)
/** the same 17 points and the same window as the code on the page */
export function eppsPulley(x: number[]): number {
  const K = 17, dt = 3 / (K - 1)
  let sum = 0
  for (let k = 0; k < K; k++) {
    const t = k * dt, w = Math.exp((-t * t) / 2)
    let c = 0, s = 0
    for (const v of x) { c += Math.cos(t * v); s += Math.sin(t * v) }
    sum += (k === 0 || k === K - 1 ? 0.5 : 1) * ((c / x.length - w) ** 2 + (s / x.length) ** 2) * w
  }
  return 2 * x.length * sum * dt
}
export const sd = (x: number[]) => { const m = x.reduce((a, b) => a + b) / x.length; return Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length) }

// ---------- one number, folded into three
export const BEADS = 90, FOLDS = 6
const nums = (() => { const g = normals(8); return Array.from({ length: BEADS }, g).map((x) => Math.max(-2.3, Math.min(2.3, x))).sort((a, b) => a - b) })()
export const number_ = (i: number) => nums[i]
const unit = (v: number[]) => { const m = v.reduce((a, b) => a + b) / v.length, c = v.map((x) => x - m), d = sd(c); return c.map((x) => x / d) }
const less = (v: number[], w: number[]) => { const k = v.reduce((a, b, i) => a + b * w[i], 0) / v.length; return v.map((x, i) => x - k * w[i]) }
const U = unit(nums), V = unit(less(unit(nums.map((x) => x * x)), U)), W = unit(less(less(unit(nums.map((x) => x ** 3)), U), V))
/** three functions of one number, each with variance 1 and with covariance 0 between them */
export const folded = (i: number, step: number): [number, number, number] => [U[i], (V[i] * step) / FOLDS, (W[i] * step) / FOLDS]
/** the Epps-Pulley number of the second coordinate, after the whole fold */
export const foldedTest = () => eppsPulley(V)
/** effective rank: exp of the entropy of the singular values 1, b, b */
export function rank(step: number) {
  const b = step / FOLDS, p = [1, b, b].map((x) => x / (1 + 2 * b)).filter((x) => x > 0)
  return Math.exp(-p.reduce((a, x) => a + x * Math.log(x), 0))
}

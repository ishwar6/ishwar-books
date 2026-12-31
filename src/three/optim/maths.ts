/** The arithmetic behind the optimizer scenes, kept apart from the drawing so it can be checked on its own. */
import curves from '../../../code/optimizer-lab/results/curves.json' with { type: 'json' }

export type V2 = [number, number]
export type V3 = [number, number, number]
export type M3 = [V3, V3, V3]

export function random(seed: number) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
const normal = (rnd: () => number) => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd())

/* ---------- AdamW: a valley with one steep and one flat direction ---------- */
export const VALLEY = { steep: 40, flat: 0.2, steps: 60, gdRate: 0.045, rate: 0.032, beta1: 0.9, beta2: 0.95, decay: 0.1, eps: 1e-8 }
export const valley = ([x, y]: V2) => (VALLEY.steep * x * x + VALLEY.flat * y * y) / 2
const slope = ([x, y]: V2): V2 => [VALLEY.steep * x, VALLEY.flat * y]
export interface Walk { at: V2[]; grad: V2[]; move: V2[] }

/** Step in proportion to the slope. */
export function gradientDescent(start: V2): Walk {
  const w: Walk = { at: [start], grad: [], move: [] }
  for (let t = 0; t < VALLEY.steps; t++) {
    const p = w.at[t], g = slope(p), d: V2 = [-VALLEY.gdRate * g[0], -VALLEY.gdRate * g[1]]
    w.grad.push(g); w.move.push(d); w.at.push([p[0] + d[0], p[1] + d[1]])
  }
  return w
}
/** AdamW as in optimizers.py, with both averages corrected for their start at zero and a cosine schedule down to 10%. */
export function adamw(start: V2): Walk {
  const w: Walk = { at: [start], grad: [], move: [] }, m = [0, 0], v = [0, 0], { beta1, beta2, decay, eps, steps } = VALLEY
  for (let t = 1; t <= steps; t++) {
    const p = w.at[t - 1], g = slope(p), rate = VALLEY.rate * (0.1 + 0.45 * (1 + Math.cos((Math.PI * (t - 1)) / steps)))
    const d = [0, 1].map((i) => {
      m[i] = beta1 * m[i] + (1 - beta1) * g[i]
      v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i]
      return -rate * ((m[i] / (1 - beta1 ** t)) / (Math.sqrt(v[i] / (1 - beta2 ** t)) + eps) + decay * p[i])
    }) as V2
    w.grad.push(g); w.move.push(d); w.at.push([p[0] + d[0], p[1] + d[1]])
  }
  return w
}

/* ---------- Muon: every stretch pushed towards 1 ---------- */
export const mul = (a: M3, b: M3) => a.map((r) => [0, 1, 2].map((j) => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j])) as M3
export const flip = (a: M3) => [0, 1, 2].map((i) => [a[0][i], a[1][i], a[2][i]]) as M3
export const diag = (d: V3): M3 => [[d[0], 0, 0], [0, d[1], 0], [0, 0, d[2]]]
const mix = (k: number, a: M3, q: number, b: M3) => a.map((r, i) => r.map((x, j) => k * x + q * b[i][j])) as M3
const frobenius = (a: M3) => Math.hypot(...a.flat())
export function turn(a: number, b: number, c: number): M3 {
  const [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)]
  return mul(mul([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], [[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]), [[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
}
export const U = turn(0.25, -0.35, 0.45), V = turn(-0.8, 0.5, 1.1)
/** The same five steps and the same three coefficients as `orthogonalize` in optimizers.py. Returns the matrix before and after every step. */
export function orthogonalize(g: M3, steps = 5): M3[] {
  const size = frobenius(g) + 1e-7
  let x = g.map((r) => r.map((e) => e / size)) as M3
  const out = [x]
  for (let s = 0; s < steps; s++) {
    const a = mul(x, flip(x)), b = mix(-4.775, a, 2.0315, mul(a, a))
    x = mix(3.4445, x, 1, mul(b, x))
    out.push(x)
  }
  return out
}
/** Stretch of `x` along the directions U and V share with the matrix it came from. */
export const stretches = (x: M3) => { const s = mul(mul(flip(U), x), V); return [s[0][0], s[1][1], s[2][2]] as V3 }
export const withStretches = (d: V3) => mul(mul(U, diag(d)), flip(V))

/* ---------- The race: one real pair of runs, 17.4M model, seed 33 ---------- */
export const TARGET = 2.09
export type Clock = 'tokens' | 'seconds'
const runs = { adamw: curves.adamw, combined: curves.combined_12m }
export type Runner = keyof typeof runs
export const track = (r: Runner, clock: Clock): V2[] => runs[r].map((p) => [clock === 'tokens' ? p.tokens / 1e6 : p.seconds, p.val])
export function lossAt(path: V2[], x: number) {
  const i = path.findIndex((p) => p[0] >= x)
  if (i < 0) return path[path.length - 1][1]
  if (i === 0) return path[0][1]
  const [a, b] = [path[i - 1], path[i]]
  return a[1] + ((x - a[0]) / (b[0] - a[0])) * (b[1] - a[1])
}
/** Where the straight line between two measurements first reaches `loss`. */
export function crossing(path: V2[], loss = TARGET) {
  const i = path.findIndex((p) => p[1] <= loss), a = path[i - 1], b = path[i]
  return a[0] + ((a[1] - loss) / (a[1] - b[1])) * (b[0] - a[0])
}

/* ---------- The weight average: A = d A + (1 - d) W ---------- */
export const BOWL = { steps: 420, step: 0.17, noise: 1.35 }
export const bowl = ([x, y]: V2) => (x * x + y * y) / 2
export function jitter(d: number, seed = 5) {
  const rnd = random(seed), w: V2[] = [[0.86, 0.62]], avg: V2[] = [[0.86, 0.62]]
  for (let t = 0; t < BOWL.steps; t++) {
    const [x, y] = w[t], g: V2 = [x + BOWL.noise * normal(rnd) * 0.4, y + BOWL.noise * normal(rnd) * 0.4], n = Math.hypot(...g) || 1
    const next: V2 = [x - (BOWL.step * g[0]) / n, y - (BOWL.step * g[1]) / n], a = avg[t]
    w.push(next)
    avg.push([d * a[0] + (1 - d) * next[0], d * a[1] + (1 - d) * next[1]])
  }
  return { w, avg }
}

/* ---------- The data-aware step, for a layer with three inputs and one output ---------- */
export const DAMP = 0.1
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export const unit = (a: V3) => { const n = Math.hypot(...a); return a.map((x) => x / n) as V3 }
export const apply = (m: M3, v: V3) => m.map((r) => dot(r, v)) as V3
export const angle = (a: V3, b: V3) => (Math.acos(Math.min(1, dot(unit(a), unit(b)))) * 180) / Math.PI
export function inverse(m: M3): M3 {
  const [[a, b, c], [d, e, f], [g, h, i]] = m, k = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  return [[(e * i - f * h) / k, (c * h - b * i) / k, (b * f - c * e) / k], [(f * g - d * i) / k, (a * i - c * g) / k, (c * d - a * f) / k], [(d * h - e * g) / k, (b * g - a * h) / k, (a * e - b * d) / k]]
}
export const BUSY = unit([0.94, 0.28, 0.2])
export const WANTED = unit([0.5, 0.95, 0.35])

/** Inputs whose energy along BUSY is `share` of the whole, and the two steps they lead to. */
export function dataAware(share: number, n = 420, seed = 11) {
  const rnd = random(seed), side = unit([-BUSY[1], BUSY[0], 0]), up: V3 = [BUSY[1] * side[2] - BUSY[2] * side[1], BUSY[2] * side[0] - BUSY[0] * side[2], BUSY[0] * side[1] - BUSY[1] * side[0]]
  const raw = Array.from({ length: n }, () => [normal(rnd), normal(rnd), normal(rnd)] as V3)
  // make the sample exactly even first (Gram-Schmidt over the three columns), then give each direction its energy
  const col = [0, 1, 2].map((k) => raw.map((r) => r[k]))
  col.forEach((c, k) => {
    for (let j = 0; j < k; j++) { const f = c.reduce((s, x, i) => s + x * col[j][i], 0) / n; c.forEach((_, i) => { c[i] -= f * col[j][i] }) }
    const len = Math.sqrt(c.reduce((s, x) => s + x * x, 0) / n)
    c.forEach((_, i) => { c[i] /= len })
  })
  const amp = [Math.sqrt(3 * share), Math.sqrt((3 * (1 - share)) / 2), Math.sqrt((3 * (1 - share)) / 2)]
  const inputs = raw.map((_, i) => [0, 1, 2].map((k) => col[0][i] * amp[0] * BUSY[k] + col[1][i] * amp[1] * side[k] + col[2][i] * amp[2] * up[k]) as V3)
  // C = average of x x^T
  const C = [0, 1, 2].map((a) => [0, 1, 2].map((b) => inputs.reduce((s, x) => s + x[a] * x[b], 0) / n)) as M3
  const c = (C[0][0] + C[1][1] + C[2][2]) / 3
  const P = inverse(C.map((r, a) => r.map((x, b) => x / c + (a === b ? DAMP : 0))) as M3)
  // squared error, one output: the gradient is the wanted change times C. With one row, orth() only sets the length to 1.
  const M = apply(C, WANTED), muon = unit(M), aware = unit(apply(P, M))
  return { inputs, C, P, muon, aware, muonOff: angle(muon, WANTED), awareOff: angle(aware, WANTED), share: dot(apply(C, BUSY), BUSY) / (3 * c) }
}

/** The small calculations behind the 3D scenes of JEPA page group 9. No three.js here: the panels read from it too. */

// ---------- page 37: one batch, two knobs, four losses
type P = [number, number]
/** look one (the guesses) and look two (the targets) of the balls A to D: the same numbers as in code/jepa/g9_learning.py */
export const LOOKS: [P[], P[]] = [[[1, 1], [1, 0], [-1, 0], [-1, -1]], [[1, 0.5], [1, -0.5], [-1, 0.5], [-1, -0.5]]]
/** 'many' is LeJEPA with every ball 64 times in the batch, so 256 balls */
export type Rule = 'agree' | 'infonce' | 'vicreg' | 'lejepa' | 'many'
export const WIDE = 1.6, STEPS = 8, LAMBDA = 0.05, TIMES = 64
const TS = Array.from({ length: 17 }, (_, k) => (k * 3) / 16), ANGLES = Array.from({ length: 24 }, (_, k) => (k * Math.PI) / 24)
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
const gap2 = (p: P, q: P) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
/** mean squared distance between the two looks */
const inv = ([a, b]: P[][]) => mean(a.map((p, i) => gap2(p, b[i])))
const co = (s: P[], j: number, k: number) => s.reduce((a, p) => a + p[j] * p[k], 0) / (s.length - 1)   // the means are 0
/** the Epps-Pulley number of one shadow, with 17 values of t */
export function test(x: number[]): number {
  let sum = 0
  TS.forEach((t, k) => {
    const bell = Math.exp((-t * t) / 2), c = mean(x.map((v) => Math.cos(t * v))), s = mean(x.map((v) => Math.sin(t * v)))
    sum += (k === 0 || k === 16 ? 0.5 : 1) * ((c - bell) ** 2 + s * s) * bell
  })
  return 2 * x.length * sum * (3 / 16)
}
const sigreg = (s: P[]) => mean(ANGLES.map((a) => test(s.map((p) => p[0] * Math.cos(a) + p[1] * Math.sin(a)))))
const LOSS: Record<Rule, (s: P[][]) => number> = {
  agree: inv,
  infonce: ([a, b]) => mean(a.map((p, i) => gap2(p, b[i]) + Math.log(b.reduce((z, q) => z + Math.exp(-gap2(p, q)), 0)))),
  vicreg: (s) => 25 * inv(s) + s.reduce((a, q) => a + 12.5 * [0, 1].reduce((h, j) => h + Math.max(0, 1 - Math.sqrt(co(q, j, j) + 1e-4)), 0) + co(q, 0, 1) ** 2, 0),
  lejepa: (s) => ((1 - LAMBDA) * inv(s)) / 8 + LAMBDA * mean(s.map(sigreg)),
  many: (s) => ((1 - LAMBDA) * inv(s)) / 8 + LAMBDA * TIMES * mean(s.map(sigreg)),   // the test carries the factor N, the agreement does not
}
/** the loss when number 1 of every embedding is multiplied by u and number 2 by w */
export const loss = (r: Rule, u: number, w: number) => LOSS[r](LOOKS.map((look) => look.map((p): P => [p[0] * u, p[1] * w])))
const GRID = 24, grids: Partial<Record<Rule, { z: number[]; top: number; low: number }>> = {}
function grid(r: Rule) {
  return (grids[r] ??= (() => { const z = Array.from({ length: (GRID + 1) ** 2 }, (_, i) => loss(r, ((i % (GRID + 1)) * WIDE) / GRID, (Math.floor(i / (GRID + 1)) * WIDE) / GRID)); return { z, top: Math.max(...z), low: Math.min(...z) } })())
}
/** height between 0 (the lowest place of the picture) and 1 (the highest) */
export function high(r: Rule, u: number, w: number) {
  const { z, top, low } = grid(r), a = Math.min(GRID, (u / WIDE) * GRID), b = Math.min(GRID, (w / WIDE) * GRID), i = Math.min(GRID - 1, Math.floor(a)), j = Math.min(GRID - 1, Math.floor(b)), x = a - i, y = b - j, n = GRID + 1
  return ((1 - y) * ((1 - x) * z[j * n + i] + x * z[j * n + i + 1]) + y * ((1 - x) * z[(j + 1) * n + i] + x * z[(j + 1) * n + i + 1]) - low) / (top - low)
}
const RATE: Record<Rule, number> = { agree: 0.3, infonce: 0.3, vicreg: 0.001, lejepa: 1.2, many: 0.03 }, ways: Partial<Record<Rule, P[]>> = {}
/** where the two knobs stand at step k: they start at 1 and 1 and walk downhill */
export function knobs(r: Rule, k: number): P {
  const way = (ways[r] ??= (() => {
    let p: P = [1, 1]
    const out: P[] = [p], h = 1e-4, keep = (x: number) => Math.min(WIDE, Math.max(0, x))
    for (let s = 0; s < STEPS; s++) {
      for (let n = 0; n < 12 * (s + 1); n++) p = [keep(p[0] - (RATE[r] * (loss(r, p[0] + h, p[1]) - loss(r, p[0] - h, p[1]))) / (2 * h)), keep(p[1] - (RATE[r] * (loss(r, p[0], p[1] + h) - loss(r, p[0], p[1] - h))) / (2 * h))]
      out.push(p)
    }
    return out
  })())
  return way[Math.min(k, STEPS)]
}

// ---------- page 38: a plan of two pushes is a point, and its energy is a height
export const POWER = 0.8, GOAL = 2, ROUNDS = 5, PLANS = 40, ELITES = 6, TEMPERATURE = 0.5, LOW = -1.6, HIGH = 3.4
export type Search = 'cem' | 'mppi' | 'slope'
export const ends = (a: P) => POWER * (a[0] + a[1])
export const energy = (a: P) => (ends(a) - GOAL) ** 2
export interface Round { plans: P[]; weight: number[]; mean: P }
function normals(seed: number) {
  let s = seed
  const u = () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
}
function search(how: Search): Round[] {
  const g = normals(4), out: Round[] = []
  let m: P = [0, 0], d: P = [0.8, 0.8]
  for (let r = 0; r <= ROUNDS; r++) {
    if (how === 'slope') { out.push({ plans: [m], weight: [1], mean: m }); const k = 2 * (ends(m) - GOAL) * POWER * 0.2; m = [m[0] - k, m[1] - k]; continue }
    const plans = Array.from({ length: PLANS }, () => [m[0] + d[0] * g(), m[1] + d[1] * g()] as P), e = plans.map(energy)
    const best = [...e].sort((a, b) => a - b)[ELITES - 1], raw = e.map((x) => (how === 'cem' ? (x <= best ? 1 : 0) : Math.exp(-x / TEMPERATURE))), all = raw.reduce((a, b) => a + b), weight = raw.map((x) => x / all)
    const mid = (j: 0 | 1) => weight.reduce((a, w, i) => a + w * plans[i][j], 0), next: P = [mid(0), mid(1)]
    if (how === 'cem') d = [0, 1].map((j) => Math.sqrt(weight.reduce((a, w, i) => a + w * (plans[i][j] - next[j]) ** 2, 0))) as P
    m = next
    out.push({ plans, weight, mean: m })
  }
  return out
}
const found: Partial<Record<Search, Round[]>> = {}
export const round = (how: Search, k: number) => (found[how] ??= search(how))[Math.min(k, ROUNDS)]

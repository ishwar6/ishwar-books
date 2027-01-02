/** The numbers behind the 3D scenes of JEPA page group 8. Nothing here needs three.js. */
function dice(seed: number) {
  let a = seed >>> 0
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
}
const avg = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length

/* A video of 60 seconds with six scenes of uneven length. One embedding for each second, drawn as height and depth. */
export const LENGTHS = [22, 3, 14, 2, 13, 6], SECONDS = 60, CAPTIONS = 6
const MEANING: [number, number][] = [[0.1, 0.1], [0.75, -0.5], [-0.25, 0.45], [0.6, 0.5], [-0.05, -0.45], [0.5, 0]]
export const SCENE_OF = LENGTHS.flatMap((n, k) => new Array<number>(n).fill(k))
export const STREAM = (() => { const g = dice(4); return SCENE_OF.map((k): [number, number] => [MEANING[k][0] + 0.035 * g(), MEANING[k][1] + 0.035 * g()]) })()
/** Join neighbours until k pieces are left, always the pair that adds the least variance (Ward). Gives the middle second of each piece. */
export function byMeaning(k: number) {
  const parts = STREAM.map(([h, d], i) => ({ a: i, b: i + 1, h, d }))
  const cost = (i: number) => { const p = parts[i], q = parts[i + 1], n = p.b - p.a, m = q.b - q.a; return ((n * m) / (n + m)) * ((p.h - q.h) ** 2 + (p.d - q.d) ** 2) }
  while (parts.length > k) {
    let i = 0
    for (let j = 1; j < parts.length - 1; j++) if (cost(j) < cost(i)) i = j
    const p = parts[i], q = parts[i + 1], n = p.b - p.a, m = q.b - q.a
    parts.splice(i, 2, { a: p.a, b: q.b, h: (p.h * n + q.h * m) / (n + m), d: (p.d * n + q.d * m) / (n + m) })
  }
  return parts.map((p) => Math.floor((p.a + p.b) / 2))
}
export const byClock = (k: number) => Array.from({ length: k }, (_, i) => Math.floor(((i + 0.5) * SECONDS) / k))
export const PICKS: Record<string, number[]> = { clock: byClock(CAPTIONS), meaning: byMeaning(CAPTIONS) }
export const covered = (mode: string, n: number) => new Set(PICKS[mode].slice(0, n).map((s) => SCENE_OF[s])).size

/* 22 losses against the plain model. Spread between seeds 1.68 points, as in arXiv 2605.15394. */
export const LOSSES = 22, SPREAD = 1.68, SEEDS = 10, HELPS = 13, TRUE_GAIN = 3
const DRAWS = (() => { const g = dice(11); return Array.from({ length: LOSSES }, () => Array.from({ length: SEEDS }, () => SPREAD * g())) })()
const PLAIN = (() => { const g = dice(5); return Array.from({ length: SEEDS }, () => SPREAD * g()) })()
/** The mean gain of every loss after n seeds. In the mode `real`, one loss truly helps. */
export const gains = (mode: string, n: number) => DRAWS.map((d, k) => avg(d.slice(0, n)) - avg(PLAIN.slice(0, n)) + (mode === 'real' && k === HELPS ? TRUE_GAIN : 0))
export const top = (v: number[]) => v.indexOf(Math.max(...v))

/* A heart recording: 8 leads, 12 time slots. Every lead sees the same beat with its own strength. */
export const LEADS = 8, SLOTS = 12, HIDDEN = 6, LEAD = 3
const BEAT = [0.12, 0.9, 0.3, 0.2], STRENGTH = [0.7, 0.9, 0.55, 0.8, 1, 0.95, 0.75, 0.6]
export const heart = (lead: number, slot: number) => STRENGTH[lead] * BEAT[slot % BEAT.length] * (1 + 0.06 * Math.sin(slot * 2.1))
export const isHidden = (mode: string, lead: number, slot: number) => slot === HIDDEN && (mode === 'all' || lead === LEAD)

/* Two views of 26 things. Across: the signal, equal in both views. Up: the clutter. */
export const THINGS = 26, CLUTTER = 2
type P = [number, number]
export const VIEWS: Record<string, [P, P][]> = Object.fromEntries(['fresh', 'same'].map((kind) => {
  const g = dice(21)
  return [kind, Array.from({ length: THINGS }, (): [P, P] => { const s = g(), a = CLUTTER * g(), b = CLUTTER * g(); return [[s + 0.3 * g(), a], [s + 0.3 * g(), kind === 'same' ? a : b]] })]
}))
const on = (p: P, t: number) => p[0] * Math.cos(t) + p[1] * Math.sin(t)
export function corr(a: number[], b: number[]) { const x = avg(a), y = avg(b), c = (u: number[], p: number, v: number[], q: number) => avg(u.map((w, i) => (w - p) * (v[i] - q))); return c(a, x, b, y) / Math.sqrt(c(a, x, a, x) * c(b, y, b, y)) }
/** The one direction each method keeps: the longest one, or the one in which the two views agree best. */
export function keeps(method: 'rebuild' | 'predict', kind: string) {
  let best = 0, score = -Infinity
  for (let d = 0; d < 180; d++) {
    const t = (d * Math.PI) / 180, a = VIEWS[kind].map((v) => on(v[0], t)), b = VIEWS[kind].map((v) => on(v[1], t)), m = avg(a)
    const s = method === 'rebuild' ? avg(a.map((x) => (x - m) ** 2)) : corr(a, b)
    if (s > score) { score = s; best = t }
  }
  return best
}
export const METHOD: Record<string, { how: 'rebuild' | 'predict'; kind: string }> = { rebuild: { how: 'rebuild', kind: 'fresh' }, predict: { how: 'predict', kind: 'fresh' }, same: { how: 'predict', kind: 'same' } }
export const DIR = Object.fromEntries(Object.entries(METHOD).map(([m, v]) => [m, keeps(v.how, v.kind)]))
/** How much of the signal is left after the fall onto the kept line: the squared correlation with it. */
export const signalLeft = (mode: string) => { const V = VIEWS[METHOD[mode].kind]; return corr(V.map((v) => on(v[0], DIR[mode])), V.map((v) => v[0][0])) ** 2 }

/* A way of 20 steps round a wall. The planner sees 5 steps ahead and wants to end as near to its target as possible. */
export const STRIDE = 0.12, AHEAD = 5
export const WAY: P[] = (() => { const w: P[] = [[-0.18, 0.55]]; const go = (n: number, x: number, z: number) => { for (let i = 0; i < n; i++) { const [a, b] = w[w.length - 1]; w.push([a + x * STRIDE, b + z * STRIDE]) } }; go(9, 0, -1); go(3, 1, 0); go(8, 0, 1); return w })()
export const WALL = { x: 0, from: -0.47, to: 0.75 }
const far = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1])
/** Where up to five steps in one direction end. The wall stops a walk. */
export function walk(from: P, angle: number, steps = AHEAD): P {
  let [x, z] = from
  for (let i = 0; i < steps; i++) { const a = x + Math.cos(angle) * STRIDE, b = z + Math.sin(angle) * STRIDE; if ((x < 0) !== (a < 0) && b > WALL.from) break; x = a; z = b }
  return [x, z]
}
export const FAN = Array.from({ length: 16 }, (_, i) => (i * Math.PI) / 8)
export const nearest = (from: P, target: P) => FAN.flatMap((a) => Array.from({ length: AHEAD }, (_, n) => walk(from, a, n + 1))).reduce((best, p) => (far(p, target) < far(best, target) - 1e-9 ? p : best))
/** Flags that the planner aims at, and the places it reaches. */
export const FLAGS: Record<string, number[]> = { near: [5], far: [20, 20, 20], flags: [5, 9, 12, 16, 20] }
export const TRIP: Record<string, P[]> = Object.fromEntries(Object.entries(FLAGS).map(([m, f]) => { const t: P[] = [WAY[0]]; f.forEach((k) => t.push(nearest(t[t.length - 1], WAY[k]))); return [m, t] }))
export const arrived = (mode: string) => far(TRIP[mode][TRIP[mode].length - 1], WAY[FLAGS[mode][FLAGS[mode].length - 1]]) < 0.13
export const gap = (a: P, b: P) => far(a, b)

/* One boat, two headings, one hidden current. */
export const NORTH: P = [0, 2], EAST: P = [2, 0], CURRENT: P = [0.6, -0.5], THERE: Record<string, P> = { same: CURRENT, other: [0.9, -0.1] }
export const plus = (a: P, b: P, k = 1): P => [a[0] + k * b[0], a[1] + k * b[1]]
export const SEEN = plus(NORTH, CURRENT)
export const WHAT_IF = plus(plus(SEEN, EAST), NORTH, -1)
export const TRUTH = (mode: string) => plus(EAST, THERE[mode])
export const CURRENTS = (() => { const g = dice(9); return Array.from({ length: 14 }, (): P => [0.45 * g(), 0.45 * g()]) })()

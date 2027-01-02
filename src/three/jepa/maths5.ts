/** The numbers of the 3D scenes of page group 5, without three.js. */

/** A small random generator with a seed, so that everybody sees the same picture. */
const dice = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }

/* ---- 1. Masks: 8 time steps of 14 x 14 places ---- */
export const T = 8, G = 14
export type Mask = 'single' | 'tube' | 'short' | 'long'
/** k places out of n, by chance */
const some = (n: number, k: number, r: () => number) => { const a = Array.from({ length: n }, (_, i) => i); for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (n - i)); [a[i], a[j]] = [a[j], a[i]] } return new Set(a.slice(0, k)) }
const union = (count: number, side: number, r: () => number) => { const s = new Set<number>(); for (let b = 0; b < count; b++) { const y = Math.floor(r() * (G - side + 1)), x = Math.floor(r() * (G - side + 1)); for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) s.add((y + i) * G + x + j) } return s }
function build(mode: Mask) {
  const r = dice(mode === 'long' ? 21 : 5), n = T * G * G
  if (mode === 'single') { const s = some(n, Math.round(0.9 * n), r); return Array.from({ length: n }, (_, i) => s.has(i)) }
  const s = mode === 'tube' ? some(G * G, Math.round(0.9 * G * G), r) : mode === 'short' ? union(8, 5, r) : union(2, 12, r)
  return Array.from({ length: n }, (_, i) => s.has(i % (G * G)))
}
export const MASKS: Record<Mask, boolean[]> = { single: build('single'), tube: build('tube'), short: build('short'), long: build('long') }
/** What the panel says about a mask: how many tokens are hidden, and for how many of them another frame shows the same place. */
export function leak(mode: Mask) {
  const m = MASKS[mode], open = Array.from({ length: G * G }, (_, p) => Array.from({ length: T }, (_, t) => !m[t * G * G + p]).some(Boolean))
  const hidden = m.filter(Boolean).length
  return { hidden, seen: m.length - hidden, leaks: m.filter((h, i) => h && open[i % (G * G)]).length }
}
/** The real sampler cuts a batch to its shortest list of visible tokens. So many are left on average, by our count (results/g5_masks.json). The list starts with the first frame. */
export const LEFT: Partial<Record<Mask, number>> = { short: 366, long: 99 }
export const kept = (mode: Mask) => { let n = 0; const most = LEFT[mode] ?? Infinity; return MASKS[mode].map((h) => !h && n++ < most) }
/** The place that the scene follows through time. It is hidden in the fourth time step of every mask. */
export const PLACE = Array.from({ length: G * G }, (_, p) => p).find((p) => p % G > 4 && p % G < 9 && p > 5 * G && (Object.keys(MASKS) as Mask[]).every((k) => MASKS[k][3 * G * G + p]) && Array.from({ length: T }, (_, t) => !MASKS.single[t * G * G + p]).filter(Boolean).length === 2) ?? 90

/* ---- 2. 3D-RoPE: one pair of numbers for time, row and column ---- */
export const TURN = 36   // degrees for each step
export const KEY: [number, number, number] = [0, 4, 3], QUERY: [number, number, number] = [1, 4, 5]
export type Move = 'both' | 'one'
/** both: a few steps are enough. one: nine steps, until the time dial has made a full turn */
export const MOVES: Record<Move, number> = { both: 4, one: 9 }
/** Query and key after `k` steps in time: both go along, or only the query. */
export function places(mode: Move, k: number) {
  const q = [QUERY[0] + k, QUERY[1], QUERY[2]], s = [KEY[0] + (mode === 'both' ? k : 0), KEY[1], KEY[2]]
  const parts = q.map((x, i) => Math.cos(((x - s[i]) * TURN * Math.PI) / 180))
  return { q, s, parts, sum: parts.reduce((a, b) => a + b, 0) }
}

/* ---- 3. The context loss of V-JEPA 2.1: a weight for every visible patch ---- */
export const HOLE = { y: 4, x: 3, h: 5, w: 6 }
export type Pull = 'none' | 'same' | 'near'
export const inHole = (y: number, x: number) => y >= HOLE.y && y < HOLE.y + HOLE.h && x >= HOLE.x && x < HOLE.x + HOLE.w
/** Distance in patches from a place to the nearest hidden one */
export const far = (y: number, x: number) => Math.hypot(Math.max(HOLE.y - y, 0, y - HOLE.y - HOLE.h + 1), Math.max(HOLE.x - x, 0, x - HOLE.x - HOLE.w + 1))
export const pull = (mode: Pull, d: number) => (mode === 'none' ? 0 : mode === 'same' ? 0.5 : 0.5 / Math.sqrt(d))
/** Mean weight of all visible patches */
export const mean = (mode: Pull) => { const w = Array.from({ length: G * G }, (_, i) => [Math.floor(i / G), i % G]).filter(([y, x]) => !inHole(y, x)).map(([y, x]) => pull(mode, far(y, x))); return w.reduce((a, b) => a + b, 0) / w.length }

/* ---- 4. A ball, a box and a splice ---- */
export const FRAMES = 16, CUT = 7, TILES = { x: 16, y: 6 }
export type Clip = 'real' | 'spliced' | 'repaired'
const grain = (seed: number) => { const r = dice(seed); return Array.from({ length: TILES.x * TILES.y }, () => Math.floor(r() * 5) - 2) }
const FIRST = grain(3), SECOND = grain(8)
export const noise = (clip: Clip, frame: number) => (clip === 'spliced' && frame >= CUT ? SECOND : FIRST)
/** Place of the ball from -1 to 1, or null if it is not there any more */
export const ball = (clip: Clip, frame: number) => (clip !== 'real' && frame >= CUT ? null : -1 + (2 * (frame + 0.5)) / FRAMES)
export const BOX = 0.36
export const behind = (x: number) => Math.abs(x) < BOX + 0.05
/** The detector without physics: how much the background changes from the frame before, in grey levels */
export const change = (clip: Clip, frame: number) => { if (!frame) return 0; const a = noise(clip, frame - 1), b = noise(clip, frame); return a.reduce((s, x, i) => s + Math.abs(x - b[i]), 0) / a.length }
/** The first frame in which the ball should be seen again */
export const DUE = Array.from({ length: FRAMES }, (_, f) => f).find((f) => f > CUT && !behind(ball('real', f)!))!

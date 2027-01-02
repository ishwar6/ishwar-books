import clouds from '../../../code/jepa/results/g2_clouds.json' with { type: 'json' }

// ---------- the energy landscape: E(x, y) = (y^2 - x)^2
export const energy = (x: number, y: number) => (y * y - x) ** 2
export const SPEEDS: Record<string, number> = { slow: 0.25, middle: 1, fast: 2.25 }
export const STARTS = [-1.9, -0.25, 0.25, 1.9], ROLLS = 14
/** A ball starts at y and goes down the slope: y <- y - 0.05 dE/dy, with dE/dy = 4y (y^2 - x). */
export function rolled(x: number, start: number, steps: number) {
  let y = start
  for (let k = 0; k < steps; k++) y -= 0.05 * 4 * y * (y * y - x)
  return y
}

// ---------- the latent variable: F(y) = min over z of the squared distance to the answer that z gives
export const AXES = [2, 1] as const, BAND = 0.4
export type Freedom = 'angle' | 'band' | 'free'
const RIM = Array.from({ length: 180 }, (_, i) => { const a = (i * Math.PI) / 90; return [AXES[0] * Math.cos(a), AXES[1] * Math.sin(a)] as const })
/** Distance from a point to the ellipse. */
export const toRim = (a: number, b: number) => Math.sqrt(Math.min(...RIM.map(([p, q]) => (a - p) ** 2 + (b - q) ** 2)))
export const free = (m: Freedom, a: number, b: number) => m === 'free' ? 0 : Math.max(0, toRim(a, b) - (m === 'band' ? BAND : 0)) ** 2
export const TESTS: [name: string, a: number, b: number][] = [['on the ring', 2, 0], ['in the middle', 0, 0], ['outside', 3, 0]]

// ---------- snapshots of the toy network
export const MARKS = clouds.marks, LAST = MARKS.length - 1
interface Run { points: number[][][]; rows: number[][]; cos: number[][] }
const runs = clouds.cloud as unknown as Record<string, Run>
export type Arm = 'agree' | 'no_cov' | 'vicreg' | 'cosine' | 'infonce'
export const BALLS = 40
/** Point i of look 0 or 1 at a moment of the training. */
export function place(arm: Arm, step: number, look: 0 | 1, i: number, per: number): [number, number, number] {
  const p = runs[arm].points[step][look]
  return [p[i * 3] / per, p[i * 3 + 1] / per, p[i * 3 + 2] / per]
}
export const row = (arm: Arm, step: number) => { const [loss, std, rank, r2] = runs[arm].rows[step]; return { loss, std, rank, r2 } }
export const cosines = (arm: Arm, step: number) => ({ same: runs[arm].cos[step][0], other: runs[arm].cos[step][1] })

const tiles = clouds.tiles as unknown as Record<string, { c: number[][]; rows: number[][] }>
export const D = 8
export const cov = (arm: string, step: number) => tiles[arm].c[step].map((v) => v / 100)
export const tileRow = (arm: string, step: number) => { const [loss, std, rank, r2] = tiles[arm].rows[step]; return { loss, std, rank, r2 } }

// ---------- one mode of a linear network with a predictor (Tian et al., 2021), target = the encoder itself (tau = 1)
export interface Mode { p: number; s: number }
/** The speed of p and s. `noise` is the variance sigma^2 that two looks do not share, `decay` the weight decay. */
export function speed({ p, s }: Mode, stop: boolean, pred: boolean, noise: number, decay: number): Mode {
  const a = 1 + noise
  const dp = s * (1 - a * p), pull = stop ? p * (1 - a * p) : -(a * p * p - 2 * p + a)
  return { p: pred ? dp - decay * p : 0, s: 2 * s * (pull - decay) }
}
/** Small steps (Heun). Gives s at every `each`-th step. */
export function grow(start: number, stop: boolean, pred: boolean, noise: number, decay: number, time = 40, dt = 0.02, each = 10) {
  let m: Mode = { p: pred ? start : 1, s: start * start }
  const out = [m.s]
  for (let k = 1; k <= Math.round(time / dt); k++) {
    const a = speed(m, stop, pred, noise, decay), b = speed({ p: m.p + dt * a.p, s: m.s + dt * a.s }, stop, pred, noise, decay)
    m = { p: m.p + (dt / 2) * (a.p + b.p), s: m.s + (dt / 2) * (a.s + b.s) }
    if (k % each === 0) out.push(m.s)
  }
  return out
}
/** The two resting sizes of the predictor, or nothing if the weight decay is too strong. */
export function rest(noise: number, decay: number): [number, number] | undefined {
  const r = 1 - 4 * decay * (1 + noise)
  return r < 0 ? undefined : [(1 - Math.sqrt(r)) / (2 * (1 + noise)), (1 + Math.sqrt(r)) / (2 * (1 + noise))]
}

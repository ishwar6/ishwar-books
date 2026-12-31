/** The numbers of the scenes of the three maths pages. Every value equals code/deepseek/results/part10_check.json. */
export const softmax = (z: number[]) => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s) }
/** Rung 3: the first score moves, the other two stay at 1 and 0. */
export const REST = [1, 0], FIRST = [-1, 0, 1, 2, 3, 4]
export const scores = (a: number) => [a, ...REST]

/** Rung 7: a grid of SIDE by SIDE numbers against a tall strip and a wide strip of rank r. */
export const SIDE = 6, RANKS = [1, 2, 3]
export const full = SIDE * SIDE, strips = (r: number) => 2 * SIDE * r
/** DeepSeek-V3: all keys from the hidden state directly (16,384 x 7,168), or through a latent of 512 numbers. */
export const V3 = { direct: 16384 * 7168, two: 512 * 7168 + 16384 * 512 }

/** Rung 13: mean, standard deviation (divide by G) and advantages of one group of rewards. */
export function advantage(r: number[]) {
  const mean = r.reduce((a, b) => a + b, 0) / r.length
  const std = Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / r.length)
  return { mean, std, adv: r.map((v) => (std ? (v - mean) / std : 0)) }
}
export const GROUPS: [string, number[]][] = [['2110', [2, 1, 1, 0]], ['2000', [2, 0, 0, 0]], ['2220', [2, 2, 2, 0]], ['1111', [1, 1, 1, 1]]]

/** Rung 14: the clipped objective of one token. */
export const A = Math.SQRT2
export const clip = (rho: number, eps: number) => Math.min(1 + eps, Math.max(1 - eps, rho))
export const term = (rho: number, a: number, eps: number) => Math.min(rho * a, clip(rho, eps) * a)
export const RATIOS = [0.5, 0.8, 1, 1.1, 1.2, 1.5], EPS = [0.1, 0.2, 0.3]

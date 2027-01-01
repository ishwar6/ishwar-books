/** The numbers of the scenes of the six maths pages. Every value equals code/deepseek/results/part10_check.json. */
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

/** Rung 1: the arrow q and five arrows k. The dot product is |q| = 3 times the shadow of k on the line of q. */
export type Vec = [number, number, number]
export const Q: Vec = [1, 2, 2]
export const ARROWS: [string, string, Vec][] = [['near', 'Near', [2, 2, 1]], ['same', 'Same way', [1, 2, 2]], ['right', 'Right angle', [2, 1, -2]], ['opposite', 'Opposite', [-1, -2, -2]], ['long', 'Near, twice as long', [4, 4, 2]]]
export const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export const len = (a: Vec) => Math.sqrt(dot(a, a))

/** Rung 5: the scores after n training steps with learning rate `eta` from (2, 1, 0); token 1 is right. */
export const STEPS = [0, 1, 2, 5], RATES = [0.5, 1, 2]
export const loss = (z: number[]) => -Math.log(softmax(z)[0])
export function walk(n: number, eta: number) {
  const path = [[2, 1, 0]]
  for (let i = 0; i < n; i++) { const z = path[i], p = softmax(z); path.push(z.map((v, j) => v - eta * (p[j] - (j ? 0 : 1)))) }
  return path
}

/* The numbers behind the scenes of the R1 pages on GRPO (source part2.md). The same numbers are in the text and in eqs/r2.py. */
/** The chance of the right answer: under the old model, and the three new models that the scene can show. */
export const OLD = 0.2, NEWS = [0.2, 0.25, 0.6]
export const RIGHT = 2, WRONG = 8
/** The ratio of a right and of a wrong answer, and the weighted average reward. */
export const weigh = (p: number) => {
  const tidy = (v: number) => Number(v.toFixed(4)), right = tidy(p / OLD), wrong = tidy((1 - p) / (1 - OLD))   // 0.6 / 0.2 is not exactly 3 in a computer
  return { right, wrong, all: RIGHT * right + WRONG * wrong, reward: (RIGHT * right) / 10 }
}

export type Estimate = 'k3' | 'k1'
/** One sample of the KL. `p`: the chance under the policy. `ref`: the chance under the reference. */
export const estimate = (kind: Estimate, p: number, ref: number) => (kind === 'k3' ? ref / p - Math.log(ref / p) - 1 : -Math.log(ref / p))
export const SPOTS: [string, number, number][] = [['s28', 0.2, 0.8], ['s48', 0.4, 0.8], ['s55', 0.5, 0.5], ['s82', 0.8, 0.2]]

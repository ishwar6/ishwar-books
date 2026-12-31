/** Shared numbers of the 3D scene of DeepSeek Part 4. They equal the table "ratio, A = +1.414, A = -1.414" of the article. */
export const EPS = 0.2
/** the advantage of the best and of the worst answer in the group of four: 1 / 0.7071 */
export const ADV = Math.SQRT2
export type Move = 'good' | 'bad' | 'wrong'
/** `adv`: the advantage of the answer. `to`: the ratio that the update moves the token to, from 1. */
export const MOVES: Record<Move, { adv: number; to: number }> = {
  good: { adv: ADV, to: 1.5 },
  bad: { adv: -ADV, to: 0.5 },
  wrong: { adv: -ADV, to: 1.5 },
}
export const clip = (ratio: number) => Math.min(1 + EPS, Math.max(1 - EPS, ratio))
/** What the objective counts for one token: the smaller of the plain term and the clipped term. */
export const counted = (ratio: number, adv: number) => Math.min(ratio * adv, clip(ratio) * adv)

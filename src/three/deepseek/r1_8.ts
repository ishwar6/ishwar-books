/** The numbers of the two scenes of Part 8 of the R1 paper pages. The bench code/deepseek/eqs/r8.py computes them again. */

/** Scores of four possible tokens at three places of an answer, and the token that was written there. */
export const LOGITS = [[2, 1, 0, -1], [0, 1, 3, 0], [1, 0, 0, 2]], WRITTEN = [1, 2, 3]
/** The scores after the last token: they predict a token that nobody wrote. */
export const EXTRA = [1, 2, 0, 1]
export const shares = (z: number[]) => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s) }
export const logp = LOGITS.map((z, t) => Math.log(shares(z)[WRITTEN[t]]))

/** One group: rewards 2, 0, 1, 0, a ratio for each real token, epsilon 0.2, beta 0.04, and the old policy as the reference. */
export const REWARDS = [2, 0, 1, 0], LEN = [3, 2, 4, 1], PLACES = 4
const RHO = [[1.5, 1.1, 0.9, 2], [0.7, 1.1, 2, 2], [1, 1.3, 1.1, 0.9], [1.3, 2, 2, 2]]   // 2 fills the padding places
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
const m = mean(REWARDS), std = Math.sqrt(REWARDS.reduce((a, r) => a + (r - m) ** 2, 0) / (REWARDS.length - 1))
export const ADV = REWARDS.map((r) => (r - m) / (std + 1e-4))
/** The loss of each place, as grpo_loss computes it before the mask. */
export const CELL = RHO.map((row, i) => row.map((rho) => {
  const a = ADV[i], x = 1 / rho
  return -(Math.min(rho * a, Math.min(1.2, Math.max(0.8, rho)) * a) - 0.04 * (x - Math.log(x) - 1))
}))
export const real = (i: number, t: number) => t < LEN[i]
export const ROW = CELL.map((row, i) => mean(row.slice(0, LEN[i])))
export const LOSS = mean(ROW), NO_MASK = mean(CELL.map(mean))
export const TOKEN_MEAN = CELL.reduce((s, row, i) => s + row.slice(0, LEN[i]).reduce((a, b) => a + b, 0), 0) / LEN.reduce((a, b) => a + b, 0)

/** The 40 held-out questions with saved text, before and after the run of the Instruct model: 1 right, 0 wrong. From results/r1_part8_eval_instruct.json. */
export const BEFORE = '1100001000000000000100000000011001000000', AFTER = '0110001000100000101000110100001010010000'
export const TILES = BEFORE.length
/** 1: became right. -1: became wrong. 0: no change. */
export const changeOf = (i: number) => Number(AFTER[i]) - Number(BEFORE[i])
export const sumOf = (s: string) => [...s].filter((v) => v === '1').length

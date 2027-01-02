/** The four toy tokens of the page, as in the output of code/papers/deepseek-r1/r1_part1.py. */
export const TOKENS = ['18', '9', '16', '2'], LOGITS = [2, 1, 0.5, -1], TEMPS = [0.2, 0.3, 0.6, 1, 1.5, 3], TOP_P = 0.95
export function probs(t: number) {
  const e = LOGITS.map((z) => Math.exp((z - LOGITS[0]) / t)), s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}
/** Top-p: the logits are sorted, so keep a token while the ones above it add up to less than 0.95. Then divide by the sum. */
export function cut(p: number[]) {
  let before = 0
  const kept = p.map((v) => { const on = before < TOP_P; before += v; return on ? v : 0 }), s = kept.reduce((a, b) => a + b, 0)
  return kept.map((v) => v / s)
}

/** The vote on page 1: the chance of exactly j right answers among five, when one is right with the chance p. */
export const ways = (j: number) => [1, 5, 10, 10, 5, 1][j]
export const right = (j: number, p: number) => ways(j) * p ** j * (1 - p) ** (5 - j)
export const wins = (p: number) => right(3, p) + right(4, p) + right(5, p)

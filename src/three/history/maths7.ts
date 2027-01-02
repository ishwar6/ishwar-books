/** The numbers of the scenes of source part 7. Nothing here needs three.js. */

/** The fitted formula of 2022 for the loss: N weights, D tokens. */
export const E = 1.69
export const small = (n: number) => 406.4 / n ** 0.34, short = (d: number) => 410.7 / d ** 0.28
export const loss = (n: number, d: number) => E + small(n) + short(d)
/** Gopher's budget as the paper counts it. */
export const BUDGET = 5.76e23
const G = ((0.34 * 406.4) / (0.28 * 410.7)) ** (1 / 0.62)
export const BEST_N = G * (BUDGET / 6) ** (0.28 / 0.62)
export const SPOTS: Record<string, [n: number, d: number]> = { gopher: [280e9, 300e9], chinchilla: [70e9, 1400e9], best: [BEST_N, BUDGET / 6 / BEST_N] }

/** The toy text of 2016 and its ten joins (h7_tokens.json). "_" is the mark for the end of a word. */
export const TEXT: [string, number][] = [['low', 5], ['lower', 2], ['newest', 6], ['widest', 3]]
export const JOINS: [string, string, number][] = [['e', 's', 9], ['es', 't', 9], ['est', '_', 9], ['l', 'o', 7], ['lo', 'w', 7], ['n', 'e', 6], ['ne', 'w', 6], ['new', 'est_', 6], ['low', '_', 5], ['w', 'i', 3]]
export function pieces(word: string, joins: number) {
  let p = [...word, '_']
  for (const [a, b] of JOINS.slice(0, joins)) {
    const q: string[] = []
    for (let i = 0; i < p.length; i++) if (p[i] === a && p[i + 1] === b) { q.push(a + b); i++ } else q.push(p[i])
    p = q
  }
  return p
}
export const tokens = (joins: number) => TEXT.reduce((s, [w, n]) => s + pieces(w, joins).length * n, 0)

/** One query and one key of two numbers, turned by 0.3 for each position. */
export const Q = [1, 0.5], K = [0.8, -0.2], THETA = 0.3, TURNS = 24
export const PLACES: Record<string, [q: number, k: number]> = { near: [3, 1], late: [102, 100], far: [5, 1] }
export const angle = (v: number[]) => Math.atan2(v[1], v[0])
export const score = (id: string) => { const d = (PLACES[id][1] - PLACES[id][0]) * THETA; return Q[0] * (K[0] * Math.cos(d) - K[1] * Math.sin(d)) + Q[1] * (K[0] * Math.sin(d) + K[1] * Math.cos(d)) }

/** Share of the tokens that each of 8 experts got in our test, in percent (h7_experts.json). */
export const SHARES: Record<string, number[]> = { none: [31.7, 19, 16.4, 11.7, 9.1, 6, 4.9, 1.2], bias: [16.6, 12.9, 12.7, 12.5, 12.4, 12.3, 12.3, 8.2] }
/** The same shares as 100 whole tokens: the largest remainders are rounded up. */
export function hundred(mode: string) {
  const s = SHARES[mode], n = s.map(Math.floor), order = s.map((x, i) => [x % 1, i]).sort((a, b) => b[0] - a[0])
  for (let k = 0, miss = 100 - n.reduce((a, b) => a + b, 0); k < miss; k++) n[order[k][1]]++
  return n
}
/** In which order the 100 tokens arrive: every expert at an even pace. */
export const arrivals = (mode: string) => hundred(mode).flatMap((n, e) => Array.from({ length: n }, (_, j) => ({ e, j, t: (j + 0.5) / n + e * 1e-4 }))).sort((a, b) => a.t - b.t)

/** The guesses of the small model and what the large one says. */
export const GUESS = ['on', 'the', 'old', 'mat'], TRUE = ['on', 'the', 'red']

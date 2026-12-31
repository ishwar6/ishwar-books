/** The numbers of DeepSeek Part 5. They are the numbers of the article (code/deepseek/part5_cost.py). */
export const LAYERS = 61
/** Multiply-adds for one (query, key) pair in one layer: the 128-head attention on the latent (MQA mode), the same in MHA mode, and the lightning indexer. */
export const C_MAIN = 139264, C_MHA = 40960, C_IDX = 8192
/** DeepSeek-V3.2 keeps the best 2,048 earlier tokens for each query. */
export const K = 2048
/** The rest of the model: 2 FLOPs for each of the 37 billion active weights, in GFLOP for one token. */
export const WEIGHTS = 74

/** The toy of the first scene: 48 earlier tokens, the best 6 are read. */
export const TOY = { tokens: 48, keep: 6 }
/** Invented scores between 0 and 1, the same on every visit. They only show the mechanism. */
export const SCORE = Array.from({ length: TOY.tokens }, (_, i) => {
  const v = Math.sin((i + 1) * 12.9898) * 43758.5453, u = v - Math.floor(v)
  return u * u
})
/** The tokens that are kept, best first. */
export const PICKED = SCORE.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, TOY.keep).map((p) => p[1])
/** Multiply-adds in one layer for one new token. */
export const work = (scored: number, read: number) => scored * C_IDX + read * C_MAIN

/** The context lengths of the calculator. */
export const CTX = [8192, 16384, 32768, 65536, 131072]
const pairs = (L: number) => (L * (L + 1)) / 2
const pairsTop = (L: number) => pairs(Math.min(L, K)) + Math.max(0, L - K) * K
export type CostMode = 'decode' | 'prefill'
/** Attention FLOPs of all 61 layers. Decode: one new token at position L, in GFLOP. Prefill: a whole prompt of L tokens, in TFLOP. */
export function cost(mode: CostMode, L: number) {
  const f = 2 * LAYERS
  if (mode === 'decode') return { full: (f * C_MAIN * L) / 1e9, idx: (f * C_IDX * L) / 1e9, main: (f * C_MAIN * Math.min(L, K)) / 1e9, rest: WEIGHTS }
  return { full: (f * C_MHA * pairs(L)) / 1e12, idx: (f * C_IDX * pairs(L)) / 1e12, main: (f * C_MAIN * pairsTop(L)) / 1e12, rest: (WEIGHTS * L) / 1e3 }
}

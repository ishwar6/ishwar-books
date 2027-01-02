/** The numbers of the scenes of source part 3. Nothing here needs three.js. */
export const SENTENCE = 'I arrived at the bank after crossing the river'.split(' ')
export const BANK = 4, RIVER = 8

/** One cell is 10 billion parameters by 50 billion tokens, so its cost is 6 x 10e9 x 50e9 = 3e21 calculations. */
export const RUNS: Record<string, { name: string; params: number; tokens: number }> = { gopher: { name: 'Gopher', params: 280, tokens: 300 }, chinchilla: { name: 'Chinchilla', params: 70, tokens: 1400 } }
export const cells = (id: string) => [RUNS[id].tokens / 50, RUNS[id].params / 10]
export const cost = (id: string) => (6 * RUNS[id].params * RUNS[id].tokens) / 1e5   // in 1e23

/** Noise steps that are left at the four moments of the page. */
export const MOMENTS = [100, 15, 5, 0]

/** Three tries that are right with chance p: the eight boxes of a cube. */
export const P: Record<string, number> = { strong: 0.6, weak: 0.4 }
export const vote = (p: number) => ({ three: p ** 3, two: 3 * p * p * (1 - p), all: p ** 3 + 3 * p * p * (1 - p) })

/** How many of 200 chains are still right after 1 to 20 steps (h3_chain.json). */
export const CHAINS: Record<string, number[]> = {
  plain: [200, 186, 160, 125, 115, 104, 86, 69, 57, 46, 41, 36, 26, 22, 18, 14, 13, 10, 9, 6, 4],
  checked: [200, 190, 173, 141, 131, 120, 109, 90, 79, 68, 58, 54, 44, 36, 32, 29, 28, 23, 20, 13, 9],
}
export const TOTAL = 200

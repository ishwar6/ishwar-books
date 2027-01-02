/** Our real run of r1_part5_reject.py: 10 problems, 8 answers each. Each digit is the sieve that stops the answer:
 *  0 not finished in 2,048 tokens, 1 wrong, 2 mixed language, 3 a paragraph over 120 words, 4 a code block, 5 kept. */
export const PROBLEMS: { name: string; stops: number[] }[] = [
  { name: 'GSM8K', stops: [5, 5, 5, 5, 5, 5, 5, 5] },
  { name: 'GSM8K', stops: [1, 5, 5, 3, 5, 5, 5, 5] },
  { name: 'GSM8K', stops: [0, 5, 5, 0, 0, 5, 4, 0] },
  { name: 'GSM8K', stops: [5, 5, 5, 5, 5, 5, 5, 5] },
  { name: 'GSM8K', stops: [5, 5, 5, 5, 5, 0, 5, 5] },
  { name: 'MATH L1', stops: [5, 5, 5, 5, 0, 5, 5, 5] },
  { name: 'MATH L2', stops: [0, 0, 0, 0, 0, 0, 0, 0] },
  { name: 'MATH L3', stops: [0, 0, 0, 0, 0, 0, 0, 0] },
  { name: 'MATH L4', stops: [0, 0, 0, 0, 0, 0, 0, 0] },
  { name: 'MATH L5', stops: [0, 0, 0, 0, 0, 0, 0, 0] },
]
export const SIEVES = ['finished', 'right answer', 'one language', 'no long paragraph', 'no code block']
/** How many answers pass the first n sieves. */
export const left = (n: number) => PROBLEMS.reduce((sum, p) => sum + p.stops.filter((s) => s >= n).length, 0)
export const problemsLeft = (n: number) => PROBLEMS.filter((p) => p.stops.some((s) => s >= n)).length

/** Three rows of the long version's Table 3: IF-Eval, AIME 2024, AlpacaEval 2.0. */
export const MODELS: [name: string, ifEval: number, aime: number, alpaca: number][] = [['R1-Zero', 46.6, 77.9, 24.7], ['Dev-1', 71.7, 59, 50.1], ['Dev-2', 72, 74, 55.8], ['Dev-3', 78.1, 78.1, 62.1], ['R1', 83.3, 79.8, 87.6]]

/** The long version's Table 5: samples and mean tokens. STEM and logic together are the rest of the two totals. */
const ALL = 804745, MEAN = 5355.3, known: [string, number, number][] = [['Math', 395285, 6094.2], ['Code', 211129, 7435.7], ['General', 177812, 1419.8]]
const rest = ALL - known.reduce((a, [, n]) => a + n, 0), restTokens = ALL * MEAN - known.reduce((a, [, n, l]) => a + n * l, 0)
export const DOMAINS: [name: string, samples: number, tokens: number][] = [known[0], known[1], ['STEM, logic', rest, restTokens / rest], known[2]]
export const shareOf = (i: number, tokens: boolean) => (tokens ? (DOMAINS[i][1] * DOMAINS[i][2]) / (ALL * MEAN) : DOMAINS[i][1] / ALL)
export const TABLE5 = { samples: ALL, mean: MEAN }

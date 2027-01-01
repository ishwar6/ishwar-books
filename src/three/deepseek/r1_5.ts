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

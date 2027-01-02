/** The numbers and the small sums that the newer DeepSeek scenes and their panels share. Each one stands on its page or is computed here from such numbers. */
export const choose = (n: number, k: number) => { let v = 1; for (let i = 1; i <= k; i++) v = (v * (n - k + i)) / i; return Math.round(v) }

// Part 2: the same layer with big experts, small experts, and one shared expert
export const SPLIT: Record<string, { stored: string; used: string; teams: number }> = {
  big: { stored: '16 big', used: '2 big', teams: choose(16, 2) },
  small: { stored: '64 small', used: '8 small', teams: choose(64, 8) },
  shared: { stored: '63 small + 1 shared', used: '7 small + 1 shared', teams: choose(63, 7) },
}
// Part 2: "The cat sat on the mat". Each pass: [place of the word, how it got there].
export type Got = 'main' | 'kept' | 'guess' | 'lost'
export const SAID = ['cat', 'sat', 'on', 'the', 'mat']
export const PASSES: Record<string, [number, Got][][]> = {
  plain: [[[0, 'main']], [[1, 'main']], [[2, 'main']], [[3, 'main']], [[4, 'main']]],
  good: [[[0, 'main'], [1, 'guess']], [[1, 'kept'], [2, 'main'], [3, 'guess']], [[3, 'kept'], [4, 'main']]],
  miss: [[[0, 'main'], [1, 'lost']], [[1, 'main'], [2, 'guess']], [[2, 'kept'], [3, 'main'], [4, 'guess']], [[4, 'kept']]],
}

// Part 3: turns of two RoPE pairs in a window
export const turns = (pair: number, tokens: number, slow = 1) => (tokens * 10000 ** ((-2 * pair) / 64)) / (2 * Math.PI) / slow

// Part 5: the indexer learns from shares
export const TARGET = [0.7, 0.2, 0.1], BEGIN = [0.5, 0.3, 0.2]
const soft = (z: number[]) => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s) }
/** The shares after each of 20 steps against the slope q - p, with a step size of 1. */
export const LEARN = (() => { let z = BEGIN.map(Math.log); const out = [BEGIN]; for (let i = 0; i < 20; i++) { const q = soft(z); z = z.map((v, j) => v - (q[j] - TARGET[j])); out.push(soft(z)) } return out })()
export const far = (q: number[]) => TARGET.reduce((s, p, i) => s + p * Math.log(p / q[i]), 0)

// Part 6: two streams through 40 mixing layers
export const MIX: Record<string, [number, number]> = { free: [1.1, 0.1], fixed: [0.366, 0.634] }
export function streams(mode: string, layers = 40) {
  const [a, b] = MIX[mode], out: [number, number][] = [[4, 2]]
  for (let i = 0; i < layers; i++) { const [x, y] = out[i]; out.push([a * x + b * y, b * x + a * y]) }
  return out
}

// Part 7: 688.6 GB of weights on 8 GPUs of 141 GB, with 11.4 GB of attention
export const LOAD: Record<string, { copied: number; part: number }> = { slice: { copied: 0, part: 688.6 / 8 }, mix: { copied: 11.4, part: (688.6 - 11.4) / 8 }, copy: { copied: 0, part: 688.6 } }

// Part 8: three answers, each right with the chance p. Bit i says whether answer i is right.
export const ones = (i: number) => (i & 1) + ((i >> 1) & 1) + ((i >> 2) & 1)
export const odds = (i: number, p: number) => p ** ones(i) * (1 - p) ** (3 - ones(i))
export const counts = (i: number, rule: string) => ones(i) >= (rule === 'pass' ? 1 : 2)
export const total = (rule: string, p: number) => Array.from({ length: 8 }, (_, i) => (counts(i, rule) ? odds(i, p) : 0)).reduce((a, b) => a + b, 0)

// Part 9: the survival chances of 20 guesses, and the toy's plan for three graph sizes
export const ALIVE = [[0.95, 0.88, 0.8, 0.7, 0.59], [0.8, 0.48, 0.24, 0.1, 0.03], [0.7, 0.35, 0.14, 0.04, 0.01], [0.97, 0.92, 0.87, 0.8, 0.72]]
export const ORDER = ALIVE.flatMap((a, r) => a.map((v, j) => ({ r, j, v }))).sort((a, b) => b.v - a.v || a.j - b.j)
export const PLAN: Record<string, { checked: number; expected: string; ms: string; rate: string }> = {
  g8: { checked: 4, expected: '7.72', ms: '10.4', rate: '0.743' }, g16: { checked: 12, expected: '13.69', ms: '12.0', rate: '1.141' }, g24: { checked: 20, expected: '15.08', ms: '15.6', rate: '0.967' },
}

// Part 10: how many pairs are read
export const pairs = (n: number, k = n) => Array.from({ length: n }, (_, i) => Math.min(i + 1, k)).reduce((a, b) => a + b, 0)

// Part 11: 20 requests of an agent, and how much of each is new
export const ASK = { first: 20000, more: 1000, n: 20, clock: 50 }
export const sent = (i: number) => ASK.first + i * ASK.more
export const reused = (mode: string, i: number) => (i ? (mode === 'end' ? sent(i - 1) : ASK.clock) : 0)
export const sums = (mode: string, upTo = ASK.n) => { let all = 0, hit = 0; for (let i = 0; i < upTo; i++) { all += sent(i); hit += reused(mode, i) } return { all, hit, made: all - hit } }

// Part 11: the best 2 of 12 scores, one block of 4 at a time
export const BLOCKS = [[5, 1, 9, 3], [2, 8, 4, 7], [6, 0, 10, 2]], BEST = 2, FULL = 4
export interface Scan { block: number; bar: number; buffer: number[]; entered: number; work: number }
/** Two states for each block: after the filter, and after the small top-k. The last state is the answer. */
export function scan(order: number[]) {
  let bar = -Infinity, buffer: number[] = [], entered = 0, work = 0
  const out: Scan[] = [], note = (block: number) => out.push({ block, bar, buffer, entered, work })
  order.forEach((b, n) => {
    const pass = BLOCKS[b].filter((v) => v > bar)
    buffer = [...buffer, ...pass]; entered += pass.length; note(n)
    const last = n === order.length - 1
    if (buffer.length >= FULL || last) {
      work += buffer.length
      const full = buffer.length >= FULL
      buffer = [...buffer].sort((a, c) => c - a).slice(0, BEST)
      if (full) { bar = buffer[BEST - 1]; if (last) work += buffer.length }   // a last, small top-k still reads the survivors
    }
    note(n)
  })
  return out
}

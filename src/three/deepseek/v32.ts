/** The numbers and the small sums behind the scenes of the DeepSeek-V3.2 pages. Each number stands on its page or is computed here from such numbers. */
import { chance } from './v32_kit'

// Part 1: 64 of 1,536 tokens, and the loss of our test
export const FIELD = { n: 1536, keep: 64 }
export type Pick = 'best' | 'first' | 'recent' | 'random'
export const LOSS: Record<Pick | 'all', number> = { all: 2.35, best: 2.413, first: 2.948, recent: 4.874, random: 8.145 }
const most = (score: (i: number) => number) => new Set(Array.from({ length: FIELD.n }, (_, i) => i).sort((a, b) => score(b) - score(a)).slice(0, FIELD.keep))
/** Recent, first and random are exact. The places of "best" are an example: a few groups, the first token, and the newest ones. */
export const KEPT: Record<Pick, Set<number>> = {
  recent: most((i) => i),
  first: most((i) => (i ? i : FIELD.n)),
  random: most((i) => chance(i, 5)),
  best: most((i) => (i ? [210, 475, 640, 918, 1203, 1404].reduce((m, s) => Math.max(m, 1 - Math.abs(i - s) / 9), i > 1516 ? 0.9 : 0) + chance(i, 9) * 0.5 : 9)),
}

// Part 2: two judges, three words
export const WORDS: [string, number, number][] = [['teapot', 3, -1], ['silver', -2, 2], ['and', -1, -1]]
/** Equation 1 with the trust 2 and 1. `relu` from 0 (off) to 1 (on). */
export const mark = (a: number, b: number, relu = 1) => relu * (2 * Math.max(0, a) + Math.max(0, b)) + (1 - relu) * (2 * a + b)

// Part 5: the work of one new token, in glances
export const K = 2048
export const full = (t: number) => 17 * t
export const sparse = (t: number, k = K) => t + 17 * Math.min(t, k)

// Part 6: the credit of one token, and the three-word leash
export const credit = (r: number, a: number) => Math.min(r * a, Math.max(0.8, Math.min(1.2, r)) * a)
const OLD = [0.6, 0.3, 0.1], REF = [0.5, 0.25, 0.25], NEW = [0.7, 0.25, 0.05]
const softmax = (z: number[]) => { const e = z.map(Math.exp), s = e[0] + e[1] + e[2]; return e.map((v) => v / s) }
const centred = (p: number[]) => { const z = p.map(Math.log), m = (z[0] + z[1] + z[2]) / 3; return z.map((v) => v - m) }
export const START = centred(NEW), GOAL = centred(REF)
/** The true KL for the scores of cup and box. The three scores always add up to 0 here. */
export const kl = (cup: number, box: number) => softmax([-cup - box, cup, box]).reduce((s, p, i) => s + p * Math.log(p / REF[i]), 0)
export type Leash = 'eq7' | 'k3'
/** The average slope of the fee for each score, with words from the old model. */
export function slope(z: number[], how: Leash) {
  const p = softmax(z), w = p.map((v, i) => (how === 'eq7' ? v * Math.log(v / REF[i]) : OLD[i] * (1 - REF[i] / v))), s = w[0] + w[1] + w[2]
  return w.map((v, i) => v - p[i] * s)
}
/** Small steps down the slope, from the new model of the page to the reference. */
export function descent(how: Leash, steps = 90, rate = 0.5) {
  const path = [START]
  for (let i = 0; i < steps; i++) { const z = path[i], g = slope(z, how); path.push(z.map((v, j) => v - rate * g[j])) }
  return path
}

// Part 7: three answers and a toy router
export const ANSWERS = [
  { name: 'A', good: true, old: [0.25, 0.4], now: [0.2, 0.25] },
  { name: 'B', good: false, old: [0.125, 0.8], now: [0.12, 0.8] },
  { name: 'C', good: false, old: [0.5, 0.2], now: [0.1, 0.4] },
].map((a) => { const far = a.old.map((o, i) => Math.log(o / a.now[i])); return { ...a, far, drift: (far[0] + far[1]) / 2 } })
export const EXPERTS = { score: [2.0, 1.3, 1.2999, 0.5], says: [1, 3, -2, 0.5], nudge: 0.0002 }
/** The output of the two experts that work. */
export function routed(a: number, b: number, score = EXPERTS.score) { const x = Math.exp(score[a]), y = Math.exp(score[b]); return (x * EXPERTS.says[a] + y * EXPERTS.says[b]) / (x + y) }

// Part 8: the text at each request, and one hundred groups of 16 tries
export type Rule = 'v32' | 'r1' | 'v4'
/** name, kind, the request that first reads it */
export const TALK: [string, 'user' | 'thought' | 'call' | 'answer', number][] = [
  ['question 1', 'user', 0], ['thought 1', 'thought', 1], ['call + result 1', 'call', 1], ['thought 2', 'thought', 2], ['call + result 2', 'call', 2],
  ['thought 3', 'thought', 3], ['answer 1', 'answer', 3], ['question 2', 'user', 3],
]
export const REQUESTS = ['1.1', '1.2', '1.3', '2.1']
export const dropped = (rule: Rule, i: number, request: number) => TALK[i][1] === 'thought' && TALK[i][2] <= request && (rule === 'r1' || (rule === 'v32' && request === 3))
export const GROUPS = 100, TRIES = 16
export const COLD: Record<string, number> = { p0: 0, p01: 0.001, p1: 0.01, p10: 0.1 }
export const hit = (p: number, tries = TRIES) => 1 - (1 - p) ** tries
/** One draw of 1,600 tries. The same dice for every chance, so a better start keeps the good tries of a worse one. */
export const good = (i: number, p: number) => chance(i, 280) < p
export const lucky = (p: number) => Array.from({ length: GROUPS }, (_, g) => Array.from({ length: TRIES }, (_, t) => good(g * TRIES + t, p)).some(Boolean)).filter(Boolean).length

// Part 9: four tries at a question, and fifty tasks
export const left = (p: number, gate: number) => 100 * (1 - p) ** gate
export const MIX = { easy: 35, pEasy: 0.83, pHard: 0.12, same: 0.62 }
export const mixed = (k: number) => (MIX.easy * hit(MIX.pEasy, k) + (50 - MIX.easy) * hit(MIX.pHard, k)) / 50
/** One right plan in this many tidy plans, and the part that obeys the rules of day 2. */
export const PLANS = 37251, DAY2 = 0.46

// Part 10: two students and an exam of 30 questions
const choose = (n: number, k: number) => { let v = 1; for (let i = 1; i <= k; i++) v = (v * (n - k + i)) / i; return v }
const binomial = (k: number, p: number) => choose(30, k) * p ** k * (1 - p) ** (30 - k)
/** The chance that V3.2 gets `a` of 30 right and GPT-5 gets `b`. */
export const both = (a: number, b: number) => binomial(a, 0.931) * binomial(b, 0.946)
export const WINS = (() => { let v = 0, t = 0; for (let a = 0; a <= 30; a++) for (let b = 0; b <= 30; b++) { if (a > b) v += both(a, b); if (a === b) t += both(a, b) } return { v32: v, tie: t, gpt: 1 - v - t } })()

// Part 11: a window of 131,072 tokens that is cleaned at 80%
export const WINDOW = 131072, LIMIT = 0.8 * WINDOW
export const CLEAN = { summary: () => 9000, part: (u: number) => 1000 + 0.25 * (u - 1000), all: () => 1000 }
/** How full the window is after each of 300 steps, and how many clean-ups it took. */
export function filling(rule: keyof typeof CLEAN) {
  let used = 1000, resets = 0
  return [{ used, resets }, ...Array.from({ length: 300 }, () => { used += 1200; if (used > LIMIT) { used = CLEAN[rule](used); resets++ } return { used, resets } })]
}

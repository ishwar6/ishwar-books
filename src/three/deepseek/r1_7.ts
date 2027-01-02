/** A search over a small tree, the same as search() in code/papers/deepseek-r1/r1_part7_stats.py (results/r1_part7_stats.json). */
export const PRIOR = [0.5, 0.3, 0.2], RIGHT = '121', ROUNDS = 60
export type SearchMode = 'good' | 'blind' | 'cap'
/** A node is the string of its choices: '' is the question, '12' is choice 1 and then choice 2. */
export type Visits = Map<string, number>

const value = (path: string, blind: boolean) => path.length === 3 ? Number(path === RIGHT) : blind ? 0.5 : RIGHT.startsWith(path) ? 0.8 : 0.2

/** The visits of every node after each round, and the round in which the right answer was reached first (0: never). */
export function search(mode: SearchMode) {
  const wide = mode === 'cap' ? 2 : 3, N: Visits = new Map([['', 0]]), W = new Map([['', 0]]), frames: Visits[] = [new Map(N)]
  let first = 0
  for (let r = 1; r <= ROUNDS; r++) {
    let path = ''
    while (path.length < 3 && (path === '' || N.get(path))) {
      const kids = Array.from({ length: wide }, (_, a) => path + a), total = kids.reduce((s, k) => s + (N.get(k) ?? 0), 0)
      const score = (k: string, a: number) => { const n = N.get(k) ?? 0; return (n ? W.get(k)! / n : 0) + (PRIOR[a] * Math.sqrt(Math.max(total, 1))) / (1 + n) }
      let best = 0
      kids.forEach((k, a) => { if (score(k, a) > score(kids[best], best)) best = a })
      path = kids[best]
      if (!N.has(path)) { N.set(path, 0); W.set(path, 0) }
    }
    const v = value(path, mode === 'blind')
    if (path === RIGHT && !first) first = r
    for (let i = 0; i <= path.length; i++) { const k = path.slice(0, i); N.set(k, N.get(k)! + 1); W.set(k, W.get(k)! + v) }
    frames.push(new Map(N))
  }
  return { frames, first }
}
export const RUNS: Record<SearchMode, ReturnType<typeof search>> = { good: search('good'), blind: search('blind'), cap: search('cap') }

/** An exam of 30 new questions, k answers to each, true score 0.8. Model A has the chance 0.8 on every question. Model B always solves 80% of the questions and never the others. */
export const EXAM = 30, TRUE = 0.8
/** The standard errors from the formula of the page. */
export const errorA = (k: number) => Math.sqrt((TRUE * (1 - TRUE)) / k / EXAM), ERROR_B = Math.sqrt((TRUE * (1 - TRUE)) / EXAM)
/** The chance of each exam score, in steps of one question, from `n` independent tries. A score between two steps goes to the nearer one. */
export function spread(n: number) {
  const out = new Array<number>(EXAM + 1).fill(0)
  let log = n * Math.log(1 - TRUE)                       // the log of the chance of 0 right; then from j to j + 1
  for (let j = 0; j <= n; j++) {
    out[Math.round((j / n) * EXAM)] += Math.exp(log)
    log += Math.log((n - j) / (j + 1)) + Math.log(TRUE / (1 - TRUE))
  }
  return out
}

/** Five saved answers, two of them right. Every way to pick k of them. */
export const ANSWERS = [true, true, false, false, false]
export function picks(k: number) {
  const out: number[][] = []
  const go = (from: number, have: number[]) => { if (have.length === k) { out.push(have); return } for (let i = from; i < ANSWERS.length; i++) go(i + 1, [...have, i]) }
  go(0, [])
  return out
}
export const holds = (pick: number[]) => pick.some((i) => ANSWERS[i])

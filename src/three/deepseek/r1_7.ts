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

import { range } from './sa_data'

// Book on agents, chapter 1: 100 runs of ten steps
export const RUNS = 100, STEPS = 10, SURE: Record<string, number> = { p90: 0.9, p95: 0.95, p99: 0.99 }
export const alive = (mode: string, step: number) => Math.round(RUNS * SURE[mode] ** step)

// Chapter 3: three thoughts deep, five proposals from each kept node (our choice), and the success rates of the paper
export const WIDTH = 5, KEEP: Record<string, number> = { chain: 1, tree1: 1, tree5: 5 }, SOLVED: Record<string, number> = { chain: 4, tree1: 45, tree5: 74 }
export interface Thought { id: number; up: number; level: number; x: number; z: number; kept: boolean }
/** The nodes of one search. Which proposals look promising is made up. */
function grow(mode: string) {
  const all: Thought[] = [{ id: 0, up: -1, level: 0, x: 0, z: 0, kept: true }]
  let front = [all[0]]
  for (let level = 1; level <= 3; level++) {
    const wide = mode === 'chain' ? 1 : WIDTH, next = front.flatMap((up, f) => range(wide).map((w) => {
      const spread = mode === 'tree5' && level > 1 ? 0 : 0.27, x = mode === 'tree5' && level > 1 ? (f - 2) * 0.5 : up.x + (w - (wide - 1) / 2) * spread, z = mode === 'tree5' && level > 1 ? (w - 2) * 0.24 : 0
      return { id: 0, up: up.id, level, x, z, kept: false }
    }))
    next.forEach((n, i) => { n.id = all.length + i; n.kept = mode === 'chain' || (mode === 'tree1' ? i === (level === 2 ? 3 : 1) : level === 1 || i % 5 === (Math.floor(i / 5) * 2 + level) % 5) })
    all.push(...next)
    front = next.filter((n) => n.kept)
  }
  return all
}
export const TREES = Object.fromEntries(Object.keys(KEEP).map((m) => [m, grow(m)]))

// Chapter 4: right 40 times in 100, and wrong in m different ways
export const WRONG: Record<string, { m: number; vote: number }> = { m1: { m: 1, vote: 25 }, m2: { m: 2, vote: 50 }, m5: { m: 5, vote: 76 } }
export const binOf = (mode: string, i: number) => (i < 40 ? 0 : 1 + ((i - 40) % WRONG[mode].m))

// Book on data systems: a small table. An order is one row, and a question of the analyst needs one column
export const ROWS = 16, COLS = 8, WANT = { row: 9, col: 5 }

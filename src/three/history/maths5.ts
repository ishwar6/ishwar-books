/** The numbers of the scenes of source parts 5 and 6. Nothing here needs three.js. */
const G = 0.9

/** The corridor: a pit at cell 0, a goal at cell 4. `values` after a number of sweeps. */
export const SWEEPS: Record<string, number> = { random: 2, best: 4 }
export function values(mode: string, sweeps: number) {
  let v = [0, 0, 0, 0, 0]
  const go = (v: number[], to: number) => (to === 0 ? -1 : to === 4 ? 1 : G * v[to])
  for (let k = 0; k < sweeps; k++) v = v.map((_, s) => (s === 0 || s === 4 ? 0 : mode === 'best' ? Math.max(go(v, s - 1), go(v, s + 1)) : 0.5 * go(v, s - 1) + 0.5 * go(v, s + 1)))
  return v
}

/** A light at moment 2, juice at moment 6. TD learning with alpha 0.5 and gamma 0.9; row = one trial, entry = the surprise at each moment. */
export const TIME = 8, LIGHT = 2, JUICE = 6, TRIALS = 16
export const SURPRISE: number[][] = (() => {
  const v = new Array(TIME + 1).fill(0), rows: number[][] = []
  for (let n = 0; n <= TRIALS; n++) {
    const juice = n < TRIALS ? 1 : 0, row = new Array(TIME).fill(0)   // the last row is the trial without juice
    row[LIGHT] = G * v[LIGHT]   // nothing announces the light itself
    for (let t = LIGHT; t < JUICE; t++) { const d = (t + 1 === JUICE ? juice : 0) + (t + 1 === JUICE ? 0 : G * v[t + 1]) - v[t]; row[t + 1] = d; v[t] += 0.5 * d }
    rows.push(row)
  }
  return rows
})()

/** A diary of 40 pages from 5 places, 8 pages each; a batch has 8 pages. */
export const PAGES = 40, ROOM = 8, BATCHES = 5
export const batch = (mode: string, n: number) => Array.from({ length: 8 }, (_, i) => (mode === 'order' ? n * 8 + i : (i * 5 + n * 3 + ((i * i + n) % 5)) % PAGES))
export const places = (mode: string, n: number) => new Set(batch(mode, n).map((p) => Math.floor(p / ROOM))).size

/** Three moves in a tree search: value, prior and visits after 12 visits, then the same rule goes on. */
export const MOVES = [{ q: 0.5, p: 0.6, n: 10 }, { q: 0.4, p: 0.3, n: 2 }, { q: 0, p: 0.1, n: 0 }], CPUCT = 1.5, LOOKS = 24
export const bonus = (p: number, n: number, all: number) => (CPUCT * p * Math.sqrt(all)) / (1 + n)
export const SEARCH: { n: number[]; pick: number }[] = (() => {
  const n = MOVES.map((m) => m.n), out: { n: number[]; pick: number }[] = []
  for (let k = 0; k <= LOOKS; k++) {
    const all = n[0] + n[1] + n[2], s = MOVES.map((m, i) => m.q + bonus(m.p, n[i], all)), pick = s.indexOf(Math.max(...s))
    out.push({ n: [...n], pick })
    n[pick]++
  }
  return out
})()

/** Groups of eight answers, 1 for right and 0 for wrong. */
export const GROUPS: Record<string, number[]> = { some: [1, 0, 0, 1, 1, 0, 0, 0], most: [1, 1, 1, 1, 0, 1, 1, 1], all: [1, 1, 1, 1, 1, 1, 1, 1] }
export function judge(r: number[]) {
  const mean = r.reduce((a, b) => a + b, 0) / r.length, std = Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / r.length)
  return { mean, std, adv: r.map((x) => (std ? (x - mean) / std : 0)) }
}

/** The numbers of the scenes of the DeepSeek-V4 pages (code/papers/deepseek-v4/part*.md). Each one is on its page or computed here from numbers on the page. */
const DAY = 1048576

/** Part 1: entries in one layer after n tokens. */
export const WINDOW = 128
export const GROW: Record<string, number> = { t128: 128, t512: 512, t1024: 1024 }
export const GROW_BY = 32
export const entries = (n: number) => ({ all: n, window: Math.min(n, WINDOW), csa: Math.floor(n / 4), hca: Math.floor(n / 128) })

/** Part 2: the layers of both models. */
export type Kind = 'window' | 'csa' | 'hca'
export const MODELS: Record<string, { name: string; layers: number; experts: number }> = { pro: { name: 'V4-Pro', layers: 61, experts: 384 }, flash: { name: 'V4-Flash', layers: 43, experts: 256 } }
export const kindOf = (m: string, layer: number): Kind => (layer < 2 ? (m === 'pro' ? 'hca' : 'window') : layer % 2 === 0 ? 'csa' : 'hca')
/** The experts of the token " key" in the first layer of V4-Flash, from the published table. */
const KEY = [5, 35, 55, 133, 173, 233]
/** Six experts for a layer: drawn by chance, except for the first layer of Flash. */
export function picksOf(m: string, layer: number) {
  if (m === 'flash' && layer === 0) return KEY
  const n = MODELS[m].experts, out: number[] = []
  let v = (layer + 1) * 7919 + n
  while (out.length < 6) { v = (v * 1103515245 + 12345) % 2147483648; const e = Math.floor(v / 65536) % n; if (!out.includes(e)) out.push(e) }
  return out
}

/** Part 3: the table that the page balances by hand, [[a, b], [c, d]]. */
export type Table = [[number, number], [number, number]]
const byColumn = (m: Table): Table => { const a = m[0][0] + m[1][0], b = m[0][1] + m[1][1]; return [[m[0][0] / a, m[0][1] / b], [m[1][0] / a, m[1][1] / b]] }
const byRow = (m: Table): Table => m.map(([a, b]) => [a / (a + b), b / (a + b)]) as Table
const RAW: Table = [[3, 1], [1, 1]]
const rounds = (n: number) => { let m = RAW; for (let i = 0; i < n; i++) m = byRow(byColumn(m)); return m }
export const BALANCE: Record<string, Table> = { raw: RAW, columns: byColumn(RAW), rows: rounds(1), twenty: rounds(20) }
export const rowSums = (m: Table) => m.map(([a, b]) => a + b)
export const columnSums = (m: Table) => [m[0][0] + m[1][0], m[0][1] + m[1][1]]

/** Part 5: the last token of each picture. */
export const MONTH: Record<string, number> = { t127: 127, t128: 128, t200: 200, t384: 384 }
const KEYS = Object.keys(MONTH), before = (k: string) => (k === KEYS[0] ? 0 : MONTH[KEYS[KEYS.indexOf(k) - 1]])
/** Eight tokens come in at each step, from the picture before. */
export const beats = (k: string) => Math.max(1, Math.ceil((MONTH[k] - before(k)) / 8))
export const tokenAt = (k: string, step: number) => (step >= beats(k) ? MONTH[k] : before(k) + step * 8)
export const sees = (t: number) => ({ cards: Math.floor(t / 128), window: Math.min(t, 128), open: t % 128 })

/** Part 6: GB for a text of n tokens, the window of V4 included. */
export const TEXTS: Record<string, number> = { k128: 131072, k512: 524288, m1: DAY }
const CARD = 584, CSA = (CARD + 68) / 4, HCA = CARD / 128
export const BILL = [
  { name: 'V3.2', gb: (n: number) => 61 * 788 * n / 1e9 },
  { name: 'V4-Pro', gb: (n: number) => ((30 * CSA + 31 * HCA) * n + 61 * 128 * CARD) / 1e9 },
  { name: 'V4-Flash', gb: (n: number) => ((21 * CSA + 20 * HCA) * n + 43 * 128 * CARD) / 1e9 },
]

/** Part 7: three singular values over ten steps of equation 28. */
const FAST = [3.4445, -4.775, 2.0315], CALM = [2, -1.5, 0.5]
export const STARTS = [0.5, 0.05, 0.001]
export const isFast = (mode: string, step: number) => mode === 'fast' || (mode === 'mix' && step <= 8)
export function strengths(mode: string, step: number) {
  return STARTS.map((s) => { for (let k = 1; k <= step; k++) { const [a, b, c] = isFast(mode, k) ? FAST : CALM; s = a * s + b * s ** 3 + c * s ** 5 } return s })
}

/** Part 8: the plan of v4_part8_waves.py. One link and one chip, k equal waves. Plan (a) takes 100. */
const IN = 17.24, WORK = 48.26, OUT = 34.5
export const WAVES: Record<string, number> = { w1: 1, w3: 3, w32: 32 }
/** For each wave, the times when it: enters the link, leaves it, starts computing, ends, enters the link again, leaves it. */
export function wavePlan(k: number) {
  const d = IN / k, w = WORK / k, c = OUT / k, log: number[][] = []
  let link = 0, chip = 0, nd = 0, nw = 0, nc = 0
  while (nc < k) {
    const out = nc < nw ? Math.max(link, log[nc][3]) : Infinity, go = nd < k ? link : Infinity, cook = nw < nd ? Math.max(chip, log[nw][1]) : Infinity
    if (out <= go && out <= cook) { link = out + c; log[nc].push(out, link); nc++ }
    else if (go <= cook) { link = go + d; log.push([go, link]); nd++ }
    else { chip = cook + w; log[nw].push(cook, chip); nw++ }
  }
  return { log, total: Math.max(link, chip) }
}

/** Part 11: twelve pages of the student, by subject (0 maths, 1 code, 2 writing). */
export const SUBJECTS = ['maths', 'coding', 'writing']
const PAGES = [0, 1, 2, 0, 2, 1, 1, 0, 2, 0, 1, 2]
export const orderOf = (mode: string) => { const i = PAGES.map((_, k) => k); return mode === 'sorted' ? i.sort((a, b) => PAGES[a] - PAGES[b] || a - b) : i }
export const subjectOf = (page: number) => PAGES[page]
/** How often a teacher's head was loaded after n pages. */
export const loads = (mode: string, n: number) => orderOf(mode).slice(0, n).filter((p, i, a) => !i || PAGES[a[i - 1]] !== PAGES[p]).length

/** Part 12: 200 answers, half short and half long. 90% of the short ones and 50% of the long ones are finished before a stop. */
export const stops = (mode: string, step: number) => {
  if (mode === 'log') return [{ short: 0, long: 0, open: 200 }, { short: 90, long: 50, open: 60 }, { short: 100, long: 100, open: 0 }][step]
  return [{ short: 0, long: 0, open: 200 }, { short: 90, long: 50, open: 60 }, { short: 90, long: 50, open: 60 }, { short: 117, long: 65, open: 18 }][step]
}

/** Part 14: 1,024 ways for ten tosses. */
export const WAYS = 1024, TOSSES = 10
export const WINS: Record<string, number> = { w7: 7, w8: 8, w9: 9 }
export const winsOf = (way: number, tosses = TOSSES) => { let n = 0; for (let b = 0; b < tosses; b++) n += (way >> b) & 1; return n }
export const isFar = (k: number, wins: number) => Math.abs(k - TOSSES / 2) >= wins - TOSSES / 2
export const farWays = (wins: number) => { let n = 0; for (let v = 0; v < WAYS; v++) if (isFar(winsOf(v), wins)) n++; return n }

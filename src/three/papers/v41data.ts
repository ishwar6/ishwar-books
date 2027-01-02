import { FIELD, PICTURES, PLACES } from './v41runs'

// Part 2, 3, 4: the plan of V4.1-Flash
export const LAYERS = 40
export const LISTS = [2, 8, 14, 20]
/** The list that a layer reads: the nearest one below, or its own. Layers 0 and 1 read none. */
export const listOf = (l: number, own: boolean) => (l < 2 ? -1 : own ? l : Math.max(...LISTS.filter((k) => k <= l)))
export const ASKS = [5, 12, 19, 26, 33, 39]
export const HALF = { tokens: 12, layers: 8, window: 3 }
/** Does token t pass layer l (from 0)? The last place is the token that is written. */
export function works(mode: string, t: number, l: number) {
  const { tokens, layers, window } = HALF
  if (t === tokens) return mode === 'write'
  return mode === 'usual' || l < layers / 2 || t >= tokens - window
}
export function layerSteps(mode: string, upTo: number) {
  let n = 0
  for (let t = 0; t <= HALF.tokens; t++) for (let l = 0; l < HALF.layers; l++) if (works(mode, t, l) && at(mode, t, l) < upTo) n++
  return n
}
/** In which step a token passes a layer: reading goes layer by layer, and the written token comes after it. */
export const at = (_mode: string, t: number, l: number) => (t === HALF.tokens ? HALF.layers + l : l)

// Part 5: six layers, a window of four
export const REPLAY = { layers: 6, window: 4 }
export const width = (mode: string, l: number) => (mode === 'exact' ? (REPLAY.layers - l) * REPLAY.window : REPLAY.window)
/** How many places of its window token number i of the replayed piece (from 1) can see. */
export const sees = (i: number) => Math.min(i, REPLAY.window)

// Part 6: numbers of 4 bits
const VALUES = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
export const CARD = [0.9, -0.3, 0.05, 2.4, -1.1, 0.6, 0.2, -0.7, 1.6, -2.1, 0.4, 1.2, -0.5, 0.8, -1.4, 0.3]
export const LARGE = 10
const e4m3 = (x: number) => { const step = 2 ** (Math.max(Math.floor(Math.log2(x)), -6) - 3); return Math.round(x / step) * step }
export const scaleOf = (x: number[]) => e4m3(Math.max(...x.map(Math.abs)) / 6)
export function squeeze(x: number[]) {
  const k = scaleOf(x)
  return x.map((v) => Math.sign(v) * k * VALUES.reduce((a, b) => (Math.abs(b - Math.abs(v) / k) < Math.abs(a - Math.abs(v) / k) ? b : a)))
}
export const numbersOf = (mode: string) => (mode.startsWith('big') ? CARD.map((v, i) => (i === 3 ? LARGE : v)) : CARD)

// Part 7: walks through the streams. Rows 0 to 3: the streams. Row 4: the result of the last block. Row 5: the input of the next one
export const TILES = 8
export const WALKS: Record<string, { name: string; read: number[]; write: number[] }[]> = {
  v4: [{ name: 'update', read: [0, 1, 2, 3, 4], write: [0, 1, 2, 3] }, { name: 'recipe', read: [0, 1, 2, 3], write: [] }, { name: 'mix', read: [0, 1, 2, 3], write: [5] }, { name: 'norm', read: [5], write: [5] }],
  v41: [{ name: 'all in one', read: [0, 1, 2, 3, 4], write: [0, 1, 2, 3, 5] }],
}
/** Moved numbers after some steps, in units of d. */
export const moved = (mode: string, step: number) => WALKS[mode].reduce((s, w, i) => s + (Math.min(TILES, Math.max(0, step - i * TILES)) / TILES) * (w.read.length + w.write.length), 0)

// Part 8: guesses
export const CHANCE: [string, number[]][] = [['code', [0.98, 0.96, 0.95, 0.93, 0.9]], ['chat', [0.85, 0.8, 0.75, 0.7, 0.65]], ['poem', [0.6, 0.5, 0.45, 0.4, 0.35]]]
export const alive = (c: number[]) => c.map((_, i) => c.slice(0, i + 1).reduce((a, b) => a * b, 1))
export const CHECKED: Record<string, number[]> = { quiet: [5, 5, 5], busy: [5, 2, 0], very: [3, 0, 0] }
export const gained = (mode: string, k: number) => 1 + alive(CHANCE[k][1]).slice(0, CHECKED[mode][k]).reduce((a, b) => a + b, 0)

// Part 9: three rows, two columns
const TABLE = [[6, 8], [0.3, 0.1], [0.02, 0.06]]
const size = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length)
export const rowSize = (m: number[][]) => m.map(size)
export const columnSize = (m: number[][]) => m[0].map((_, k) => size(m.map((r) => r[k])))
/** The table after some turns, as RMS 1: odd turns make the rows even, even turns the columns. */
export function balanced(turns: number) {
  let m = TABLE
  for (let t = 1; t <= turns; t++) { const r = rowSize(m), c = columnSize(m); m = m.map((row, i) => row.map((v, k) => v / (t % 2 ? r[i] : c[k]))) }
  return m
}

// Part 10: pictures for 8 machines
export const MACHINES = 8
export const PICS = PICTURES.length
/** Which machine gets a picture, and when. In order: the list is cut into 8 parts. With a plan: from large to small, always to the smallest load. */
function share(plan: boolean) {
  const order = PICTURES.map((_, i) => i), load = Array<number>(MACHINES).fill(0)
  if (plan) order.sort((a, b) => PICTURES[b] - PICTURES[a])
  return order.map((i, n) => {
    const m = plan ? load.indexOf(Math.min(...load)) : Math.floor((n * MACHINES) / PICS), from = load[m]
    load[m] += PICTURES[i]
    return { m, from, kb: PICTURES[i], n: plan ? n : n - Math.ceil((m * PICS) / MACHINES) }
  })
}
export const SHARES: Record<string, ReturnType<typeof share>> = { order: share(false), plan: share(true) }
export const FAIR = PICTURES.reduce((a, b) => a + b, 0) / MACHINES
export const largest = (mode: string) => Math.max(...Array.from({ length: MACHINES }, (_, m) => SHARES[mode].reduce((s, p) => s + (p.m === m ? p.kb : 0), 0))) / FAIR

// Part 11
export const ROOM = 40
export const field = (mode: string, step: number) => FIELD[mode][Math.min(step, FIELD[mode].length - 1)]

// Part 12: a hill of reward
export const DIAL = { s: 6000, p: 0.9, k0: 0.3, low: 25, tau: 30, norm: 10000 }
export const price = (b: number) => DIAL.k0 * Math.exp(-(b - DIAL.low) / DIAL.tau)
export const solved = (l: number) => DIAL.p * (1 - Math.exp(-l / DIAL.s))
export const reward = (l: number, b: number) => solved(l) - (price(b) * l) / DIAL.norm
export const bestLength = (b: number) => DIAL.s * Math.log((DIAL.p * DIAL.norm) / DIAL.s / DIAL.k0) + (DIAL.s / DIAL.tau) * (b - DIAL.low)

// Part 13
const bits = (s: string) => { const b = atob(s), out: boolean[] = []; for (let i = 0; i < b.length; i++) for (let k = 7; k >= 0; k--) out.push(!!((b.charCodeAt(i) >> k) & 1)); return out }
export const FRAMES = PLACES.any.length
export const places = (mode: string, step: number) => bits(PLACES[mode][Math.min(step, FRAMES - 1)])

// Part 15: five events, in minutes
export const EVENTS: { name: string; min: number; after: string[] }[] = [{ name: 'plan', min: 100 / 60, after: [] }, { name: 'parser', min: 10, after: ['plan'] }, { name: 'reports', min: 18, after: ['plan'] }, { name: 'tests', min: 5, after: ['plan'] }, { name: 'review', min: 6, after: ['parser', 'reports', 'tests'] }]
/** Start and end of each event if one of them takes half the time, and the way that decides. */
export function schedule(half: string) {
  const end: Record<string, number> = {}, via: Record<string, string> = {}
  const rows = EVENTS.map((e) => { const min = e.name === half ? e.min / 2 : e.min, last = [...e.after].sort((a, b) => end[b] - end[a])[0], from = last ? end[last] : 0; end[e.name] = from + min; via[e.name] = last ?? ''; return { name: e.name, from, min } })
  const way: string[] = []
  for (let n = 'review'; n; n = via[n]) way.unshift(n)
  return { rows, way, total: end.review }
}

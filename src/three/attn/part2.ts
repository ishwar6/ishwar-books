export type Design = 'mha' | 'gqa' | 'mqa' | 'mla'
export const TEXT = ['The', 'cat', 'sat', 'on', 'the', 'mat']
/** `size`: head-sized vectors that one word leaves in the toy model with 8 heads. MLA has the sizes of DeepSeek-V2: a note of 4 heads and a position key of half a head. */
export const STORE: Record<Design, { size: number; sees: string; model: string; real: string }> = {
  mha: { size: 16, sees: 'its own key', model: 'Llama 2 7B', real: '512 KiB' },
  gqa: { size: 4, sees: 'the key of its group', model: 'Llama 3.1 8B', real: '128 KiB' },
  mqa: { size: 2, sees: 'one key for all', model: 'Falcon 7B', real: '8 KiB' },
  mla: { size: 4.5, sees: 'its own view of a note', model: 'DeepSeek-V3', real: '68.6 KiB' },
}
export const STEP = 30, PLACES = 13
export const score = (apart: number) => Math.cos((apart * STEP * Math.PI) / 180)

/** Twelve tokens, room for six. The fact (place 4) is needed only when the question comes at the end. */
export type Rule = 'window' | 'h2o' | 'snapkv'
export const LINE = ['The', 'red', 'code', 'is', '4821', '.', 'The', 'tea', 'is', 'hot', 'Code', '?']
export const ROOM = 6, FACT = 4
/** Toy numbers: the share that each token receives from every later token, and the votes of the last two tokens. */
const RATE = [0.5, 0.05, 0.25, 0.04, 0.06, 0.05, 0.22, 0.04, 0.05, 0.05, 0.05, 0.05]
const VOTE = [0.3, 0.03, 0.04, 0.12, 0.35, 0.1, 0.02, 0.01, 0.01, 0.02, 0, 0]
export interface Frame { arrived: number; kept: boolean[]; tower: number[]; step: 'read' | 'drop' | 'vote' }
export function frames(rule: Rule): Frame[] {
  const out: Frame[] = [], n = LINE.length, kept = LINE.map(() => false), none = LINE.map(() => 0)
  const add = (arrived: number, step: Frame['step'], tower: number[]) => out.push({ arrived, kept: [...kept], tower, step })
  for (let t = 0; t < n; t++) {
    kept[t] = true
    const got = rule === 'h2o' ? RATE.map((r, j) => (j < t ? r * (t - j) : 0)) : none
    add(t + 1, 'read', got)
    if (rule === 'snapkv' || kept.filter(Boolean).length <= ROOM) continue
    const old = kept.flatMap((k, j) => (k && j <= t - 3 ? [j] : []))   // the newest three always stay
    kept[rule === 'window' ? old.filter((j) => j > 0)[0] : old.reduce((a, b) => (got[b] < got[a] ? b : a))] = false
    add(t + 1, 'drop', got)
  }
  if (rule === 'snapkv') {
    const votes = VOTE.map((v) => v * 8)
    add(n, 'vote', votes)
    const best = VOTE.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, ROOM - 2).map((p) => p[1])
    kept.forEach((_, j) => { kept[j] = j >= n - 2 || best.includes(j) })
    add(n, 'drop', votes)
  }
  return out
}

/** Absorption: the query [1, 2] and the key matrix with the rows [1, 0] and [1, 1]. */
export type Way = 'open' | 'absorb' | 'turn'
export const NOTES = 8
/** The query after `back` turns of 90 degrees and then the matrix. */
export function asked(back: number): [number, number] {
  let [x, y] = [1, 2]
  for (let k = 0; k < back % 4; k++) [x, y] = [-y, x]
  return [x, x + y]
}

/** With or without a KV cache: how many key/value pairs are computed and read until step t (one step for each word). */
export type Keep = 'none' | 'cache'
export const computed = (keep: Keep, t: number) => (keep === 'none' ? (t * (t + 1)) / 2 : t)
export const readBack = (keep: Keep, t: number) => (keep === 'none' ? 0 : (t * (t - 1)) / 2)

/** Grouped-query attention in the toy model of the page: 1 layer, 8 query heads, 4 numbers in a key, 2 bytes for a number. */
export const HEADS = 8
export const bytesOf = (pairs: number) => 2 * 1 * pairs * 4 * 2
/** One number out of each of the eight finished key matrices. A shared matrix starts with the average of its group. */
export const WEIGHT = [0.2, 0.6, 0.5, 0.1, 0.7, 0.3, 0.4, 0.8]
export const startOf = (pair: number, pairs: number) => {
  const g = HEADS / pairs
  return WEIGHT.slice(pair * g, pair * g + g).reduce((a, b) => a + b, 0) / g
}

/** Rounding to 2 bits: the four keys and the query of the page. A group is one key (`token`) or one place of all keys (`place`). */
export type Grouping = 'token' | 'place'
export const KEYS = [[8, 0.4, 1.2], [9, 1.2, 0], [7, 0, 0.9], [6, 0.8, 0.4]], ASKS = [0, 1, -1], LEVELS = 4
export const groupOf = (by: Grouping, key: number, place: number) => (by === 'token' ? key : place)
export function levels(by: Grouping, group: number): number[] {
  const all = KEYS.flatMap((k, i) => k.filter((_, p) => groupOf(by, i, p) === group)), low = Math.min(...all), step = (Math.max(...all) - low) / (LEVELS - 1)
  return Array.from({ length: LEVELS }, (_, q) => low + q * step)
}
export const rounded = (by: Grouping) => KEYS.map((k, i) => k.map((x, p) => levels(by, groupOf(by, i, p)).reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a))))
export const scores = (keys: number[][]) => keys.map((k) => k.reduce((s, x, p) => s + x * ASKS[p], 0))

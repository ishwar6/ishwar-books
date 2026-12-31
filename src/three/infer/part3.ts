import { BLOCKS, REQUESTS, SLAB, SLOTS, type Way } from './numbers'

// ---- Part 3: the small memory of the paging scene. The same rules as code/writings/llm-inference/p3_paging.py, section 13 ----
export interface Moment { /** who holds each block, or -1 */ owner: Int8Array; /** tokens inside each block */ fill: Uint8Array; /** block table of each request */ tables: number[][]; running: number; waiting: number; done: number; /** share of the booked slots that hold a token */ used: number }
const SPARE = 10   // with pages, some blocks stay free for the answers that grow

/** Every moment from the start to the last answer. One step writes one token for each running request. */
export function runMemory(way: Way): Moment[] {
  const order = Array.from({ length: BLOCKS }, (_, i) => (i * 37 + 11) % BLOCKS)   // free blocks come back in no special order
  const owner = new Int8Array(BLOCKS).fill(-1), tables: number[][] = REQUESTS.map(() => []), size = REQUESTS.map(() => 0), out: Moment[] = []
  let next = 0, done = 0
  const free = () => order.filter((b) => owner[b] < 0)
  const take = (r: number, b = free()[0]) => { if (b === undefined) throw new Error('memory full'); owner[b] = r; tables[r].push(b) }
  const admit = () => {
    for (; next < REQUESTS.length; next++) {
      if (way === 'slabs') {
        let at = 0
        while (at < BLOCKS && owner.subarray(at, at + SLAB).some((o) => o >= 0)) at += SLAB
        if (at >= BLOCKS) return
        for (let b = at; b < at + SLAB; b++) take(next, b)
      } else {
        const need = Math.ceil(REQUESTS[next][0] / SLOTS)
        if (free().length < need + SPARE) return
        for (let i = 0; i < need; i++) take(next)
      }
      size[next] = REQUESTS[next][0]
    }
  }
  const note = () => {
    const fill = new Uint8Array(BLOCKS)
    tables.forEach((list, r) => list.forEach((b, i) => (fill[b] = Math.max(0, Math.min(SLOTS, size[r] - i * SLOTS)))))
    const booked = tables.reduce((n, t) => n + t.length, 0) * SLOTS, held = fill.reduce((a, b) => a + b, 0)
    out.push({ owner: owner.slice(), fill, tables: tables.map((t) => [...t]), running: next - done, waiting: REQUESTS.length - next, done, used: booked ? held / booked : 1 })
  }
  admit()
  note()
  while (done < REQUESTS.length) {
    tables.forEach((list, r) => { if (list.length) { size[r]++; while (list.length * SLOTS < size[r]) take(r) } })
    tables.forEach((list, r) => { if (list.length && size[r] === REQUESTS[r][0] + REQUESTS[r][1]) { list.forEach((b) => (owner[b] = -1)); tables[r] = []; done++ } })
    admit()
    note()
  }
  return out
}

// ---- Part 3: the pieces of one block of Llama 3.1 8B ----
export const LAYERS = 32, KV_HEADS = 8, TOKENS = 16
/** One token in one head of one layer: a key and a value of 128 numbers, 2 bytes each. */
export const PIECE = 128 * 2 * 2
export type Cutting = 'whole' | 'layers' | 'gpus'
export const headsOnGpu = (cut: Cutting) => (cut === 'gpus' ? KV_HEADS / 2 : KV_HEADS)

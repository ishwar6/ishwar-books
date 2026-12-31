/** Part 1, "The batch, measured from 1 to 128": Qwen2.5-0.5B, 512 tokens of context. Milliseconds for one step. */
export const STEP_MS: Record<number, number> = { 1: 10.0, 8: 11.9, 64: 19.7, 128: 29.3 }
/** Tokens per second for one user and for all users, from the same table. */
export const RATE: Record<number, [number, number]> = { 1: [100, 100], 8: [84, 670], 64: [51, 3242], 128: [34, 4367] }
/** The part of a step that is the trip through memory, from the line fitted in the same section. */
export const TRIP_MS = 10.6

/** Part 2, the size formula, for Llama 3.1 8B: 2 x layers x KV heads x head dim x bytes. */
export const LAYERS = 32
export const kvBytes = (heads: number) => 2 * LAYERS * heads * 128 * 2

// ---- a small memory shared by twelve requests, filled in two ways ----
export type Way = 'slabs' | 'pages'
export const SLOTS = 16, BLOCKS = 64, SLAB = 16, PER_STEP = 4
/** Prompt and answer length in tokens. */
export const REQUESTS = [[40, 64], [24, 40], [56, 48], [18, 90], [30, 30], [64, 52], [22, 74], [44, 36], [28, 60], [50, 44], [36, 80], [20, 32]]
export interface Moment { /** who holds each block, or -1 */ owner: Int8Array; /** tokens inside each block */ fill: Uint8Array; running: number; waiting: number; done: number }

/** Every moment from the first step to the last answer. Requests start in order, as soon as they fit. */
export function fillMemory(way: Way): Moment[] {
  const order = Array.from({ length: BLOCKS }, (_, i) => (i * 37 + 11) % BLOCKS)   // free blocks come back in no special order
  const owner = new Int8Array(BLOCKS).fill(-1), blocks: number[][] = REQUESTS.map(() => []), size = REQUESTS.map(() => 0), over = REQUESTS.map(() => false)
  const out: Moment[] = []
  let next = 0
  const free = () => order.filter((b) => owner[b] < 0)
  const take = (r: number) => { const b = free()[0]; if (b === undefined) throw new Error('memory full'); owner[b] = r; blocks[r].push(b) }
  while (over.some((o) => !o)) {
    for (let r = 0; r < next; r++) if (!over[r]) {
      if (size[r] >= REQUESTS[r][0] + REQUESTS[r][1]) { over[r] = true; blocks[r].forEach((b) => (owner[b] = -1)); blocks[r] = []; continue }
      size[r] += PER_STEP
      while (way === 'pages' && blocks[r].length * SLOTS < size[r]) take(r)
    }
    while (next < REQUESTS.length) {
      if (way === 'slabs') {
        let at = -1
        for (let b = 0; b < BLOCKS && at < 0; b += SLAB) if (owner.subarray(b, b + SLAB).every((o) => o < 0)) at = b
        if (at < 0) break
        for (let b = at; b < at + SLAB; b++) { owner[b] = next; blocks[next].push(b) }
      } else {
        const need = Math.ceil(REQUESTS[next][0] / SLOTS)
        if (free().length < need + 10) break   // keep some blocks for the requests that already run
        for (let i = 0; i < need; i++) take(next)
      }
      size[next] = REQUESTS[next][0]
      next++
    }
    const fill = new Uint8Array(BLOCKS)
    blocks.forEach((list, r) => list.forEach((b, i) => (fill[b] = Math.max(0, Math.min(SLOTS, size[r] - i * SLOTS)))))
    const done = over.filter(Boolean).length
    out.push({ owner: owner.slice(), fill, running: next - done, waiting: REQUESTS.length - next, done })
  }
  return out
}
export const inUse = (m: Moment) => { let held = 0, full = 0; m.owner.forEach((o, b) => { if (o >= 0) { held += SLOTS; full += m.fill[b] } }); return held ? full / held : 1 }

// ---- a toy model of eight layers on several GPUs ----
export type Cut = 'tp' | 'pp' | 'both'
export const STACK = 8, WIDTH = 4
export const CUTS: Record<Cut, { gpus: number; busy: number; holds: string; talks: number }> = {
  tp: { gpus: 4, busy: 4, holds: 'a quarter of all 8 layers', talks: 2 * STACK },
  pp: { gpus: 4, busy: 1, holds: '2 whole layers', talks: 3 },
  both: { gpus: 8, busy: 4, holds: 'a quarter of 4 layers', talks: 2 * STACK + 1 },
}

// ---- Part 1: reading at once, writing one by one ----
/** One prefill of 512 tokens and one decode step, measured on Qwen2.5-0.5B with its 24 layers. */
export const PROMPT = 512, READ_MS = 27.4, WRITE_MS = STEP_MS[1], MODEL_LAYERS = 24

// ---- Part 1: the memories of an H100, in GB, and Llama 3.1 8B in it ----
export const H100 = { hbm: 80, l2: 0.05, sms: 132, onSm: 0.000512, bandwidth: 3350 }
export const LLAMA_GB = 16.1
/** Registers, shared memory and L2 together (34 + 34 + 50 MB in the article): the weights fill them this many times. */
export const FILLS = Math.round(LLAMA_GB / 0.118)
export const READ_ALL_MS = (LLAMA_GB / H100.bandwidth) * 1000

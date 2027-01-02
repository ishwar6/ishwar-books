/** Part 1, "The batch, measured from 1 to 128": Qwen2.5-0.5B, 512 tokens of context. Milliseconds for one step. */
export const STEP_MS: Record<number, number> = { 1: 10.0, 4: 11.1, 16: 12.8 }
/** Part 2, the size formula, for Llama 3.1 8B: 2 x layers x KV heads x head dim x bytes. */
export const LAYERS = 32
export const kvBytes = (heads: number) => 2 * LAYERS * heads * 128 * 2

// ---- a small memory shared by twelve requests, filled in two ways ----
export type Way = 'slabs' | 'pages'
export const SLOTS = 16, BLOCKS = 64, SLAB = 16
/** Prompt and answer length in tokens. */
export const REQUESTS = [[40, 64], [24, 40], [56, 48], [18, 90], [30, 30], [64, 52], [22, 74], [44, 36], [28, 60], [50, 44], [36, 80], [20, 32]]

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
/** Registers, shared memory and L2 together (35 + 35 + 52 MB in the article): the weights fill them this many times. */
export const FILLS = Math.round(LLAMA_GB / 0.1216)
/** A step looks up one row of the input table (1.05 GB) and reads all the other weights. */
export const READ_GB = 15.01, READS = Math.round(READ_GB / 0.1216)
export const READ_ALL_MS = (READ_GB / H100.bandwidth) * 1000

import { H100, LAYERS, READ_GB, kvBytes } from './numbers'

/** Batches of Llama 3.1 8B on an H100. The same numbers are in results/p2_kv_numbers_stdout.txt. */
export type Batch = '1' | '28' | '104' | 'long'
export const BATCHES: Record<Batch, { chats: number; tokens: number }> = {
  1: { chats: 1, tokens: 4096 }, 28: { chats: 28, tokens: 4096 }, 104: { chats: 104, tokens: 4096 }, long: { chats: 13, tokens: 32768 },
}
export const notesGB = (b: Batch) => (BATCHES[b].chats * BATCHES[b].tokens * kvBytes(8)) / 1e9
export const stepMs = (b: Batch) => ((READ_GB + notesGB(b)) / H100.bandwidth) * 1000
/** The scene shows one real millisecond in this many seconds. */
export const SLOW = 0.14
/** Vectors that one token leaves: a key and a value for every head of every layer. */
export const vectors = (heads: number) => 2 * LAYERS * heads

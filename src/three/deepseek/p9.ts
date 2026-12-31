/** The numbers of the two scenes of DeepSeek Part 9. Every value is from code/deepseek/results (part9_kv_calc_stdout.txt, part9_toys_stdout.txt). */
export type PoolMode = 'c8k' | 'c32k' | 'c131k' | 'c1m'
/** One cube of the pool scene is 64 blocks of 128 tokens. One block is 114,048 bytes after alignment. */
export const BLOCK_TOKENS = 128, BLOCK_BYTES = 114048, TOKEN_BYTES = 890, CUBE_BLOCKS = 64, SLOT_BYTES = 3478464, MAX_CUBES = 128
export const POOL_MODES: PoolMode[] = ['c8k', 'c32k', 'c131k', 'c1m']
export const POOL: Record<PoolMode, { tokens: number; cubes: number }> = { c8k: { tokens: 8192, cubes: 1 }, c32k: { tokens: 32768, cubes: 4 }, c131k: { tokens: 131072, cubes: 16 }, c1m: { tokens: 1048576, cubes: 128 } }
export const mib = (bytes: number) => bytes / 1048576
export const blocksOf = (m: PoolMode) => POOL[m].tokens / BLOCK_TOKENS
export const bytesOf = (m: PoolMode) => blocksOf(m) * BLOCK_BYTES

export type LbMode = 'one' | 'copies'
/** The toy of part9_toys.py, step 1: tokens for each of 8 experts, and which experts each of 4 GPUs holds. */
export const GPUS = 4, MEAN = 50
export const EXPERT_LOAD = [90, 10, 10, 20, 15, 15, 30, 10]
export const PLACE: Record<LbMode, number[][]> = { one: [[0, 1], [2, 3], [4, 5], [6, 7]], copies: [[0, 3, 7], [0, 6, 4], [0, 6, 1], [0, 5, 2]] }
export const COPIES: Record<LbMode, number[]> = { one: [1, 1, 1, 1, 1, 1, 1, 1], copies: [4, 1, 1, 1, 1, 1, 2, 1] }
export const gpuLoads = (m: LbMode) => PLACE[m].map((es) => es.reduce((a, e) => a + EXPERT_LOAD[e] / COPIES[m][e], 0))
export const ratio = (m: LbMode) => Math.max(...gpuLoads(m)) / MEAN
/** Slowest GPU over the mean, over the three steps of the toy. */
export const THREE_STEPS: Record<LbMode, number> = { one: 2.0, copies: 1.07 }

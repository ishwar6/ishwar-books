// Chapter 1: a fused multiply-add takes 3 cycles, and the core has 4 pipes
export const DEEP = 3, PIPES = 4, CYCLES = 15, CHAINS: Record<string, number> = { c1: 1, c4: 4, c12: 12 }
/** The cycle in which work number i starts. A chain may start its next one only when the last one is finished. */
export function starts(chains: number, i: number) { const round = Math.floor(i / chains), slot = i % chains; return round * DEEP + Math.floor(slot / PIPES) }
export const finished = (chains: number, cycle: number) => { let n = 0; while (starts(chains, n) + DEEP < cycle) n++; return n }

// Chapter 2: T4, 320 GB/s, 400 ns, one load of 4 bytes for each thread
export const WAIT = 400, TOP = 320, THREADS: Record<string, number> = { t8: 8000, t32: 32000, t64: 64000 }
export const reached = (threads: number) => Math.min(TOP, (threads * 4) / WAIT)
export const needed = (TOP * WAIT) / 4

// Chapter 3: 32 threads. In the split warp, threads whose number is a multiple of 3 take the first path. Each path has 3 instructions here
export const LANES = 32, PATH = 3
export const takesA = (i: number) => i % 3 === 0
export function turnOf(mode: string, step: number) { return !step ? 'start' : mode === 'same' ? (step <= PATH ? 'a' : 'end') : step <= PATH ? 'a' : step <= 2 * PATH ? 'b' : 'end' }

// Chapter 4: 1,024 blocks on two chips
export const BLOCKS = 1024, CHIPS: Record<string, number> = { laptop: 20, server: 148 }
export const rounds = (mode: string) => Math.ceil(BLOCKS / CHIPS[mode])

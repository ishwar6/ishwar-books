/** The numbers of the scenes of source part 2. Nothing here needs three.js. */

/** Dropout: two hidden layers of 9 neurons. Each example switches a neuron off with a chance of one half. */
export const LAYER = 9, EXAMPLES = 6
function coins(seed: number) { let s = seed; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32 } }
export const MASKS: boolean[][] = (() => { const r = coins(11); return Array.from({ length: EXAMPLES }, () => Array.from({ length: LAYER * 2 }, () => r() < 0.5)) })()
export const working = (mode: string, step: number, layer: number) => (mode === 'use' ? LAYER : MASKS[step].slice(layer * LAYER, (layer + 1) * LAYER).filter(Boolean).length)

/** Pictures of 6 by 6 pixels and the kernel with rows -1, 0, 1. */
export const PICTURE: Record<string, (r: number, k: number) => number> = { edge: (_, k) => (k > 2 ? 1 : 0), moved: (_, k) => (k > 3 ? 1 : 0), flat: () => 1 }
export const fit = (mode: string, r: number, k: number) => { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += (j - 1) * PICTURE[mode](r + i, k + j); return s }

/** The example of the page: a row of digits, written backwards, and where the network looked (h2_attention.json). */
export const DIGITS = [3, 1, 4, 1, 5, 9, 2, 6]
export const LOOK: [number, number][] = [[7, 0.998], [7, 1], [6, 0.999], [5, 1], [4, 1], [3, 0.998], [2, 1], [1, 1]]

/** A toy tree: 5 moves at every turn, 4 turns deep. The policy keeps 2 moves, the value stops after 2 turns. */
export const WIDE = 5, DEEP = 4, KEEP = 2, STOP = 2
export const layer = (mode: string, level: number) => (mode === 'both' && level > STOP ? 0 : (mode === 'all' ? WIDE : KEEP) ** level)
export const looked = (mode: string, step: number) => { let n = 0; for (let l = 1; l <= step; l++) n += layer(mode, l); return n }

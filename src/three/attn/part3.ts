export type Pattern = 'full' | 'window' | 'mixed' | 'chosen'
/** The toy model of the scene: words, layers, and how many words a short view holds. */
export const T = 20, LAYERS = 6, W = 4
/** Every sixth layer of the mixed model looks at everything. It stands at the back. */
export const isGlobal = (p: Pattern, layer: number) => p === 'full' || (p === 'mixed' && layer === LAYERS - 1)
/** Which earlier words row `i` reads in one layer. The chosen words are an illustration: itself, the word before, the first word, and one far word. */
export function reads(p: Pattern, layer: number, i: number): number[] {
  if (isGlobal(p, layer) || i < W) return Array.from({ length: i + 1 }, (_, j) => j)
  if (p !== 'chosen') return Array.from({ length: W }, (_, k) => i - k)
  return [i, i - 1, 0, 1 + ((i * 7 + layer * 5) % (i - 2))]
}
export const looks = (p: Pattern, rows: number) => {
  let n = 0
  for (let l = 0; l < LAYERS; l++) for (let i = 0; i < rows; i++) n += reads(p, l, i).length
  return n
}
/** One head at 131,072 tokens, averaged over the layers: window 1,024, top-k 2,048. */
export const REAL: Record<Pattern, string> = { full: '8.6 billion', window: '134 million', mixed: '1.5 billion', chosen: '266 million' }

export const SLOTS = 8
export const STORY = ['A', 'ring', 'never', 'grows', 'because', 'each', 'new', 'word', 'takes', 'the', 'place', 'of', 'the', 'oldest', 'word', 'that', 'it', 'holds']

/** Gemma 3 27B: every sixth layer is global, the others keep the last 1,024 tokens. One token takes 2 x 16 heads x 128 numbers x 2 bytes in one layer. */
export const GEMMA = { layers: 62, window: 1024, bytes: 8192 }
export const FULL_TEXT = 131072
/** Tokens that layer `l` stores after `n` tokens. */
export const held = (all: boolean, l: number, n: number) => (all || l % 6 === 5 ? n : Math.min(n, GEMMA.window))
/** Bytes of the global rows at the back and of the other layers. */
export function shelfBytes(all: boolean, n: number) {
  let back = 0, front = 0
  for (let l = 0; l < GEMMA.layers; l++) l % 6 === 5 ? (back += held(all, l, n)) : (front += held(all, l, n))
  return { back: back * GEMMA.bytes, front: front * GEMMA.bytes }
}

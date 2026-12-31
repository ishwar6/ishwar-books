/** The numbers of DeepSeek Part 6. Every one is in the article (code/deepseek/part6.md) and in results/part6_kv_per_token_stdout.txt. */
export type Gen = 'g67' | 'v3' | 'v32' | 'v4' | 'v41'
export type Kind = 'kv' | 'mla' | 'csa' | 'hca' | 'full' | 'none'
export interface Slab { bytes: number; kind: Kind }
export const ORDER: Gen[] = ['g67', 'v3', 'v32', 'v4', 'v41']

/** `stores`: layers that add bytes for each token. `one`: what one of them stores. `gb`: the cache of 1,048,576 tokens in GB. */
export const GENS: Record<Gen, { name: string; year: string; layers: number; stores: number; one: string; bytes: number; gb: string; say: string }> = {
  g67: { name: 'DeepSeek LLM 67B', year: '2023', layers: 95, stores: 95, one: '4,096 bytes', bytes: 389120, gb: '408.02', say: 'Every layer keeps 8 keys and 8 values.' },
  v3: { name: 'DeepSeek-V3', year: '2024', layers: 61, stores: 61, one: '1,152 bytes', bytes: 70272, gb: '73.69', say: 'One shared latent in each layer: 5.5 times less.' },
  v32: { name: 'DeepSeek-V3.2', year: '2025', layers: 61, stores: 61, one: '788 bytes', bytes: 48068, gb: '50.40', say: 'The latent in FP8, plus an indexer key.' },
  v4: { name: 'DeepSeek-V4-Flash', year: '2026', layers: 43, stores: 41, one: '163 or 4.56 bytes', bytes: 3514, gb: '3.68', say: 'One entry for 4 or 128 tokens: 13.7 times less.' },
  v41: { name: 'DeepSeek-V4.1-Flash', year: '2026', layers: 40, stores: 4, one: '178 or 356 bytes', bytes: 890, gb: '0.93', say: 'Only 4 layers store: 437 times less than in 2023.' },
}

const CSA = (584 + 68) / 4, HCA = 584 / 128, FULL = 288 + 68
/** What each layer stores for one token of context, from the lowest layer up. */
export function slabs(gen: Gen): Slab[] {
  const n = GENS[gen].layers
  return Array.from({ length: n }, (_, l): Slab => {
    if (gen === 'g67') return { bytes: 2 * 8 * 128 * 2, kind: 'kv' }
    if (gen === 'v3') return { bytes: (512 + 64) * 2, kind: 'mla' }
    if (gen === 'v32') return { bytes: 656 + 132, kind: 'mla' }
    if (gen === 'v4') return l < 2 ? { bytes: 0, kind: 'none' } : l % 2 === 0 ? { bytes: CSA, kind: 'csa' } : { bytes: HCA, kind: 'hca' }
    return l === 2 || l === 8 || l === 14 ? { bytes: FULL / 2, kind: 'full' } : l === 20 ? { bytes: FULL, kind: 'full' } : { bytes: 0, kind: 'none' }
  })
}

export type Mode = 'all' | 'csa' | 'hca'
/** The strip of the second scene: 48 tokens, a window of 4. `group`: tokens in one entry in the drawing. `picks`: the entries the query reads. */
export const TOKENS = 48, WINDOW = 4
export const STRIP: Record<Mode, { group: number; picks: number[]; drawn: number; stored: string; reads: string; bytes: string; say: string }> = {
  all: { group: 1, picks: [5, 13, 14, 29, 33, 41], drawn: 48, stored: '1,048,576', reads: 'best 2,048', bytes: '788', say: 'Cheap to read, but every token is still stored.' },
  csa: { group: 4, picks: [1, 3, 7], drawn: 12, stored: '262,144', reads: 'best 512 + window', bytes: '163', say: 'A quarter of the entries. The indexer picks a few.' },
  hca: { group: 16, picks: [0, 1, 2], drawn: 3, stored: '8,192', reads: 'all 8,192 + window', bytes: '4.56', say: 'So few entries that the query reads all of them.' },
}

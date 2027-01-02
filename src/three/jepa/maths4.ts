/** The numbers of the scenes of JEPA group 4. Nothing here needs three.js. */
export const GRID = 14, H = 5, W = 6
/** Top left corner of the four target blocks: the example of the page (code/jepa/g4_masks.py prints the same counts). */
export const BLOCKS: [number, number][] = [[1, 1], [2, 7], [7, 0], [6, 6]]
export const inBlock = (b: number, i: number) => { const r = Math.floor(i / GRID) - BLOCKS[b][0], c = (i % GRID) - BLOCKS[b][1]; return r >= 0 && r < H && c >= 0 && c < W }
export const owner = (i: number) => BLOCKS.findIndex((_, b) => inBlock(b, i))
/** The context square is always 13 x 13 on this grid. What lies in a target block leaves it. */
export const inContext = (i: number) => Math.floor(i / GRID) < GRID - 1 && i % GRID < GRID - 1 && owner(i) < 0
const all = Array.from({ length: GRID * GRID }, (_, i) => i)
export const CONTEXT = all.filter(inContext).length, HIDDEN = all.filter((i) => owner(i) >= 0).length

/** Table 6 of the I-JEPA paper, page 8: the shape of the hole, the share the encoder sees, and the score with 1% of the labels. */
export const HOLES: Record<string, { name: string; score: number; seen: number; hole: string }> = {
  multi: { name: 'Four blocks', score: 54.2, seen: 0.25, hole: '4 blocks, each 0.15 to 0.2' },
  block: { name: 'One block', score: 20.2, seen: 0.4, hole: '1 block of 0.6' },
  random: { name: 'Random', score: 17.6, seen: 0.4, hole: '0.6 of the patches, scattered' },
  quad: { name: 'Quadrants', score: 15.5, seen: 0.25, hole: '3 quarters of the photo' },
}
/** An even mixture without a pattern: the patches in a fixed random order. */
const ORDER = (() => { let s = 7; const r = () => (s = (s * 16807) % 2147483647) / 2147483647, a = [...all]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] } return a })()
const RANDOM = new Set(ORDER.slice(0, Math.round(0.6 * all.length)))
/** What happens to patch i: seen by the encoder, hidden and to be guessed, or not used. */
export function role(mode: string, i: number): 'seen' | 'hidden' | 'unused' {
  const r = Math.floor(i / GRID), c = i % GRID
  if (mode === 'multi') return owner(i) >= 0 ? 'hidden' : inContext(i) ? 'seen' : 'unused'
  if (mode === 'block') return r >= 1 && r < 12 && c >= 2 && c < 13 ? 'hidden' : 'seen'   // 11 x 11 = 121 of 196, a share of 0.62
  if (mode === 'random') return RANDOM.has(i) ? 'hidden' : 'seen'
  return r < GRID / 2 && c < GRID / 2 ? 'seen' : 'hidden'
}

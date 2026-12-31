/** Part 5: the three small requests of the article, and where their keys and values go. Token IDs are invented; sizes are Qwen2.5-0.5B.
 *  The totals (24 and 11 positions, 288 and 132 KiB) are saved by worked_examples() in code/sglang/simulate.py. */
export const SHARED = ['10', '11', '12', '13', '14', '15'], TAILS = [['20', '21'], ['30', '31'], ['20', '40']]
export const LENGTH = 8, SLOTS = TAILS.length * LENGTH, LAYERS = 24
/** one token, all layers: 24 layers x 2 (key and value) x 2 KV heads x 64 numbers x 2 bytes */
export const KIB = (LAYERS * 2 * 2 * 64 * 2) / 1024
export type Way = 'tree' | 'copies'
export interface Step { tokens: string[]; reused: number; /** the memory slot of each of its tokens */ slot: number[]; /** slots in use afterwards */ used: number }

/** One tree: a token that is already in the tree keeps its slot. A copy each: every request takes eight new slots. */
export function play(way: Way): Step[] {
  const slots = new Map<string, number>()   // every ID stands at one place of this small tree, so the ID can be the key
  let used = 0
  return TAILS.map((tail) => {
    const tokens = [...SHARED, ...tail], miss = tokens.findIndex((t) => !slots.has(t)), reused = way === 'copies' ? 0 : miss < 0 ? LENGTH : miss
    const slot = tokens.map((t, i) => { if (i >= reused) slots.set(t, used++); return slots.get(t)! })
    return { tokens, reused, slot, used }
  })
}

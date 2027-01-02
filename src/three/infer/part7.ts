/** Numbers of LLM Inference Part 7 for its own scenes. */

// ---- four GPUs add their vectors (code/multigpu/collectives.py prints the same trace) ----
export type Shape = 'ring' | 'two'
export const GPUS = 4
export interface Move { from: number; to: number; piece: number }
export interface Round { moves: Move[]; add: boolean; /** what every GPU holds after this round */ held: number[][]; /** pieces that are the complete sum */ ready: boolean[][] }

const start = () => Array.from({ length: GPUS }, (_, g) => Array.from({ length: GPUS }, (_, p) => (g + 1) * (p + 1)))
const wrap = (v: number) => ((v % GPUS) + GPUS) % GPUS

/** Every round, played with real numbers. Round 0 is the start. */
export function allReduce(shape: Shape): Round[] {
  const all = Array.from({ length: GPUS }, (_, i) => i)
  const plan: { moves: Move[]; add: boolean }[] = shape === 'ring'
    ? [
        ...[0, 1, 2].map((k) => ({ add: true, moves: all.map((g) => ({ from: g, to: wrap(g + 1), piece: wrap(g - k) })) })),
        ...[0, 1, 2].map((k) => ({ add: false, moves: all.map((g) => ({ from: g, to: wrap(g + 1), piece: wrap(g + 1 - k) })) })),
      ]
    : [
        { add: true, moves: all.flatMap((g) => all.filter((t) => t !== g).map((t) => ({ from: g, to: t, piece: t }))) },
        { add: false, moves: all.flatMap((g) => all.filter((t) => t !== g).map((t) => ({ from: g, to: t, piece: g }))) },
      ]
  let held = start()
  const total = (p: number) => GPUS * (GPUS + 1) / 2 * (p + 1)
  const rounds: Round[] = [{ moves: [], add: true, held, ready: held.map((v) => v.map(() => false)) }]
  for (const { moves, add } of plan) {
    const next = held.map((v) => [...v])
    for (const m of moves) next[m.to][m.piece] = add ? next[m.to][m.piece] + held[m.from][m.piece] : held[m.from][m.piece]
    held = next
    rounds.push({ moves, add, held, ready: held.map((v) => v.map((x, p) => x === total(p))) })
  }
  return rounds
}
/** One number of the vector on its way to GPU 'GPUS - 1' (ring) or straight to its own GPU (two steps): the sums it goes through. */
export function follow(shape: Shape, piece: number, step: number) {
  const part = (g: number) => (g + 1) * (piece + 1), order = Array.from({ length: GPUS }, (_, i) => wrap(piece + i))
  if (shape === 'two') return step ? `${order.map(part).join(' + ')} = ${order.reduce((a, g) => a + part(g), 0)}` : `${part(piece)}`
  let sum = part(piece), text = `${sum}`
  for (let k = 1; k <= Math.min(step, GPUS - 1); k++) { text = `${sum} + ${part(order[k])} = ${sum + part(order[k])}`; sum += part(order[k]) }
  return text
}
/** Steps on eight GPUs, and all 160 all-reduces of one Llama 3.1 70B token at batch 1 (2 to 10 microseconds for each step). */
export const COST: Record<Shape, { on8: number; token: string }> = { ring: { on8: 14, token: '4.5 to 22.4 ms' }, two: { on8: 2, token: '0.65 to 3.2 ms' } }

// ---- the KV cache of Llama 3.1 405B on two servers of 8 H100s (code/multigpu/page_math.py, fit_405b) ----
export type Way = 'tp16' | 'both' | 'tokens'
/** gigabytes: usable in one server, half of the weights, the cache of one chat of 4,096 tokens */
export const ROOM = 576, HALF_WEIGHTS = 811.7 / 2, CHAT = 2.11395
export const WAYS: Record<Way, { copies: number; stores: string; names: [string, string] }> = {
  tp16: { copies: 2, stores: '4 of 8 heads, twice', names: ['heads 1 to 4, twice', 'heads 5 to 8, twice'] },
  both: { copies: 1, stores: 'half of the layers', names: ['layers 1 to 63', 'layers 64 to 126'] },
  tokens: { copies: 1, stores: '4 of 8 heads, once', names: ['heads 1 to 4, once', 'heads 5 to 8, once'] },
}
/** Gigabytes of cache in one server for one chat. */
export const share = (w: Way) => (CHAT * WAYS[w].copies) / 2
export const fits = (w: Way) => Math.floor((ROOM - HALF_WEIGHTS) / share(w))

// ---- the toy model of the split scene ----
/** Exchanges that one token needs: all-reduces between the slices of a layer, and hand-offs from one stage to the next. */
export const TALKS = { tp: { inside: 16, on: 0 }, pp: { inside: 0, on: 3 }, both: { inside: 16, on: 1 } }

import { range } from './sa_data'

// Chapter 2: the cosines of our three sentences
export const COS: Record<string, number> = { near: 0.382, apart: 0.082, long: 0.382 }
export const LEN: Record<string, number> = { near: 1, apart: 1, long: 2 }
export const degrees = (cos: number) => (Math.acos(cos) * 180) / Math.PI
export const apartBy = (m: string) => Math.sqrt(1 + LEN[m] ** 2 - 2 * LEN[m] * COS[m])

// Chapter 5: a text of 600 tokens, and one fact on tokens 190 to 209
export const TEXT = 600, BEAD = 10, FACT = [190, 210]
export const CUTTERS: Record<string, { size: number; overlap: number }> = { none: { size: 200, overlap: 0 }, over: { size: 200, overlap: 30 }, small: { size: 50, overlap: 0 } }
export function chunks(mode: string) {
  const { size, overlap } = CUTTERS[mode], out: [number, number][] = []
  for (let a = 0; a < TEXT; a += size - overlap) { out.push([a, Math.min(TEXT, a + size)]); if (a + size >= TEXT) break }
  return out
}
export const whole = (c: [number, number]) => c[0] <= FACT[0] && c[1] >= FACT[1]

// Chapter 23: A is first in one list only. B is third in both
export const LISTS = [['A', 'C', 'B', 'D', 'E'], ['F', 'G', 'B', 'H', 'I']], DOCS = [...new Set(LISTS.flat())]
export const KS: Record<string, number> = { k0: 0, k10: 10, k60: 60 }
export const part = (k: number, list: number, doc: string) => { const r = LISTS[list].indexOf(doc); return r < 0 ? 0 : 1 / (k + r + 1) }
export const fused = (k: number) => DOCS.map((d) => ({ d, s: part(k, 0, d) + part(k, 1, d) })).sort((a, b) => b.s - a.s)

// Chapter 24: six words of a question, twelve of a chunk. Which word of the chunk fits best is made up
export const ASKS = 6, WORDS = 12, BEST = [1, 4, 3, 8, 10, 7]

// Chapter 18: GB for 1.6 billion vectors. One block is 100 GB
export const RAM: Record<string, number> = { full: 9252.1, int8: 2313, bin: 289.13 }, PILE = 93

// Chapter 30: twelve documents, four workers, a lease of two turns, three attempts
export const ITEMS = 12, TEAM = 4, TRIES = 3
export type Spot = { at: 'queue' | 'work' | 'lost' | 'done' | 'dead'; n: number }
/** Plays the queue, turn by turn. In `crash` worker 2 dies with a document in its hands. In `poison` document 2 always fails. */
function play(mode: string) {
  let queue = range(ITEMS), dead: number[] = [], done: number[] = [], lost: { item: number; until: number } | null = null, gone = false
  const tries = Array<number>(ITEMS).fill(0), frames: Spot[][] = []
  let hands: (number | null)[] = Array(TEAM).fill(null)
  const shot = () => frames.push(range(ITEMS).map((i) => {
    if (hands.includes(i)) return { at: 'work', n: hands.indexOf(i) }
    if (lost?.item === i) return { at: 'lost', n: 1 }
    if (done.includes(i)) return { at: 'done', n: done.indexOf(i) }
    if (dead.includes(i)) return { at: 'dead', n: dead.indexOf(i) }
    return { at: 'queue', n: queue.indexOf(i) }
  }))
  shot()
  for (let turn = 1; done.length + dead.length < ITEMS && turn < 20; turn++) {
    hands.forEach((i) => {
      if (i === null) return
      if (mode === 'poison' && i === 1) { if (tries[i] >= TRIES) dead = [...dead, i]; else queue = [...queue.slice(0, 2), i, ...queue.slice(2)] } else done = [...done, i]
    })
    hands = hands.map(() => null)
    if (lost && turn >= lost.until) { queue = [lost.item, ...queue]; lost = null }
    hands = hands.map((_, w) => { if ((gone && w === 1) || !queue.length) return null; const i = queue[0]; queue = queue.slice(1); tries[i]++; return i })
    shot()
    if (mode === 'crash' && turn === 1) { lost = { item: hands[1]!, until: turn + 2 }; hands[1] = null; gone = true; shot() }
  }
  return { frames, tries }
}
export const QUEUE = Object.fromEntries(['well', 'crash', 'poison'].map((m) => [m, play(m)]))

// Chapter 15: the nodes of the graph, and the way of three questions through it
export const NODES: Record<string, [number, number, number]> = { you: [-1.35, 0, 0], agent: [-0.7, 0, 0], search: [0, 0, -0.62], grade: [0.68, 0, 0], rewrite: [0, 0, 0.66], answer: [1.32, 0, 0] }
export const EDGES: [string, string][] = [['you', 'agent'], ['agent', 'search'], ['search', 'grade'], ['grade', 'answer'], ['grade', 'rewrite'], ['rewrite', 'agent']]
export const ROUTES: Record<string, string[]> = { chat: ['you', 'agent', 'you'], good: ['you', 'agent', 'search', 'grade', 'answer'], bad: ['you', 'agent', 'search', 'grade', 'rewrite', 'agent', 'search', 'grade', 'answer'] }
export const callsAt = (mode: string, step: number) => ROUTES[mode].slice(0, step + 1).filter((x) => x !== 'you' && x !== 'search').length

import { range } from './sa_data'

// Chapter 5: the rank-1 example of the text
export const COL = [1, 0.5, -1, 2], ROW = [0.2, -0.4, 0, 0.6]
export const cell = (r: number, k: number) => COL[r] * ROW[k]

// Chapter 6: six tokens, at least four A's, and A comes with probability 0.6
export const LONG = 6, NEED = 4, PA = 0.6
const MEMO = new Map<number, number>()
export function value(t: number, k: number): number {
  if (t === LONG) return k >= NEED ? 1 : 0
  const id = t * 10 + k
  if (!MEMO.has(id)) MEMO.set(id, PA * value(t + 1, k + 1) + (1 - PA) * value(t + 1, k))
  return MEMO.get(id)!
}
export const REPLIES: Record<string, string> = { win: 'ABAABA', lose: 'BABABA', late: 'BBAAAA' }
export const count = (reply: string, t: number) => [...reply.slice(0, t)].filter((x) => x === 'A').length

// Chapter 7: the gap between two rewards, and 100 people who choose
export const GAPS: Record<string, number> = { g0: 0, g09: 0.9, g2: 2 }
export const wins = (gap: number) => 1 / (1 + Math.exp(-gap))

// Chapter 8: the clipped objective and the four cases of the text
export const EPS = 0.2
export const clipped = (r: number, a: number) => Math.min(r * a, Math.min(1 + EPS, Math.max(1 - EPS, r)) * a)
export const CASES: Record<string, { r: number; a: number }> = { up: { r: 1.3, a: 1.5 }, down: { r: 0.9, a: 1.5 }, low: { r: 0.7, a: -0.8 }, high: { r: 1.5, a: -0.8 } }
export const pushes = (r: number, a: number) => (a > 0 ? r < 1 + EPS : r > 1 - EPS)
export const NR = 31, NA = 17, atR = (i: number) => 0.4 + i * 0.04, atA = (j: number) => -2 + j * 0.25
export const people = range(100)

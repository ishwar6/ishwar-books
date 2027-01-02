/** The numbers of the scenes of source part 1 (code/history/part1.md). Nothing here needs three.js. */

/** The perceptron rule on the AND table, one example at a time, from zero and with learning rate 1. */
export interface Lesson1 { round: number; x: number[]; said: number; want: number; w: number[]; b: number }
export const TABLE: number[][] = [[0, 0], [0, 1], [1, 0], [1, 1]]
export const learnAnd = (): Lesson1[] => {
  let w = [0, 0], b = 0
  const out: Lesson1[] = [{ round: 0, x: [], said: 0, want: 0, w, b }]
  for (let round = 1; round <= 6; round++) for (const x of TABLE) {
    const want = x[0] & x[1], said = w[0] * x[0] + w[1] * x[1] + b > 0 ? 1 : 0, e = want - said
    w = [w[0] + e * x[0], w[1] + e * x[1]]
    b += e
    out.push({ round, x, said, want, w, b })
  }
  return out
}
export const AND = learnAnd()

/** Straight cuts through the square: 8 directions, 3 places each. `yes` is the side of the cut that says 1. */
export const CUTS = Array.from({ length: 24 }, (_, i) => { const t = (Math.floor(i / 3) * Math.PI) / 4; return { n: [Math.cos(t), Math.sin(t)], d: [0, 0.35, -0.35][i % 3] } })
export const WANT: Record<string, number[]> = { and: [0, 0, 0, 1], or: [0, 1, 1, 1], xor: [0, 1, 1, 0] }
export const says = (k: number) => TABLE.map(([p, q]) => (CUTS[k].n[0] * (p - 0.5) + CUTS[k].n[1] * (q - 0.5) - CUTS[k].d > 1e-9 ? 1 : 0))
export const right = (mode: string, k: number) => says(k).filter((y, i) => y === WANT[mode][i]).length
/** the first cut that gets all four, or the last one */
export const stop = (mode: string) => { const k = CUTS.findIndex((_, i) => right(mode, i) === 4); return k < 0 ? CUTS.length : k }
/** the cut that is shown at a step; after a search without success the best one comes back */
export const shown = (mode: string, step: number) => (step < CUTS.length ? step : CUTS.findIndex((_, i) => right(mode, i) === 3 && i % 3 === 2))
export const best = (mode: string, k: number) => Math.max(...CUTS.slice(0, k + 1).map((_, i) => right(mode, i)))

/** A Hopfield network of 100 neurons with two stored patterns that do not resemble each other.
 *  a and b say how well the state agrees with each pattern: 1 is equal, 0 is unrelated, -1 is turned around. */
export const energy = (a: number, b: number) => -50 * (a * a + b * b) + 1
export const ROLL = 12
export const START: Record<string, [number, number]> = { near: [0.5, 0], far: [-0.5, 0], mix: [0.5, 0.5] }
export const GOAL: Record<string, [number, number]> = { near: [1, 0], far: [-1, 0], mix: [0.5, 0.5] }
export const at = (mode: string, step: number): [number, number] => { const t = Math.min(1, step / ROLL), s = START[mode], g = GOAL[mode]; return [s[0] + (g[0] - s[0]) * t, s[1] + (g[1] - s[1]) * t] }

/** Steps and losses of the XOR run; the weights are in data.json. */
export const XOR_LOSS: [number, number][] = [[0, 0.2633], [50, 0.2498], [100, 0.2471], [130, 0.232], [150, 0.2029], [170, 0.1466], [200, 0.0408], [250, 0.0115], [500, 0.002], [5000, 0.0001]]

/** From "bank" back to "river" in the sentence of the page there are 16 steps. */
export const WORDS = 'river was wide and after a long walk in the heat we sat down on the bank'.split(' ')
export const BACK = WORDS.length - 1
export const FACTOR: Record<string, number> = { half: 0.5, near: 0.99, more: 1.1, one: 1 }

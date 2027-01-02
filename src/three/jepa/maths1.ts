// The numbers behind the scenes of page group 1. code/jepa/test_g1.py checks them against the text of the pages.
import blur from '../../../code/jepa/results/g1_blur.json'

// ---- the ball behind the box. Seconds count from the last clear look ----
/** one picture per second from -2 to 4, and one more picture in which the box is lifted */
export const LAST = 7
export const second = (step: number) => Math.min(step, 6) - 2
/** position after t seconds: it rolls 1 per second, and at position 4 something may happen */
export const ballAt = (mode: string, t: number) => (t <= 2 || mode === 'on' ? t + 2 : mode === 'slow' ? 4 + (t - 2) * 0.5 : 4)
export const speedAt = (mode: string, t: number) => (t <= 2 || mode === 'on' ? 1 : mode === 'slow' ? 0.5 : 0)
export const guessAt = (t: number) => 2 + t
export const isHiddenAt = (step: number) => step > 2 && step < LAST
/** the two parts of the distance: squared error of the place, squared error of the speed */
export const parts = (mode: string) => [(guessAt(4) - ballAt(mode, 4)) ** 2, (1 - speedAt(mode, 4)) ** 2]
export const distance = (mode: string) => parts(mode)[0] + parts(mode)[1]

// ---- three learners and one stone: the histograms of g1_blur.py, in the world where 70% go right ----
const film = blur['film_0.7']
export const BINS = film.truth.length
const total = (h: number[]) => h.reduce((s, x) => s + x, 0)
export const TRUTH = film.truth.map((x) => x / total(film.truth))
export const MOMENTS: number[] = film.at
const binOf = (x: number) => Math.min(BINS - 1, Math.floor(((x + 3) / 6) * BINS))
const spike = (x: number) => Array.from({ length: BINS }, (_, i) => (i === binOf(x) ? 1 : 0))
/** the run with seed 0, like the two histograms. The answers of one learner differ by less than 0.01, so one bar is enough */
const mean = (who: string) => blur['0.7'].find((q) => q.learner === who && q.seed === 0)!.mean
export const GUESS = { square: mean('squared error'), abs: mean('absolute error') }
export const answers = (mode: string, step: number) => (mode === 'many' ? film.hist[step].map((x) => x / total(film.hist[step])) : spike(mode === 'abs' ? GUESS.abs : GUESS.square))
export const shareRight = (h: number[]) => h.reduce((s, x, i) => s + (i >= BINS / 2 ? x : 0), 0)
/** the share of answers between -0.5 and 0.5, where no ball goes, as counted by the script */
export const between = (mode: string, step: number) => (mode === 'many' ? film.mid[step] : Math.abs(mode === 'abs' ? GUESS.abs : GUESS.square) < 0.5 ? 1 : 0)
export const centre = (i: number) => -3 + (6 * (i + 0.5)) / BINS

// ---- a cart, a hole and a wind that the world model does not know ----
export type P2 = [number, number]
export const GOAL: P2 = [6, 0], HOLE: P2 = [3, 0.25], RADIUS = 0.75, WIND = 0.24, MOVES = 6
const BUMPS = Array.from({ length: 13 }, (_, i) => -1.8 + i * 0.3)
const far = (a: P2, b: P2) => Math.hypot(a[0] - b[0], a[1] - b[1])
const plan = (from: P2, left: number, bump: number): P2[] => Array.from({ length: left + 1 }, (_, j) => { const u = j / left; return [from[0] + (GOAL[0] - from[0]) * u, from[1] + (GOAL[1] - from[1]) * u + bump * Math.sin(Math.PI * u)] })
/** the length of the way, plus a high price for every point in or near the hole */
export const cost = (way: P2[]) => way.slice(1).reduce((s, p, i) => s + far(p, way[i]) + 20 * Math.max(0, RADIUS + 0.2 - far(p, HOLE)), 0)
export const plans = (from: P2, left: number) => BUMPS.map((b) => plan(from, left, left > 1 ? b : 0)).map((way) => ({ way, cost: cost(way) }))
export const best = <T extends { cost: number }>(all: T[]) => all.reduce((a, b) => (b.cost < a.cost ? b : a))
/** where the cart stands after each step */
export function drive(mode: string): P2[] {
  const at: P2[] = [[0, 0]], first = best(plans([0, 0], MOVES)).way
  for (let k = 0; k < MOVES; k++) {
    const here = at[k], way = mode === 'again' ? best(plans(here, MOVES - k)).way : first, i = mode === 'again' ? 0 : k
    at.push([here[0] + way[i + 1][0] - way[i][0], here[1] + way[i + 1][1] - way[i][1] + WIND])
  }
  return at
}
export const ROUTE: Record<string, P2[]> = { once: drive('once'), again: drive('again') }
export const inHole = (p: P2) => far(p, HOLE) < RADIUS
export const fellAt = (mode: string) => ROUTE[mode].findIndex(inHole)
export const miss = (mode: string) => far(ROUTE[mode][MOVES], GOAL)

// ---- two halves that should agree (Becker and Hinton, 1992), with eight cases ----
/** the common cause, what each half sees of it, and one more input for each half that is only noise */
const DEPTH = [-1.3, -0.9, -0.5, -0.1, 0.2, 0.6, 0.9, 1.1]
const N1 = [0.2, -0.3, 0.1, 0.3, -0.2, 0.2, -0.1, -0.2], N2 = [-0.2, 0.1, 0.3, -0.2, 0.2, -0.3, 0.2, -0.1]
const O1 = [0.9, -0.7, 0.4, -1.0, 0.8, -0.3, -0.8, 0.7], O2 = [-0.5, 0.9, -0.8, 0.6, -0.9, 0.9, -0.6, 0.4]
export const CASES = DEPTH.length
type W = number[]
export const outputs = (w: W) => ({ a: DEPTH.map((d, i) => w[0] * (d + N1[i]) + w[1] * O1[i]), b: DEPTH.map((d, i) => w[2] * (d + N2[i]) + w[3] * O2[i]) })
const variance = (x: number[]) => { const m = total(x) / x.length; return total(x.map((v) => (v - m) ** 2)) / x.length }
export const gapOf = (w: W) => { const { a, b } = outputs(w); return total(a.map((x, i) => (x - b[i]) ** 2)) / CASES }
export const spreadOf = (w: W) => { const { a, b } = outputs(w); return Math.sqrt((variance(a) + variance(b)) / 2) }
export const info = (w: W) => { const { a, b } = outputs(w); return 0.5 * Math.log(variance(a.map((x, i) => x + b[i])) / variance(a.map((x, i) => x - b[i]))) }
function learn(loss: (w: W) => number, rate: number, every: number): W[] {
  let w: W = [0.5, 0.7, 0.6, -0.6]
  const seen = [w]
  for (let t = 1; t <= every * 6; t++) {
    const g = w.map((_, k) => { const up = [...w], down = [...w]; up[k] += 1e-4; down[k] -= 1e-4; return (loss(up) - loss(down)) / 2e-4 })
    w = w.map((x, k) => x - rate * g[k])
    if (t % every === 0) seen.push(w)
  }
  return seen
}
export const LEARNED: Record<string, W[]> = { agree: learn(gapOf, 0.1, 60), vary: learn((w) => -info(w), 0.05, 12) }

// ---- forty answers with 1% errors per token ----
export const ANSWERS = 40, COLUMNS = 11, TOKENS = 20, ERR = 0.01
const REPAIR: Record<string, number> = { never: 0, often: 0.2 }
function random(seed: number) { let a = seed; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } }
function write(mode: string) {
  const rnd = random(5)
  return Array.from({ length: ANSWERS }, () => {
    let ok = true
    let clean = true
    const row = [true], never = [true]
    for (let n = 1; n < COLUMNS * TOKENS - TOKENS + 1; n++) { const u = rnd(); ok = ok ? u >= ERR : u < REPAIR[mode]; clean &&= ok; if (n % TOKENS === 0) { row.push(ok); never.push(clean) } }
    return [row, never]
  })
}
const DRAWN = { never: write('never'), often: write('often') }
const pick = (k: number): Record<string, boolean[][]> => ({ never: DRAWN.never.map((r) => r[k]), often: DRAWN.often.map((r) => r[k]) })
/** right at this moment, and never wrong up to this moment (every token counts, not only the ones shown) */
export const WRITTEN = pick(0), CLEAN = pick(1)
export const stillRight = (mode: string, step: number) => WRITTEN[mode].filter((r) => r[step]).length
/** 0: never wrong, 1: wrong now, 2: right again after an error */
export const stateOf = (mode: string, i: number, step: number) => (!WRITTEN[mode][i][step] ? 1 : CLEAN[mode][i][step] ? 0 : 2)
export const neverWrong = (mode: string, step: number) => CLEAN[mode].filter((r) => r[step]).length
/** the formula of the page: P(right) after n tokens */
export const chance = (e: number, r: number, n: number) => { const rest = e + r ? r / (r + e) : 1; return rest + (1 - rest) * (1 - e - r) ** n }

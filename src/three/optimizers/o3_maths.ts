/** The small examples of source part 3 (code/optimizers/o3_curve.py and o3_sharp.py), computed again for the scenes. */
const clip = (v: number) => Math.max(-1, Math.min(1, v))

/** A hillside with a saddle at (0, 0) and two lowest points at a = -1 and a = 1. It is steep in b. */
export const hill = (a: number, b: number) => a ** 4 / 4 - a * a / 2 + 5 * b * b
const ga = (a: number) => a ** 3 - a, ha = (a: number) => 3 * a * a - 1
const RULE: Record<string, (p: [number, number]) => [number, number]> = {
  sign: ([a, b]) => [a - 0.3 * Math.sign(ga(a)), b - 0.3 * Math.sign(b)],
  newton: ([a, b]) => [a - ga(a) / ha(a), 0 * b],
  sophia: ([a, b]) => [a - 0.3 * clip(ga(a) / Math.max(0.5 * ha(a), 1e-12)), b - 0.3 * clip((10 * b) / 5)],
}
export const HILL_STEPS = 8
export const WALK = Object.fromEntries(Object.entries(RULE).map(([k, f]) => {
  const p: [number, number][] = [[0.3, 0.8]]
  for (let i = 0; i < HILL_STEPS; i++) p.push(f(p[i]))
  return [k, p]
}))

/** A valley with a flat floor: every place with x = 0 has loss 0, and the walls are steep where y is large. */
export const floor = (x: number, y: number) => ((1 + y * y) * x * x) / 2
const slope = (x: number, y: number): [number, number] => [(1 + y * y) * x, y * x * x]
const look = ([x, y]: [number, number], rho: number): [number, number] => {
  const g = slope(x, y), n = Math.hypot(...g) + 1e-12
  return [x + (rho * g[0]) / n, y + (rho * g[1]) / n]
}
export const RHO: Record<string, number> = { plain: 0, sam: 0.5 }
export const PATH = Object.fromEntries(Object.entries(RHO).map(([k, rho]) => {
  const at: [number, number][] = [[1, 2]], probe = [look([1, 2], rho)]
  for (let i = 0; i < 200; i++) { const g = slope(...probe[i]); at.push([at[i][0] - 0.1 * g[0], at[i][1] - 0.1 * g[1]]); probe.push(look(at[i + 1], rho)) }
  return [k, { at, probe }]
}))
/** Steps that are shown. */
export const SHOWN = [0, 1, 2, 3, 4, 5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200]

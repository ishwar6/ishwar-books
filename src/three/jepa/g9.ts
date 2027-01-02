import { Color } from 'three'
import { fade, lesson, type Colours, type V3 } from '../history/kit'
import { GOAL, HIGH, LOW, PLANS, POWER, ROUNDS, STEPS, WIDE, energy, high, knobs, round, type Rule, type Search } from './maths9'

/** Low places are green, high ones violet. */
const ground = (h: number, c: Colours) => fade(new Color().copy(c.green).lerp(c.blue, Math.min(1, h * 2)).lerp(c.violet, Math.max(0, h * 2 - 1)), c, 0.45)

/** The loss of one batch as a landscape over two knobs. The ball starts at 1 and 1 and walks downhill. */
export const createLossScene = lesson({
  yaw: -2.25, pitch: 0.8, fit: [1.35, 1.12], first: 'agree', tour: ['agree', 'many'], speed: 6,
  steps: () => STEPS, wait: (_, s) => (s ? 0.75 : 1.8),
  build(t) {
    const M = 33, land = t.sheet(M, M, 0.95), marks = t.balls(3, 20), trail = t.rods(STEPS + 2), K = 1.45 / WIDE, H = 0.85
    return (mode, step, c) => {
      const r = mode as Rule, tall = (u: number, w: number) => high(r, u, w) ** 0.6   // the order of the heights is kept
      const at = (u: number, w: number, up = 0): V3 => [(u - WIDE / 2) * K, tall(u, w) * H - 0.45 + up, (w - WIDE / 2) * K]
      land.shape((a, b) => ({ p: at(a * WIDE, b * WIDE), c: ground(tall(a * WIDE, b * WIDE), c) }))
      for (let k = 0; k < step; k++) trail.rod(k, at(...knobs(r, k), 0.035), at(...knobs(r, k + 1), 0.035), 0.012, c.amber)
      const now = knobs(r, step)
      marks.ball(0, at(0, 0, 0.03), 0.09, c.pink)
      marks.ball(1, at(...now, 0.05), 0.11, c.amber)
      marks.ball(2, at(1, 1, 0.03), 0.055, c.text)
      t.label('collapse', at(0, 0, 0.06), c.pink, 0, -22)
      t.label(step ? 'now' : 'start', at(...now, 0.08), c.amber, 0, -24)
      t.small('number 1 off', at(0, WIDE, 0), c.text, 0, 18)
      t.small('number 2 off', at(WIDE, 0, 0), c.text, 0, 18)
    }
  },
})

/** Every plan of two pushes is a point. Its height is the energy that the model gives it. */
export const createPlansScene = lesson({
  yaw: 1.75, pitch: 0.7, fit: [1.35, 1.1], first: 'cem', tour: ['cem', 'mppi'], speed: 6,
  steps: () => ROUNDS, wait: (_, s) => (s ? 1.5 : 2),
  build(t) {
    const M = 33, land = t.sheet(M, M, 0.9), dots = t.balls(PLANS, 12), mid = t.balls(1, 22), lines = t.rods(2), trail = t.rods(ROUNDS + 1), K = 1.6 / (HIGH - LOW), H = 0.8, top = Math.sqrt(energy([LOW, LOW]))
    return (mode, step, c) => {
      const hold = (x: number) => Math.min(HIGH, Math.max(LOW, x)), tall = (a: [number, number]) => Math.min(1, Math.sqrt(energy(a)) / top)   // drawn as the root, so the bottom can be seen
      const at = (a: [number, number], up = 0): V3 => { const q: [number, number] = [hold(a[0]), hold(a[1])]; return [(q[0] - (LOW + HIGH) / 2) * K, tall(q) * H - 0.35 + up, ((LOW + HIGH) / 2 - q[1]) * K] }
      land.shape((u, w) => { const a: [number, number] = [LOW + u * (HIGH - LOW), LOW + w * (HIGH - LOW)]; return { p: at(a), c: ground(tall(a), c) } })
      const valley = (sum: number, i: number, col: Color) => lines.rod(i, at([sum - HIGH, HIGH], 0.015), at([HIGH, sum - HIGH], 0.015), 0.013, col)
      valley(GOAL / POWER, 0, c.amber); valley(GOAL, 1, c.green)
      const q = round(mode as Search, step), most = Math.max(...q.weight)
      if (mode !== 'slope') q.plans.forEach((p, i) => { const part = q.weight[i] / most; dots.ball(i, at(p, 0.03), 0.03 + 0.035 * part, part > 0.05 ? c.amber : fade(c.muted, c, 0.2)) })
      for (let k = 0; k < step; k++) trail.rod(k, at(round(mode as Search, k).mean, 0.05), at(round(mode as Search, k + 1).mean, 0.05), 0.01, c.text)
      mid.ball(0, at(q.mean, 0.06), 0.12, c.text)
      t.label('the plan', at(q.mean, 0.1), c.text, 0, -26)
      t.label('model: goal', at([0.2, GOAL / POWER - 0.2], 0.02), c.amber, -66, 0)
      t.label('world: goal', at([2.7, GOAL - 2.7], 0.02), c.green, 62, -14)
      t.small('first push', at([0.3, LOW], 0), c.text, 24, 20)
      t.small('second push', at([LOW, 0.9], 0), c.text, 0, 18)
    }
  },
})

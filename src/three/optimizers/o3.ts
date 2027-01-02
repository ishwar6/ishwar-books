import { Color } from 'three'
import { fade, lesson, type V3 } from '../history/kit'
import { HILL_STEPS, PATH, RHO, SHOWN, WALK, floor, hill } from './o3_maths'

/** A hillside with a saddle. Three rules start at the same place. */
export const createHillScene = lesson({
  yaw: -0.4, pitch: 0.85, fit: [1.85, 1.2], first: 'sign', tour: ['sign', 'newton', 'sophia'], speed: 7,
  steps: () => HILL_STEPS, wait: (_, s) => (s ? 0.75 : 1.3),
  build(t) {
    const land = t.sheet(49, 33, 0.9), ball = t.balls(12, 18), rods = t.rods(HILL_STEPS)
    const X = (a: number, b: number, up = 0): V3 => [a * 0.95, hill(a, b) * 0.2 - 0.25 + up, -b * 0.95]
    return (mode, step, c) => {
      const walk = WALK[mode], col = mode === 'sign' ? c.amber : mode === 'newton' ? c.pink : c.green
      land.shape((u, w) => { const a = (u - 0.5) * 2.9, b = (w - 0.5) * 1.8; return { p: X(a, b), c: new Color().copy(fade(c.blue, c, 0.15)).lerp(fade(c.muted, c, 0.4), Math.min(1, Math.max(0, (hill(a, b) + 0.25) / 2.2))) } })
      for (let i = 0; i <= step; i++) ball.ball(i, X(...walk[i], i === step ? 0.07 : 0.02), i === step ? 0.14 : 0.05, col)
      for (let i = 0; i < step; i++) rods.rod(i, X(...walk[i], 0.03), X(...walk[i + 1], 0.03), 0.009, col)
      ball.ball(10, X(1, 0), 0.06, c.green); ball.ball(11, X(-1, 0), 0.06, c.green)
      t.label('lowest', X(1, 0), c.green, 24, 26); t.label('lowest', X(-1, 0), c.green, -10, 26); t.label('saddle', X(0, 0), c.pink, 0, 28)
    }
  },
})

/** A valley whose floor is equally low everywhere, but narrow at one end and wide at the other. */
export const createFloorScene = lesson({
  yaw: -0.62, pitch: 0.66, fit: [1.5, 1.05], first: 'plain', tour: ['plain', 'sam'], speed: 7,
  steps: () => SHOWN.length - 1, wait: (_, s) => (s ? 0.65 : 1.3),
  build(t) {
    const land = t.sheet(41, 41, 0.9), ball = t.balls(SHOWN.length + 2, 18), rods = t.rods(SHOWN.length + 1)
    const X = (x: number, y: number, up = 0): V3 => [(1.2 - y) * 0.78, Math.min(3, floor(x, y)) * 0.28 - 0.4 + up, x * 0.62]
    return (mode, step, c) => {
      const k = SHOWN[step], { at, probe } = PATH[mode], col = mode === 'plain' ? c.amber : c.green
      land.shape((u, w) => { const y = 2.5 - u * 3, x = (w - 0.5) * 2.5; return { p: X(x, y), c: new Color().copy(fade(c.blue, c, 0.15)).lerp(fade(c.muted, c, 0.4), Math.min(1, floor(x, y) / 2.4)) } })
      for (let i = 0; i < step; i++) { ball.ball(i, X(...at[SHOWN[i]], 0.03), 0.045, col); rods.rod(i, X(...at[SHOWN[i]], 0.03), X(...at[SHOWN[i + 1]], 0.03), 0.008, col) }
      ball.ball(step, X(...at[k], 0.07), 0.13, col)
      if (RHO[mode]) { ball.ball(SHOWN.length, X(...probe[k], 0.05), 0.09, c.violet); rods.rod(SHOWN.length, X(...at[k], 0.08), X(...probe[k], 0.06), 0.01, c.violet); t.label('looks here', X(...probe[k], 0.1), c.violet, 0, -30) }
      t.label('narrow end', X(0, 2.5), c.pink, 0, 24); t.label('wide end', X(0, -0.3), c.green, 0, 24)
    }
  },
})

import { Color } from 'three'
import { fade, lesson, type V3 } from '../history/kit'
import { WALKS, loss } from './o12_maths'

/** A ball with real optimizer steps in the narrow valley. Height is the loss. */
const valley = (modes: string[]) => lesson({
  yaw: -0.5, pitch: 0.62, fit: [1.62, 1.0], first: modes[0], tour: modes, speed: 11,
  steps: (m) => WALKS[m].length - 1, wait: (_, s) => (s ? Math.max(0.1, 0.5 - s * 0.04) : 1.3),
  build(t) {
    const land = t.sheet(41, 31, 0.9), ball = t.balls(82, 16), rope = t.rods(81, 6)
    const X = (x: number, y: number, up = 0): V3 => [(x - 2.5) * 0.165, -0.34 + loss(x, y) * 0.0075 + up, y * 0.34]
    return (mode, step, c) => {
      const path = WALKS[mode]
      land.shape((u, w) => { const x = -6.5 + 18 * u, y = -2.2 + 4.4 * w; return { p: X(x, y), c: new Color().copy(fade(c.blue, c, 0.12)).lerp(fade(c.muted, c, 0.4), Math.min(1, loss(x, y) / 75)) } })
      for (let i = 0; i <= step; i++) {
        ball.ball(i, X(path[i][0], path[i][1], i === step ? 0.07 : 0.025), i === step ? 0.13 : 0.042, c.amber)
        if (i < step) rope.rod(i, X(path[i][0], path[i][1], 0.025), X(path[i + 1][0], path[i + 1][1], 0.025), 0.008, fade(c.amber, c, 0.3))
      }
      ball.ball(81, X(0, 0), 0.07, c.green)
      t.label('start', X(10, 1), c.muted, 0, -26)
      t.label('lowest point', X(0, 0), c.green, 0, 30)
    }
  },
})
export const createRateScene = valley(['slow', 'plain', 'wild'])
export const createMomentumScene = valley(['plain', 'light', 'heavy'])
export const createOwnScene = valley(['plain', 'ada1', 'ada2'])
export const createAdamScene = valley(['heavy', 'rms', 'adam'])

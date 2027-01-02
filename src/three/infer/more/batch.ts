import { film, mix, v } from './film'
import { SLOW, SPAN, STEP } from './numbers'

const COLS = 16, ROWS = 8, GAP = 0.2, TOKEN = 0.066, FLOOR = -0.62
const spot = (i: number) => [((i % COLS) - (COLS - 1) / 2) * GAP, (Math.floor(i / COLS) - (ROWS - 1) / 2) * GAP] as const
/** the middle of the field fills first */
const ORDER = Array.from({ length: COLS * ROWS }, (_, i) => i).sort((a, b) => Math.hypot(...spot(a)) - Math.hypot(...spot(b)) || a - b)

export const create = film<{ steps: number }>({
  modes: ['1', '8', '32', '128'], still: '128', view: { fit: [2.0, 1.4], pitch: 0.5, yaw: -0.5 }, speed: 18,
  length: () => (SPAN * SLOW) / 1000,
  build(kit) {
    const pads = kit.boxes(COLS * ROWS, 0.1), text = kit.boxes(COLS * ROWS, 0.08), wall = kit.boxes(1, 0.02, true)
    return (mode, t, { c, word }) => {
      const users = Number(mode), ms = (t * 1000) / SLOW, steps = Math.floor(ms / STEP[mode] + 1e-9), now = ms / STEP[mode] - steps
      ORDER.forEach((place, rank) => {
        const [x, z] = spot(place), on = rank < users, h = steps * TOKEN
        pads.set(place, x, FLOOR, z, GAP * 0.86, 0.04, GAP * 0.86, on ? mix(c.blue, c.bg, 0.25) : mix(c.muted, c.bg, 0.75))
        if (on && steps) text.set(place, x, FLOOR + 0.03 + h / 2, z, GAP * 0.62, h, GAP * 0.62, mix(c.green, c.bg, (rank % 3) * 0.14)); else text.hide(place)
      })
      // the weights pass through the whole field once in every step
      if (ms < SPAN - 1) wall.set(0, (now - 0.5) * (COLS * GAP + 0.1), FLOOR - 0.06, 0, 0.07, 0.07, ROWS * GAP + 0.3, c.amber); else wall.hide(0)
      word('weights', 'one read of the weights', v(0, FLOOR - 0.06, (ROWS * GAP) / 2 + 0.15), c.amber, 0, 26)
      word('steps', `${steps} ${steps === 1 ? 'token' : 'tokens'} each`, v(0, FLOOR + 0.06 + steps * TOKEN, users > 32 ? -ROWS * GAP * 0.5 : users > 8 ? -0.55 : users > 1 ? -0.2 : 0), c.green, 0, -24)
      return { steps }
    }
  },
})

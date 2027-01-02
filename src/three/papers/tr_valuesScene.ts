import { range } from './sa_data'
import { count, LONG, REPLIES, value } from './tr_data'
import { stepper, waits } from './v4kit'

const P = 0.27, LOW = -0.62, H = 1.15, X = (t: number) => (t - LONG / 2) * P * 1.25, Z = (k: number) => (LONG / 2 - k) * P
const STATES = range(LONG + 1).flatMap((t) => range(t + 1).map((k) => [t, k] as const))

/** Each state is a pillar as high as its chance of success. A reply is a walk over the pillars, token by token. */
export const createValuesScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.56, pitchRange: [0.1, 1.4], fit: [1.68, 1.6] },
  cells: [[STATES.length, 0.06], [1, 0.5]],
  names: ['is-focus', '', ''],
  modes: { win: waits(LONG, 1), lose: waits(LONG, 1), late: waits(LONG, 1) },
  first: 'win',
  speed: 6,
  place({ c, cells, mode, step, dim, name }) {
    const reply = REPLIES[mode], on = (t: number, k: number) => t <= step && count(reply, t) === k
    STATES.forEach(([t, k], i) => {
      const v = value(t, k), h = 0.03 + v * H, hue = v > 0.5 ? c.green : c.pink
      cells[0].set(i, X(t), LOW + h / 2, Z(k), 0.24, h, 0.22, on(t, k) ? c.amber : dim(hue, 0.25 + 0.5 * (1 - Math.abs(v - 0.5) * 2)))
    })
    const k = count(reply, step), v = value(step, k)
    cells[1].set(0, X(step), LOW + 0.03 + v * H + 0.11, Z(k), 0.19, 0.19, 0.19, c.text)
    name(0, `${v.toFixed(2)}`, v > 0.5 ? c.green : c.pink, X(step), LOW + 0.14 + v * H, Z(k), 0, -28)
    name(1, 'start', c.text, X(0), LOW, Z(0) + 0.1, -6, 18)
    name(2, 'six tokens', c.text, X(5), LOW, Z(0) + 0.1, 0, 20)
  },
}))

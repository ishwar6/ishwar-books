import { Rods } from './rods'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'
import { BITS, bitsOf, INPUT, turn, turned } from './wr_data'

const R = 0.86, FINE = 96, LOW = -0.12, RISE = 0.012
const spot = (t: number, r: number, y: number) => [Math.sin(t * Math.PI * 2) * r, y, -Math.cos(t * Math.PI * 2) * r]

/** A clock hand that turns by halves of halves. Each bit that is 1 adds its turn, one floor higher. */
export const createPhaseScene = stepper(() => {
  let ring: Rods, hand: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: 0, pitch: 0.74, pitchRange: [0.1, 1.5], fit: [1.52, 1.2] },
    cells: [[BITS, 0.15], [1, 0.5]],
    names: ['is-focus', 'is-focus', ''],
    modes: Object.fromEntries(Object.keys(INPUT).map((k) => [k, waits(BITS, 0.6)])),
    first: 'x100',
    build(root) { ring = new Rods(root, FINE * 2); hand = new Rods(root, BITS * 2 + 2) },
    place({ c, cells, mode, step, dim, name }) {
      const x = INPUT[mode], bits = bitsOf(x), now = turned(x, step), goal = turn(x)
      range(FINE).forEach((i) => {
        ring.set(i, spot(i / FINE, R, LOW), spot((i + 1) / FINE, R, LOW), 0.009, dim(c.muted, 0.35))
        // the part of the circle that is turned already
        const a = (i / FINE) * now, b = ((i + 1) / FINE) * now
        now ? ring.set(FINE + i, spot(a, R * 0.62, LOW), spot(b, R * 0.62, LOW), 0.03, c.amber) : ring.hide(FINE + i)
      })
      range(BITS).forEach((k) => {
        const on = bits[k], y = LOW + 0.06 + k * RISE, t = turned(x, k + 1)
        if (k < step && on) { hand.set(k, spot(0, 0, y), spot(t, R * 0.94, y), 0.018, dim(c.blue, k === step - 1 ? 0 : 0.45)) } else hand.hide(k)
        cells[0].set(k, 1.18, LOW - 0.5 + k * 0.13, -0.3, 0.16, 0.09, 0.16, k < step ? (on ? c.blue : dim(c.muted, 0.5)) : dim(c.muted, 0.8))
      })
      hand.set(BITS * 2, spot(0, 0, LOW), spot(goal, R * 1.12, LOW), 0.012, c.green)
      cells[1].set(0, 0, LOW + 0.05, 0, 0.1, 0.1, 0.1, c.text)
      name(0, `1/√${x}`, c.green, ...(spot(goal, R * 1.22, LOW) as [number, number, number]))
      name(1, `${now.toFixed(4)} turn`, c.amber, -R, LOW, R, 0, 0)
      name(2, 'bits', c.text, 1.18, LOW + 0.8, -0.3, 0, -14)
    },
  }
})

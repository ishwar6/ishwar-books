import { range } from './sa_data'
import { atA, atR, CASES, clipped, EPS, NA, NR, pushes } from './tr_data'
import { stepper } from './v4kit'

const W = 2.3 / NR, D = 1.7 / NA, MID = 0.0, H = 0.2, X = (r: number) => ((r - 1) / 0.6) * 1.15, Z = (a: number) => -(a / 2) * 0.8, LOW = MID - 0.75

/** The objective as a landscape: to the right the ratio grows, to the back the advantage. Where it is flat, nothing pushes any more. */
export const createClipScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.46, pitch: 0.56, pitchRange: [0.1, 1.45], fit: [1.76, 1.5] },
  cells: [[NR * NA, 0.03], [1, 0.5]],
  names: ['is-focus', '', ''],
  modes: { up: [1.2], down: [1.2], low: [1.2], high: [1.2] },
  first: 'up',
  tour: 2.4,
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const at = CASES[mode]
    range(NR * NA).forEach((i) => {
      const r = atR(i % NR), a = atA(Math.floor(i / NR)), y = MID + clipped(r, a) * H, flat = !pushes(r, a) || Math.abs(a) < 0.01
      cells[0].set(i, X(r), (y + LOW) / 2, Z(a), W * 1.02, y - LOW, D * 1.02, flat ? dim(c.muted, 0.35) : a > 0 ? dim(c.green, 0.25) : dim(c.pink, 0.25))
    })
    const r = step ? at.r : 1, y = MID + clipped(r, at.a) * H
    cells[1].set(0, X(r), y + 0.09, Z(at.a), 0.17, 0.17, 0.17, c.amber)
    name(0, step ? (pushes(at.r, at.a) ? 'slope: still pushed' : 'flat: no push') : 'ratio 1', c.amber, X(r), y + 0.15, Z(at.a), 0, -26)
    name(1, `ratio ${1 - EPS}`, c.text, X(1 - EPS), LOW, Z(-2) + 0.1, -10, 18)
    name(2, `${1 + EPS}`, c.text, X(1 + EPS), LOW, Z(-2) + 0.1, 0, 18)
  },
}))

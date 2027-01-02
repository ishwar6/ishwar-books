import { doing, range, SESSIONS } from './sa_data'
import { Rods } from './rods'
import { stepper, waits } from './v4kit'

const MOST = 12, LOW = -0.3, OUT = 1.18, LINE = 0.74, NEAR = 0.34, EDGE = 48
const corner = (i: number, r: number) => [Math.sin((i / EDGE) * Math.PI * 2) * r, LOW, Math.cos((i / EDGE) * Math.PI * 2) * r]

/** Sessions stand in a circle around one person. A session that needs the person comes to the middle, where only one fits. */
export const createKneeScene = stepper(() => {
  let rods: Rods
  return {
  camera: { fov: 30, distance: 4, yaw: -0.2, pitch: 0.72, pitchRange: [0.2, 1.45], fit: [1.5, 1.36] },
  cells: [[MOST, 0.1], [MOST, 0.1], [1, 0.5]],
  names: ['is-focus', 'is-focus'],
  modes: { n3: waits(24, 0.5), n5: waits(24, 0.5), n12: waits(24, 0.5) },
  first: 'n12',
  speed: 7,
  build(root) { rods = new Rods(root, EDGE * 2) },
  place({ c, cells, mode, step, dim, name }) {
    const n = SESSIONS[mode]
    ;[OUT, LINE].forEach((r, k) => range(EDGE).forEach((i) => rods.set(k * EDGE + i, corner(i, r), corner(i + 1, r), 0.006, dim(k ? c.pink : c.blue, 0.55))))
    range(MOST).forEach((i) => {
      if (i >= n) { cells[0].hide(i); cells[1].hide(i); return }
      const s = doing(n, i, step), a = ((i + 0.5) / n) * Math.PI * 2, r = s.is === 'works' ? OUT : s.is === 'waits' ? LINE : NEAR
      const x = Math.sin(a) * r, z = Math.cos(a) * r, k = s.is === 'works' ? c.blue : s.is === 'waits' ? c.pink : c.green, h = 0.05 + 0.3 * s.far
      cells[0].set(i, x, LOW, z, 0.2, 0.05, 0.2, dim(k, 0.45))
      cells[1].set(i, x, LOW + h / 2, z, 0.13, h, 0.13, k)
    })
    cells[2].set(0, 0, LOW + 0.14, 0, 0.28, 0.28, 0.28, c.amber)
    const wait = range(n).filter((i) => doing(n, i, step).is === 'waits').length
    name(0, 'you', c.amber, 0, LOW + 0.3, 0, 0, -18)
    name(1, `minute ${step}: ${wait ? `${wait} wait for you` : 'nobody waits'}`, wait ? c.pink : c.green, 0, LOW, OUT + 0.12, 0, 10)
  },
  }
})

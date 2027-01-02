import { isAlarm, isWork, MAIL, range, stoppedBy } from './sa_data'
import { stepper } from './v4kit'

const LOW = -0.5, B = 0.095, GX = [0, -0.5, 0.52], P = 0.135, seat = (i: number) => (i * 23) % MAIL
/** Seat number k of a heap that starts at x. */
const heap = (x: number, k: number, wide = 6): [number, number, number] => [x - Math.floor(k / wide) * P, LOW + B / 2, ((k % wide) - (wide - 1) / 2) * P]

/** Forty messages fly through two gates. Each gate lets some balls drop to the floor. */
export const createGatesScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.4, pitch: 0.36, pitchRange: [0, 1.3], fit: [1.68, 1.14] },
  cells: [[MAIL, 0.5], [6, 0.1], [1, 0.02]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: { code: [1.4, 1.5, 1.5], model: [1.4, 1.5, 1.5], both: [1.4, 1.5, 1.5] },
  first: 'both',
  speed: 4.5,
  place({ c, cells, mode, step, dim, name }) {
    const count = [0, 0, 0]
    range(MAIL).forEach((i) => {
      const stop = stoppedBy(mode, i), s = seat(i), k = count[stop]++
      const y = LOW + 0.3 + (s % 4) * P, z = (Math.floor(s / 4) % 5 - 2) * P, deep = Math.floor(s / 20) * P
      const hue = isWork(i) ? c.amber : isAlarm(i) && mode === 'model' && step >= 3 ? c.pink : c.blue
      let p: [number, number, number] = [-1.28 + deep, y, z]
      if (step >= 1) p = [GX[1] - 0.24 + deep, y, z]
      if (step >= 2) p = stop === 1 ? heap(GX[1] - 0.14, k) : [GX[2] - 0.34 + deep, y, z]
      if (step >= 3) p = stop === 1 ? heap(GX[1] - 0.14, k) : stop === 2 ? heap(GX[2] - 0.14, k) : [GX[2] + 0.42 + deep, y, z]
      cells[0].set(i, ...p, B, B, B, step >= 2 && p[1] < LOW + 0.1 ? dim(hue, 0.35) : hue)
    })
    ;[1, 2].forEach((g) => {
      const on = g === 1 ? mode !== 'model' : mode !== 'code', k = on ? (g === 1 ? c.green : c.violet) : dim(c.muted, 0.6), o = (g - 1) * 3, x = GX[g]
      cells[1].set(o, x, LOW + 0.46, -0.48, 0.07, 0.92, 0.07, k)
      cells[1].set(o + 1, x, LOW + 0.46, 0.48, 0.07, 0.92, 0.07, k)
      cells[1].set(o + 2, x, LOW + 0.92, 0, 0.07, 0.07, 1.03, k)
      name(g - 1, `${g === 1 ? 'code' : 'model'}${on ? '' : ': off'}`, on ? k : c.muted, x, LOW + 0.95, 0, 0, -22)
    })
    cells[2].set(0, 0, LOW - 0.02, 0, 2.9, 0.02, 1.1, dim(c.muted, 0.72))
    if (step >= 3) name(2, `${count[0]} get through`, count[0] === 10 ? c.green : c.pink, 0, LOW, 0.6, 0, 22)
  },
}))

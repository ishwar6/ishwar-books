import { BEAT, lane, LOADS, MINUTE, range } from './sa_data'
import { stepper, waits } from './v4kit'

const MOST = 40, LOW = -0.36, S = 0.105, P = 0.125, STOP = -0.14, GO = 1.24, Z = [-0.5, 0.5]

/** Two Routers get the same messages. The taxi takes one of them on each ride, the bus takes everybody who waits. */
export const createBusScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.24, pitch: 0.6, pitchRange: [0.1, 1.4], fit: [1.64, 1.14] },
  cells: [[MOST, 0.14], [MOST, 0.14], [2, 0.08], [2, 0.03]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.keys(LOADS).map((k) => [k, waits(MINUTE / BEAT, 0.26)])),
  first: 'l40',
  speed: 12,
  place({ c, cells, mode, step, dim, name }) {
    const second = step * BEAT
    Z.forEach((z, g) => {
      const s = lane(mode, !!g, second), hue = g ? c.green : c.pink, x = STOP + 0.24 + (GO - STOP - 0.34) * s.far
      range(MOST).forEach((i) => {
        const wait = i - s.call.to
        if (i >= s.arrived || (i < s.call.to && (!s.riding || i < s.call.from))) cells[g].hide(i)
        else if (wait >= 0) cells[g].set(i, STOP - Math.floor(wait / 3) * P, LOW + S / 2, z + ((wait % 3) - 1) * P, S, S, S, hue)
        else { const k = i - s.call.from; cells[g].set(i, x + ((k % 2) - 0.5) * P, LOW + 0.07 + S / 2, z + (Math.floor(k / 2) - 0.5) * P, S, S, S, c.blue) }
      })
      cells[2].set(g, s.riding ? x : STOP + 0.24, LOW + 0.04, z, 0.3, 0.05, 0.32, c.amber)
      cells[3].set(g, 0.5, LOW - 0.02, z, 1.6, 0.02, 0.44, dim(c.muted, 0.6))
      name(g, `${g ? 'in groups' : 'one by one'}: ${s.waiting} ${s.waiting === 1 ? 'waits' : 'wait'}`, hue, g ? -0.5 : -0.5, LOW, g ? z + 0.24 : z - 0.24, 0, g ? 22 : -30)
    })
    name(2, `second ${Math.floor(second)}`, c.text, 1.1, LOW, Z[0] - 0.24, 0, -30)
  },
}))

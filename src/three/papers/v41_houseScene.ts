import { LAYERS, LISTS } from './v41data'
import { stepper, waits } from './v4kit'

const LOW = -1, H = 0.05, X = -0.2, CX = 0.72, FRONT = 0.42
const y = (l: number) => LOW + l * H + H / 2

/** A house with 40 floors and four cabinets. A token climbs at the front. A read token leaves after layer 19 (from 0). */
export const createHouseScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.16, pitchRange: [-0.1, 1.2], fit: [1.4, 1.16] },
  cells: [[LAYERS, 0.05], [LISTS.length * 2, 0.06], [1, 0.5]],
  names: ['is-focus', '', '', 'is-focus'],
  modes: { read: waits(21, 0.16), write: waits(LAYERS, 0.13) },
  first: 'read',
  tour: 2.4,
  speed: 12,
  place({ c, cells, mode, step, dim, name }) {
    const read = mode === 'read', end = read ? 21 : LAYERS, l = Math.min(step, end - 1), out = step >= end
    for (let i = 0; i < LAYERS; i++) {
      const hue = i < 2 ? c.muted : i < 20 ? c.blue : c.violet
      cells[0].set(i, X, y(i), 0, 0.84, H * 0.72, 0.6, i <= l && !(read && i === 20) ? hue : dim(hue, 0.66))
    }
    LISTS.forEach((k, i) => {
      const full = l >= k && (read || k < 20 || step > 20)
      cells[1].set(i, CX, y(k), 0, 0.34, 0.15, 0.4, dim(c.amber, full ? 0.1 : 0.7))
      if (full) cells[1].set(4 + i, CX, y(k) + 0.1, 0.02, 0.26, 0.03, 0.3, c.green); else cells[1].hide(4 + i)
    })
    // a read token stops in front of the cabinet of layer 20: its entry is made there, and then it leaves
    const bx = read && out ? 1.16 : read && l === 20 ? 0.5 : X
    cells[2].set(0, bx, y(read ? Math.min(l, 19) : l), FRONT, 0.15, 0.15, 0.15, c.pink)
    name(0, read ? (out ? 'leaves here' : l > 19 ? 'its last entry' : `layer ${l}`) : out ? 'next word' : `layer ${l}`, c.pink, bx, y(read ? Math.min(l, 19) : l), FRONT, read && out ? -6 : -52, read && out ? -24 : 0)
    name(1, 'upper half', c.violet, X + 0.42, y(33), 0, 62, 0)
    name(2, 'lower half', c.blue, X, y(0), 0.3, 0, 26)
    name(3, 'cabinets', c.amber, CX, y(20) + 0.14, 0, -8, -22)
  },
}))

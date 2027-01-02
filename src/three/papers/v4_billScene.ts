import { BILL, TEXTS } from './v4data'
import { stepper } from './v4kit'

const SIDE = 0.2, P = 0.212, LOW = -0.62, MAX = 51
/** How many blocks side by side and one behind the other, and the centre of each pile. */
const PILES = [{ x: -0.72, nx: 4, nz: 3 }, { x: 0.3, nx: 3, nz: 2 }, { x: 1.06, nx: 3, nz: 2 }]

/** One block is 1 GB. Three piles: the cache of one text in V3.2, V4-Pro and V4-Flash. */
export const createBillScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.36, pitch: 0.3, pitchRange: [0.02, 1.3], fit: [1.5, 1.12] },
  cells: BILL.map(() => [MAX, 0.07] as [number, number]),
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.keys(TEXTS).map((k) => [k, []])),
  first: 'k128',
  tour: 2.2,
  speed: 4,
  place({ c, cells, mode, name }) {
    const n = TEXTS[mode], hue = [c.violet, c.amber, c.blue]
    BILL.forEach((b, m) => {
      const { x, nx, nz } = PILES[m], gb = b.gb(n)
      for (let i = 0; i < MAX; i++) {
        const part = Math.min(1, gb - i), layer = Math.floor(i / (nx * nz)), j = i % (nx * nz)
        if (part <= 0) { cells[m].hide(i); continue }
        cells[m].set(i, x + ((j % nx) - (nx - 1) / 2) * P, LOW + layer * P + (SIDE * part) / 2, ((nz - 1) / 2 - Math.floor(j / nx)) * P, SIDE, SIDE * part, SIDE, hue[m])
      }
      name(m, b.name, hue[m], x, LOW + Math.ceil(gb / (nx * nz)) * P, 0, 0, -28)
    })
  },
}))

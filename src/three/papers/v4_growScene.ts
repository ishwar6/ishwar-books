import { entries, GROW, GROW_BY } from './v4data'
import { stepper, waits } from './v4kit'

const TURN = 32, R = 0.3, RISE = 0.057, SIZE = 0.046, LOW = -0.8, X = [-0.98, 0, 0.98]
const at = (i: number, x: number) => { const a = (i / TURN) * Math.PI * 2; return [x + Math.cos(a) * R, LOW + (i / TURN) * RISE, Math.sin(a) * R] as const }

/** Three coils, one box for each stored entry of a layer: every token, a card for 4 tokens, a card for 128. */
export const createGrowScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.25, pitch: 0.3, pitchRange: [0, 1.2], fit: [1.42, 1.3] },
  cells: [[1024, 0.1], [384, 0.1], [136, 0.1]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.entries(GROW).map(([k, n]) => [k, waits(n / GROW_BY, 0.16)])),
  first: 't1024',
  place({ c, cells, step, name }) {
    const e = entries(step * GROW_BY), put = (g: number, n: number, max: number, window: number, card: typeof c.blue) => {
      for (let i = 0; i < max; i++) {
        const fresh = window < 0 ? i >= n - e.window : i < window
        if (i >= n) cells[g].hide(i); else cells[g].set(i, ...at(i, X[g]), SIZE, SIZE, SIZE, fresh ? c.blue : card)
      }
    }
    put(0, e.all, 1024, -1, c.violet)
    put(1, e.window + e.csa, 384, e.window, c.amber)
    put(2, e.window + e.hca, 136, e.window, c.green)
    const y = (n: number) => LOW + (n / TURN) * RISE + 0.1
    name(0, 'every token', c.violet, X[0], y(e.all), 0, 0, -14)
    name(1, 'CSA', c.amber, X[1], y(e.window + e.csa), 0, 0, -14)
    name(2, 'HCA', c.green, X[2], y(e.window + e.hca), 0, 0, -14)
  },
}))

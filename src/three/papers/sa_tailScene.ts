import { percentile, ranks, times } from './sa_data'
import { stepper } from './v4kit'

const LOW = -0.66, H = 1.35 / 40.2, ROW = 20, W = 2.7 / 100, LIST: Record<string, { t: number[]; r: number[] }> = {}
const list = (mode: string) => (LIST[mode] ??= { t: times(mode), r: ranks(times(mode)) })

/** One hundred tasks as towers of minutes: first in five runs, then all in one row from the fastest to the slowest. */
export const createTailScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.3, pitchRange: [0, 1.3], fit: [1.62, 1.16] },
  cells: [[100, 0.04], [2, 0.1]],
  names: ['is-focus', 'is-focus', ''],
  modes: { good: [2.2, 2], bad: [2.2, 2] },
  first: 'bad',
  speed: 4,
  place({ c, cells, mode, step, dim, name }) {
    const { t, r } = list(mode)
    t.forEach((m, i) => {
      const run = Math.floor(i / ROW), h = m * H, hue = mode === 'bad' && run === 4 ? c.pink : run % 2 ? dim(c.blue, 0.3) : c.blue
      if (!step) cells[0].set(i, ((i % ROW) - (ROW - 1) / 2) * 0.125, LOW + h / 2, (2 - run) * 0.26, 0.085, h, 0.085, hue)
      else cells[0].set(i, (r[i] - 49.5) * W, LOW + h / 2, 0, W * 0.86, h, 0.2, hue)
    })
    ;[0.5, 0.95].forEach((p, k) => {
      const x = (99 * p - 49.5) * W, v = percentile(t, p)
      if (step < 2) { cells[1].hide(k); return }
      cells[1].set(k, x, LOW + (k ? 0.72 : 0.4), 0.16, 0.012, k ? 1.44 : 0.8, 0.012, k ? c.amber : c.green)
      name(k, `p${p * 100}: ${v.toFixed(1)} min`, k ? c.amber : c.green, x, LOW + (k ? 1.44 : 0.8), 0.16, k ? -34 : 0, -18)
    })
    name(2, step ? '100 tasks, the fastest on the left' : '5 runs, 20 tasks in each row', c.text, 0, LOW, step ? 0.2 : 0.7, 0, 22)
  },
}))

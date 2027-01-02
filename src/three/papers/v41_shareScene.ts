import { FAIR, MACHINES, PICS, SHARES } from './v41data'
import { stepper, waits } from './v4kit'

const LOW = -0.86, P = 0.33, TALL = 1.34, X = (m: number) => (m - (MACHINES - 1) / 2) * P, STEPS = 41

/** 328 pictures go to 8 machines. The height of a box is the size of the file. The plate at the top of the fair share shows who has too much. */
export const createShareScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.16, pitchRange: [-0.1, 1.2], fit: [1.5, 1.14] },
  cells: [[PICS, 0.04], [1, 0.02]],
  names: ['is-focus', ''],
  modes: { order: waits(STEPS, 0.1), plan: waits(STEPS, 0.1) },
  first: 'order',
  tour: 2.6,
  speed: 10,
  place({ c, cells, mode, step, dim, name }) {
    const u = TALL / FAIR, hue = mode === 'plan' ? c.green : c.amber
    SHARES[mode].forEach((p, i) => {
      // in order, all machines fill at the same time. With the plan, one picture is given out after the other
      if (mode === 'plan' ? p.n >= step * 8 : p.n >= step) { cells[0].hide(i); return }
      const h = p.kb * u; cells[0].set(i, X(p.m), LOW + p.from * u + h / 2, 0, 0.25, Math.max(0.004, h - 0.004), 0.25, p.from + p.kb > FAIR * 1.01 ? c.pink : dim(hue, (i % 3) * 0.16))
    })
    cells[1].set(0, 0, LOW + TALL, -0.2, MACHINES * P, 0.012, 0.06, c.text)
    name(0, 'a fair share', c.text, X(0), LOW + TALL, -0.2, 20, -24)
    name(1, '8 machines', c.muted, 0, LOW, 0.12, 0, 24)
  },
}))

import { reached, THREADS, TOP } from './gpu_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const MOST = 64, SEATS = 32, LOW = -0.1, X0 = -0.5, LONG = 1.5, TURNS = 12

/** A long pipe to the memory. One ball is 1,000 loads on their way. Only a full pipe brings the full bandwidth. */
export const createFlightScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.42, pitchRange: [0, 1.4], fit: [1.66, 1.06] },
  cells: [[MOST, 0.5], [4, 0.04], [1, 0.05], [1, 0.1]],
  names: ['is-focus', 'is-focus', 'is-focus', ''],
  modes: Object.fromEntries(Object.keys(THREADS).map((k) => [k, waits(TURNS, 0.5)])),
  first: 't8',
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    const balls = THREADS[mode] / 1000, flying = Math.min(SEATS, balls)
    range(MOST).forEach((i) => {
      if (i >= balls) { cells[0].hide(i); return }
      if (i >= flying) { const k = i - flying; cells[0].set(i, -1.0 - Math.floor(k / 12) * 0.12, LOW - 0.1 + (k % 3) * 0.12, (Math.floor(k / 3) % 4 - 1.5) * 0.12, 0.09, 0.09, 0.09, c.pink); return }
      const gap = SEATS / flying, t = (Math.floor(i / 4) * gap + step) % (SEATS / 4), lane = i % 4, y = lane < 2 ? -0.065 : 0.065, z = lane % 2 ? 0.065 : -0.065
      cells[0].set(i, X0 + ((t + 0.5) / (SEATS / 4)) * LONG, LOW + y, z, 0.1, 0.1, 0.1, c.amber)
    })
    // the pipe: four long edges
    ;[[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([a, b], i) => cells[1].set(i, X0 + LONG / 2, LOW + a * 0.17, b * 0.17, LONG, 0.02, 0.02, dim(c.blue, 0.2)))
    cells[2].set(0, 1.22, LOW, 0, 0.3, 0.6, 0.6, dim(c.blue, 0.2))
    const part = reached(THREADS[mode]) / TOP
    cells[3].set(0, 0.25 - (1.5 * (1 - part)) / 2, LOW - 0.5, 0.3, 1.5 * part, 0.07, 0.07, part < 1 ? c.pink : c.green)
    name(0, `in flight: ${(flying * 4)} KB`, c.amber, 0.2, LOW + 0.2, 0, 0, -28)
    name(1, `${reached(THREADS[mode])} of ${TOP} GB/s`, part < 1 ? c.pink : c.green, 0.1, LOW - 0.5, 0.3, 0, 24)
    name(2, 'memory', c.blue, 1.22, LOW + 0.3, 0, 0, -22)
    if (balls > flying) name(3, 'no room', c.pink, -1.1, LOW + 0.24, 0, 0, -24)
  },
}))

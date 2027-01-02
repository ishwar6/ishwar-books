import { alive, RUNS, STEPS } from './ag_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const S = 0.085, P = 0.1, LOW = -0.5, X = (k: number) => -1.3 + k * 0.25, seat = (i: number) => (i * 37) % RUNS

/** One hundred runs march through ten gates. At each gate some fall, and a fallen run does not come back. */
export const createStepsScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.32, pitchRange: [0, 1.3], fit: [1.66, 1.12] },
  cells: [[RUNS, 0.5], [STEPS * 3, 0.1]],
  names: ['is-focus', 'is-focus'],
  modes: { p90: waits(STEPS, 0.75), p95: waits(STEPS, 0.75), p99: waits(STEPS, 0.75) },
  first: 'p90',
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    range(RUNS).forEach((i) => {
      // run i falls at the first gate that lets fewer than i + 1 through
      const fell = range(step).find((k) => i >= alive(mode, k + 1)), s = seat(i), y = LOW + 0.1 + (s % 10) * P, z = (Math.floor(s / 10) - 4.5) * P
      if (fell === undefined) cells[0].set(i, X(step) + 0.1, y, z, S, S, S, c.green)
      else { const k = i - alive(mode, fell + 1); cells[0].set(i, X(fell) + 0.06 + (k % 2) * 0.09, LOW + 0.03, (Math.floor(k / 2) - 2.5) * 0.15, S * 0.8, S * 0.8, S * 0.8, dim(c.pink, 0.2)) }
    })
    range(STEPS).forEach((k) => {
      const hue = k < step ? c.violet : dim(c.muted, 0.4), x = X(k) + 0.2
      cells[1].set(k * 3, x, LOW + 0.55, -0.56, 0.025, 1.1, 0.025, hue)
      cells[1].set(k * 3 + 1, x, LOW + 0.55, 0.56, 0.025, 1.1, 0.025, hue)
      cells[1].set(k * 3 + 2, x, LOW + 1.1, 0, 0.025, 0.025, 1.14, hue)
    })
    name(0, `${alive(mode, step)} still right`, c.green, X(step) + 0.1, LOW + 1.1, 0, 0, -26)
    name(1, `step ${step} of ${STEPS}`, c.text, 0, LOW, 0.6, 0, 26)
  },
}))

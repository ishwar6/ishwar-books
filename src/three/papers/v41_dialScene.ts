import { bestLength, reward } from './v41data'
import { stepper } from './v4kit'

const NL = 34, NB = 16, PL = 0.07, PB = 0.1, LOW = -0.6, H = 1.05
const len = (i: number) => (i + 0.5) * 1000, effort = (j: number) => 25 + j * 5
const X = (l: number) => (l / 1000 - NL / 2) * PL, Z = (b: number) => ((b - 25) / 5 - (NB - 1) / 2) * PB

/** The reward for each length (left to right) and each effort (back to front). The small balls mark the best length of each effort. */
export const createDialScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.56, pitchRange: [0.05, 1.5], fit: [1.62, 1.3] },
  cells: [[NL * NB, 0.02], [1, 0.5], [NB, 0.5]],
  names: ['is-focus', '', ''],
  modes: { e25: [], e50: [], e75: [], e100: [] },
  first: 'e25',
  tour: 2.2,
  speed: 5,
  place({ c, cells, mode, dim, name }) {
    const on = Number(mode.slice(1)), top = bestLength(on)
    for (let j = 0; j < NB; j++) {
      const b = effort(j), here = b === on
      for (let i = 0; i < NL; i++) {
        const v = Math.max(0, reward(len(i), b)) * H * (b > on ? 0.02 : 1), h = Math.max(0.006, v)   // rows in front of the chosen one lie flat
        cells[0].set(j * NL + i, X(len(i)), LOW + h / 2, Z(b), PL * 0.9, h, PB * 0.82, here ? (Math.abs(len(i) - top) <= 500 ? c.pink : c.amber) : dim(c.blue, b > on ? 0.75 : 0.35))
      }
      cells[2].set(j, X(bestLength(b)), LOW + (b > on ? 0.02 : reward(bestLength(b), b) * H) + 0.02, Z(b), 0.045, 0.045, 0.045, c.green)
    }
    cells[1].set(0, X(top), LOW + reward(top, on) * H + 0.05, Z(on), 0.09, 0.09, 0.09, c.pink)
    name(0, `best: ${Math.round(top).toLocaleString('en-US')} tokens`, c.pink, X(top), LOW + reward(top, on) * H + 0.06, Z(on), 0, -24)
    name(1, 'effort 100', c.muted, X(0), LOW, Z(100), -6, 20)
    name(2, 'longer thinking', c.muted, X(20000), LOW, Z(100), 0, 26)
  },
}))

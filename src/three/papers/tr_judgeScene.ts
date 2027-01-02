import { GAPS, people, wins } from './tr_data'
import { stepper, waits } from './v4kit'

const LOW = -0.66, B = 0.105, X = [-0.62, 0.62], IN = 4, TURNS = 10

/** One hundred people choose between two answers. The gap of the rewards lifts one side, and decides how many go there. */
export const createJudgeScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.3, pitchRange: [0, 1.3], fit: [1.4, 1.16] },
  cells: [[100, 0.5], [2, 0.03]],
  names: ['is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.keys(GAPS).map((k) => [k, waits(TURNS, 0.32)])),
  first: 'g09',
  speed: 6,
  place({ c, cells, mode, step, dim, name }) {
    const all = Math.round(wins(GAPS[mode]) * 100), seat = [0, 0]
    people.forEach((i) => {
      // a mixed order, so both sides grow together
      const first = ((i * 37) % 100) < all, side = first ? 0 : 1
      if (i >= step * (100 / TURNS)) { const a = (i / 100) * Math.PI * 2; cells[0].set(i, Math.sin(a) * 1.15, LOW + 0.05, Math.cos(a) * 0.95, B * 0.7, B * 0.7, B * 0.7, dim(c.muted, 0.4)); return }
      const s = seat[side]++
      cells[0].set(i, X[side] + ((s % IN) - 1.5) * B, LOW + 0.03 + B * (0.5 + Math.floor(s / (IN * IN)) * 0.98), (Math.floor(s / IN) % IN - 1.5) * B, B, B, B, first ? c.green : c.pink)
    })
    X.forEach((x, i) => cells[1].set(i, x, LOW, 0, 0.5, 0.03, 0.5, dim(i ? c.pink : c.green, 0.55)))
    name(0, `better answer: ${seat[0]}`, c.green, X[0], LOW + 0.05 + B * Math.ceil(seat[0] / 16), 0, 0, -26)
    name(1, `other: ${seat[1]}`, c.pink, X[1], LOW + 0.05 + B * Math.ceil(seat[1] / 16), 0, 0, -26)
  },
}))

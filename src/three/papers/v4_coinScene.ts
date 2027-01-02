import { isFar, TOSSES, WAYS, WINS, winsOf } from './v4data'
import { stepper, waits } from './v4kit'

const W = 0.21, TOP = 1.13, DROP = 0.079, FLOOR = -0.66, BALL = 0.044, FLOCK = 16, IN = 4, DEEP = 3, FALL = TOSSES + 2
export const STEPS = WAYS / FLOCK + FALL
/** One ball for each of the 1,024 ways, in a mixed order. */
const WAY = Array.from({ length: WAYS }, (_, i) => (i * 421) % WAYS), SEAT = (() => { const n = Array<number>(TOSSES + 1).fill(0); return WAY.map((w) => n[winsOf(w)]++) })()
const PEGS = Array.from({ length: TOSSES }, (_, r) => Array.from({ length: r + 1 }, (_, k) => [(k - r / 2) * W, TOP - r * DROP - 0.045] as const)).flat()

/** Ten tosses are ten rows of pegs: right is a win, left a loss. All 1,024 ways fall once. */
export const createCoinScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.2, pitch: 0.1, pitchRange: [-0.2, 1.1], fit: [1.3, 1.26] },
  cells: [[WAYS, 0.5], [PEGS.length, 0.5]],
  names: [...Array<string>(TOSSES + 1).fill(''), ''],
  modes: Object.fromEntries(['w8', 'w7', 'w9'].map((k) => [k, waits(STEPS, 0.09)])),
  first: 'w8',
  keep: true,
  speed: 14,
  place({ c, cells, mode, step, name }) {
    const wins = WINS[mode]
    WAY.forEach((w, i) => {
      const t = step - Math.floor(i / FLOCK), k = winsOf(w), hue = isFar(k, wins) ? c.pink : c.blue
      if (t < 0) { cells[0].hide(i); return }
      if (t <= TOSSES) { const won = winsOf(w, t); cells[0].set(i, (won - t / 2) * W, TOP + 0.03 - t * DROP, (((i % FLOCK) - 7.5) / 7.5) * 0.07, BALL, BALL, BALL, hue); return }
      const s = SEAT[i], a = s % IN, b = Math.floor(s / IN) % DEEP, h = Math.floor(s / (IN * DEEP))
      cells[0].set(i, (k - TOSSES / 2) * W + (a - (IN - 1) / 2) * BALL, FLOOR + BALL / 2 + h * BALL * 0.96, (b - 1) * BALL, BALL, BALL, BALL, hue)
    })
    PEGS.forEach(([x, y], i) => cells[1].set(i, x, y, 0, 0.026, 0.026, 0.16, c.muted))
    for (let k = 0; k <= TOSSES; k++) name(k, String(k), isFar(k, wins) ? c.pink : c.muted, (k - TOSSES / 2) * W, FLOOR, 0.06, 0, 12)
    name(11, 'wins in ten tosses', c.text, 0, FLOOR, 0.06, 0, 32)
  },
}))

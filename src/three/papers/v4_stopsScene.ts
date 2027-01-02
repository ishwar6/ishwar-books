import { stops } from './v4data'
import { stepper } from './v4kit'

const COLS = 10, ROWS = 13, P = 0.094, LOW = -0.4, SHORT = 0.1, LONG = 0.5, BX = [-0.66, 0.66]
/** Which seat of a field a stop hits: the same mixed order each time. */
const mixed = (i: number) => (i * 37) % 100

/** 200 answers grow like plants. Left the short ones, right the long ones. A stop hits long ones more often. */
export const createStopsScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.5, pitchRange: [0.05, 1.4], fit: [1.46, 1.1] },
  cells: [[COLS * ROWS, 0.1], [COLS * ROWS, 0.1]],
  names: ['is-focus', 'is-focus'],
  modes: { fresh: [1.6, 2.6, 1.6], log: [1.6, 2.6] },
  first: 'fresh',
  tour: 3.2,
  speed: 4,
  place({ c, cells, mode, step, dim, name }) {
    const log = mode === 'log', s = stops(mode, step)
    ;[0, 1].forEach((f) => {
      const full = f ? LONG : SHORT, hue = f ? c.amber : c.blue, done = f ? s.long : s.short, first = f ? 50 : 90
      for (let i = 0; i < COLS * ROWS; i++) {
        // seats 0 to 99 are the first hundred, in a mixed order. New answers take the free seats, then seats behind them
        const seat = i < 100 ? mixed(i) : i, x = BX[f] + ((seat % COLS) - (COLS - 1) / 2) * P, z = ((ROWS - 1) / 2 - Math.floor(seat / COLS)) * P - 0.05
        const set = (h: number, k: typeof hue) => cells[f].set(i, x, LOW + h / 2, z, 0.066, h, 0.066, k)
        const open = log ? 100 : step < 2 ? 100 : first + 30
        if (i < done) set(full, hue)
        else if (i >= open) cells[f].hide(i)
        else if (step === 1) set(log ? full * 0.5 : 0.02, c.pink)
        else if (step === 3) { if (i < open) set(0.02, c.pink) }
        else set(full * 0.5, dim(hue, 0.5))
      }
      name(f, `${step ? done : 100} ${f ? 'long' : 'short'}${step ? ', done' : ''}`, hue, BX[f], LOW + full, -0.66, 0, -24)
    })
  },
}))

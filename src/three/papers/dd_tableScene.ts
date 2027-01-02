import { COLS, ROWS, WANT } from './ag_data'
import { range } from './sa_data'
import { stepper } from './v4kit'

const X = (k: number) => (k - (COLS - 1) / 2) * 0.24 - 0.15, Z = (r: number) => (r - (ROWS - 1) / 2) * 0.125, LOW = -0.25

/** One table, two questions. A customer needs one row of it. The CFO needs one column of every row. */
export const createTableScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.44, pitch: 0.7, pitchRange: [0.1, 1.45], fit: [1.5, 1.22] },
  cells: [[ROWS * COLS, 0.08]],
  names: ['is-focus', 'is-focus'],
  modes: { row: [1, 1.3], col: [1, 1.3] },
  first: 'row',
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const row = mode === 'row', hue = row ? c.amber : c.green
    range(ROWS * COLS).forEach((i) => {
      const r = Math.floor(i / COLS), k = i % COLS, hit = row ? r === WANT.row : k === WANT.col, up = step && hit
      cells[0].set(i, X(k), LOW + (up ? (step > 1 ? 0.5 : 0.1) : 0), Z(r), 0.21, 0.07, 0.1, up ? hue : dim(c.blue, 0.45 + (k % 2) * 0.12))
    })
    name(0, step > 1 ? (row ? 'one order: 8 cells' : 'all amounts: 16 cells') : '16 orders, 8 columns', step > 1 ? hue : c.text, row ? X(3) : X(WANT.col), LOW + (step > 1 ? 0.55 : 0), step > 1 ? (row ? Z(WANT.row) : Z(0)) : Z(ROWS) + 0.05, 0, step > 1 ? -26 : 22)
    if (step > 1) name(1, row ? 'a customer asks' : 'the CFO asks', c.text, -0.15, LOW, Z(ROWS) + 0.05, 0, 22)
  },
}))

import { BALANCE, columnSums, rowSums } from './v4data'
import { stepper } from './v4kit'

const LOW = -0.56, H = 0.3, W = 0.4, X = [-0.48, 0.1], Z = [-0.6, -0.02], SX = 0.7, SZ = 0.62
const say = (v: number) => (Math.abs(v - Math.round(v)) < 5e-4 ? String(Math.round(v)) : v.toFixed(3).replace(/0$/, ''))

/** The 2 x 2 table of the page as four columns. The flat posts beside it are the sums of its rows and columns. */
export const createBalanceScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.5, pitchRange: [0.05, 1.4], fit: [1.34, 1.1] },
  cells: [[4, 0.06], [4, 0.06]],
  names: ['', '', '', '', '', '', '', '', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.keys(BALANCE).map((k) => [k, []])),
  first: 'raw',
  tour: 2.6,
  speed: 5,
  place({ c, cells, mode, name }) {
    const m = BALANCE[mode]
    m.forEach((row, r) => row.forEach((v, k) => {
      const i = r * 2 + k, h = v * H
      cells[0].set(i, X[k], LOW + h / 2, Z[r], W, h, W, k ? c.amber : c.blue)
      name(i, say(v), c.text, X[k], LOW + h, Z[r], 0, -14)
    }))
    const sum = (i: number, v: number, x: number, z: number, w: number, d: number) => {
      const h = v * H, good = Math.abs(v - 1) < 5e-4
      cells[1].set(i, x, LOW + h / 2, z, w, h, d, good ? c.green : c.pink)
      name(4 + i, say(v), good ? c.green : c.pink, x, LOW + h, z, 0, -14)
    }
    rowSums(m).forEach((v, r) => sum(r, v, SX, Z[r], 0.06, W))
    columnSums(m).forEach((v, k) => sum(2 + k, v, X[k], SZ, W, 0.06))
    name(8, 'row sums', c.text, SX, LOW, Z[1], -16, 30)
    name(9, 'column sums', c.text, X[0], LOW, SZ, 30, 26)
  },
}))

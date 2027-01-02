import { balanced, columnSize, rowSize } from './v41data'
import { stepper } from './v4kit'

const LOW = -0.56, H = 0.62, W = 0.3, X = (k: number) => -0.5 + k * 0.5, Z = (r: number) => -0.62 + r * 0.44, SX = 0.62, SZ = 0.72
const TURNS: Record<string, number> = { start: 0, rows: 1, columns: 2, again: 3, many: 21 }
const say = (v: number) => (v < 0.095 ? v.toFixed(2) : v.toFixed(v > 5 ? 0 : 2))

/** Three tokens, two features. The flat posts at the edges are the typical sizes of the rows and columns. The goal is 1. */
export const createTableScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.66, pitchRange: [0.05, 1.4], fit: [1.38, 1.14] },
  cells: [[6, 0.06], [5, 0.06]],
  names: ['', '', '', '', '', 'is-focus', 'is-focus'],
  modes: { start: [], rows: [], columns: [], again: [], many: [] },
  first: 'start',
  tour: 2.4,
  speed: 5,
  place({ c, cells, mode, name }) {
    const m = balanced(TURNS[mode]), high = (v: number) => (mode === 'start' ? v * 0.13 : v * H)   // the first table is drawn at a smaller scale
    m.forEach((row, r) => row.forEach((v, k) => {
      const h = Math.max(0.012, high(v)); cells[0].set(r * 2 + k, X(k), LOW + h / 2, Z(r), W, h, W, k ? c.amber : c.blue)
    }))
    const edge = (i: number, v: number, x: number, z: number, w: number, d: number) => {
      const h = Math.max(0.012, high(v)), hue = Math.abs(v - 1) < 0.05 ? c.green : c.pink
      cells[1].set(i, x, LOW + h / 2, z, w, h, d, hue); name(i, say(v), hue, x, LOW + h, z, i < 3 ? 20 : 0, i < 3 ? 0 : -13)
    }
    rowSize(m).forEach((v, r) => edge(r, v, SX, Z(r), 0.06, W))
    columnSize(m).forEach((v, k) => edge(3 + k, v, X(k), SZ, W, 0.06))
    name(5, 'size of each row', c.text, SX, LOW, Z(2), -14, 32)
    name(6, 'size of each column', c.text, X(0), LOW, SZ, -6, 24)
  },
}))

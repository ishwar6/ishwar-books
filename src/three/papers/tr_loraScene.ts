import { range } from './sa_data'
import { cell, COL, ROW } from './tr_data'
import { stepper } from './v4kit'

const P = 0.27, LOW = -0.16, H = 0.62, X = (k: number) => 0.12 + (k - 1.5) * P, Z = (r: number) => 0.08 + (r - 1.5) * P
const bar = (v: number): [number, number] => { const h = Math.max(0.02, Math.abs(v) * H); return [LOW + (v < 0 ? -h / 2 : h / 2), h] }

/** One column times one row gives sixteen numbers. Every row of the table is the same shape, only larger, smaller or upside down. */
export const createLoraScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.5, pitch: 0.46, pitchRange: [0, 1.4], fit: [1.42, 1.24] },
  cells: [[16, 0.06], [4, 0.06], [4, 0.06], [1, 0.02]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: { zero: [1], one: [1, 0.9, 0.9, 0.9] },
  first: 'one',
  speed: 4,
  place({ c, cells, mode, step, dim, name }) {
    const zero = mode === 'zero'
    range(4).forEach((k) => { const [y, h] = bar(ROW[k]); cells[1].set(k, X(k), y, Z(-1.7), 0.18, h, 0.18, ROW[k] ? c.amber : dim(c.amber, 0.6)) })
    range(4).forEach((r) => { const [y, h] = bar(zero ? 0 : COL[r] / 2); cells[2].set(r, X(-1.9), y, Z(r), 0.18, h, 0.18, zero ? dim(c.violet, 0.6) : c.violet) })
    range(16).forEach((i) => {
      const r = Math.floor(i / 4), k = i % 4, v = zero || r > step - 1 + (step === 4 ? 1 : 0) ? 0 : cell(r, k), [y, h] = bar(v)
      cells[0].set(i, X(k), y, Z(r), 0.2, h, 0.2, v > 0 ? c.green : v < 0 ? c.pink : dim(c.muted, 0.45))
    })
    cells[3].set(0, X(1.5), LOW - 0.006, Z(1.5), P * 4.1, 0.008, P * 4.1, dim(c.muted, 0.75))
    name(0, 'A: 4 numbers', c.amber, X(3), LOW + 0.34, Z(-1.7), 0, -26)
    name(1, 'B: 4 numbers', c.violet, X(-1.9), LOW, Z(3), -10, 42)
    name(2, zero ? 'B × A is all zero' : 'B × A: 16 numbers', zero ? c.text : c.green, X(2), LOW, Z(3.9), 20, 58)
  },
}))

import { numbersOf, squeeze } from './v41data'
import { stepper } from './v4kit'

const N = 16, P = 0.17, H = 0.3, MID = -0.3
const X = (i: number) => (i - (N - 1) / 2) * P

/** 16 numbers as columns, up or down. Behind: as they are. In front: after the trip through 4 bits. */
export const createBitsScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.28, pitchRange: [-0.3, 1.3], fit: [1.5, 1.16] },
  cells: [[N, 0.1], [N, 0.1], [1, 0.02]],
  names: ['is-focus', 'is-focus', ''],
  modes: { before: [], after: [], big: [], bigafter: [] },
  first: 'before',
  tour: 2.6,
  speed: 5,
  place({ c, cells, mode, dim, name }) {
    const x = numbersOf(mode), y = squeeze(x), done = mode.endsWith('after'), big = mode.startsWith('big'), k = big ? 0.13 : H
    const bar = (g: number, i: number, v: number, z: number, hue: typeof c.blue) => { const h = Math.max(0.012, Math.abs(v) * k); cells[g].set(i, X(i), MID + (Math.sign(v) * h) / 2, z, 0.11, h, 0.11, hue) }
    x.forEach((v, i) => bar(0, i, v, done ? -0.2 : 0, done ? dim(c.blue, 0.55) : big && i === 3 ? c.pink : c.blue))
    if (done) y.forEach((v, i) => bar(1, i, v, 0.16, v === 0 ? c.pink : c.green)); else x.forEach((_, i) => cells[1].hide(i))
    cells[2].set(0, 0, MID, 0, N * P + 0.1, 0.008, 0.7, dim(c.muted, 0.6))
    name(0, done ? 'as it was' : '16 numbers', c.blue, X(N - 1), MID, -0.2, 0, -66)
    if (done) name(1, 'read back', c.green, X(1), MID, 0.4, 0, 62)
    if (big) name(2, '10', c.pink, X(3), MID + 10 * k, done ? -0.2 : 0, 0, -14)
  },
}))

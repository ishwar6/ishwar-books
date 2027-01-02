import { BLOCK, EVERYTHING, HOPS, range, readSoFar } from './sa_data'
import { Rods } from './rods'
import { stepper, waits } from './v4kit'

const ALL = Math.round(EVERYTHING / BLOCK), WX = 0.98, WY = -0.5, B = 0.1, IN = 4
const AT: [number, number, number][] = [[-1.34, 0.86, 0.2], [-0.84, 0.2, -0.3], [-0.24, 0.74, 0.2], [0.24, -0.16, -0.35]]
/** Cards whose IDs appear on the way and that nobody opens. Each one hangs on card number `on`. */
const SIDE: [number, number, number, number][] = [[1, -1.28, -0.08, -0.62], [1, -1.02, -0.42, 0.06], [1, -0.5, -0.38, -0.66], [3, -0.24, -0.6, 0.1], [3, 0.22, -0.66, -0.12], [3, 0.5, -0.3, -0.8]]

/** A net of cards. The walk opens four of them, one after the other, and blocks of 100 tokens arrive in the window. */
export const createRecallScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.16, pitch: 0.24, pitchRange: [-0.2, 1.2], fit: [1.84, 1.16] },
    cells: [[4, 0.06], [SIDE.length, 0.06], [ALL, 0.08], [1, 0.04]],
    names: ['is-focus', 'is-focus', 'is-focus', 'is-focus', 'is-focus'],
    modes: { walk: waits(4, 1.3), cut: waits(3, 1.3), all: [1, 1.2] },
    first: 'walk',
    speed: 5,
    build(root) { rods = new Rods(root, 3 + SIDE.length) },
    place({ c, cells, mode, step, dim, name }) {
      const all = mode === 'all' && step > 0, open = all ? 4 : mode === 'all' ? 0 : step, tokens = all ? EVERYTHING : readSoFar(open)
      AT.forEach((p, i) => {
        const on = i < open, hue = i % 2 ? c.green : i ? c.amber : c.blue
        cells[0].set(i, ...p, on ? 0.34 : 0.24, on ? 0.24 : 0.17, 0.04, on ? hue : dim(hue, 0.6))
        name(i, HOPS[i][0], on ? hue : c.muted, p[0], p[1], p[2], 0, -32)
      })
      SIDE.forEach(([on, x, y, z], i) => {
        const seen = on < open
        cells[1].set(i, x, y, z, 0.15, 0.11, 0.03, all ? c.violet : dim(c.muted, seen ? 0.25 : 0.65))
        rods.set(3 + i, AT[on], [x, y, z], 0.006, dim(c.muted, seen ? 0.3 : 0.7))
      })
      range(3).forEach((i) => (mode === 'cut' && i === 2 ? rods.hide(i) : rods.set(i, AT[i], AT[i + 1], i + 1 < open ? 0.018 : 0.01, i + 1 < open ? c.amber : i < open ? c.text : dim(c.muted, 0.5))))
      const n = Math.round(tokens / BLOCK)
      range(ALL).forEach((i) => {
        if (i >= n) { cells[2].hide(i); return }
        cells[2].set(i, WX + ((i % IN) - (IN - 1) / 2) * B * 1.08, WY + B * (0.6 + Math.floor(i / (IN * IN)) * 1.04), (Math.floor(i / IN) % IN - (IN - 1) / 2) * B * 1.08, B, B, B, all ? c.pink : c.blue)
      })
      cells[3].set(0, WX, WY - 0.03, 0, 0.56, 0.04, 0.56, dim(c.text, 0.5))
      name(4, `window: ${tokens.toLocaleString('en-US')} tokens`, all ? c.pink : c.text, WX, WY, 0.28, -14, 28)
    },
  }
})

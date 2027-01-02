import { range } from './sa_data'
import { stepper, waits } from './v4kit'
import { CARDS, FRAME, FRAMES, moved, WEIGHTS } from './wr_data'

const N = 50, LOW = -0.5, B = 0.115, P = 0.125, FLY = 42, WIDE = 1.5

/** The weights stay in the warehouse. A copy of each box goes through the door for every token, and the door is as wide as the bandwidth. */
export const createDoorScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.46, pitch: 0.5, pitchRange: [0.1, 1.4], fit: [1.66, 1.2] },
  cells: [[N, 0.1], [FLY, 0.14], [3, 0.03], [1, 0.05], [16, 0.12]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.keys(CARDS).map((k) => [k, waits(FRAMES, 0.5)])),
  first: 'r90',
  speed: 9,
  place({ c, cells, mode, step, dim, name }) {
    const gb = moved(mode, step * FRAME), tokens = Math.floor(gb / WEIGHTS), part = gb / WEIGHTS - tokens, gap = (CARDS[mode].speed / 1792) * 1.3, lanes = Math.max(1, Math.round(gap / 0.19))
    range(N).forEach((i) => {
      const read = step > 0 && i < part * N
      cells[0].set(i, -1.3 + (i % 5) * P, LOW + B / 2 + Math.floor(i / 25) * P, (Math.floor(i / 5) % 5 - 2) * P * 1.9, B, B, B * 1.7, read ? c.blue : dim(c.blue, 0.5))
    })
    // what flies now: one box for each lane and place. They move on by one place at each step
    range(FLY).forEach((i) => {
      const lane = i % 7, slot = Math.floor(i / 7)
      if (!step || lane >= lanes) { cells[1].hide(i); return }
      const x = -0.5 + ((slot + step) % 6) * 0.24, wrap = (slot + step) % 6 === 0
      if (wrap) cells[1].hide(i); else cells[1].set(i, x, LOW + 0.1, (lane - (lanes - 1) / 2) * 0.19, 0.1, 0.1, 0.1, c.amber)
    })
    const side = (WIDE - gap) / 2, dark = dim(c.text, 0.35)
    cells[2].set(0, 0, LOW + 0.26, -(gap + side) / 2, 0.07, 0.52, side, dark)
    cells[2].set(1, 0, LOW + 0.26, (gap + side) / 2, 0.07, 0.52, side, dark)
    cells[2].set(2, 0, LOW + 0.55, 0, 0.07, 0.07, WIDE, dark)
    cells[3].set(0, 1.12, LOW + 0.02, 0, 0.5, 0.06, 0.9, c.green)
    range(16).forEach((i) => (i < tokens ? cells[4].set(i, 1.0 + (i % 2) * 0.2, LOW + 0.12 + Math.floor(i / 8) * 0.13, (Math.floor(i / 2) % 4 - 1.5) * 0.2, 0.15, 0.1, 0.15, c.pink) : cells[4].hide(i)))
    name(0, 'VRAM: 5 GB', c.blue, -1.05, LOW + 0.26, -0.5, 0, -22)
    name(1, `door: ${CARDS[mode].speed.toLocaleString('en-US')} GB/s`, c.amber, 0, LOW, 0.75, -10, 26)
    name(2, `${step * FRAME} ms: ${tokens} ${tokens === 1 ? 'token' : 'tokens'}`, c.pink, 1.12, LOW + 0.3, -0.45, 0, -24)
  },
}))

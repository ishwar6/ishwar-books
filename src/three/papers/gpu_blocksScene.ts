import { BLOCKS, CHIPS, rounds } from './gpu_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const SIDE = 32, P = 0.056, LOW = -0.3, OX = -0.42

/** One launch of 1,024 blocks. In each round every SM takes one block, so a chip with more SMs needs fewer rounds. */
export const createBlocksScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.42, pitch: 0.7, pitchRange: [0.1, 1.45], fit: [1.95, 1.5] },
  cells: [[BLOCKS, 0.12], [148, 0.1]],
  names: ['is-focus', 'is-focus'],
  modes: { laptop: waits(rounds('laptop') + 1, 0.17), server: waits(rounds('server') + 1, 1) },
  first: 'laptop',
  speed: 10,
  place({ c, cells, mode, step, dim, name }) {
    const sm = CHIPS[mode], from = (step - 1) * sm, to = step * sm
    range(BLOCKS).forEach((i) => {
      const run = step > 0 && i >= from && i < to, done = i < from, h = run ? 0.2 : 0.04
      cells[0].set(i, OX + ((i % SIDE) - 15.5) * P, LOW + h / 2, (Math.floor(i / SIDE) - 15.5) * P, 0.046, h, 0.046, run ? c.amber : done ? c.green : dim(c.muted, 0.5))
    })
    range(148).forEach((i) => (i < sm ? cells[1].set(i, 0.86 + (i % 6) * 0.1, LOW + 0.04, (Math.floor(i / 6) - 12) * 0.075, 0.085, 0.07, 0.06, step > 0 && from + i < BLOCKS ? c.amber : c.violet) : cells[1].hide(i)))
    name(0, `round ${Math.min(step, rounds(mode))}: ${Math.min(BLOCKS, Math.max(0, from)).toLocaleString('en-US')} done`, c.green, OX, LOW, 0.95, 0, 20)
    name(1, `${sm} SMs`, c.violet, 1.1, LOW + 0.1, -0.95, 0, -22)
  },
}))

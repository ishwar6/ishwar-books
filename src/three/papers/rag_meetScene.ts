import { ASKS, BEST, WORDS } from './rag_data'
import { Rods } from './rods'
import { range } from './sa_data'
import { stepper } from './v4kit'

const Y = [0.62, -0.5], QX = (i: number) => (i - (ASKS - 1) / 2) * 0.27, DX = (i: number) => (i - (WORDS - 1) / 2) * 0.22, LINKS = ASKS * WORDS

/** Words of a question above, words of a chunk below. The three designs differ in who may look at whom. */
export const createMeetScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.18, pitchRange: [-0.2, 1.2], fit: [1.56, 1.06] },
    cells: [[ASKS, 0.14], [WORDS, 0.14], [2, 0.5]],
    names: ['is-focus', 'is-focus', 'is-focus'],
    modes: { one: [1, 1.4], late: [1, 1.4], cross: [1, 1.4] },
    first: 'one',
    build(root) { rods = new Rods(root, LINKS) },
    place({ c, cells, mode, step, dim, name }) {
      const q = (i: number) => [QX(i), Y[0], 0], d = (i: number) => [DX(i), Y[1], 0]
      range(ASKS).forEach((i) => cells[0].set(i, QX(i), Y[0], 0, 0.2, 0.13, 0.2, c.blue))
      range(WORDS).forEach((i) => cells[1].set(i, DX(i), Y[1], 0, 0.17, 0.13, 0.2, mode === 'late' && step > 1 && BEST.includes(i) ? c.amber : c.green))
      let n = 0
      if (mode === 'one') {
        const a = [0, 0.24, 0], b = [0, -0.14, 0]
        if (step) { range(ASKS).forEach((i) => rods.set(n++, q(i), a, 0.008, dim(c.blue, 0.3))); range(WORDS).forEach((i) => rods.set(n++, d(i), b, 0.008, dim(c.green, 0.3))) }
        if (step > 1) rods.set(n++, a, b, 0.024, c.amber)
        step ? cells[2].set(0, 0, 0.24, 0, 0.16, 0.16, 0.16, c.blue) : cells[2].hide(0)
        step ? cells[2].set(1, 0, -0.14, 0, 0.16, 0.16, 0.16, c.green) : cells[2].hide(1)
      } else {
        cells[2].hide(0); cells[2].hide(1)
        if (step) range(ASKS).forEach((i) => range(WORDS).forEach((j) => {
          const best = BEST[i] === j
          if (mode === 'cross') rods.set(n++, q(i), d(j), 0.006, step > 1 ? c.amber : dim(c.amber, 0.5))
          else if (step === 1) rods.set(n++, q(i), d(j), 0.003, dim(c.muted, 0.5))
          else if (best) rods.set(n++, q(i), d(j), 0.018, c.amber)
        }))
      }
      const links = mode === 'one' ? '1 comparison' : mode === 'late' ? '6 best matches' : '72 pairs'
      while (n < LINKS) rods.hide(n++)
      name(0, 'question', c.blue, 0, Y[0], 0, 0, -26)
      name(1, 'chunk', c.green, -0.9, Y[1], 0.1, 0, 28)
      if (step > 1) name(2, links, c.amber, 0.86, 0.16, 0, 14, 0)
    },
  }
})

import { PILE, RAM } from './rag_data'
import { range } from './sa_data'
import { stepper } from './v4kit'

const LOW = -0.5, B = 0.145, P = 0.155, RX = 0.66, KX = -0.72
const seat = (x: number, i: number): [number, number, number] => [x + ((i % 5) - 2) * P, LOW + B / 2 + Math.floor(i / 25) * P, (Math.floor(i / 5) % 5 - 2) * P]

/** Ninety-three blocks of 100 GB. A small copy of each vector stays in memory, and the originals move to the disk. */
export const createRamScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.46, pitchRange: [0.05, 1.4], fit: [1.56, 1.12] },
  cells: [[PILE, 0.1], [Math.round(RAM.int8 / 100), 0.1], [2, 0.03]],
  names: ['is-focus', 'is-focus'],
  modes: { full: [1], int8: [1, 1.5], bin: [1, 1.5] },
  first: 'full',
  speed: 4,
  place({ c, cells, mode, step, dim, name }) {
    const small = mode !== 'full', copy = small && step ? Math.round(RAM[mode] / 100) : 0, moved = small && step > 1
    range(PILE).forEach((i) => cells[0].set(i, ...seat(moved ? KX : RX + (copy ? 0 : 0), i), B, B, B, moved ? dim(c.blue, 0.4) : mode === 'full' ? c.pink : c.blue))
    range(Math.round(RAM.int8 / 100)).forEach((i) => {
      if (i >= copy) { cells[1].hide(i); return }
      const [x, y, z] = seat(RX, i)
      cells[1].set(i, x, moved ? y : y + 0.8, z, B, B, B, c.green)
    })
    cells[2].set(0, RX, LOW - 0.02, 0, 0.94, 0.03, 0.94, dim(c.text, 0.55))
    cells[2].set(1, KX, LOW - 0.02, 0, 0.94, 0.03, 0.94, dim(c.muted, 0.6))
    const gb = moved || mode === 'full' ? RAM[mode] : RAM.full
    name(0, `memory: ${Math.round(gb).toLocaleString('en-US')} GB`, moved ? c.green : c.pink, RX, LOW + (moved ? (copy > 25 ? 0.4 : 0.22) : copy ? 1.1 : 0.7), -0.3, -14, -24)
    name(1, moved ? 'disk: the originals' : 'disk: empty', c.muted, KX, LOW, 0.5, 0, 24)
  },
}))

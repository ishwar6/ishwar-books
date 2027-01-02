import { binOf, WRONG } from './ag_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const LOW = -0.56, R = 0.82, T = 0.034, TURNS = 10, W = 0.3
const spot = (k: number, all: number): [number, number] => { const a = ((k + 0.5) / all) * Math.PI * 2; return [Math.sin(a) * R, Math.cos(a) * R * 0.8] }

/** One hundred answers as coins on a round table. The highest pile wins the vote, right or wrong. */
export const createVoteScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.2, pitch: 0.5, pitchRange: [0.1, 1.4], fit: [1.36, 1.24] },
  cells: [[100, 0.3], [6, 0.05]],
  names: ['is-focus', 'is-focus'],
  modes: { m1: waits(TURNS, 0.3), m2: waits(TURNS, 0.3), m5: waits(TURNS, 0.3) },
  first: 'm1',
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    const { m } = WRONG[mode], pile = Array<number>(m + 1).fill(0), full = Array<number>(m + 1).fill(0)
    range(100).forEach((i) => full[binOf(mode, i)]++)
    range(100).forEach((k) => {
      const i = (k * 37) % 100, bin = binOf(mode, i), [x, z] = spot(bin, m + 1)
      if (k >= step * (100 / TURNS)) { cells[0].hide(k); return }
      cells[0].set(k, x, LOW + 0.03 + (pile[bin]++ + 0.5) * T * (m === 1 ? 0.62 : 0.8), z, W, T * 0.55, W, bin ? dim(c.pink, 0.12 * ((bin - 1) % 3)) : c.green)
    })
    range(6).forEach((b) => { if (b > m) { cells[1].hide(b); return } const [x, z] = spot(b, m + 1); cells[1].set(b, x, LOW, z, W + 0.1, 0.03, W + 0.1, dim(c.muted, 0.5)) })
    const [x, z] = spot(0, m + 1), best = m, [u, v] = spot(best, m + 1), t = T * (m === 1 ? 0.62 : 0.8)
    name(0, `right: ${pile[0]}`, c.green, x, LOW + 0.05 + pile[0] * t, z, 14, -20)
    name(1, `${m > 1 ? 'each wrong one' : 'wrong'}: ${pile[best]}`, c.pink, u, LOW + 0.05 + pile[best] * t, v, -14, -20)
  },
}))

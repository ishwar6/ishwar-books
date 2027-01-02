import { TILES, WALKS } from './v41data'
import { stepper, waits } from './v4kit'

const P = 0.27, D = 0.26, LOW = -0.3, ROWS = 6
const X = (t: number) => (t - (TILES - 1) / 2) * P, Z = (r: number) => (r < 4 ? r - 2.1 : r === 4 ? -3.4 : 2.9) * D

/** Four streams in tiles. Behind them the result of the last block, in front the input of the next one. A gate walks over the tiles. */
export const createStreamScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.36, pitch: 0.62, pitchRange: [0.1, 1.45], fit: [1.5, 1.12] },
  cells: [[ROWS * TILES, 0.12], [3, 0.1]],
  names: ['', '', '', 'is-focus'],
  modes: { v4: waits(WALKS.v4.length * TILES, 0.2), v41: waits(TILES, 0.34) },
  first: 'v4',
  tour: 2.4,
  speed: 11,
  place({ c, cells, mode, step, dim, name }) {
    const all = WALKS[mode], end = step >= all.length * TILES, n = end ? all.length - 1 : Math.floor(step / TILES), w = all[n], now = end ? TILES : step % TILES
    for (let r = 0; r < ROWS; r++) for (let t = 0; t < TILES; t++) {
      const here = !end && t === now, used = w.read.includes(r), made = w.write.includes(r), past = t < now
      const before = all.slice(0, n).some((q) => q.write.includes(r)), hue = (past && made) || (!past && before) ? c.green : r === 4 ? c.violet : r === 5 ? c.muted : c.blue
      const empty = r === 5 && !((past && made) || before), h = empty ? 0.03 : here && used ? 0.24 : 0.12
      cells[0].set(r * TILES + t, X(t), LOW + h / 2, Z(r), P * 0.84, h, D * 0.8, here && used ? c.amber : empty ? dim(c.muted, 0.6) : hue)
    }
    const x = X(0) + (end ? TILES - 0.3 : now) * P, hue = end ? dim(c.muted, 0.4) : c.pink, z0 = Z(4) - 0.2, z1 = Z(5) + 0.2
    cells[1].set(0, x, LOW + 0.24, z0, 0.04, 0.52, 0.04, hue)
    cells[1].set(1, x, LOW + 0.24, z1, 0.04, 0.52, 0.04, hue)
    cells[1].set(2, x, LOW + 0.5, (z0 + z1) / 2, 0.04, 0.04, z1 - z0, hue)
    name(0, 'last result', c.violet, X(0), LOW, Z(4), -4, -20)
    name(1, '4 streams', c.blue, X(0), LOW, Z(1.5), -36, 12)
    name(2, 'next input', c.muted, X(2), LOW, Z(5), 0, 24)
    name(3, end ? 'done' : all.length > 1 ? `walk ${n + 1}: ${w.name}` : 'one walk', end ? c.green : c.pink, x, LOW + 0.5, z0, 0, -22)
  },
}))

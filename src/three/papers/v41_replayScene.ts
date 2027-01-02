import { REPLAY, sees, width } from './v41data'
import { stepper, waits } from './v4kit'

const { layers: L, window: W } = REPLAY, T = L * W, P = 0.107, D = 0.26, LOW = -0.36
const X = (t: number) => (t - (T - 1) / 2) * P, Z = (l: number) => ((L - 1) / 2 - l) * D

/** Old tokens from left to right, layers from front to back. A post is a token that must pass this layer again. Its height is how much of its window it sees. */
export const createReplayScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.6, pitchRange: [0.1, 1.45], fit: [1.5, 1.08] },
  cells: [[T * L, 0.12]],
  names: ['', '', 'is-focus', ''],
  modes: { exact: waits(L, 0.55), bounded: waits(L, 0.55) },
  first: 'exact',
  tour: 2.6,
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    for (let l = 0; l < L; l++) for (let t = 0; t < T; t++) {
      const i = l * T + t, w = width(mode, l), on = t >= T - w && l < step, see = mode === 'exact' ? W : sees(t - (T - w) + 1), h = on ? 0.085 * see : 0.02
      cells[0].set(i, X(t), LOW + h / 2, Z(l), P * 0.74, h, D * 0.6, on ? (see < W ? c.amber : c.blue) : dim(c.muted, 0.72))
    }
    name(0, 'layer 1', c.muted, X(0), LOW, Z(0), -8, 20)
    name(1, 'layer 6', c.muted, X(0), LOW, Z(L - 1), -14, -18)
    name(2, mode === 'exact' ? 'the staircase' : 'the band', c.blue, X(mode === 'exact' ? 11 : T - 3), LOW + 0.34, Z(mode === 'exact' ? 2 : L - 1), 0, -26)
    name(3, 'old tokens, newest at the right', c.text, X(9), LOW, Z(0), 0, 34)
  },
}))

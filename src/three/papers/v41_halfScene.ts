import { at, HALF, works } from './v41data'
import { stepper, waits } from './v4kit'

const { tokens: T, layers: L } = HALF, P = 0.19, LOW = -0.86, GAP = 0.16
const X = (t: number) => (t - T / 2) * P + (t === T ? 0.1 : 0), Y = (l: number) => LOW + l * P + (l >= L / 2 ? GAP : 0)

/** 12 tokens pass 8 layers. Between the halves lies the list that the upper layers read. */
export const createHalfScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.34, pitch: 0.2, pitchRange: [-0.2, 1.2], fit: [1.5, 1.12] },
  cells: [[(T + 1) * L, 0.16], [T + 1, 0.1]],
  names: ['', '', 'is-focus', ''],
  modes: { usual: waits(L, 0.5), ced: waits(L, 0.5), write: waits(L * 2, 0.3) },
  first: 'usual',
  tour: 2.2,
  speed: 8,
  place({ c, cells, mode, step, dim, name }) {
    for (let t = 0; t <= T; t++) for (let l = 0; l < L; l++) {
      const i = t * L + l, yes = works(mode, t, l)
      if (t === T && mode !== 'write') { cells[0].hide(i); continue }
      const done = yes && at(mode, t, l) < step, s = yes ? (done ? 0.145 : 0.07) : 0.045, hue = t === T ? c.pink : l < L / 2 ? c.blue : c.violet
      cells[0].set(i, X(t), Y(l), 0, s, s, s, done ? hue : dim(c.muted, yes ? 0.3 : 0.75))
    }
    for (let t = 0; t <= T; t++) {
      const ready = mode !== 'usual' && (t < T ? step >= L / 2 : mode === 'write' && step >= L + L / 2)
      if (ready) cells[1].set(t, X(t), Y(L / 2) - (P + GAP) / 2, 0, 0.15, 0.05, 0.3, c.green); else cells[1].hide(t)
    }
    name(0, 'upper half', c.violet, X(0), Y(L - 1), 0, 6, -24)
    name(1, 'lower half', c.blue, X(0), Y(0), 0, 6, 26)
    if (mode !== 'usual' && step >= L / 2) name(2, 'the list', c.green, X(3), Y(L / 2) - (P + GAP) / 2, 0.15, 0, 0)
    if (mode === 'write') name(3, 'written', c.pink, X(T), Y(L - 1), 0, -4, -24)
  },
}))

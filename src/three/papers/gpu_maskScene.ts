import { LANES, PATH, takesA, turnOf } from './gpu_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const LOW = -0.35, P = 0.27, X = (i: number) => ((i % 8) - 3.5) * P - 0.12, Z = (i: number) => (Math.floor(i / 8) - 1.5) * 0.3

/** The 32 threads of a warp. On a branch they take turns: while one group works, the other one is switched off. */
export const createMaskScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.66, pitchRange: [0.1, 1.45], fit: [1.66, 1.2] },
  cells: [[LANES, 0.14], [LANES, 0.05], [PATH * 2, 0.1]],
  names: ['is-focus', 'is-focus'],
  modes: { same: waits(PATH + 1, 0.9), split: waits(2 * PATH + 1, 0.9) },
  first: 'split',
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    const turn = turnOf(mode, step), split = mode === 'split', cost = Math.min(step, split ? 2 * PATH : PATH)
    range(LANES).forEach((i) => {
      const a = !split || takesA(i), hue = a ? c.blue : c.amber, on = turn === (a ? 'a' : 'b'), h = on ? 0.34 : 0.1
      const done = a ? Math.min(step, PATH) : Math.max(0, Math.min(step - PATH, PATH))
      cells[0].set(i, X(i), LOW + 0.03 + h / 2, Z(i), 0.17, h, 0.17, on ? hue : dim(hue, done === PATH ? 0.35 : 0.68))
      cells[1].set(i, X(i), LOW, Z(i), 0.23, 0.03, 0.23, dim(c.muted, 0.6))
    })
    range(PATH * 2).forEach((i) => (i < cost ? cells[2].set(i, 1.16, LOW + 0.06 + i * 0.13, -0.2, 0.3, 0.11, 0.3, i < PATH ? c.blue : c.amber) : cells[2].hide(i)))
    name(0, turn === 'start' ? 'one warp, 32 threads' : turn === 'end' ? 'together again' : !split ? 'all 32 work' : turn === 'a' ? '11 work, 21 wait' : '21 work, 11 wait', turn === 'b' ? c.amber : turn === 'a' ? c.blue : c.text, -0.12, LOW, 0.62, 0, 26)
    name(1, `time: ${cost}`, c.text, 1.16, LOW + 0.06 + cost * 0.13, -0.2, 0, -22)
  },
}))

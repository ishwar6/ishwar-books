import { alive, CHANCE, CHECKED } from './v41data'
import { stepper } from './v4kit'

const LOW = -0.56, X = (g: number) => -0.5 + g * 0.34, Z = (k: number) => (k - 1) * 0.56

/** Five guesses for each of three texts. The height is the chance that a guess is still alive. Checked guesses stand, the others lie flat. */
export const createDraftScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.48, pitch: 0.42, pitchRange: [0.05, 1.4], fit: [1.6, 1.16] },
  cells: [[15, 0.08], [15, 0.08]],
  names: ['is-focus', 'is-focus', 'is-focus', ''],
  modes: { quiet: [], busy: [], very: [] },
  first: 'quiet',
  tour: 2.6,
  speed: 5,
  place({ c, cells, mode, dim, name }) {
    const hue = [c.green, c.blue, c.violet]
    CHANCE.forEach(([n, p], k) => {
      alive(p).forEach((v, g) => {
        const i = k * 5 + g, on = g < CHECKED[mode][k], h = on ? v : 0.03
        cells[0].set(i, X(g), LOW + h / 2, Z(k), 0.24, h, 0.26, on ? hue[k] : dim(c.muted, 0.45))
        if (on) cells[1].hide(i); else cells[1].set(i, X(g), LOW + v, Z(k), 0.24, 0.012, 0.26, dim(hue[k], 0.6))
      })
      name(k, `${n}: ${CHECKED[mode][k]}`, hue[k], X(0) - 0.34, LOW, Z(k), -14, 0)
    })
    name(3, 'guess 1 to 5', c.muted, X(2), LOW, Z(2) + 0.2, 0, 26)
  },
}))

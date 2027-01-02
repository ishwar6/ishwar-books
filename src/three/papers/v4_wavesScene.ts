import { WAVES, wavePlan } from './v4data'
import { stepper, waits } from './v4kit'

const LOW = -0.3, SIDE = 0.5, LINK = [0, 0.56], CHIP = [0, -0.56], LEFT = -1.05, RIGHT = 1.05
const PLANS = Object.fromEntries(Object.entries(WAVES).map(([m, k]) => [m, wavePlan(k)]))

/** The tokens of one layer, cut into waves. Each wave crosses the network, is computed on the chip, and crosses the network again. */
export const createWavesScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.24, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.66, 1.14] },
  cells: [[32, 0.1], [2, 0.05]],
  names: ['is-focus', 'is-focus', '', ''],
  modes: Object.fromEntries(Object.entries(PLANS).map(([m, p]) => [m, waits(Math.ceil(p.total), 0.08)])),
  first: 'w1',
  tour: 1.6,
  speed: 12,
  place({ c, cells, mode, step, dim, name }) {
    const k = WAVES[mode], { log } = PLANS[mode], s = SIDE / Math.cbrt(k), row = Math.ceil(Math.cbrt(k)), g = s * 1.14
    const end = step >= Math.ceil(PLANS[mode].total)
    let link = false, chip = false
    const pile = (i: number, x: number) => { const a = i % row, b = Math.floor(i / row) % row, h = Math.floor(i / (row * row)); return [x + (a - (Math.min(row, k) - 1) / 2) * g, LOW + 0.03 + s / 2 + h * g, (b - (Math.min(row, Math.ceil(k / row)) - 1) / 2) * g] as const }
    for (let i = 0; i < 32; i++) {
      if (i >= k) { cells[0].hide(i); continue }
      const [a, b, d, e, f, z] = log[i], y = LOW + 0.03 + s / 2
      const on = (at: number[], lag: number) => [at[0] + lag, y, at[1]] as const
      let p = pile(i, LEFT), hue = c.text
      if (step >= z) { p = pile(i, RIGHT); hue = c.green }
      else if (step >= f) { p = on(LINK, 0.25); hue = c.green; link = true }
      else if (step >= e) { p = on(CHIP, 0.32 + s * 0.5); hue = c.green }
      else if (step >= d) { p = on(CHIP, 0); hue = c.amber; chip = true }
      else if (step >= b) { p = on(CHIP, -0.32 - s * 0.5); hue = c.blue }
      else if (step >= a) { p = on(LINK, -0.25); hue = c.blue; link = true }
      cells[0].set(i, ...p, s, s, s, hue)
    }
    cells[1].set(0, LINK[0], LOW, LINK[1], 1.1, 0.03, 0.56, link ? c.blue : dim(c.muted, 0.7))
    cells[1].set(1, CHIP[0], LOW, CHIP[1], 0.62, 0.03, 0.56, chip ? c.amber : dim(c.muted, 0.7))
    name(0, link ? 'network: busy' : end ? 'network' : 'network: waits', link ? c.blue : c.muted, LINK[0], LOW, LINK[1] + 0.28, 0, 24)
    name(1, chip ? 'chip: busy' : end ? 'chip' : 'chip: waits', chip ? c.amber : c.muted, CHIP[0], LOW + SIDE, CHIP[1], 0, -28)
    name(2, 'to do', c.text, LEFT, LOW, 0.3, 0, 22)
    name(3, 'done', c.green, RIGHT, LOW, 0.3, 0, 22)
  },
}))

import { CHAINS, CYCLES, DEEP, PIPES, starts } from './gpu_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const MOST = 60, LOW = -0.4, X = (stage: number) => -0.62 + stage * 0.44, Z = (p: number) => (p - 1.5) * 0.34, S = 0.17

/** Four pipes with three stages. One long chain leaves most places empty, and twelve chains fill all of them. */
export const createPipesScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.36, pitch: 0.56, pitchRange: [0.1, 1.4], fit: [1.58, 1.12] },
  cells: [[MOST, 0.12], [PIPES * DEEP, 0.04]],
  names: ['is-focus', 'is-focus', ''],
  modes: Object.fromEntries(Object.keys(CHAINS).map((k) => [k, waits(CYCLES, 0.62)])),
  first: 'c1',
  speed: 8,
  place({ c, cells, mode, step, dim, name }) {
    const chains = CHAINS[mode], hues = [c.amber, c.blue, c.violet, c.pink]
    range(PIPES * DEEP).forEach((i) => cells[1].set(i, X(Math.floor(i / PIPES)), LOW, Z(i % PIPES), 0.38, 0.04, 0.28, dim(c.muted, 0.55)))
    let done = 0
    range(MOST).forEach((i) => {
      const stage = step - 1 - starts(chains, i), pipe = (i % chains) % PIPES, hue = hues[(i % chains) % 4]
      if (stage < 0) cells[0].hide(i)
      else if (stage < DEEP) cells[0].set(i, X(stage), LOW + 0.02 + S / 2, Z(pipe), S, S, S, hue)
      else { const k = done++; cells[0].set(i, 1.0 + (k % 4) * 0.13, LOW + 0.05 + Math.floor(k / 20) * 0.12, (Math.floor(k / 4) % 5 - 2) * 0.13, 0.1, 0.1, 0.1, c.green) }
    })
    name(0, `cycle ${step}`, c.text, X(0), LOW + 0.3, Z(0), 0, -28)
    name(1, `${done} finished`, c.green, 1.2, LOW + 0.4, -0.3, -10, -20)
    name(2, '4 pipes, 3 cycles each', c.text, X(1), LOW, Z(3) + 0.14, 0, 20)
  },
}))

import { CUTS, range, REREAD } from './sa_data'
import { stepper, waits } from './v4kit'

const N = REREAD.steps, W = 2.7 / N, LOW = -0.72, H = 1.5 / (REREAD.fixed + N * REREAD.grow), SHOWN = 8

/** One thin wall for each of 200 model calls, as high as the text it reads. A cut lets the wall start low again. */
export const createRereadScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.42, pitch: 0.34, pitchRange: [0, 1.3], fit: [1.72, 1.12] },
  cells: [[N, 0.02], [N, 0.02]],
  names: ['is-focus', ''],
  modes: Object.fromEntries(Object.keys(CUTS).map((k) => [k, waits(SHOWN, 0.28)])),
  first: 'k1',
  keep: true,
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const k = CUTS[mode], long = N / k
    range(N).forEach((i) => {
      if (i >= (step * N) / SHOWN) { cells[0].hide(i); cells[1].hide(i); return }
      const part = Math.floor(i / long), x = (i - (N - 1) / 2) * W, z = (part - (k - 1) / 2) * -0.1, base = REREAD.fixed * H, grown = (i % long) * REREAD.grow * H
      cells[0].set(i, x, LOW + base / 2, z, W * 0.94, base, 0.34, c.violet)
      if (grown) cells[1].set(i, x, LOW + base + grown / 2, z, W * 0.94, grown, 0.34, part % 2 ? dim(c.blue, 0.35) : c.blue); else cells[1].hide(i)
    })
    const last = (REREAD.fixed + (long - 1) * REREAD.grow) * H
    if (step === SHOWN) name(0, `the last call reads ${Math.round((REREAD.fixed + (long - 1) * REREAD.grow) / 1000)},000 tokens`, c.blue, 1.35, LOW + last, (k - 1) * -0.05, -84, -22)
    name(1, '200 calls, from left to right', c.text, 0, LOW, 0.3 + k * 0.05, 0, 20)
  },
}))

import { BEAD, chunks, CUTTERS, FACT, TEXT, whole } from './rag_data'
import { range } from './sa_data'
import { stepper } from './v4kit'

const N = TEXT / BEAD, W = 2.8 / N, X = (t: number) => (t / TEXT - 0.5) * 2.8, TOP = 0.5, MOST = 12, LOW = -0.32, EXTRA = 12

/** A ribbon of text above, and the chunks that are cut from it below. The orange fact must arrive in one piece. */
export const createOverlapScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.34, pitchRange: [0, 1.4], fit: [1.66, 1.1] },
  cells: [[N, 0.15], [N + EXTRA, 0.15], [MOST, 0.05]],
  names: ['is-focus', 'is-focus'],
  modes: { none: [1.2, 1.4], over: [1.2, 1.4], small: [1.2, 1.4] },
  first: 'none',
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const all = chunks(mode), fact = (i: number) => i * BEAD >= FACT[0] && i * BEAD < FACT[1], hue = [c.blue, c.violet]
    range(N).forEach((i) => cells[0].set(i, X((i + 0.5) * BEAD), TOP, -0.3, W * 0.86, 0.09, 0.2, fact(i) ? c.amber : dim(c.text, 0.45)))
    let n = 0
    all.forEach(([a, b], k) => {
      const row = CUTTERS[mode].size > 100 ? k : k % 4, z = -0.1 + row * 0.24, y = LOW - row * 0.05, full = whole([a, b]), cut = !full && a < FACT[1] && b > FACT[0]
      for (let t = a; t < b; t += BEAD) {
        const i = t / BEAD
        if (step) cells[1].set(n, X(t + BEAD / 2), y, z, W * 0.86, 0.09, 0.13, fact(i) ? c.amber : hue[k % 2]); else cells[1].set(n, X(t + BEAD / 2), TOP - 0.02, -0.3, W * 0.8, 0.07, 0.13, hue[k % 2])
        n++
      }
      if (step) cells[2].set(k, X((a + b) / 2), y - 0.07, z, X(b) - X(a) - 0.01, 0.03, 0.19, step > 1 && full ? c.green : step > 1 && cut ? c.pink : dim(c.muted, 0.6)); else cells[2].hide(k)
    })
    while (n < N + EXTRA) cells[1].hide(n++)
    range(MOST).forEach((k) => { if (k >= all.length) cells[2].hide(k) })
    name(0, 'one fact', c.amber, X(200), TOP, -0.3, 0, -24)
    if (step > 1) { const ok = all.some(whole); name(1, ok ? 'whole in one chunk' : 'cut in two', ok ? c.green : c.pink, X(200), LOW - 0.14, 0.75, 20, 24) }
  },
}))

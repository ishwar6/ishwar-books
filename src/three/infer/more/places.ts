import { film, mix, part, v } from './film'

/** Two runs of the closed loop on the T4: average first wait and average gap between tokens, in milliseconds. */
export const LOOPS: Record<string, { n: number; wait: number; gap: number }> = { '8': { n: 8, wait: 617, gap: 21.3 }, '128': { n: 128, wait: 3090.7, gap: 167.37 } }
const TOKENS = 128, hold = (m: string) => (LOOPS[m].wait + (TOKENS - 1) * LOOPS[m].gap) / 1000
export const request = hold
export const WINDOW = 24.35
const WIDE = 2.7, DEEP = 1.9, THIN = DEEP / 128, FLOOR = -0.5, TALL = 1.05 / 47, LONG = 5
const X = (s: number) => (s / WINDOW - 0.5) * WIDE
const TURNS = Math.ceil(WINDOW / hold('8'))

/** Time runs to the right, and every place is one row. A green wall is an answer: its height is the speed of that stream. */
export const create = film<{ seconds: number; finished: number; written: number }>({
  modes: ['8', '128'], still: '128', view: { fit: [1.95, 1.45], yaw: -0.55, pitch: 0.48 }, speed: 30, length: () => LONG, rest: 3.5,
  build(kit) {
    const wall = kit.boxes(128 + 8 * TURNS, 0.02, true), low = kit.boxes(128 + 8 * TURNS, 0.02, true), floor = kit.boxes(1, 0.01)
    return (mode, t, { c, word }) => {
      const { n, wait, gap } = LOOPS[mode], now = part(t, 0, LONG) * WINDOW, one = hold(mode), tall = (1000 / gap) * TALL
      floor.set(0, 0, FLOOR - 0.02, 0, WIDE + 0.06, 0.02, DEEP + 0.06, mix(c.muted, c.bg, 0.76))
      let finished = 0, written = 0, id = 0
      for (let p = 0; p < n; p++) for (let k = 0; k < (n === 8 ? TURNS : 1); k++, id++) {
        const a = k * one, b = a + wait / 1000, e = Math.min(WINDOW, a + one), z = (p - (n - 1) / 2) * THIN, put = (x: typeof wall, from: number, to: number, h: number, hue: typeof c.blue) => { const w = ((Math.min(now, to) - from) / WINDOW) * WIDE; if (w > 0.002) x.set(id, X(from) + w / 2, FLOOR + h / 2, z, w - 0.004, h, THIN * 0.86, hue); else x.hide(id) }
        put(low, a, Math.min(b, WINDOW), 0.045, c.amber)
        put(wall, b, e, tall, mix(c.green, c.bg, (p % 2) * 0.18 + (k % 2) * 0.12))
        finished += Number(now >= a + one - 1e-9)
        if (now > b) written += Math.min(TOKENS, 1 + ((now - b) * 1000) / gap)
      }
      for (; id < 128 + 8 * TURNS; id++) { wall.hide(id); low.hide(id) }
      word('n', `${n} places`, v(WIDE / 2, FLOOR, n === 8 ? 0 : 0.2), c.text, 14, 24)
      word('t', 'time: 24 seconds', v(-0.1, FLOOR, DEEP / 2), c.text, 0, 24)
      word('h', `${Math.round(1000 / gap)} tokens/s each`, v(0.1, FLOOR + tall, n === 8 ? 0 : -DEEP / 2), c.green, 0, n === 8 ? -30 : -18)
      return { seconds: Math.round(now), finished, written: Math.round(written / 10) * 10 }
    }
  },
})

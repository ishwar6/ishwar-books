import { film, mix, part, v } from './film'
import { ease } from '../../stage'

/** The row of the worked example, and the scale of each weight: the largest weight of its group over the largest code. */
export const ROW = [0.12, -0.03, 0.05, 0.9]
const group = (mode: string, i: number) => (mode === 'pairs' ? ROW.slice(i < 2 ? 0 : 2, i < 2 ? 2 : 4) : ROW), top = (mode: string) => (mode === 'eight' ? 127 : 7)
export const step = (mode: string, i: number) => Math.max(...group(mode, i).map(Math.abs)) / top(mode)
export const rounded = (mode: string, i: number) => { const s = step(mode, i); return Math.round(ROW[i] / s) * s + 0 }
const X = (w: number) => (w - 0.44) * 2.5, Z = (i: number) => (i - 1.5) * 0.42, FLOOR = -0.42, LEFT = -0.14, LANE = 140

/** One lane for each weight. The balls fall from the true value to the nearest mark of their ruler. */
export const create = film<{ got: string[]; lost: number }>({
  modes: ['one', 'pairs', 'eight'], still: 'one', view: { fit: [1.85, 1.15], yaw: -0.36, pitch: 0.5 }, length: () => 3.6, rest: 3.2, speed: 14,
  build(kit) {
    const lane = kit.boxes(4, 0.02), mark = kit.boxes(4 * LANE, 0.02), ball = kit.balls(4, true), pole = kit.boxes(4, 0.02)
    return (mode, t, { c, word }) => {
      const hues = [c.blue, c.green, c.violet, c.amber], down = ease(part(t, 0.7, 1.7)), over = t > 1.7
      const got = ROW.map((_, i) => rounded(mode, i))
      ROW.forEach((w, i) => {
        const s = step(mode, i), x = X(w) + (X(got[i]) - X(w)) * down, gone = over && got[i] === 0
        lane.set(i, X(0.4), FLOOR - 0.03, Z(i), 1.12 * 2.5, 0.03, 0.34, mix(c.muted, c.bg, 0.74))
        for (let k = 0; k < LANE; k++) {
          const at = (k - Math.floor(-LEFT / s)) * s, id = i * LANE + k
          if (at > 0.9001 || at < LEFT) { mark.hide(id); continue }
          const zero = Math.abs(at) < 1e-9
          mark.set(id, X(at), FLOOR + (zero ? 0.05 : 0.02), Z(i), mode === 'eight' ? 0.006 : 0.016, zero ? 0.13 : 0.07, 0.3, zero ? c.text : hues[i])
        }
        pole.set(i, X(w), FLOOR + 0.35, Z(i), 0.012, 0.7, 0.012, mix(hues[i], c.bg, 0.3))
        ball.set(i, x, FLOOR + 0.78 - down * 0.66, Z(i), 0.13, 0.13, 0.13, gone ? c.pink : hues[i])
        word(`w${i}`, over ? (got[i] === 0 ? '0' : got[i].toFixed(3).replace('-', '−')) : String(w).replace('-', '−'), v(X(0.94), FLOOR, Z(i)), gone ? c.pink : hues[i], 24, 0)
      })
      word('z', 'zero', v(X(0), FLOOR, Z(3) + 0.17), c.text, 0, 18)
      return { got: got.map((g) => (g === 0 ? '0' : g.toFixed(3).replace('-', '−'))), lost: got.filter((g) => g === 0).length }
    }
  },
})

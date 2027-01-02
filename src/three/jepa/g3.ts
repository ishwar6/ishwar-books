import { fade, lesson, type V3 } from '../history/kit'
import { BEADS, BINS, DRAWS, EDGE, FOLDS, LABELS, POINTS, TURNS, TRUE, answer, bars, bell, degrees, folded, number_, place, points, probe, shadow, type Cloud, type Shape } from './maths3'

/** Twelve labelled points. Their height is the label. The probe is a flat sheet through them, and every new set of labels tilts it. */
export const createProbeScene = lesson({
  yaw: -0.62, pitch: 0.3, fit: [1.75, 1.4], first: 'stretched', tour: ['stretched', 'round'], speed: 5,
  steps: () => DRAWS - 1, wait: () => 1.3,
  build(t) {
    const pts = t.balls(LABELS, 18), feet = t.balls(LABELS, 10), stems = t.rods(LABELS + 4), sheet = t.sheet(2, 2, 0.5), K = 0.4, H = 0.36, FLOOR = -0.78, R = 1.75
    return (mode, step, c) => {
      const m = mode as Cloud, w = probe(m, step)
      for (let i = 0; i < LABELS; i++) {
        const [a, b] = place(m, i), y = answer(m, step, i) * H
        pts.ball(i, [a * K, y, b * K], 0.085, c.green)
        feet.ball(i, [a * K, FLOOR, b * K], 0.07, c.blue)
        stems.rod(i, [a * K, FLOOR, b * K], [a * K, y, b * K], 0.005, fade(c.muted, c, 0.3))
      }
      const at = (a: number, b: number, k: readonly number[]): V3 => [a * K, (k[0] * a + k[1] * b) * H, b * K]
      sheet.shape((u, v) => ({ p: at((u * 2 - 1) * R, (v * 2 - 1) * R, w), c: c.amber }))
      const edge: [number, number][] = [[-R, -R], [R, -R], [R, R], [-R, R]]
      edge.forEach((e, i) => { const f = edge[(i + 1) % 4]; stems.rod(LABELS + i, at(...e, [TRUE, TRUE]), at(...f, [TRUE, TRUE]), 0.011, c.green) })
      t.label('learned probe', at(R, R, w), c.amber, 0, 24)
      t.label('the cloud', [place(m, 0)[0] * K, FLOOR, 0], c.blue, 0, 26)
    }
  },
})

/** A cloud, a direction that turns, and the shadow of the cloud on this direction beside the bell curve. */
export const createShadowScene = lesson({
  yaw: -0.18, pitch: 0.16, fit: [2.1, 1.25], first: 'cross', tour: ['cross', 'flat', 'round'], speed: 6,
  steps: () => TURNS, wait: (_, s) => (s ? 0.9 : 1.5),
  build(t) {
    const pts = t.balls(POINTS, 10), beads = t.balls(POINTS, 8), b = t.boxes(BINS + 1, 0.05), r = t.rods(28), K = 0.27, CX = -0.85, L = -0.6, HX = (x: number) => 0.85 + x * 0.25, HY = (d: number) => L + d * 0.8
    return (mode, step, c) => {
      const m = mode as Shape, a = (degrees(step) * Math.PI) / 180, x = shadow(m, step)
      points(m).forEach((p, i) => {
        pts.ball(i, [CX + p[0] * K, p[1] * K, p[2] * K], 0.04, c.blue)
        const s = Math.max(-3.1, Math.min(3.1, x[i])) * K
        if (i % 4 < 2) beads.ball(i, [CX + s * Math.cos(a), s * Math.sin(a), 0.86], 0.026, c.amber)
      })
      r.rod(0, [CX - 3.1 * K * Math.cos(a), -3.1 * K * Math.sin(a), 0.86], [CX + 3.1 * K * Math.cos(a), 3.1 * K * Math.sin(a), 0.86], 0.009, c.amber)
      bars(x).forEach((h, k) => { if (h > 0) b.box(k, [HX(-EDGE + ((k + 0.5) * 2 * EDGE) / BINS), L + (h * 0.8) / 2, 0], [0.085, h * 0.8, 0.085], c.amber) })
      b.box(BINS, [HX(0), L - 0.015, 0], [1.6, 0.02, 0.16], fade(c.muted, c, 0.4))
      for (let k = 0; k < 24; k++) { const u = -3 + k / 4, w = u + 0.25; r.rod(k + 1, [HX(u), HY(bell(u)), 0.07], [HX(w), HY(bell(w)), 0.07], 0.012, c.green) }
      t.label('direction', [CX + 3.1 * K * Math.cos(a), 3.1 * K * Math.sin(a), 0.86], c.amber, 0, step === 6 ? -18 : -20)
      t.label('bell curve', [HX(1.5), HY(bell(1.5)), 0.07], c.green, 46, -16)
      t.label('shadow', [HX(0), L, 0.1], c.amber, 0, 24)
    }
  },
})

/** One number for each image is a line. A projector can fold this line until it fills three directions. */
export const createFoldScene = lesson({
  yaw: -0.55, pitch: 0.24, fit: [1.5, 1.45], first: 'fold', speed: 4,
  steps: () => FOLDS, wait: (_, s) => (s ? 0.9 : 1.6),
  build(t) {
    const low = t.balls(BEADS, 12), high = t.balls(BEADS, 12), r = t.rods(BEADS + 8), K = 0.24, Y = 0.24, B = -0.78
    return (_, step, c) => {
      const top = (i: number): V3 => { const p = folded(i, step); return [p[0] * K, Y + p[1] * K, p[2] * K] }
      for (let i = 0; i < BEADS; i++) {
        low.ball(i, [number_(i) * K, B, 0], 0.055, c.blue)
        high.ball(i, top(i), 0.055, c.amber)
        if (i) r.rod(i, top(i - 1), top(i), 0.006, fade(c.amber, c, 0.35))
      }
      r.rod(0, [-2.6 * K, B, 0], [2.6 * K, B, 0], 0.006, fade(c.blue, c, 0.3))
      ;[8, 30, 60, 82].forEach((i, k) => r.rod(BEADS + k, [number_(i) * K, B, 0], top(i), 0.005, fade(c.muted, c, 0.25)))
      t.label('encoder: a line', [2.3 * K, B, 0], c.blue, 20, 24)
      t.label('after the projector', top(BEADS - 1), c.amber, -10, -22)
    }
  },
})

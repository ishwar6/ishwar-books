import data from './data.json'
import { fade, lesson, type V3 } from './kit'
import { FLOWERS, LINES, NEW, POINTS, away, errors, votes } from './maths4'

/** A ruler among three points. Each error is the side of a real square, so the squares show what is added up. */
export const createRulerScene = lesson({
  yaw: -0.62, pitch: 0.24, fit: [1.45, 1.42], first: 'flat', tour: ['flat', 'two', 'best'], speed: 4,
  steps: () => 1, wait: () => 1.1,
  build(t) {
    const balls = t.balls(3, 24), rods = t.rods(4), squares = t.boxes(3, 0.01), U = 0.48
    const P = (x: number, y: number, z = 0): V3 => [(x - 2) * 0.8 - 0.2, (y - 3.6) * U, z]
    return (mode, step, c) => {
      const { w, b } = LINES[mode], col = mode === 'best' ? c.green : mode === 'two' ? c.blue : c.amber
      rods.rod(0, P(0.55, w * 0.55 + b), P(3.25, w * 3.25 + b), 0.026, col)
      errors(mode).forEach((e, i) => {
        const [x, y] = POINTS[i], side = Math.abs(e) * U
        balls.ball(i, P(x, y), 0.13, c.text)
        if (side > 0.001) {
          rods.rod(1 + i, P(x, y), P(x, y - e), 0.012, c.pink)
          if (step) squares.box(i, P(x, y - e / 2, side / 2), [0.02, side, side], fade(c.pink, c, 0.15))
        }
        if (step) t.label(side > 0.001 ? (e * e).toFixed(2) : '0', P(x, Math.max(y, y - e), side / 2), c.pink, 0, -20)
      })
      t.label(LINES[mode].name, mode === 'flat' ? P(3.25, b) : P(0.55, w * 0.55 + b), col, mode === 'flat' ? -34 : 74, mode === 'flat' ? 26 : 4)
    }
  },
})

/** A circle grows around the new flower until it holds k stored flowers, and they vote. */
export const createNearScene = lesson({
  yaw: -0.25, pitch: 0.85, fit: [1.62, 1.3], first: 'k3', tour: ['k1', 'k3', 'k5'], speed: 5,
  steps: (m) => Number(m[1]), wait: (_, s) => (s ? 0.9 : 1),
  build(t) {
    const balls = t.balls(6, 22), ring = t.rods(48), lines = t.rods(5), box = t.boxes(6, 0.1), S = 2.1, FAR = 1.48
    // E is 3.49 cm away: it stands at the edge of the picture, in its true direction
    const P = (i: number): V3 => { const dx = FLOWERS[i][2] - NEW[0], dy = FLOWERS[i][3] - NEW[1], k = i === 4 ? FAR / away(4) : S; return [dx * k, 0, -dy * k] }
    return (mode, step, c) => {
      const hue = (kind: string) => (kind === 'versicolor' ? c.green : kind === 'virginica' ? c.violet : c.pink)
      const r = step ? (step === 5 ? FAR : away(step - 1) * S) : 0.08
      for (let i = 0; i < 48; i++) { const a = (i / 48) * Math.PI * 2, b = ((i + 1) / 48) * Math.PI * 2; ring.rod(i, [Math.cos(a) * r, 0, Math.sin(a) * r], [Math.cos(b) * r, 0, Math.sin(b) * r], 0.011, c.amber) }
      balls.ball(5, [0, 0, 0], 0.15, c.amber)
      FLOWERS.forEach((f, i) => {
        const inside = i < step, p = P(i)
        balls.ball(i, p, inside ? 0.15 : 0.1, inside ? hue(f[1]) : fade(hue(f[1]), c, 0.35))
        if (inside) lines.rod(i, [0, 0, 0], p, 0.013, hue(f[1]))
        t.label(i === 4 ? 'E, far away' : f[0], p, hue(f[1]), [-16, 12, 18, 0, 0][i], [20, 22, -22, -22, 24][i])
      })
      let k = 0
      ;['versicolor', 'virginica', 'setosa'].forEach((kind, j) => { for (let n = 0; n < votes(step, kind); n++) box.box(k++, [-1.25 + j * 0.22, 0.1 + n * 0.19, -0.95], [0.17, 0.17, 0.17], hue(kind)) })
      if (k) t.label('votes', [-1.03, 0, -0.95], c.text, 0, 24)
      t.label('new', [0, 0, 0], c.amber, step ? 26 : 22, 4)
    }
  },
})

/** 120 points in a plane, lifted by the sum of their two squares. Then a flat cut separates them. */
export const createLiftScene = lesson({
  yaw: 0.5, pitch: 0.34, fit: [1.55, 1.3], first: 'flat', tour: ['flat', 'lift', 'cut'], speed: 3.2,
  steps: () => 0, wait: () => 1,
  build(t) {
    const { x, s, sv, w, b } = data.ring, balls = t.balls(x.length, 10), plane = t.sheet(2, 2, 0.5), floor = t.rods(4), K = 0.46, H = 0.23, L = -0.62
    const cut = -b / ((w[0] + w[2]) / 2)   // the border that the SVM found, where x1² + x2² has this value
    return (mode, _, c) => {
      const up = mode !== 'flat', q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, d]): V3 => [a * 1.05, L - 0.04, d * 1.05])
      q.forEach((p, i) => floor.rod(i, p, q[(i + 1) % 4], 0.006, c.muted))
      x.forEach(([p, d], i) => balls.ball(i, [p * K, L + (up ? (p * p + d * d) * H : 0), -d * K], mode === 'cut' && sv.includes(i) ? 0.11 : 0.062, s[i] > 0 ? c.pink : c.blue))
      if (mode === 'cut') plane.shape((u, k) => ({ p: [(u - 0.5) * 2.2, L + cut * H, (k - 0.5) * 2.2], c: c.green }))
      t.label('middle group', [0, L + (up ? 0.1 : 0), 0], c.pink, 0, up ? 34 : 0)
      t.label('ring', [0, L + (up ? 1.05 : 0), -2 * K], c.blue, 0, -24)
      if (mode === 'cut') t.label('flat cut', [1.1, L + cut * H, 1.1], c.green, -20, 20)
    }
  },
})

import { fade, lesson, type V3 } from '../history/kit'
import { AXES, BALLS, BAND, D, LAST, ROLLS, SPEEDS, STARTS, TESTS, cov, energy, free, place, rolled, type Arm, type Freedom } from './maths2'

/** The landscape E(x, y). A speed x cuts a slice out of it, and balls roll down in y along this slice. */
export const createLandscapeScene = lesson({
  yaw: -0.72, pitch: 0.78, fit: [1.7, 1.25], first: 'slow', tour: ['slow', 'middle', 'fast'], speed: 6,
  steps: () => ROLLS, wait: (_, s) => (s ? 0.32 : 1.4),
  build(t) {
    const sheet = t.sheet(41, 61, 0.5), r = t.rods(64), b = t.balls(STARTS.length, 20), X1 = 2.6, Y1 = 2
    const H = (e: number) => 0.85 * (e / (e + 1.5)) - 0.4, px = (x: number) => (x / X1 - 0.5) * 1.5, pz = (y: number) => (y / Y1) * 0.85
    return (mode, step, c) => {
      const x = SPEEDS[mode]
      sheet.shape((u, w) => { const a = u * X1, y = (w * 2 - 1) * Y1, e = energy(a, y); return { p: [px(a), H(e), pz(y)] as V3, c: fade(c.violet, c, 0.25).lerp(c.green, 1 / (1 + 14 * e)) } })
      for (let k = 0; k < 60; k++) { const y = -Y1 + (k * 2 * Y1) / 60, z = y + (2 * Y1) / 60; r.rod(k, [px(x), H(energy(x, y)) + 0.01, pz(y)], [px(x), H(energy(x, z)) + 0.01, pz(z)], 0.011, c.blue) }
      STARTS.forEach((s, i) => { const y = rolled(x, s, step); b.ball(i, [px(x), H(energy(x, y)) + 0.06, pz(y)], 0.11, c.amber) })
      t.label(`x = ${x}`, [px(x), H(energy(x, -Y1)), pz(-Y1)], c.blue, 0, -18)
      if (step >= ROLLS) { const y = Math.sqrt(x); t.label(`y = ${y}`, [px(x), H(0), pz(y)], c.green, -44, 14); t.label(`y = \u2212${y}`, [px(x), H(0), pz(-y)], c.green, 46, 10) }
    }
  },
})

/** The free energy over two-dimensional answers, for a latent variable with little, more, and full freedom. */
export const createLatentScene = lesson({
  yaw: -0.45, pitch: 0.72, fit: [1.85, 1.15], first: 'angle', tour: ['angle', 'band', 'free'], speed: 5,
  steps: () => TESTS.length, wait: (_, s) => (s ? 1.1 : 1.8),
  build(t) {
    const sheet = t.sheet(57, 37, 0.8), r = t.rods(76), b = t.balls(TESTS.length, 20), K = 0.3, H = (f: number) => 0.9 * (f / (f + 1)) - 0.35
    return (mode, step, c) => {
      const m = mode as Freedom
      sheet.shape((u, w) => { const a = (u * 2 - 1) * 3.3, y = (w * 2 - 1) * 2, f = free(m, a, y); return { p: [a * K, H(f), y * K] as V3, c: fade(c.muted, c, 0.25).lerp(m === 'free' ? c.pink : c.green, 1 / (1 + 25 * f)) } })
      if (m !== 'free') for (let i = 0; i < 72; i++) { const p = (i * Math.PI) / 36, q = p + Math.PI / 36; r.rod(i, [AXES[0] * Math.cos(p) * K, H(0) + 0.012, AXES[1] * Math.sin(p) * K], [AXES[0] * Math.cos(q) * K, H(0) + 0.012, AXES[1] * Math.sin(q) * K], m === 'band' ? 0.02 : 0.012, c.violet) }
      TESTS.slice(0, step).forEach(([, a, y], i) => {
        const f = free(m, a, y), good = i === 0
        b.ball(i, [a * K, H(f) + 0.05, y * K], 0.09, good ? c.green : c.pink)
        t.label(`F = ${f ? f.toFixed(2) : '0'}`, [a * K, H(f) + 0.05, y * K], good ? c.green : c.pink, 0, -24)
      })
      if (!step) t.label(m === 'free' ? 'z can be any point' : m === 'band' ? `z: angle and a shift up to ${BAND}` : 'z: only the angle', [0, H(0), AXES[1] * K], c.violet, 0, 26)
    }
  },
})

/** Magnification of the picture: the run that only agrees is ten times larger, or nobody could see it. */
const ZOOM: Partial<Record<Arm, number>> = { agree: 2.2, no_cov: 0.22, vicreg: 0.22 }
/** Forty balls, two looks each, in the three numbers that the toy network gives them, at eight moments of the training. */
export const createCloudScene = lesson({
  yaw: -0.5, pitch: 0.3, fit: [1.45, 1.25], first: 'agree', tour: ['agree', 'no_cov', 'vicreg'], speed: 4,
  steps: () => LAST, wait: (_, s) => (s ? 1.2 : 1.8),
  build(t) {
    const b = t.balls(BALLS * 2, 14), r = t.rods(BALLS + 3)
    return (mode, step, c) => {
      const arm = mode as Arm, k = ZOOM[arm]!
      const at = (look: 0 | 1, i: number): V3 => place(arm, step, look, i, 1000).map((v) => Math.max(-0.95, Math.min(0.95, v * k))) as V3
      for (let i = 0; i < BALLS; i++) {
        b.ball(i, at(0, i), 0.06, c.blue); b.ball(BALLS + i, at(1, i), 0.06, c.green)
        r.rod(i, at(0, i), at(1, i), 0.004, fade(c.muted, c, 0.2))
      }
      ;([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]).forEach((a, i) => r.rod(BALLS + i, a.map((v) => v * -0.7) as V3, a.map((v) => v * 0.7) as V3, 0.004, fade(c.muted, c, 0.55)))
    }
  },
})

/** The same forty balls on the unit sphere: pulled only, or pulled and pushed. */
export const createSphereScene = lesson({
  yaw: -0.5, pitch: 0.3, fit: [1.4, 1.4], first: 'cosine', tour: ['cosine', 'infonce'], speed: 4,
  steps: () => LAST, wait: (_, s) => (s ? 1.2 : 1.8),
  build(t) {
    const b = t.balls(BALLS * 2, 14), r = t.rods(3 * 48 + BALLS), R = 0.68
    return (mode, step, c) => {
      const arm = mode as Arm, at = (look: 0 | 1, i: number): V3 => place(arm, step, look, i, 100).map((v) => v * R) as V3
      for (let i = 0; i < BALLS; i++) {
        b.ball(i, at(0, i), 0.055, c.blue); b.ball(BALLS + i, at(1, i), 0.055, c.green)
        r.rod(i, at(0, i), at(1, i), 0.006, c.muted)
      }
      for (let k = 0; k < 48; k++) {
        const p = (k * Math.PI) / 24, q = p + Math.PI / 24, u = [R * Math.cos(p), R * Math.sin(p)], w = [R * Math.cos(q), R * Math.sin(q)], g = fade(c.muted, c, 0.5)
        r.rod(BALLS + k, [u[0], u[1], 0], [w[0], w[1], 0], 0.004, g)
        r.rod(BALLS + 48 + k, [u[0], 0, u[1]], [w[0], 0, w[1]], 0.004, g)
        r.rod(BALLS + 96 + k, [0, u[0], u[1]], [0, w[0], w[1]], 0.004, g)
      }
    }
  },
})

/** The 8 by 8 covariance matrix of the toy network as towers. The diagonal is the variance, the rest is the covariance. */
export const createTilesScene = lesson({
  yaw: -0.5, pitch: 0.66, fit: [1.55, 1.2], first: 'vicreg', tour: ['vicreg', 'no_cov', 'no_var'], speed: 5,
  steps: () => LAST, wait: (_, s) => (s ? 1.1 : 1.8),
  build(t) {
    const b = t.boxes(D * D, 0.08), S = 0.17, off = ((D - 1) * S) / 2
    return (mode, step, c) => {
      const m = cov(mode, step), top = (v: number) => Math.min(1.8, Math.abs(v)) * 0.45 - 0.3
      m.forEach((v, i) => {
        const row = Math.floor(i / D), col = i % D, h = Math.max(0.012, Math.min(1.8, Math.abs(v)) * 0.45), diagonal = row === col
        b.box(i, [col * S - off, h / 2 - 0.3, row * S - off], [S * 0.84, h, S * 0.84], diagonal ? c.green : fade(c.muted, c, 0.45).lerp(c.pink, Math.min(1, Math.abs(v))))
      })
      t.label('variance', [-off, top(m[0]), -off], c.green, 0, -24)
      t.label('covariance', [off, top(m[D - 1]), -off], c.pink, 0, -24)
    }
  },
})

import { Color } from 'three'
import data from './data.json'
import { fade, lesson, type V3 } from './kit'
import { AND, BACK, CUTS, FACTOR, ROLL, TABLE, WANT, XOR_LOSS, at, energy, right, says, shown, stop } from './maths1'

const S = 1.5, sq = (x: number[], y = 0): V3 => [(x[0] - 0.5) * S, y, (0.5 - x[1]) * S]
const FRAME = [[0, 0], [1, 0], [1, 1], [0, 1]]
/** the piece of the line w.x + b = 0 inside the square */
function zero(w: number[], b: number): number[][] | null {
  const f = (p: number[]) => w[0] * p[0] + w[1] * p[1] + b, hits: number[][] = []
  FRAME.forEach((p, i) => { const r = FRAME[(i + 1) % 4], a = f(p), c = f(r); if (a !== c) { const t = a / (a - c); if (t >= 0 && t <= 1) hits.push([p[0] + (r[0] - p[0]) * t, p[1] + (r[1] - p[1]) * t]) } })
  const far = hits.find((h) => Math.hypot(h[0] - hits[0][0], h[1] - hits[0][1]) > 1e-6)
  return far ? [hits[0], far] : null
}

/** The total of one neuron as a tilted sheet over the four inputs. Where it crosses height 0 is the border. */
export const createPlaneScene = lesson({
  yaw: -0.5, pitch: 0.42, fit: [1.34, 1.08], first: 'hand', tour: ['hand', 'learn'], speed: 7,
  steps: (m) => (m === 'hand' ? 0 : AND.length - 1), wait: () => 0.62,
  build(t) {
    const balls = t.balls(4, 20), rods = t.rods(9), sheet = t.sheet(21, 21, 0.62), H = 0.24
    return (mode, step, c) => {
      const s = AND[step], w = mode === 'hand' ? [1, 1] : s.w, b = mode === 'hand' ? -1.5 : s.b, f = (p: number[]) => w[0] * p[0] + w[1] * p[1] + b
      sheet.shape((u, k) => { const z = f([u, k]); return { p: sq([u, k], z * H), c: z > 0 ? c.blue : fade(c.muted, c, 0.2) } })
      FRAME.forEach((p, i) => rods.rod(i, sq(p), sq(FRAME[(i + 1) % 4]), 0.007, c.muted))
      TABLE.forEach((x, i) => {
        const y = f(x) > 0 ? 1 : 0, ok = y === WANT.and[i], now = mode === 'learn' && step > 0 && s.x === x
        rods.rod(4 + i, sq(x), sq(x, f(x) * H), 0.012, ok ? c.green : c.pink)
        balls.ball(i, sq(x), now ? 0.2 : 0.13, ok ? c.green : c.pink)
        t.label(`(${x.join(', ')}) ${WANT.and[i] ? 'yes' : 'no'}`, sq(x), ok ? c.green : c.pink, 0, x[1] ? -26 : 26)
      })
      const line = zero(w, b)
      if (line) rods.rod(8, sq(line[0]), sq(line[1]), 0.022, c.amber)
    }
  },
})

/** Four posts at the corners of a square, and a wall that tries 24 places. */
export const createCutScene = lesson({
  yaw: -0.16, pitch: 0.62, fit: [1.4, 1.02], first: 'and', tour: ['and', 'or', 'xor'], speed: 11,
  steps: stop, wait: () => 0.5,
  build(t) {
    const posts = t.boxes(4, 0.08), rods = t.rods(5), wall = t.sheet(2, 2, 0.72), R = 1.02
    return (mode, step, c) => {
      const k = shown(mode, step), { n, d } = CUTS[k], y = says(k), all = right(mode, k) === 4, p = (along: number, up: number): V3 => [(n[0] * d - n[1] * along) * S, up, -(n[1] * d + n[0] * along) * S]
      FRAME.forEach((f, i) => rods.rod(i, sq(f, -0.3), sq(FRAME[(i + 1) % 4], -0.3), 0.007, c.muted))
      TABLE.forEach((x, i) => {
        const h = WANT[mode][i] ? 0.62 : 0.16, col = y[i] === WANT[mode][i] ? c.green : c.pink
        posts.box(i, sq(x, -0.3 + h / 2), [0.2, h, 0.2], col)
        t.label(`(${x.join(', ')}) ${WANT[mode][i] ? 'yes' : 'no'}`, sq(x, -0.3 + h), col, 0, -18)
      })
      wall.shape((u, w) => ({ p: p((u - 0.5) * R, -0.3 + w * 0.5), c: all ? c.green : c.amber }))
      const from = p(0, -0.3), to: V3 = [from[0] + n[0] * 0.3, -0.3, from[2] - n[1] * 0.3]
      rods.rod(4, from, to, 0.02, c.blue)
      t.label('yes side', to, c.blue, 0, 20)
    }
  },
})

/** The energy of every state, seen through two numbers: how well it agrees with memory A and with memory B. */
export const createValleyScene = lesson({
  yaw: -0.62, pitch: 0.5, fit: [1.42, 1.05], first: 'near', tour: ['near', 'far', 'mix'], speed: 9,
  steps: (m) => (m === 'mix' ? 1 : ROLL), wait: (_, s) => (s ? 0.14 : 1.2),
  build(t) {
    const land = t.sheet(33, 33, 0.92), ball = t.balls(14, 18), h = (a: number, b: number) => 0.4 + energy(a, b) * 0.015
    const X = (a: number, b: number, up = 0): V3 => [a * 1.12, h(a, b) + up, b * 1.12]
    return (mode, step, c) => {
      // u and w run along the two diagonals, so the sheet is the diamond |a| + |b| <= 1
      land.shape((u, w) => { const a = u + w - 1, b = w - u, e = (a * a + b * b); return { p: X(a, b), c: new Color().copy(fade(c.blue, c, 0.1)).lerp(fade(c.muted, c, 0.35), 1 - e) } })
      const [a, b] = at(mode, step)
      ball.ball(0, X(a, b, 0.09), 0.17, c.amber)
      for (let i = 1; i <= step && mode !== 'mix'; i++) { const q = at(mode, i - 1); ball.ball(i, X(q[0], q[1], 0.03), 0.045, c.amber) }
      t.label('memory A', X(1, 0), c.green, 0, 22)
      t.label('memory B', X(0, 1), c.green, 0, 22)
      t.label('false twin of A', X(-1, 0), c.pink, 0, 22)
      t.label('false twin of B', X(0, -1), c.pink, 0, -22)
    }
  },
})

const sig = (z: number) => 1 / (1 + Math.exp(-z))
/** What the small network answers for every point of the square, at ten moments of its training. */
export const createFoldScene = lesson({
  yaw: -0.5, pitch: 0.4, fit: [1.35, 1.18], first: 'answer', tour: ['answer', 'h1', 'h2'], speed: 4,
  steps: (m) => (m === 'answer' ? XOR_LOSS.length - 1 : 0), wait: (_, s) => (s ? 0.9 : 1.4),
  build(t) {
    const sheet = t.sheet(29, 29, 0.86), balls = t.balls(4, 18), rods = t.rods(8), H = 0.95, L = -0.42
    return (mode, step, c) => {
      const n = mode === 'answer' ? data.xor[step] : data.xor[data.xor.length - 1]
      const hid = (x: number[], k: number) => sig(x[0] * n.W[0][k] + x[1] * n.W[1][k] + n.b[k])
      const f = (x: number[]) => (mode === 'answer' ? sig(hid(x, 0) * n.V[0] + hid(x, 1) * n.V[1] + n.c) : hid(x, mode === 'h1' ? 0 : 1))
      const low = fade(c.muted, c, 0.35), high = mode === 'answer' ? c.blue : c.amber
      sheet.shape((u, w) => { const y = f([u, w]); return { p: sq([u, w], L + y * H), c: new Color().copy(low).lerp(high, y) } })
      FRAME.forEach((p, i) => rods.rod(i, sq(p, L), sq(FRAME[(i + 1) % 4], L), 0.007, c.muted))
      TABLE.forEach((x, i) => {
        const y = f(x), want = WANT.xor[i], ok = Math.abs(y - want) < 0.5, col = mode !== 'answer' ? c.amber : ok ? c.green : c.pink
        balls.ball(i, sq(x, L + (mode === 'answer' ? want : y) * H), 0.12, col)
        rods.rod(4 + i, sq(x, L), sq(x, L + Math.max(y, mode === 'answer' ? want : 0.01) * H), 0.008, col)
        t.label(mode === 'answer' ? `(${x.join(', ')}) wants ${want}` : `(${x.join(', ')}) ${y.toFixed(2)}`, sq(x, L + (mode === 'answer' ? want : y) * H), col, 0, x[1] ? -22 : 24)
      })
    }
  },
})

/** A correction travels from "bank" back to "river". At each word it is multiplied by the same number. */
export const createSignalScene = lesson({
  yaw: -0.4, pitch: 0.34, fit: [1.62, 0.92], first: 'half', tour: ['half', 'more', 'one'], speed: 12,
  steps: () => BACK, wait: (_, s) => (s ? 0.26 : 0.9),
  build(t) {
    const balls = t.balls(BACK + 1, 20), words = t.boxes(BACK + 1, 0.1), belt = t.rods(2), X = (k: number) => 1.44 - (k * 2.88) / BACK
    return (mode, step, c) => {
      const f = FACTOR[mode], col = f < 0.9 ? c.pink : f > 1 ? c.amber : c.green
      belt.rod(0, [X(0), -0.3, 0.16], [X(BACK), -0.3, 0.16], 0.012, c.muted)
      belt.rod(1, [X(0), -0.3, -0.16], [X(BACK), -0.3, -0.16], 0.012, c.muted)
      for (let k = 0; k <= BACK; k++) {
        words.box(k, [X(k), -0.33, 0], [0.12, 0.05, 0.3], k === 0 || k === BACK ? c.blue : fade(c.muted, c, 0.45))
        // the size of a ball is the strength of the correction
        if (k <= step) { const d = 0.13 * f ** k; if (d > 0.002) balls.ball(k, [X(k), -0.3 + d / 2, 0], d, k === step ? col : fade(col, c, 0.35)) }
      }
      t.label('bank', [X(0), -0.3, 0], c.blue, 0, 30)
      t.label('river', [X(BACK), -0.3, 0], c.blue, 0, 30)
      t.label(`after ${step} steps`, [X(step), -0.24 + 0.13 * f ** step, 0], col, 0, -22)
    }
  },
})

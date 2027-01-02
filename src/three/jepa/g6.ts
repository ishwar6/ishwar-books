import { fade, lesson, type V3 } from '../history/kit'
import { ACTS, CHAIN, COLOURS, FIRST, PLAN, ROOM, TASKS, TIMES, embed, films, links, looks, place, type Eye, type P2, type Task, type Way } from './maths6'

/** Two films side by side on one table. The picture "now" is the same in both. */
export const createStateScene = lesson({
  yaw: -0.15, pitch: 0.7, fit: [1.9, 1.45], first: 'one', tour: ['one', 'two'], speed: 5,
  steps: () => 3, wait: (_, s) => (s ? 2 : 1.6),
  build(t) {
    const boxes = t.boxes(6, 0.05), balls = t.balls(8, 24), rods = t.rods(6), X = (p: number) => (p - 5) * 0.5, Z = [-0.68, 0.68]
    return (mode, step, c) => {
      films(mode === 'one' ? 1 : 2).forEach((f, i) => {
        const z = Z[i], two = mode === 'two', at = (p: number, up = 0.1): V3 => [X(p), up, z]
        boxes.box(i, [0, -0.03, z], [1.75, 0.05, 0.6], fade(c.muted, c, 0.5))
        if (two) { balls.ball(i, at(f.before), 0.15, fade(c.blue, c, 0.45)); rods.rod(i, at(f.before), at(f.now), 0.012, fade(c.blue, c, 0.2)); t.small('before', at(f.before), c.blue, 0, 20) }
        balls.ball(2 + i, at(f.now), 0.19, c.blue)
        t.small('now', at(f.now), c.blue, 0, 22)
        t.label(`film ${i + 1}`, [-1.05, 0, z], c.text, 0, 0)
        if (step > 0) { balls.ball(4 + i, at(f.guess, 0.36), 0.17, c.amber); rods.rod(2 + i, at(f.now), at(f.guess, 0.36), 0.01, c.amber); t.small('guess', at(f.guess, 0.36), c.amber, 0, -20) }
        if (step > 1) { balls.ball(6 + i, at(f.truth), 0.19, c.green); t.small('next', at(f.truth), c.green, 0, 22) }
        if (step > 2 && f.error > 0) { rods.rod(4 + i, at(f.guess, 0.36), at(f.truth), 0.02, c.pink); t.small(`error ${f.error}`, [X((f.guess + f.truth) / 2), 0.22, z], c.pink, i ? -34 : 34, -10) }
      })
    }
  },
})

/** A cloud of imagined plans, the best ones, a smaller cloud, one step. And again. */
export const createPlanScene = lesson({
  yaw: -0.2, pitch: 0.95, fit: [1.55, 1.4], first: 'near', tour: ['near', 'line', 'foot'], speed: 7,
  steps: (m) => looks(m as Task).length - 1, wait: (_, s) => (s < 8 ? 1.15 : 0.42),
  build(t) {
    const { candidates: N, horizon: H } = PLAN, U = 0.18, floor = t.boxes(4, 0.02), balls = t.balls(20, 20), cloud = t.rods(N * H, 6), way = t.rods(16)
    const P = (p: P2, y = 0.05): V3 => [(p[0] - 5) * U, y, (5 - p[1]) * U]
    return (mode, step, c) => {
      const k = looks(mode as Task)[step], { goal } = TASKS[mode as Task], [lo, hi] = ROOM.door, S = ROOM.size
      floor.box(0, [0, -0.03, 0], [S * U, 0.04, S * U], fade(c.muted, c, 0.72))
      const wall = (i: number, a: number, b: number) => floor.box(i, [0, 0.1, (5 - (a + b) / 2) * U], [0.04, 0.24, (b - a) * U], fade(c.text, c, 0.35))
      wall(1, 0, lo); wall(2, hi, S)
      k.paths.forEach((path, i) => path.slice(1).forEach((p, h) => {
        const good = k.best[i], y = good ? 0.1 : 0.05
        cloud.rod(i * H + h, P(path[h], y), P(p, y), good ? 0.011 : 0.005, good ? c.green : fade(c.amber, c, 0.35))
      }))
      k.walked.slice(1).forEach((p, i) => way.rod(i, P(k.walked[i], 0.03), P(p, 0.03), 0.016, c.blue))
      k.walked.slice(0, -1).forEach((p, i) => balls.ball(2 + i, P(p, 0.03), 0.05, fade(c.blue, c, 0.3)))
      balls.ball(0, P(k.at, 0.08), 0.13, c.blue)
      balls.ball(1, P(goal, 0.08), 0.15, c.green)
      t.label('goal', P(goal, 0.08), c.green, 0, 26)
      t.label('agent', P(k.at, 0.08), c.blue, -10, 28)
      t.small('door', P([5, (lo + hi) / 2], 0.24), c.text, 26, -8)
    }
  },
})

/** Left: four films with a moving agent. Right: where the eye puts each picture. The lazy eye puts all pictures of a film on one point. */
export const createEyesScene = lesson({
  yaw: -0.3, pitch: 0.62, fit: [1.8, 1.1], first: 'wall', tour: ['wall', 'agent'], speed: 5,
  steps: () => TIMES, wait: () => 1.5,
  build(t) {
    const boxes = t.boxes(6, 0.05), balls = t.balls(20, 20), rods = t.rods(12), lane = (n: number) => (n - 1.5) * 0.38
    return (mode, step, c) => {
      const eye = mode as Eye, now = Math.min(step, TIMES - 1), hue = [c.blue, c.green, c.violet, c.pink]
      boxes.box(4, [0.72, -0.03, 0], [1.1, 0.03, 1.46], fade(c.muted, c, 0.65))
      FIRST.forEach((_, n) => {
        const z = lane(n), A = (time: number): V3 => [-0.72 + (place(n, time) - 4.5) * 0.105, 0.09, z]
        const e = (time: number): V3 => { const s = embed(eye, n, time); return eye === 'wall' ? [0.72 + s[0] * 0.32, 0.06, s[1] * 0.38] : [0.72 + (s[0] - 4.5) * 0.085, 0.06, (n - 1.5) * 0.34] }
        boxes.box(n, [-0.72, -0.01, z], [1.1, 0.06, 0.32], fade(hue[n], c, 0.55))
        for (let k = 0; k < now; k++) {
          rods.rod(n * 2 + k, A(k), A(k + 1), 0.012, c.amber)
          if (eye === 'agent') rods.rod(8 + n, e(0), e(now), 0.01, c.amber)
        }
        balls.ball(n, A(now), 0.13, c.amber)
        balls.ball(4 + n, e(now), 0.13, hue[n])
        t.small(now ? (ACTS[n][now - 1] > 0 ? 'right' : 'left') : 'start', A(now), c.text, 27, -3)
        if (eye === 'wall') t.small(`(${COLOURS[n].join(', ').replace(/-/g, '\u2212')})`, e(now), c.text, 0, -18)
        else t.small(String(place(n, now)), e(now), c.text, 14, -16)
      })
      t.label('four films', [-0.72, 0, 0.78], c.text, 0, 30)
      t.label('embeddings', [0.72, 0, 0.78], c.text, 0, 30)
    }
  },
})

/** Green: the truth. Orange: the guesses. A red bar is the error at that step. */
export const createRolloutScene = lesson({
  yaw: -0.25, pitch: 0.28, fit: [1.75, 1.1], first: 'forced', tour: ['forced', 'free', 'bug'], speed: 6,
  steps: (m) => (m === 'bug' ? 2 : CHAIN), wait: (m, s) => (m === 'bug' ? 2 : s ? 1 : 1.4),
  build(t) {
    const balls = t.balls(16, 20), rods = t.rods(16), bars = t.boxes(8, 0.05)
    return (mode, step, c) => {
      const n = mode === 'bug' ? 2 : CHAIN, all = links(mode as Way, n), X = (k: number) => (k - n / 2) * (n === 2 ? 0.62 : 0.3)
      const T = (k: number): V3 => [X(k), 0.5, -0.1], G = (k: number): V3 => [X(k), 0.02, 0.1]
      for (let k = 0; k <= all.length; k++) { balls.ball(k, T(k), 0.14, c.green); t.small(String(1 + k), T(k), c.green, 0, -22) }
      all.slice(0, step).forEach((l, i) => {
        balls.ball(8 + i, G(l.t), 0.14, c.amber)
        t.small(l.guess.toFixed(1), G(l.t), c.amber, 0, 20)
        rods.rod(i, mode === 'forced' || i === 0 ? T(l.t - 1) : G(l.t - 1), G(l.t), 0.012, mode === 'forced' || i === 0 ? c.green : c.amber)
        bars.box(i, [X(l.t), -0.34 - l.error * 0.32, 0.1], [0.12, l.error * 0.64, 0.12], c.pink)
        t.small(l.error.toFixed(1), [X(l.t), -0.34 - l.error * 0.64, 0.1], c.pink, 0, 14)
        if (mode === 'bug') rods.rod(8 + i, G(l.t), T(l.target), 0.02, l.target === l.t ? c.green : c.pink)
      })
      t.label('truth', T(0), c.green, -34, -6)
      if (step) t.label('guess', G(1), c.amber, -46, 10)
    }
  },
})

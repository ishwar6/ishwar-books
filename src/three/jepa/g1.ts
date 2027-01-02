import { Color } from 'three'
import { fade, lesson, type V3 } from '../history/kit'
import { ANSWERS, BINS, CASES, COLUMNS, GOAL, HOLE, LAST, LEARNED, MOMENTS, MOVES, RADIUS, ROUTE, TOKENS, TRUTH, WRITTEN, answers, ballAt, best, centre, distance, fellAt, guessAt, isHiddenAt, outputs, parts, plans, second, stateOf, type P2 } from './maths1'

/** A ball rolls behind a box. The guess floats above the box while the ball cannot be seen. Then the box is lifted. */
export const createBallScene = lesson({
  yaw: -0.3, pitch: 0.24, fit: [1.12, 0.8], first: 'on', tour: ['on', 'slow', 'stop'], speed: 6,
  steps: () => LAST, wait: (_, s) => (s === LAST - 1 ? 1.6 : 1),
  build(t) {
    const boxes = t.boxes(5, 0.04), balls = t.balls(3, 24), rods = t.rods(10), X = (p: number) => (p - 3.2) * 0.29
    return (mode, step, c) => {
      const now = second(step), last = step === LAST, p: V3 = [X(ballAt(mode, now)), 0.09, 0]
      boxes.box(0, [0, -0.02, 0], [2.1, 0.03, 0.62], fade(c.muted, c, 0.45))
      boxes.box(1, [X(4), last ? 0.78 : 0.17, 0], [0.84, 0.32, 0.36], fade(c.muted, c, 0.15))
      for (let k = 0; k <= 6; k++) rods.rod(k, [X(k), 0.0, 0.25], [X(k), 0.0, 0.31], 0.006, c.text)
      if (!isHiddenAt(step)) { balls.ball(0, p, 0.18, last ? c.green : c.blue); t.label(last ? 'the real ball' : 'seen', p, last ? c.green : c.blue, last && mode !== 'on' ? 6 : 0, -28) }
      if (step > 2) {
        const g: V3 = [X(guessAt(now)), last ? 0.09 : 0.5, last ? 0.2 : 0]
        balls.ball(1, g, last ? 0.15 : 0.17, c.amber)
        t.label('the guess', g, c.amber, last ? 10 : 0, last ? 32 : -26)
        if (last) {
          // the distance as a stack: the place below, the speed on top
          const [place, speed] = parts(mode), h = 0.155, x = X(0.45)
          if (place) { boxes.box(2, [x, (place * h) / 2, 0], [0.16, place * h, 0.16], c.pink); t.small(`place ${place}`, [x + 0.1, (place * h) / 2, 0], c.pink, 30, 2) }
          if (speed) { boxes.box(3, [x, (place + speed / 2) * h + 0.012, 0], [0.16, speed * h, 0.16], fade(c.pink, c, 0.45)); t.small(`speed ${speed}`, [x + 0.1, (place + speed / 2) * h + 0.012, 0], c.pink, 38, speed < 1 ? -8 : 0) }
          t.label(`D = ${distance(mode)}`, [x, distance(mode) * h, 0], distance(mode) ? c.pink : c.green, 0, -22)
        }
      }
      if (!last) t.label('box', [X(4), 0.34, 0.18], c.muted, isHiddenAt(step) ? 74 : 0, 6)
      t.small('0', [X(0), 0, 0.34], c.muted, 0, 10); t.small('2', [X(2), 0, 0.34], c.muted, 0, 10); t.small('4', [X(4), 0, 0.34], c.muted, 0, 10); t.small('6', [X(6), 0, 0.34], c.muted, 0, 10)
    }
  },
})

/** Heaps of answers in front of the truth: one guess, or many small steps. */
export const createBlurScene = lesson({
  yaw: -0.32, pitch: 0.3, fit: [1.08, 0.85], first: 'square', tour: ['square', 'abs', 'many'], speed: 5,
  steps: (m) => (m === 'many' ? MOMENTS.length - 1 : 1), wait: (_, s) => (s ? 1.1 : 1.8),
  build(t) {
    const bars = t.boxes(BINS * 2 + 1, 0.05), X = (i: number) => centre(i) * 0.33, H = 1.1, blend = new Color()
    return (mode, step, c) => {
      bars.box(BINS * 2, [0, -0.015, 0], [2.0, 0.02, 0.62], fade(c.muted, c, 0.5))
      const show = mode === 'many' || step > 0, h = answers(mode, mode === 'many' ? step : 0), part = mode === 'many' ? step / (MOMENTS.length - 1) : 1
      for (let i = 0; i < BINS; i++) {
        if (TRUTH[i] > 0.002) bars.box(i, [X(i), (TRUTH[i] * H) / 2, -0.16], [0.056, TRUTH[i] * H, 0.16], c.green)
        // a single guess puts everything into one bin: that bar is cut, so that it fits the picture
        if (show && h[i] > 0.002) { const y = Math.min(0.72, h[i] * H); bars.box(BINS + i, [X(i), y / 2, 0.14], [0.056, y, 0.16], blend.copy(c.violet).lerp(c.amber, part).clone()) }
      }
      const at = h.indexOf(Math.max(...h))
      t.label('left', [X(9) - 0.1, 0, 0.3], c.muted, 0, 16); t.label('right', [X(20), 0, 0.3], c.muted, 0, 16); t.label('stone', [0, 0, 0.3], c.muted, 0, 16)
      t.label('real balls', [X(9), TRUTH[9] * H, -0.16], c.green, -16, -20)
      if (show) t.label(mode === 'many' ? (step ? 'answers' : 'pure noise') : 'all answers', [X(at), Math.min(0.72, h[at] * H), 0.14], mode === 'many' && step < 3 ? c.violet : c.amber, 0, -20)
    }
  },
})

/** A cart plans its way around a hole. A wind that it does not know pushes it at every step. */
export const createPlanScene = lesson({
  yaw: -0.3, pitch: 0.82, fit: [1.12, 0.85], first: 'once', tour: ['once', 'again'], speed: 6,
  steps: () => MOVES, wait: (_, s) => (s ? 1.3 : 2.4),
  build(t) {
    const solid = t.boxes(1, 0.02), balls = t.balls(MOVES + 4, 22), rods = t.rods(140)
    const at = (p: P2, y = 0.03): V3 => [(p[0] - 3) * 0.29, y, p[1] * 0.29]
    return (mode, step, c) => {
      const route = ROUTE[mode], here = route[step], fell = fellAt(mode), down = mode === 'once' && fell >= 0 && step >= fell
      solid.box(0, [0, -0.03, 0], [2.0, 0.03, 1.3], fade(c.muted, c, 0.6))
      balls.box(0, at(HOLE, -0.008), [RADIUS * 2 * 0.29, 0.02, RADIUS * 2 * 0.29], fade(c.pink, c, 0.1))   // a flat disc
      balls.ball(1, at(GOAL, 0.05), 0.13, c.green)
      let n = 0
      const from: P2 = mode === 'again' ? here : [0, 0], left = mode === 'again' ? MOVES - step : MOVES
      if (left > 0) {
        const all = plans(from, left), top = best(all)
        if (left > 1) all.filter((p) => p !== top).forEach((p) => p.way.slice(1).forEach((q, i) => rods.rod(n++, at(p.way[i], 0.01), at(q, 0.01), 0.0035, fade(c.amber, c, 0.5))))
        top.way.slice(1).forEach((q, i) => rods.rod(130 + i, at(top.way[i]), at(q), 0.013, c.amber))
      }
      for (let k = 1; k <= Math.min(step, down ? fell : step); k++) rods.rod(120 + k, at(route[k - 1], 0.05), at(route[k], 0.05), 0.016, c.blue)
      const cart = at(down ? route[fell] : here, down ? 0.02 : 0.08)
      balls.ball(2, cart, 0.13, down ? c.pink : c.blue)
      t.label('goal', at(GOAL, 0.1), c.green, 6, -24)
      t.label('hole', at(HOLE, 0), c.pink, 0, 12)
      t.label(down ? 'in the hole' : 'cart', cart, down ? c.pink : c.blue, down ? 0 : -6, down ? -34 : 26)
      if (step && !down) t.label('wind', [cart[0], 0.05, cart[2] - 0.22], c.violet, -40, -8)
      if (!step) t.label('cheapest plan', at(best(plans([0, 0], MOVES)).way[3]), c.amber, 0, -24)
    }
  },
})

/** Two halves of the network of 1992, and their outputs for eight cases. */
export const createAgreeScene = lesson({
  yaw: -0.4, pitch: 0.2, fit: [1.08, 0.85], first: 'agree', tour: ['agree', 'vary'], speed: 5,
  steps: () => 6, wait: (_, s) => (s ? 1 : 2.2),
  build(t) {
    const balls = t.balls(CASES * 2, 20), rods = t.rods(CASES + 1), X = (i: number) => (i - (CASES - 1) / 2) * 0.22, H = 0.48
    return (mode, step, c) => {
      const { a, b } = outputs(LEARNED[mode][step])
      rods.rod(CASES, [-0.95, 0, 0], [0.95, 0, 0], 0.004, c.muted)
      for (let i = 0; i < CASES; i++) {
        const p: V3 = [X(i), a[i] * H, 0.1], q: V3 = [X(i), b[i] * H, -0.1]
        balls.ball(i, p, 0.1, c.blue); balls.ball(CASES + i, q, 0.1, c.green)
        rods.rod(i, p, q, 0.012, c.pink)
      }
      t.label('first half', [X(0), a[0] * H, 0.1], c.blue, -20, a[0] < b[0] ? 24 : -24)
      t.label('second half', [X(7), b[7] * H, -0.1], c.green, 14, b[7] < a[7] ? 24 : -24)
      t.label('case 1', [X(0), -0.76, 0], c.muted, 0, 4); t.label('case 8', [X(7), -0.76, 0], c.muted, 0, 8)
      if (mode === 'agree' && step === 6) t.label('always the same answer', [0, 0, 0.1], c.pink, 0, -34)
    }
  },
})

/** Forty answers side by side, 200 tokens long. A tile is flat while the answer is right (blue: never wrong, green: repaired), and red and raised while it is wrong. */
export const createPathsScene = lesson({
  yaw: -0.62, pitch: 0.62, fit: [1.12, 0.85], first: 'never', tour: ['never', 'often'], speed: 7,
  steps: () => COLUMNS - 1, wait: (_, s) => (s ? 0.7 : 1.6),
  build(t) {
    const tiles = t.boxes(ANSWERS * COLUMNS, 0.12), X = (k: number) => (k - (COLUMNS - 1) / 2) * 0.165, Z = (i: number) => (i - (ANSWERS - 1) / 2) * 0.029
    return (mode, step, c) => {
      WRITTEN[mode].forEach((row, i) => { for (let k = 0; k <= step; k++) { const h = row[k] ? 0.05 : 0.13; tiles.box(i * COLUMNS + k, [X(k), h / 2, Z(i)], [0.15, h, 0.025], [c.blue, c.pink, c.green][stateOf(mode, i, k)]) } })
      t.label('start', [X(0), 0, Z(ANSWERS - 1)], c.muted, 0, 18)
      t.label(`${(COLUMNS - 1) * TOKENS} tokens`, [X(COLUMNS - 1), 0, Z(ANSWERS - 1)], c.muted, 0, 18)
      t.label('40 answers', [X(0) - 0.08, 0, 0], c.muted, -34, 0)
    }
  },
})

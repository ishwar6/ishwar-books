import { Color } from 'three'
import { fade, lesson, type V3 } from '../history/kit'
import { AHEAD, DINO_ROW, DOOR, FRAMES, GOAL, PLANS, ROW, START, STRIDE, TIME, WALL, cloud, film, height, path, seen, way } from './maths7'

/** A picture of tiles becomes one plate of 192 numbers, or stays 196 patches. Then the plan is imagined five steps ahead. */
export const createFrameScene = lesson({
  yaw: -0.95, pitch: 0.22, fit: [1.62, 1.05], first: 'one', tour: ['one', 'all'], speed: 5,
  steps: () => 3, wait: (_, s) => (s === 2 ? 1.8 : 1.5),
  build(t) {
    const tiles = t.boxes(ROW * ROW, 0.05), heads = t.boxes(DINO_ROW * DINO_ROW * (AHEAD + 1), 0.05), plates = t.boxes(AHEAD + 1, 0.1), rods = t.rods(AHEAD + 1), X = (k: number) => -0.3 + k * 0.27
    return (mode, step, c) => {
      const ink = [fade(c.muted, c, 0.55), c.text, c.blue], n = mode === 'one' ? ROW : DINO_ROW, size = 0.92 / n, gap = step ? 0.72 : 0.99
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const u = (i + 0.5) / n, w = (j + 0.5) / n
        tiles.box(j * n + i, [-1.02, 0.46 - w * 0.92, (u - 0.5) * 0.92], [0.03, size * gap, size * gap], ink[seen(u, w)])
      }
      t.label('the picture', [-1.02, 0.5, 0], c.text, 0, -18)
      if (step < 2) return
      const last = step === 3 ? AHEAD : 0
      for (let k = 0; k <= last; k++) {
        const col = k ? c.amber : c.blue
        if (mode === 'one') plates.box(k, [X(k), 0, 0], [0.05, 0.46, 0.07], col)
        else for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) heads.box(k * n * n + j * n + i, [X(k), 0.4 - (j + 0.5) * (0.8 / n), ((i + 0.5) / n - 0.5) * 0.8], [0.02, 0.036, 0.036], fade(col, c, 0.1))
        rods.rod(k, k ? [X(k - 1) + 0.04, 0, 0] : [-0.97, 0, 0], [X(k) - 0.04, 0, 0], 0.01, k ? c.amber : c.muted)
      }
      t.label(mode === 'one' ? '192 numbers' : '196 patches', [X(0), mode === 'one' ? -0.24 : -0.42, 0], c.blue, 0, 20)
      if (last) t.label('5 steps in the head', [X(3.4), mode === 'one' ? 0.24 : 0.42, 0], c.amber, 0, -18)
    }
  },
})

/** Above: the 64 squares. Below: the point of every square, as our run had it. */
export const createFoldScene = lesson({
  yaw: -0.55, pitch: 0.48, fit: [1.75, 1.75], first: 'alone', tour: ['alone', 'sigreg'], speed: 5,
  steps: () => FRAMES - 1, wait: (_, s) => (s ? 1.1 : 1.8),
  build(t) {
    const world = t.boxes(64, 0.1), dots = t.balls(64, 14), net = t.rods(112, 6), strings = t.rods(64, 5), S = 0.34
    return (mode, step, c) => {
      const p = cloud(mode, step), hue = (i: number) => new Color().copy(c.blue).lerp(c.amber, (i % 8) / 7).lerp(c.green, (Math.floor(i / 8) / 7) * 0.55)
      const up = (i: number): V3 => [((i % 8) - 3.5) * 0.13, 0.66, (Math.floor(i / 8) - 3.5) * 0.13], down = (i: number): V3 => [p[i][0] * S, -0.5, p[i][1] * S]
      let r = 0
      for (let i = 0; i < 64; i++) {
        world.box(i, up(i), [0.115, 0.03, 0.115], hue(i)); dots.ball(i, down(i), 0.05, hue(i))
        if (i % 9 === 0 || i % 7 === 0) strings.rod(i, up(i), down(i), 0.0035, fade(hue(i), c, 0.45))
        if (i % 8 < 7) net.rod(r++, down(i), down(i + 1), 0.006, fade(c.muted, c, 0.25))
        if (i < 56) net.rod(r++, down(i), down(i + 8), 0.006, fade(c.muted, c, 0.25))
      }
      t.label('64 squares', [0, 0.68, -0.5], c.text, 0, -18)
      t.label(mode === 'zoom' ? 'their points, enlarged' : 'their points', [0, -0.5, 0.72], film(mode).success > 50 ? c.green : step === FRAMES - 1 ? c.pink : c.text, 0, 22)
    }
  },
})

/** The floor of the two rooms as a landscape: the height is the distance to the goal, as the planner sees it. */
export const createLandScene = lesson({
  yaw: -0.3, pitch: 0.8, fit: [1.72, 1.42], first: 'straight', tour: ['straight', 'along'], speed: 7,
  steps: (m) => path(m).length - 1, wait: (m, s) => (s ? (m === 'walk' ? 0.6 : 0.2) : 2.2),
  build(t) {
    const M = 42, left = t.sheet(M / 2, M, 0.94), right = t.sheet(M / 2, M, 0.94), wall = t.boxes(2, 0.02), marks = t.balls(3, 20), trail = t.rods(60, 6), H = 0.62
    const X = (x: number) => (x - 32) * 0.03, Z = (y: number) => (y - 32) * 0.03
    return (mode, step, c) => {
      const at = (x: number, y: number, up = 0): V3 => [X(x), height(mode, x, y) * H - 0.3 + up, Z(y)]
      const paint = (from: number, wide: number) => (u: number, w: number) => { const x = from + u * wide, y = 3 + w * 57, h = height(mode, x, y); return { p: at(x, y), c: fade(new Color().copy(c.green).lerp(c.blue, Math.min(1, h * 1.7)).lerp(c.violet, Math.max(0, h * 1.5 - 0.6)), c, 0.42) } }
      left.shape(paint(3, WALL - 5)); right.shape(paint(WALL + 2, 26))
      wall.box(0, [X(WALL), -0.06, (Z(3) + Z(DOOR[1] - 5)) / 2], [0.035, 0.5, Z(DOOR[1] - 5) - Z(3)], fade(c.muted, c, 0.25))
      wall.box(1, [X(WALL), -0.06, (Z(DOOR[1] + 5) + Z(61)) / 2], [0.035, 0.5, Z(61) - Z(DOOR[1] + 5)], fade(c.muted, c, 0.25))
      const way = path(mode), now = way[step]
      for (let k = 0; k < step; k++) trail.rod(k, at(way[k][0], way[k][1], 0.03), at(way[k + 1][0], way[k + 1][1], 0.03), 0.011, c.amber)
      marks.ball(0, at(START[0], START[1], 0.03), 0.06, c.blue); marks.ball(1, at(GOAL[0], GOAL[1], 0.04), 0.09, c.green); marks.ball(2, at(now[0], now[1], 0.05), 0.085, c.amber)
      t.label('goal', at(GOAL[0], GOAL[1], 0.06), c.green, 8, -20); t.label('door', [X(WALL), 0.1, Z(DOOR[1])], c.text, 0, -30)
      if (step) t.label('agent', at(now[0], now[1], 0.06), c.amber, -4, -20)
      else t.label('start', at(START[0], START[1], 0.06), c.blue, 0, -20)
    }
  },
})

/** One trip, three clocks. Every floor plans only as far as the goal that the floor above gives it. */
export const createFloorsScene = lesson({
  yaw: -0.3, pitch: 0.36, fit: [2.05, 1.4], first: 'three', tour: ['flat', 'three'], speed: 6,
  steps: (m) => (m === 'flat' ? 1 : 3), wait: () => 2,
  build(t) {
    const beads = t.balls(60, 14), rods = t.rods(60), floors = t.boxes(3, 0.03), Y = [-0.55, 0.02, 0.59]
    return (mode, step, c) => {
      const at = (f: number, time: number): V3 => { const [x, z] = way(time); return [x, Y[f] + 0.05, z] }, flat = mode === 'flat'
      for (let f = 0; f < (flat ? 1 : 3); f++) {
        floors.box(f, [0, Y[f], 0], [2.25, 0.02, 1.1], fade(c.muted, c, 0.72))
        const n = TIME / STRIDE[f], plans = flat ? (step ? n : 0) : step >= 3 - f ? PLANS[f] : 0
        for (let k = 0; k <= n; k++) {
          const on = k > 0 && k <= plans, id = f * 18 + k, end = k === n && (flat || f === 2)
          beads.ball(id, at(f, k * STRIDE[f]), end ? 0.1 : k === 0 ? 0.085 : on ? 0.07 : 0.035, end ? c.green : k === 0 ? c.blue : on ? c.amber : c.text)
          if (on) rods.rod(id, at(f, (k - 1) * STRIDE[f]), at(f, k * STRIDE[f]), 0.014, c.amber)
        }
      }
      t.label('goal', at(flat ? 0 : 2, TIME), c.green, 0, -22)
      if (flat) { t.label('5 steps each', at(0, 20), c.text, 0, -30); return }
      if (step >= 2) rods.rod(57, at(2, 20), at(1, 20), 0.009, c.green)
      if (step >= 3) rods.rod(58, at(1, 10), at(0, 10), 0.009, c.green)
      if (step >= 2) t.label('sub-goal', at(1, 20), c.green, 46, -6)
      if (step >= 3) t.label('sub-goal', at(0, 10), c.green, 48, 14)
      for (const [f, n] of [[2, 20], [1, 10], [0, 5]]) t.small(`${n} steps`, [-1.1, Y[f], 0.55], c.text, 26, 12)
    }
  },
})

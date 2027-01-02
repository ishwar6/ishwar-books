import { fade, lesson, type V3 } from '../history/kit'
import { BOX, CUT, DUE, FRAMES, G, KEY, MASKS, MOVES, PLACE, T, TILES, TURN, ball, behind, change, far, inHole, kept, noise, places, pull, type Clip, type Mask, type Move, type Pull } from './maths5'

/** A block of video: 8 sheets of 14 x 14 tokens. Hidden tokens are taken out. Then one hidden place is followed through time. */
export const createTubesScene = lesson({
  yaw: -0.62, pitch: 0.3, fit: [1.52, 1.3], first: 'single', tour: ['single', 'tube', 'short', 'long'], speed: 6,
  steps: (m) => (m === 'short' || m === 'long' ? 3 : 2), wait: (_, s) => (s ? 2.6 : 1.5),
  build(t) {
    const cells = t.boxes(T * G * G, 0.05), rods = t.rods(1), marks = t.boxes(T, 0.05), D = 0.078
    const at = (k: number, p: number): V3 => [(p % G - (G - 1) / 2) * D, ((G - 1) / 2 - Math.floor(p / G)) * D, (k - (T - 1) / 2) * 0.135]
    return (mode, step, c) => {
      const m = MASKS[mode as Mask], left = step > 2 ? kept(mode as Mask) : null
      for (let i = 0; i < m.length; i++) {
        const k = Math.floor(i / (G * G)), p = i % (G * G)
        if (left) { if (!m[i]) cells.box(i, at(k, p), left[i] ? [D * 0.84, D * 0.84, 0.03] : [D * 0.34, D * 0.34, 0.02], left[i] ? c.blue : fade(c.pink, c, 0.3)); continue }
        if (step > 1 && p === PLACE) continue
        if (!step || !m[i]) cells.box(i, at(k, p), [D * 0.84, D * 0.84, 0.03], step > 1 ? fade(c.blue, c, 0.55) : fade(c.blue, c, 0.06 * k))
      }
      if (step === 2) {
        for (let k = 0; k < T; k++) marks.box(k, at(k, PLACE), [D, D, 0.045], m[k * G * G + PLACE] ? c.green : c.pink)
        rods.rod(0, at(0, PLACE), at(T - 1, PLACE), 0.008, c.green)
      }
      t.label('last frames', at(T - 1, G * (G - 1) + 8), c.muted, 30, 46)
      t.label('first frames', at(0, 2), c.muted, -6, -40)
    }
  },
})

/** Three dials, one for time, one for the row, one for the column. The blue hand is the query, the orange one the key. */
export const createRopeScene = lesson({
  yaw: -0.2, pitch: 0.14, fit: [1.5, 1.62], first: 'both', tour: ['both', 'one'], speed: 6, pitchRange: [-0.1, 0.9],
  steps: (m) => MOVES[m as Move], wait: (m) => (m === 'one' ? 1.1 : 1.6),
  build(t) {
    const N = 40, rims = t.rods(3 * N, 8), hands = t.rods(6), arcs = t.rods(3 * 12, 8), hubs = t.balls(9), R = 0.33, X = (i: number) => [0, -0.44, 0.44][i], Y = (i: number) => (i ? -0.43 : 0.47)
    const on = (i: number, deg: number, r: number, z = 0): V3 => [X(i) + Math.sin((deg * Math.PI) / 180) * r, Y(i) + Math.cos((deg * Math.PI) / 180) * r, z]
    return (mode, step, c) => {
      const now = places(mode as Move, step)
      for (let i = 0; i < 3; i++) {
        for (let k = 0; k < N; k++) rims.rod(i * N + k, on(i, (k * 360) / N, R), on(i, ((k + 1) * 360) / N, R), 0.008, fade(c.muted, c, 0.35))
        const a = now.q[i] * TURN, b = now.s[i] * TURN
        hands.rod(i * 2, on(i, 0, 0, 0.05), on(i, a, R * 0.9, 0.05), 0.02, c.blue); hands.rod(i * 2 + 1, on(i, 0, 0, -0.03), on(i, b, R * 0.9, -0.03), 0.02, c.amber)
        hubs.ball(i * 3, [X(i), Y(i), 0.01], 0.07, c.text); hubs.ball(i * 3 + 1, on(i, a, R * 0.9, 0.05), 0.07, c.blue); hubs.ball(i * 3 + 2, on(i, b, R * 0.9, -0.03), 0.07, c.amber)
        if (a !== b) for (let k = 0; k < 12; k++) arcs.rod(i * 12 + k, on(i, b + ((a - b) * k) / 12, R * 0.45), on(i, b + ((a - b) * (k + 1)) / 12, R * 0.45), 0.012, c.green)
        t.label(`${['time', 'row', 'column'][i]}: ${now.parts[i].toFixed(2).replace('-', '\u2212')}`, [X(i), Y(i) - R, 0], a === b ? c.text : c.green, 0, 20)
      }
    }
  },
})

/** The floor is one frame of 14 x 14 patches with a hole. A pillar is the weight of a visible patch in the context loss. */
export const createWeightScene = lesson({
  yaw: -0.55, pitch: 0.62, fit: [1.62, 1.12], first: 'none', tour: ['none', 'same', 'near'], speed: 5,
  steps: (m) => (m === 'none' ? 0 : 8), wait: () => 0.35,
  build(t) {
    const tiles = t.boxes(G * G, 0.05), posts = t.boxes(G * G, 0.05), D = 0.1, L = -0.22
    return (mode, step, c) => {
      for (let i = 0; i < G * G; i++) {
        const y = Math.floor(i / G), x = i % G, hole = inHole(y, x), d = far(y, x), w = pull(mode as Pull, d), px = (x - 6.5) * D, pz = (y - 6.5) * D
        tiles.box(i, [px, L, pz], [D * 0.88, 0.025, D * 0.88], hole ? c.amber : mode === 'none' ? fade(c.muted, c, 0.45) : fade(c.blue, c, 0.35))
        if (!hole && w && d <= step) posts.box(i, [px, L + 0.0125 + w * 0.45, pz], [D * 0.6, w * 0.9, D * 0.6], fade(c.green, c, 0.6 - w * 1.2))
      }
      t.label('hidden: the prediction loss', [-0.1, mode === 'none' ? L : 0.25, -0.1], c.amber, 0, mode === 'none' ? -24 : -30)
      t.label(mode === 'none' ? 'visible: no loss of their own' : 'visible: the context loss', [0, L, 0.7], mode === 'none' ? c.pink : c.green, 0, 24)
    }
  },
})

/** A wall with faint noise, a box on a table, and a ball. In front: what the detector without physics measures, frame by frame. */
export const createSpliceScene = lesson({
  yaw: -0.3, pitch: 0.24, fit: [1.95, 1.26], first: 'real', tour: ['real', 'spliced', 'repaired'], speed: 9,
  steps: () => FRAMES - 1, wait: (m, s) => (m !== 'real' && (s === CUT || s === DUE) ? 2.2 : 0.5),
  build(t) {
    const wall = t.boxes(TILES.x * TILES.y, 0.03), things = t.boxes(2, 0.04), balls = t.balls(1, 24), bars = t.boxes(FRAMES, 0.05), W = 0.98, D = (2 * W) / TILES.x
    return (mode, step, c) => {
      const clip = mode as Clip, n = noise(clip, step), x = ball(clip, step)
      n.forEach((g, i) => wall.box(i, [-W + D * (i % TILES.x + 0.5), 0.56 - D * (Math.floor(i / TILES.x) + 0.5), -0.42], [D * 0.94, D * 0.94, 0.03], fade(c.muted, c, 0.62 + g * 0.13)))
      things.box(0, [0, -0.24, 0], [2 * W, 0.04, 0.84], fade(c.muted, c, 0.5))
      things.box(1, [0, 0, 0.14], [BOX * 2 * W, 0.44, 0.06], fade(c.blue, c, 0.15))
      if (x !== null) balls.ball(0, [x * W, -0.11, -0.1], 0.22, c.amber)
      for (let f = 0; f <= step; f++) { const h = Math.max(0.012, change(clip, f) * 0.16); bars.box(f, [-W + ((f + 0.5) * 2 * W) / FRAMES, -0.56 + h / 2, 0.42], [0.08, h, 0.06], h > 0.05 ? c.pink : fade(c.muted, c, 0.2)) }
      t.label('change of the wall', [-W, -0.56, 0.42], c.muted, 60, 30)
      if (clip === 'spliced' && step >= CUT) t.label('the splice', [-W + ((CUT + 0.5) * 2 * W) / FRAMES, -0.3, 0.42], c.pink, 44, -6)
      if (clip !== 'real' && step >= DUE) t.label('where is the ball?', [BOX * W + 0.22, -0.11, 0], c.pink, 20, 0)
      if (x !== null && !behind(x)) t.label('ball', [x * W, 0, -0.1], c.amber, 0, -14)
    }
  },
})

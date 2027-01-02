import { Color } from 'three'
import { fade, lesson, type V3 } from './kit'
import { DEEP, DIGITS, EXAMPLES, LAYER, LOOK, MASKS, PICTURE, STOP, WIDE, fit, layer } from './maths2'

/** Two hidden layers and three outputs. In training, each example meets another half of the team. */
export const createTeamScene = lesson({
  yaw: -0.55, pitch: 0.22, fit: [1.48, 1.02], first: 'train', tour: ['train', 'use'], speed: 9,
  steps: (m) => (m === 'train' ? EXAMPLES - 1 : 0), wait: () => 1.5,
  build(t) {
    const balls = t.balls(LAYER * 2 + 3, 20), links = t.rods(LAYER * LAYER + LAYER * 3)
    const P = (l: number, i: number): V3 => (l < 2 ? [l ? 0.25 : -1, 0.5 - Math.floor(i / 3) * 0.5, (1 - (i % 3)) * 0.5] : [1.2, 0.5 - i * 0.5, 0])
    return (mode, step, c) => {
      const on = (l: number, i: number) => l === 2 || mode === 'use' || MASKS[step][l * LAYER + i], r = mode === 'use' ? 0.0045 : 0.009
      for (let l = 0; l < 3; l++) for (let i = 0; i < (l < 2 ? LAYER : 3); i++) balls.ball(l * LAYER + i, P(l, i), on(l, i) ? 0.19 : 0.1, l === 2 ? c.green : on(l, i) ? c.blue : fade(c.muted, c, 0.5))
      let k = 0
      for (let l = 0; l < 2; l++) for (let i = 0; i < LAYER; i++) for (let j = 0; j < (l ? 3 : LAYER); j++, k++) if (on(l, i) && on(l + 1, j)) links.rod(k, P(l, i), P(l + 1, j), r, fade(l ? c.green : c.blue, c, 0.45))
      t.label('hidden 1', [-1, -0.5, 0.5], c.blue, 0, 30)
      t.label('hidden 2', [0.25, -0.5, 0.5], c.blue, 0, 30)
      t.label('answer', [1.2, -0.5, 0], c.green, 0, 30)
    }
  },
})

/** A 3 by 3 window slides over a picture of 6 by 6. Each place gives one cell of the map above it. */
export const createSlideScene = lesson({
  yaw: -0.5, pitch: 0.55, fit: [1.25, 1.38], first: 'edge', tour: ['edge', 'moved', 'flat'], speed: 14,
  steps: () => 15, wait: (_, s) => (s ? 0.42 : 1),
  build(t) {
    const pixels = t.boxes(36, 0.06), map = t.boxes(16, 0.06), rods = t.rods(8), D = 0.27, LOW = -0.72, UP = 0.5
    const X = (k: number, r: number, y: number): V3 => [(k - 2.5) * D, y, (r - 2.5) * D]
    return (mode, step, c) => {
      const R = Math.floor(step / 4), K = step % 4, v = fit(mode, R, K), col = v ? c.green : c.amber
      for (let r = 0; r < 6; r++) for (let k = 0; k < 6; k++) {
        const on = PICTURE[mode](r, k), under = r >= R && r < R + 3 && k >= K && k < K + 3
        pixels.box(r * 6 + k, X(k, r, LOW), [D * 0.9, 0.06, D * 0.9], on ? (under ? c.blue : fade(c.blue, c, 0.45)) : fade(c.muted, c, under ? 0.25 : 0.65))
      }
      for (let i = 0; i <= step; i++) {
        const r = Math.floor(i / 4), k = i % 4, h = 0.03 + fit(mode, r, k) * 0.12, p = X(k + 1, r + 1, UP)
        map.box(i, [p[0], UP + h / 2, p[2]], [D * 0.9, h, D * 0.9], h > 0.1 ? c.green : fade(c.muted, c, 0.3))
      }
      const at = X(K + 1, R + 1, UP), e = D * 1.5, q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]): V3 => [at[0] + a * e, LOW + 0.06, at[2] + b * e])
      q.forEach((p, i) => { rods.rod(i, p, q[(i + 1) % 4], 0.014, col); rods.rod(4 + i, p, [at[0], UP - 0.02, at[2]], 0.005, fade(col, c, 0.3)) })
      t.label('the picture', X(5, 5, LOW), c.blue, -10, 30)
      t.label('the map', X(1, 1, UP + 0.1), c.green, -30, -34)
      t.label(String(v), [at[0], UP + 0.05 + v * 0.12, at[2]], col, 0, -20)
    }
  },
})

/** A row of digits is read, and written backwards. Everything goes through one point, or each step looks back. */
export const createLookScene = lesson({
  yaw: -0.2, pitch: 0.34, fit: [1.72, 1.04], first: 'one', tour: ['one', 'back'], speed: 9,
  steps: () => DIGITS.length, wait: (_, s) => (s ? 0.8 : 1.2),
  build(t) {
    const tiles = t.boxes(16, 0.12), links = t.rods(16), ball = t.balls(1, 24), n = DIGITS.length
    const IN = (i: number): V3 => [(i - 3.5) * 0.37, -0.62, 0.45], OUT = (i: number): V3 => [(i - 3.5) * 0.37, 0.58, -0.45]
    return (mode, step, c) => {
      const one = mode === 'one', now = step - 1
      DIGITS.forEach((d, i) => {
        const lit = !one && now >= 0 && LOOK[now][0] === i
        tiles.box(i, IN(i), [0.3, 0.3, 0.1], lit ? c.amber : fade(c.blue, c, 0.1))
        t.small(String(d), [IN(i)[0], IN(i)[1], 0.52], c.bg)
        if (one) links.rod(i, IN(i), [0, 0, 0], 0.011, fade(c.blue, c, 0.35))
      })
      if (one) ball.ball(0, [0, 0, 0], 0.26, c.pink)
      for (let i = 0; i < step; i++) {
        tiles.box(8 + i, OUT(i), [0.3, 0.3, 0.1], i === now ? c.green : fade(c.green, c, 0.15))
        t.small(String(DIGITS[n - 1 - i]), [OUT(i)[0], OUT(i)[1], -0.38], c.bg)
        links.rod(8 + i, one ? [0, 0, 0] : IN(LOOK[i][0]), OUT(i), i === now ? 0.02 : 0.007, i === now ? c.amber : fade(c.muted, c, 0.3))
      }
      t.label('read', IN(0), c.blue, 0, 32)
      t.label('written backwards', OUT(1), c.green, 0, -32)
      if (one) t.label('one vector', [0, 0, 0], c.pink, 74, 0)
    }
  },
})

/** A toy game tree seen from the side. Every ball is a position; the search looks at the coloured ones. */
export const createTreeScene = lesson({
  yaw: 0.3, pitch: 0.24, fit: [1.55, 1.2], first: 'all', tour: ['all', 'policy', 'both'], speed: 6,
  steps: (m) => (m === 'both' ? STOP : DEEP), wait: () => 1,
  build(t) {
    const total = (WIDE ** (DEEP + 1) - 1) / (WIDE - 1), balls = t.balls(total, 7), rods = t.rods(total)
    const rad = [0, 0.5, 0.86, 1.14, 1.36], size = [0.16, 0.11, 0.075, 0.05, 0.032]
    // each position: its place on a circle, its parent, and if the policy keeps it
    const nodes: { p: V3; up: number; level: number; keep: boolean }[] = [{ p: [0, 0.86, 0], up: -1, level: 0, keep: true }]
    for (let l = 1, from = 0; l <= DEEP; l++) {
      const n = WIDE ** (l - 1)
      for (let j = 0; j < n; j++) for (let m = 0; m < WIDE; m++) {
        const a = ((j * WIDE + m + 0.5) / (n * WIDE)) * Math.PI * 2, up = from + j
        nodes.push({ p: [Math.cos(a) * rad[l], 0.86 - l * 0.35, Math.sin(a) * rad[l]], up, level: l, keep: nodes[up].keep && (m === 1 || m === 3) })
      }
      from += n
    }
    return (mode, step, c) => {
      nodes.forEach((n, i) => {
        const seen = n.level <= step && (mode === 'all' || n.keep) && layer(mode, n.level) > 0, leaf = mode === 'both' && n.level === STOP
        const col = leaf ? c.green : mode === 'all' ? c.blue : c.amber
        if (!seen) { if (n.level <= 3) balls.ball(i, n.p, size[n.level] * 0.45, fade(c.muted, c, 0.6)); return }
        balls.ball(i, n.p, size[n.level] * (mode === 'all' ? 1 : 1.5), n.level ? col : c.text)
        if (n.up >= 0) rods.rod(i, nodes[n.up].p, n.p, mode === 'all' ? [0, 0.008, 0.005, 0.003, 0.0016][n.level] : 0.012, fade(new Color().copy(col), c, 0.35))
      })
      t.label('the board now', nodes[0].p, c.text, 0, -24)
      if (mode === 'both' && step >= STOP) t.label('value network: who is winning?', [0, 0.86 - STOP * 0.35, rad[STOP]], c.green, 0, 34)
      if (mode === 'policy' && step) t.label('policy network: 2 moves of 5', [0, 0.86 - 0.35, rad[1]], c.amber, 0, 30)
    }
  },
})

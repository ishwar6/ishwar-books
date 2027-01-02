import { Color } from 'three'
import { fade, lesson, type V3 } from './kit'
import { BUDGET, E, GUESS, K, PLACES, Q, SPOTS, TEXT, THETA, TRUE, TURNS, JOINS, angle, arrivals, loss, pieces } from './maths7'

/** The loss as a landscape over size and reading. All points of one budget lie on one road across it. */
export const createBudgetScene = lesson({
  yaw: -2.36, pitch: 0.42, fit: [1.5, 1.36], first: 'gopher', tour: ['gopher', 'chinchilla', 'best'], speed: 3,
  steps: () => 0, wait: () => 1,
  build(t) {
    const land = t.sheet(25, 25, 0.9), road = t.rods(40), ball = t.balls(3, 20), N0 = 10, N1 = 12, D0 = 11, D1 = 13.4
    const P = (n: number, d: number, up = 0): V3 => [((Math.log10(n) - N0) / (N1 - N0) - 0.5) * 2, -1.05 + (loss(n, d) - E) * 3.4 + up, (0.5 - (Math.log10(d) - D0) / (D1 - D0)) * 2]
    return (mode, _, c) => {
      land.shape((u, w) => { const n = 10 ** (N0 + u * (N1 - N0)), d = 10 ** (D0 + w * (D1 - D0)); return { p: P(n, d), c: new Color().copy(fade(c.blue, c, 0.05)).lerp(fade(c.muted, c, 0.3), Math.min(1, (loss(n, d) - E - 0.1) / 0.32)) } })
      // the road runs from the largest model that still reads 1e11 tokens to the smallest one on the map
      const at = (i: number) => { const n = 10 ** (N0 + (i / 40) * (Math.log10(BUDGET / 6 / 10 ** D0) - N0)); return P(n, BUDGET / 6 / n, 0.012) }
      for (let i = 0; i < 40; i++) { const a = at(i), b = at(i + 1); if (a[2] >= -1.001 && a[0] <= 1) road.rod(i, a, b, 0.012, c.amber) }
      Object.keys(SPOTS).forEach((id, i) => ball.ball(i, P(...SPOTS[id], 0.05), id === mode ? 0.15 : 0.07, id === mode ? (id === 'gopher' ? c.pink : c.green) : c.text))
      t.label({ gopher: 'Gopher', chinchilla: 'Chinchilla', best: 'lowest point of the road' }[mode]!, P(...SPOTS[mode], 0.1), mode === 'gopher' ? c.pink : c.green, 0, -24)
      t.label('larger models', P(1e12, 2e12), c.muted, 0, 26)
      t.label('more reading', P(7e10, 10 ** D1), c.muted, 0, 26)
    }
  },
})

/** Words as rows of tiles. A row is as deep as its word is frequent. Tiles join when their pair is the most frequent. */
export const createTilesScene = lesson({
  yaw: -0.24, pitch: 0.3, fit: [1.52, 1.12], first: 'learn', tour: ['learn', 'use'], speed: 7,
  steps: () => JOINS.length, wait: (_, s) => (s ? 1.25 : 1.5),
  build(t) {
    const tiles = t.boxes(36, 0.04), W = 0.33
    return (mode, step, c) => {
      const rows: [string, number][] = mode === 'learn' ? TEXT : [['lowest', 1]], join = step ? JOINS[step - 1][0] + JOINS[step - 1][1] : ''
      let k = 0
      rows.forEach(([word, n], r) => {
        let x = (-W * 7) / 2
        const y = mode === 'learn' ? 0.66 - r * 0.45 : 0, deep = n * 0.14
        pieces(word, step).forEach((p) => {
          const w = p.length * W, now = p === join, col = now ? c.amber : p.length > 1 ? c.green : fade(c.blue, c, 0.1)
          tiles.box(k++, [x + w / 2, y, -deep / 2], [w - 0.035, 0.3, deep], col)
          t.small(p, [x + w / 2, y, 0.03], c.bg)
          x += w
        })
        if (mode === 'learn') t.small(`${n} times`, [x, y, 0], c.text, 34)
      })
    }
  },
})

/** Two dials. Each word turns its hand by 0.3 for every position, and the dial in the middle compares the two hands. */
export const createHandsScene = lesson({
  yaw: -0.1, pitch: 0.14, fit: [1.62, 0.98], first: 'near', tour: ['near', 'late', 'far'], speed: 14,
  steps: () => TURNS + 1, wait: (_, s) => (s === 0 ? 1.3 : s === TURNS ? 0.6 : 0.09),
  build(t) {
    const dials = t.rods(3, 48), hands = t.rods(4), arc = t.rods(16), dots = t.balls(2, 16), R = 0.42
    const mid: V3[] = [[-1.06, 0.12, 0], [1.06, 0.12, 0], [0, -0.12, 0.3]]
    const tip = (o: V3, a: number, len: number, z = 0.06): V3 => [o[0] + Math.cos(a) * len, o[1] + Math.sin(a) * len, o[2] + z]
    return (mode, step, c) => {
      const [pq, pk] = PLACES[mode], f = Math.min(step, TURNS) / TURNS, aq = angle(Q) + pq * THETA * f, ak = angle(K) + pk * THETA * f, both = step > TURNS
      mid.forEach((o, i) => { if (i < 2 || both) dials.rod(i, [o[0], o[1], o[2] - 0.03], [o[0], o[1], o[2] + 0.03], R, fade(c.muted, c, 0.72)) })
      const lq = Math.hypot(...(Q as [number, number])) * 0.37, lk = Math.hypot(...(K as [number, number])) * 0.37, z = (o: V3): V3 => [o[0], o[1], o[2] + 0.06]
      hands.rod(0, z(mid[0]), tip(mid[0], ak, lk), 0.026, c.amber)
      hands.rod(1, z(mid[1]), tip(mid[1], aq, lq), 0.026, c.blue)
      dots.ball(0, tip(mid[0], ak, lk), 0.085, c.amber)
      dots.ball(1, tip(mid[1], aq, lq), 0.085, c.blue)
      if (both) {
        hands.rod(2, z(mid[2]), tip(mid[2], ak, lk), 0.026, c.amber)
        hands.rod(3, z(mid[2]), tip(mid[2], aq, lq), 0.026, c.blue)
        for (let i = 0; i < 16; i++) { const g = (k: number) => tip(mid[2], ak + ((aq - ak) * k) / 16, 0.17); arc.rod(i, g(i), g(i + 1), 0.012, c.green) }
        t.label('angle between them', [mid[2][0], mid[2][1] + R, mid[2][2]], c.green, 0, -18)
      }
      t.label(`key at ${pk}`, [mid[0][0], mid[0][1] - R, 0], c.amber, 0, 24)
      t.label(`query at ${pq}`, [mid[1][0], mid[1][1] - R, 0], c.blue, 0, 24)
    }
  },
})

/** A hundred tokens pile up in front of eight experts. */
export const createCrowdScene = lesson({
  yaw: -0.36, pitch: 0.34, fit: [1.55, 1.1], first: 'none', tour: ['none', 'bias'], speed: 9,
  steps: () => 100, wait: (_, s) => (s ? 0.07 : 0.8),
  build(t) {
    const balls = t.balls(100, 14), pads = t.boxes(8, 0.06), X = (e: number) => (e - 3.5) * 0.36, L = -0.66
    const plan: Record<string, ReturnType<typeof arrivals>> = { none: arrivals('none'), bias: arrivals('bias') }
    return (mode, step, c) => {
      const tall = new Array(8).fill(0)
      for (let e = 0; e < 8; e++) pads.box(e, [X(e), L - 0.03, 0], [0.3, 0.04, 0.3], fade(c.muted, c, 0.45))
      for (let i = 0; i < step; i++) {
        const { e, j } = plan[mode][i], top = e === 0 || e === 7
        balls.ball(i, [X(e) + ((j % 2) - 0.5) * 0.13, L + 0.06 + Math.floor(j / 4) * 0.13, ((Math.floor(j / 2) % 2) - 0.5) * 0.13], 0.125, top ? (e ? c.pink : c.amber) : c.blue)
        tall[e] = j + 1
      }
      const y = (e: number) => L + 0.1 + Math.ceil(tall[e] / 4) * 0.13
      t.label(`busiest: ${tall[0]}`, [X(0), y(0), 0], c.amber, 14, -18)
      t.label(`idlest: ${tall[7]}`, [X(7), y(7), 0], c.pink, -10, -18)
    }
  },
})

/** A block of four layers and two machines: a copy for each, a half of every layer for each, or half of the layers for each. */
export const createSplitScene = lesson({
  yaw: -0.5, pitch: 0.34, fit: [1.5, 1.1], first: 'data', tour: ['data', 'matrix', 'stack'], speed: 4.5,
  steps: () => 2, wait: (_, s) => (s ? 1.4 : 1.1),
  build(t) {
    const cells = t.boxes(64, 0.08), links = t.rods(4), D = 0.24, Y = (l: number) => (l - 1.5) * 0.3
    return (mode, step, c) => {
      const apart = step ? (mode === 'stack' ? 0.24 : 0.5) : 0, hue = [c.blue, c.amber]
      // 4 layers x 4 columns x 2 rows, and a second set for the copy
      for (let s = 0; s < 2; s++) for (let l = 0; l < 4; l++) for (let k = 0; k < 4; k++) for (let r = 0; r < 2; r++) {
        const i = s * 32 + l * 8 + k * 2 + r, z = (r - 0.5) * D
        if (mode === 'data') { if (s === 0 || step) cells.box(i, [(k - 1.5) * D + (step ? (s ? 0.74 : -0.74) : 0), Y(l), z], [D * 0.9, 0.17, D * 0.9], step ? hue[s] : fade(c.text, c, 0.3)); continue }
        if (s) continue
        const m = mode === 'matrix' ? (k > 1 ? 1 : 0) : l > 1 ? 1 : 0, side = m ? 1 : -1
        cells.box(i, [(k - 1.5) * D + (mode === 'matrix' ? side * apart * 0.6 : side * (step ? 0.5 : 0)), Y(l) + (mode === 'stack' ? side * apart * 0.4 : 0), z], [D * 0.9, 0.17, D * 0.9], step ? hue[m] : fade(c.text, c, 0.3))
      }
      if (step > 1) {
        if (mode === 'data') links.rod(0, [-0.26, 0, 0], [0.26, 0, 0], 0.035, c.green)
        if (mode === 'matrix') for (let l = 0; l < 4; l++) links.rod(l, [-0.3, Y(l), 0], [0.3, Y(l), 0], 0.022, c.green)
        if (mode === 'stack') links.rod(0, [-0.35, Y(1) + 0.01, 0], [0.35, Y(2) - 0.01, 0], 0.03, c.green)
      }
      const x = mode === 'data' ? 0.74 : mode === 'matrix' ? 0.56 : 0.5
      if (step) { t.label('machine 1', [-x, mode === 'stack' ? Y(0) - 0.1 : Y(0), 0.2], c.blue, 0, 30); t.label('machine 2', [x, mode === 'stack' ? Y(3) + 0.1 : Y(0), 0.2], c.amber, 0, mode === 'stack' ? -34 : 30) }
      else t.label('4 layers', [0, Y(3), 0], c.text, 0, -28)
    }
  },
})

/** The small model lays down four words. The large model looks at all of them in one pass. */
export const createAheadScene = lesson({
  yaw: -0.3, pitch: 0.34, fit: [1.5, 1.0], first: 'draft', tour: ['draft', 'plain'], speed: 7,
  steps: (m) => (m === 'draft' ? 7 : 6), wait: (m, s) => (m === 'plain' ? 1.1 : s < 4 ? 0.55 : 1.5),
  build(t) {
    const tiles = t.boxes(8, 0.1), big = t.boxes(1, 0.06), beams = t.rods(4), X = (i: number) => (i - 1.5) * 0.68, LOW = -0.5
    const word = (i: number, text: string, y: number, z: number, col: Color, ink: Color) => { tiles.box(i, [X(i % 4), y, z], [0.56, 0.24, 0.12], col); t.small(text, [X(i % 4), y, z + 0.08], ink) }
    return (mode, step, c) => {
      const draft = mode === 'draft', ink = c.bg, busy = draft ? step === 5 : step % 2 === 1
      big.box(0, [0, 0.52, -0.2], [2.6, 0.3, 0.5], busy ? c.blue : fade(c.blue, c, 0.55))
      t.label('large model', [0, 0.67, 0], c.blue, 0, -24)
      if (draft) {
        const checked = step >= 6
        for (let i = 0; i < Math.min(4, step); i++) {
          if (i === 3 && step >= 7) continue   // its ground is gone
          if (i === 2 && checked) word(4 + i, TRUE[2], LOW, 0.1, fade(c.blue, c, 0.1), ink)
          else word(i, GUESS[i], LOW, 0.1, checked ? (i < 2 ? fade(c.green, c, 0.1) : fade(c.muted, c, 0.3)) : fade(c.amber, c, 0.15), ink)
        }
        if (busy) for (let i = 0; i < 4; i++) beams.rod(i, [X(i), 0.37, -0.1], [X(i), LOW + 0.14, 0.1], 0.014, c.blue)
        t.label(step < 5 ? 'guesses of the small model' : step === 5 ? 'all four in one pass' : step === 6 ? '\u201cold\u201d becomes \u201cred\u201d' : '3 words from 1 pass', [0, LOW - 0.14, 0.15], step < 5 ? c.amber : c.green, 0, 28)
      } else {
        const done = Math.ceil(step / 2), now = done - 1
        for (let i = 0; i < done; i++) word(4 + i, TRUE[i], LOW, 0.1, fade(c.blue, c, 0.1), ink)
        if (busy) beams.rod(now, [X(now), 0.37, -0.1], [X(now), LOW + 0.14, 0.1], 0.014, c.blue)
        t.label(`${done} ${done === 1 ? 'word' : 'words'} from ${done} ${done === 1 ? 'pass' : 'passes'}`, [0, LOW - 0.14, 0.15], c.text, 0, 28)
      }
    }
  },
})

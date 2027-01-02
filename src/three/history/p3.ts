import data from './data.json'
import { fade, lesson, type V3 } from './kit'
import { BANK, CHAINS, MOMENTS, P, RIVER, SENTENCE, TOTAL, cells } from './maths3'

/** One sentence on a ring of chairs. A memory goes from word to word, or every pair of words meets at once. */
export const createMeetScene = lesson({
  yaw: 0.1, pitch: 0.72, fit: [1.5, 1.05], first: 'rnn', tour: ['rnn', 'att'], speed: 9,
  steps: (m) => (m === 'rnn' ? SENTENCE.length - 1 : 1), wait: (m, s) => (m === 'att' ? 1.3 : s ? 0.7 : 1.1),
  build(t) {
    const n = SENTENCE.length, seats = t.boxes(n, 0.2), memory = t.balls(1, 24), links = t.rods(n * n)
    const Q = (i: number, up = 0): V3 => { const a = Math.PI * (1.06 + (i / (n - 1)) * 1.02) + 0.0; return [Math.cos(a) * 1.25, up - 0.12, -Math.sin(a) * 0.95 - 0.45] }
    return (mode, step, c) => {
      const rnn = mode === 'rnn', key = (i: number) => i === BANK || i === RIVER
      for (let i = 0; i < n; i++) seats.box(i, Q(i), [0.2, 0.16, 0.2], key(i) ? c.blue : rnn ? (i <= step ? fade(c.text, c, 0.35) : fade(c.muted, c, 0.6)) : fade(c.text, c, 0.35))
      if (rnn) {
        memory.ball(0, Q(step, 0.24), 0.22, c.amber)
        for (let i = 0; i < step; i++) links.rod(i, Q(i, 0.24), Q(i + 1, 0.24), 0.01, c.amber)
      } else if (step) {
        let k = n
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++, k++) links.rod(k, Q(i), Q(j), key(i) && key(j) ? 0.026 : 0.006, key(i) && key(j) ? c.green : fade(c.muted, c, 0.25))
      }
      t.label('bank', Q(BANK), c.blue, 0, 28)
      t.label('river', Q(RIVER), c.blue, -44, -2)
      t.label('I', Q(0), c.text, 0, 28)
      if (rnn) t.label('memory', Q(step, 0.34), c.amber, 0, -22)
    }
  },
})

/** A field of cells: its width is the reading, its depth is the model, and its area is the bill. */
export const createFieldScene = lesson({
  yaw: -0.55, pitch: 0.72, fit: [1.62, 1.08], first: 'gopher', tour: ['gopher', 'chinchilla'], speed: 3.4,
  steps: () => 0, wait: () => 1,
  build(t) {
    const S = 0.1, boxes = t.boxes(200, 0.08)
    return (mode, _, c) => {
      const [w, d] = cells(mode), col = mode === 'gopher' ? c.amber : c.green
      // the same cells move from one shape into the other: they are numbered along the longer side
      for (let i = 0; i < w * d; i++) {
        const [x, z] = w > d ? [i % w, Math.floor(i / w)] : [Math.floor(i / d), i % d]
        boxes.box(i, [(x - (w - 1) / 2) * S, -0.1, (z - (d - 1) / 2) * S], [S * 0.86, 0.09, S * 0.86], (x + z) % 2 ? col : fade(col, c, 0.18))
      }
      const X = (w * S) / 2, Z = (d * S) / 2
      t.label(mode === 'gopher' ? 'reads 300 billion tokens' : 'reads 1.4 trillion tokens', [0, 0, Z], c.blue, 0, 30)
      t.label(mode === 'gopher' ? '280 billion parameters' : '70 billion parameters', [-X, 0, 0], col, mode === 'gopher' ? -60 : 30, -28)
    }
  },
})

/** Our toy diffusion model at the four moments of the page, one behind the other. */
export const createRollScene = lesson({
  yaw: -0.72, pitch: 0.2, fit: [1.98, 1.16], first: 'draw', tour: ['draw', 'noise'], speed: 3.6,
  steps: () => 3, wait: (_, s) => (s ? 1.9 : 1.5),
  build(t) {
    const n = data.roll['0'].length, dots = t.balls(n * 4, 6), frames = t.rods(16), K = 0.29, Z = (i: number) => (i - 1.5) * 0.98
    const roll = data.roll as unknown as Record<string, [number, number][]>
    return (mode, step, c) => {
      const order = mode === 'draw' ? MOMENTS : [...MOMENTS].reverse()
      for (let s = 0; s <= step; s++) {
        const col = s === step ? (order[s] ? c.amber : c.green) : fade(order[s] ? c.amber : c.green, c, 0.45), z = -Z(s)
        roll[order[s]].forEach(([x, y], i) => { if (Math.abs(x) < 2.9 && Math.abs(y) < 2.9) dots.ball(s * n + i, [z * -1, y * K, -x * K], 0.03, col) })
        const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]): V3 => [Z(s), a * 0.8, b * 0.8])
        q.forEach((p, i) => frames.rod(s * 4 + i, p, q[(i + 1) % 4], 0.004, fade(c.muted, c, 0.3)))
        t.label(order[s] ? `${order[s]} left` : 'no noise', [Z(s), -0.8, 0.8], order[s] ? c.amber : c.green, 0, 16)
      }
    }
  },
})

/** All outcomes of three tries fill a cube. The boxes with two or three right tries are the chance of the vote. */
export const createVoteScene = lesson({
  yaw: -0.6, pitch: 0.42, fit: [1.5, 1.3], first: 'strong', tour: ['strong', 'weak'], speed: 5,
  steps: () => 4, wait: (_, s) => (s ? 1.5 : 1),
  build(t) {
    const boxes = t.boxes(8, 0.03), S = 1.15
    return (mode, step, c) => {
      const p = P[mode], gap = step > 3 ? 0.16 : 0.025
      for (let i = 0; i < 8; i++) {
        const bits = [i & 1, (i >> 1) & 1, (i >> 2) & 1], good = 3 - bits[0] - bits[1] - bits[2]   // a 0 bit is a right try
        const at = [0, 0, 0], size = [0, 0, 0]
        if (bits.some((b, a) => b && step <= a)) continue   // not cut yet: the first box fills this direction
        bits.forEach((b, a) => {
          const cut = step > a, from = b ? p : 0, to = b || !cut ? 1 : p
          size[a] = (to - from) * S
          at[a] = ((from + to) / 2 - 0.5) * S + (cut ? (b ? gap : -gap) : 0)
        })
        const won = good >= 2, col = step < 3 ? fade(c.muted, c, 0.2) : won ? (good === 3 ? c.green : c.blue) : fade(c.muted, c, 0.35)
        boxes.box(i, [at[0], at[1], -at[2]], [size[0], size[1], size[2]], col)
      }
      const e = S / 2 + gap
      if (step >= 1) t.label('try 1 right', [-e + p * S * 0.5, -e, e], c.text, 0, 24)
      if (step >= 2) t.label('try 2 right', [-e, -e + p * S * 0.5, e], c.text, -40, 0)
      if (step >= 3) t.label('try 3 right', [e, -e, e - p * S * 0.5], c.text, 40, 24)
    }
  },
})

/** 200 chains walk 20 steps side by side. A chain with a mistake falls to the floor and stays there. */
export const createChainScene = lesson({
  yaw: -0.38, pitch: 0.36, fit: [1.72, 1.0], first: 'plain', tour: ['plain', 'checked'], speed: 9,
  steps: () => 20, wait: (_, s) => (s ? 0.5 : 1),
  build(t) {
    const balls = t.balls(TOTAL, 10), floor = t.boxes(21, 0.05), X = (k: number) => -1.5 + k * 0.15
    // the order in which the chains fail, mixed so that the holes are spread out
    const rank = Array.from({ length: TOTAL }, (_, i) => (i * 73) % TOTAL)
    return (mode, step, c) => {
      const left = CHAINS[mode]
      for (let k = 0; k <= 20; k++) floor.box(k, [X(k), -0.72, 0], [0.13, 0.02, 1.1], fade(c.muted, c, k <= step ? 0.45 : 0.75))
      const pile = new Array(21).fill(0)
      for (let i = 0; i < TOTAL; i++) {
        const y = Math.floor(i / 20), z = i % 20
        let died = 0
        for (let k = 1; k <= step && !died; k++) if (rank[i] >= left[k]) died = k
        if (!died) balls.ball(i, [X(step), -0.28 + y * 0.1, (z - 9.5) * 0.055], 0.062, c.green)
        else { const q = pile[died]++; balls.ball(i, [X(died) + ((q % 2) - 0.5) * 0.055, -0.68 + Math.floor(q / 36) * 0.05, ((Math.floor(q / 2) % 18) - 8.5) * 0.058], 0.05, c.pink) }
      }
      t.label(`${left[step]} still right`, [X(step), 0.68, 0], c.green, 0, -18)
      t.label('start', [X(0), -0.72, 0.55], c.muted, 0, 18)
      t.label('step 20', [X(20), -0.72, 0.55], c.muted, 0, 18)
    }
  },
})

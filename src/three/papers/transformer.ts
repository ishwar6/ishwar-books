import { at, film, mix, part, type Row } from './film'

const two = (x: number) => x.toFixed(2)
export const softmax = (s: number[]) => { const e = s.map(Math.exp), all = e.reduce((a, b) => a + b); return e.map((x) => x / all) }

// ---- Background: one fixed vector, or a new mix for each word. The numbers are the hand calculation on the page.
const H = [[1, 0], [0, 1], [1, 1]], NEED = [-1, 2], SOURCE = ['the', 'black', 'cat']
const LOOK = softmax(H.map((h) => h[0] * NEED[0] + h[1] * NEED[1])), BLEND = [0, 1].map((d) => H.reduce((a, h, j) => a + LOOK[j] * h[d], 0))
export const createLook = film({
  view: { yaw: -0.3, pitch: 0.42 }, modes: ['one', 'look'], length: 4.6,
  build(f) {
    const words = f.boxes(6, 0.12), out = f.boxes(3, 0.12), rods = f.rods(8), names = SOURCE.map(() => f.name()), share = SOURCE.map(() => f.name(true)), made = f.name(true)
    const X = (j: number) => (j - 1) * 0.95, TOP = 0.28, LOW = -0.78, Z = -0.55, FRONT = 0.75
    const tall = (v: number) => 0.06 + v * 0.42
    return (mode, t, c) => {
      const look = mode === 'look'
      H.forEach((h, j) => {
        const on = look || t > j * 0.6, k = look ? (t > 2 ? 0.75 * (1 - LOOK[j]) : 0) : j < 2 && t > 2 ? 0.7 : 0
        h.forEach((v, d) => words.set(j * 2 + d, X(j) + (d - 0.5) * 0.24, TOP + tall(v) / 2, Z, 0.2, on ? tall(v) : 0, 0.2, f.dim(d ? c.violet : c.blue, k)))
        names[j](SOURCE[j], c.text, X(j), TOP, Z, 0, 16)
        if (look) {
          rods.line(at(X(j), TOP - 0.12, Z), at(0, LOW + 0.5, FRONT), 0.008 + LOOK[j] * 0.06, c.amber, part(t, 0.5, 1.8))
          if (t > 1.6) share[j](LOOK[j].toFixed(3), c.amber, X(j), TOP + 0.66, Z)
        } else if (j < 2) rods.line(at(X(j) + 0.26, TOP + 0.12, Z), at(X(j + 1) - 0.28, TOP + 0.12, Z), 0.02, c.amber, part(t, 0.4 + j * 0.7, 1 + j * 0.7))
      })
      if (!look) rods.line(at(X(2), TOP - 0.12, Z), at(0, LOW + 0.5, FRONT), 0.035, c.amber, part(t, 1.9, 2.7))
      if (t > (look ? 1.9 : 2.7)) {
        const v = look ? BLEND : H[2]
        v.forEach((x, d) => out.set(d, (d - 0.5) * 0.24, LOW + tall(x) / 2, FRONT, 0.2, tall(x), 0.2, d ? c.violet : c.blue))
        made(look ? 'the mix for “noir”' : 'the one vector', c.amber, 0, LOW, FRONT, 0, 20)
      }
      const rows: Row[] = look
        ? [['Vectors the decoder reads', '3, all of them', 'good'], ['Weight of “black”', t > 1.6 ? LOOK[1].toFixed(3) : ' '], ['The mix', t > 1.9 ? `[${BLEND.map((x) => x.toFixed(3)).join(', ')}]` : ' ']]
        : [['Vectors the decoder reads', '1', 'bad'], ['For 5 words', 'the same size'], ['For 50 words', 'the same size', 'bad']]
      return { rows, say: look ? 'The next output word gets a new mix.' : 'Every word must fit in the same small note.' }
    }
  },
})

// ---- Part 1: six steps, or one. The trace is h = tanh(0.5 h + x) with x = 1 for the first word and 0 after it.
const TRACE = [Math.tanh(1)]
while (TRACE.length < 6) TRACE.push(Math.tanh(0.5 * TRACE[TRACE.length - 1]))
export const createTurns = film({
  view: { yaw: -0.5, pitch: 0.42 }, modes: ['rnn', 'attn'], length: (m) => (m === 'rnn' ? 7.2 : 3.6),
  build(f) {
    const words = f.boxes(6, 0.15), states = f.boxes(6, 0.1), rods = f.rods(40), first = f.name(), last = f.name(), now = f.name(true)
    const X = (j: number) => (j - 2.5) * 0.46, FLOOR = -0.55
    return (mode, t, c) => {
      const loop = mode === 'rnn', n = loop ? Math.min(6, Math.floor(t / 1.1)) : t > 1.6 ? 6 : 0, Z = (j: number) => (loop ? 0.75 - j * 0.34 : -0.5)
      for (let j = 0; j < 6; j++) {
        words.set(j, X(j), FLOOR, 1.15, 0.2, 0.1, 0.2, loop ? (j === n ? c.text : f.dim(c.muted, 0.3)) : c.text)
        const h = loop ? 0.03 + TRACE[j] : 0.5
        if (j < n) states.set(j, X(j), FLOOR + h / 2, Z(j), 0.26, h, 0.26, loop ? (j === n - 1 ? c.amber : f.dim(c.amber, 0.35)) : c.green)
        if (loop) {
          if (j && j < n) rods.line(at(X(j - 1), FLOOR + 0.02, Z(j - 1)), at(X(j), FLOOR + 0.02, Z(j)), 0.014, c.text)
          if (j < n) rods.line(at(X(j), FLOOR, 1.05), at(X(j), FLOOR, Z(j)), 0.006, f.dim(c.muted, 0.3))
        } else for (let i = 0; i < 6; i++) rods.line(at(X(i), FLOOR, 1.05), at(X(j), FLOOR, -0.38), j === 5 ? 0.012 : 0.006, j === 5 ? c.blue : f.dim(c.muted, 0.45), part(t, 0.3, 1.5))
      }
      first('word 1', c.text, X(0), FLOOR, 1.15, 0, 18)
      last('word 6', c.text, X(5), FLOOR, 1.15, 0, 18)
      if (n) now(loop ? `step ${n}` : 'step 1: all six', loop ? c.amber : c.green, X(loop ? n - 1 : 2.5), FLOOR + (loop ? TRACE[n - 1] + 0.05 : 0.5), Z(loop ? n - 1 : 0), 0, -24)
      return {
        rows: loop
          ? [['Steps, one after the other', `${n} of 6`, n === 6 ? 'bad' : undefined], ['Trace of word 1 now', n ? TRACE[n - 1].toFixed(4) : ' '], ['From word 1 to word 6', '5 later states']]
          : [['Steps, one after the other', `${n ? 1 : 0} of 1`, 'good'], ['New vectors made together', String(n)], ['From word 1 to word 6', 'one direct link', 'good']],
        say: loop ? 'The steps must wait for each other.' : 'Nobody waits: a GPU can do all six at once.',
      }
    }
  },
})

// ---- Part 2: the position code as three clock hands that move along the text
const HANDS = [0, 32, 64].map((i) => ({ i, speed: 1 / 10000 ** ((2 * i) / 512) })), LAST = 63, SHIFT = 5, FROM = [10, 40]
export const turnOf = (hand: number, k: number) => (HANDS[hand].speed * k * 180) / Math.PI
export const createClocks = film({
  view: { yaw: -0.42, pitch: 0.2 }, modes: ['walk', 'shift'], length: (m) => (m === 'walk' ? 9 : 4.5), speed: 30,
  build(f) {
    const Y = (h: number) => 0.84 - h * 0.84, R = 0.27, X = (p: number) => -1.6 + (p / LAST) * 3.2
    const on = (h: number, p: number, r = R) => at(X(p), Y(h) + Math.cos(HANDS[h].speed * p) * r, Math.sin(HANDS[h].speed * p) * r)
    const spirals = HANDS.map((_, h) => f.trail(Array.from({ length: 631 }, (_, k) => on(h, k / 10)), 0.011)), rods = f.rods(20), dots = f.balls(6), names = HANDS.map(() => f.name()), where = [f.name(true), f.name(true)]
    return (mode, t, c) => {
      const walk = mode === 'walk', k = walk ? 0 : part(t, 1, 3.2) * SHIFT, places = walk ? [part(t, 0.3, 8.7) * LAST] : FROM.map((p) => p + k), hue = [c.amber, c.blue, c.green]
      HANDS.forEach((hand, h) => {
        spirals[h].mesh.material.color.copy(f.dim(hue[h], 0.35))
        rods.line(at(X(0), Y(h), 0), at(X(LAST), Y(h), 0), 0.005, f.dim(c.muted, 0.3))
        places.forEach((p, n) => {
          const tip = on(h, p)
          rods.line(at(X(p), Y(h), 0), tip, 0.02, c.text)
          if (!walk) rods.line(at(X(FROM[n]), Y(h), 0), on(h, FROM[n]), 0.01, f.dim(c.text, 0.55))
          dots.set(h * 2 + n, tip.x, tip.y, tip.z, 0.11, 0.11, 0.11, hue[h])
        })
        names[h](`a full turn in ${((2 * Math.PI) / hand.speed).toFixed(1)} positions`, hue[h], X(LAST / 2), Y(h) - R, 0, 0, 13)
      })
      places.forEach((p, n) => where[n](`position ${Math.round(p)}`, c.text, X(p), Y(0) + R, 0, 0, -20))
      const words = ['Fast hand', 'Middle hand', 'Slow hand']
      return {
        rows: words.map((w, h) => [walk ? w : `${w} turns by`, walk ? `${Math.round(turnOf(h, places[0])) % 360}°` : `${Math.round(turnOf(h, k))}° and ${Math.round(turnOf(h, k))}°`, walk ? undefined : 'good'] as Row),
        say: walk ? 'Together, the hands name the place.' : 'Five places on: the same turns everywhere.',
      }
    }
  },
})

// ---- Part 3: one query, three keys. The example of the page.
const KEYS = [[2, 0], [0, 2], [1, 1]], QUERIES: Record<string, number[]> = { q1: [1, 0], q2: [0, 1], q3: [1, 1] }
export const attend = (q: number[]) => { const w = softmax(KEYS.map((k) => (q[0] * k[0] + q[1] * k[1]) / Math.SQRT2)); return { w, out: [0, 1].map((d) => w.reduce((a, x, j) => a + x * KEYS[j][d] * 5, 0)) } }
export const createQuery = film({
  view: { yaw: -0.45, pitch: 0.5 }, modes: ['q1', 'q2', 'q3'], length: 5,
  build(f) {
    const towers = f.boxes(3, 0.08), rods = f.rods(30), ball = f.balls(1), keys = KEYS.map(() => f.name()), ask = f.name(true), out = f.name(true), FLOOR = -0.6
    const P = (a: number, b: number, y = 0) => at(-0.95 + a * 0.85, FLOOR + y, 0.9 - b * 0.85)
    return (mode, t, c) => {
      const q = QUERIES[mode], { w, out: o } = attend(q), grow = part(t, 1.2, 2.4)
      for (let i = 0; i <= 4; i++) { rods.line(P(i / 2, 0), P(i / 2, 2), 0.004, f.dim(c.muted, 0.55)); rods.line(P(0, i / 2), P(2, i / 2), 0.004, f.dim(c.muted, 0.55)) }
      KEYS.forEach((k, j) => {
        rods.line(P(0, 0), P(k[0], k[1]), 0.016, f.dim(c.blue, 0.2))
        const p = P(k[0], k[1]), h = Math.max(0.02, w[j] * 1.5 * grow)
        towers.set(j, p.x, FLOOR + h / 2, p.z, 0.2, h, 0.2, c.blue)
        keys[j](`key ${j + 1}${t > 2.2 ? `: ${w[j].toFixed(3)}` : ''}`, c.blue, p.x, FLOOR + h, p.z, 0, -22)
      })
      rods.line(P(0, 0, 0.03), P(q[0], q[1], 0.03), 0.034, c.pink, part(t, 0.1, 0.9))
      ask('query', c.pink, P(0, 0).x, FLOOR, P(0, 0).z, 0, 20)
      if (t > 2.8) {
        const k = part(t, 2.8, 4.2), p = P(mix(2 / 3 + 0.3, o[0] / 5, k), mix(2 / 3 + 0.3, o[1] / 5, k), 0.07)
        ball.set(0, p.x, p.y, p.z, 0.16, 0.16, 0.16, c.green)
        if (t > 4) out('output', c.green, p.x, p.y, p.z, -8, 22)
      }
      return {
        rows: [['Query', `(${q.join(', ')})`], ['Scores q · k', t > 1 ? KEYS.map((k) => q[0] * k[0] + q[1] * k[1]).join(', ') : ' '], ['Weights', t > 2.2 ? w.map((x) => x.toFixed(3)).join(', ') : ' '], ['Output', t > 4 ? `(${two(o[0])}, ${two(o[1])})` : ' ', 'good']],
        say: mode === 'q3' ? 'No key stands out: one third of each value.' : 'The best match pulls the output to its value.',
      }
    }
  },
})

// ---- Part 4: the path from word 1 to word 8
const N = 8
export const createPath = film({
  view: { yaw: -0.3, pitch: 0.32 }, modes: ['rnn', 'conv', 'attn'], length: (m) => (m === 'rnn' ? 7 : m === 'conv' ? 4.2 : 2.8), speed: 16,
  build(f) {
    const nodes = f.balls(N * 3), rods = f.rods(100), runner = f.balls(1), a = f.name(), b = f.name(), hop = f.name(true)
    return (mode, t, c) => {
      const high = mode === 'attn' ? [-0.55, 0.55] : [-0.75, 0, 0.75], P = (row: number, i: number) => at((i - 3.5) * 0.43, high[row], 0.5 - 0.085 * (i - 3.5) ** 2)
      for (let r = 0; r < high.length; r++) for (let i = 0; i < N; i++) { const p = P(r, i); nodes.set(r * N + i, p.x, p.y, p.z, 0.12, 0.12, 0.12, r === 1 && mode === 'rnn' ? c.blue : f.dim(c.muted, 0.1)) }
      const faint = f.dim(c.muted, 0.5), link = (r: number, i: number, j: number) => rods.line(P(r, i), P(r + 1, j), 0.006, faint)
      for (let j = 0; j < N; j++) {
        if (mode === 'rnn') { link(0, j, j); link(1, j, j); if (j) rods.line(P(1, j - 1), P(1, j), 0.008, faint) }
        if (mode === 'conv') for (const o of [0, 1, 2]) { if (j - o >= 0) link(0, j - o, j); if (j - 3 * o >= 0) link(1, j - 3 * o, j) }
        if (mode === 'attn') for (let i = 0; i < N; i++) link(0, i, j)
      }
      // the way of word 1, and which of its pieces count as a step
      const way = mode === 'rnn' ? [P(0, 0), ...Array.from({ length: N }, (_, i) => P(1, i)), P(2, 7)] : mode === 'conv' ? [P(0, 0), P(1, 1), P(2, 7)] : [P(0, 0), P(1, 7)]
      const pieces = way.length - 1, s = Math.min(pieces, Math.max(0, (t - 0.4) / (mode === 'rnn' ? 0.66 : 1.4))), i = Math.min(pieces - 1, Math.floor(s))
      for (let p = 0; p < pieces; p++) rods.line(way[p], way[p + 1], 0.022, c.amber, Math.min(1, Math.max(0, s - p)))
      const p = way[i].clone().lerp(way[i + 1], s - i), steps = mode === 'rnn' ? Math.min(7, Math.max(0, Math.floor(s + 1e-6) - 1)) : Math.floor(s + 1e-6)
      runner.set(0, p.x, p.y, p.z, 0.19, 0.19, 0.19, c.amber)
      a('word 1', c.text, P(0, 0).x, high[0], P(0, 0).z, 0, 18)
      b('output 8', c.text, P(high.length - 1, 7).x, high[high.length - 1], P(0, 7).z, 0, -24)
      if (steps) hop(steps === 1 ? '1 step' : `${steps} steps`, c.amber, p.x, p.y, p.z, -62, -6)
      const at100 = { rnn: '99', conv: '5', attn: '1' }[mode]!
      return {
        rows: [['Steps from word 1 to 8', `${steps} of ${{ rnn: 7, conv: 2, attn: 1 }[mode]}`, mode === 'rnn' ? 'bad' : 'good'], ['In a text of 100 words', at100, mode === 'rnn' ? 'bad' : 'good'], ['Grows with the length n', { rnn: 'like n', conv: 'like a logarithm', attn: 'not at all' }[mode]!]],
        say: { rnn: 'Seven changes before word 1 arrives.', conv: 'The second layer jumps over the gap.', attn: 'Every output reads word 1 directly.' }[mode],
      }
    }
  },
})

// ---- Part 5: eight sentences packed in one batch, or sorted first
const LONG = [7, 19, 9, 17, 8, 12, 22, 16], BATCHES: Record<string, number[][]> = { given: [[0, 1, 2, 3, 4, 5, 6, 7]], sorted: [[0, 4, 2, 5], [7, 3], [1, 6]] }
export const createShelf = film({
  view: { yaw: -0.25, pitch: 0.75 }, modes: ['given', 'sorted'], length: 3.6, speed: 5,
  build(f) {
    const W = 22, cells = f.boxes(8 * W, 0.12), names = [f.name(), f.name(), f.name()], D = 0.138
    return (mode, t, c) => {
      const batches = BATCHES[mode], gaps = batches.length - 1
      let row = 0, slots = 0
      batches.forEach((ids, b) => {
        const wide = Math.max(...ids.map((s) => LONG[s]))
        slots += wide * ids.length
        ids.forEach((s) => {
          const z = (row++ - 3.5) * 0.235 + (b - gaps / 2) * 0.24
          for (let k = 0; k < wide; k++) {
            const real = k < LONG[s]
            if (real || t > 1.5) cells.set(s * W + k, (k - (W - 1) / 2) * D, real ? 0 : -0.05, z, D * 0.86, real ? 0.14 : 0.03, 0.18, real ? [c.blue, c.green, c.violet][b] : c.amber)
          }
          if (s === ids[0] && t > 1.5 && gaps) names[b](`${ids.length} × ${wide}`, c.text, ((wide - 1) / 2 - (W - 1) / 2) * D, 0.1, z, 0, -17)
        })
      })
      if (!gaps) names[0]('8 × 22', c.text, 0, 0.1, -3.5 * 0.235, 0, -17)
      const real = LONG.reduce((x, y) => x + y)
      return {
        rows: [['Real tokens', String(real)], ['Padding (amber)', t > 1.5 ? String(slots - real) : ' ', gaps ? 'good' : 'bad'], ['Part of the work that is waste', t > 1.5 ? `${((100 * (slots - real)) / slots).toFixed(1)}%` : ' ', gaps ? 'good' : 'bad']],
        say: gaps ? 'Similar lengths together: little air.' : 'Every row is as long as the longest one.',
      }
    }
  },
})

// ---- Part 6: a small search tree with made-up scores, so that the best first word is not the best start
interface Leaf { from: number; total: number; lane: number; kept: number }
const LEVELS = 5
/** Scores of the three candidates after a path. Made up: a hash of the path, and a first step where the winner disappoints later. */
const chance = (path: number[]) => [0, 1, 2].map((k) => {
  const x = Math.sin([...path, k].reduce((a, v, i) => a + (v + 1) * (i + 1.7) * 12.9898, 20.38)) * 43758.5453
  return -0.25 - (x - Math.floor(x)) * 0.9 - k * 0.18 - (path.length && path[0] === 0 ? 0.35 : 0)
})
export function search(width: number) {
  const levels: Leaf[][] = [], paths: number[][][] = []
  let open = [{ path: [] as number[], total: 0, index: 0 }]
  for (let l = 0; l < LEVELS; l++) {
    const all = open.flatMap((o) => chance(o.path).map((s, k) => ({ path: [...o.path, k], total: o.total + s, from: o.index })))
    const order = all.map((_, i) => i).sort((a, b) => all[b].total - all[a].total).slice(0, width)
    levels.push(all.map((a, i) => ({ from: a.from, total: a.total, lane: i - (all.length - 1) / 2, kept: order.indexOf(i) })))
    paths.push(all.map((a) => a.path))
    open = order.map((i) => ({ path: all[i].path, total: all[i].total, index: i }))
  }
  return { levels, best: open[0] }
}
const TREES = { greedy: search(1), beam: search(4) }
export const createBeam = film({
  view: { yaw: -0.28, pitch: 0.1 }, modes: ['greedy', 'beam'], length: 7,
  build(f) {
    const dots = f.balls(LEVELS * 12 + 1), rods = f.rods(70), start = f.name(), end = f.name(true)
    return (mode, t, c) => {
      const beam = mode === 'beam', { levels, best } = TREES[mode as 'greedy' | 'beam'], lowest = -4.6
      const P = (l: number, leaf?: Leaf) => (leaf ? at(-1.45 + (l + 1) * 0.58, 0.75 - (leaf.total / lowest) * 2.5, -leaf.lane * (beam ? 0.11 : 0.34)) : at(-1.45, 0.75, 0))
      const now = Math.min(LEVELS, Math.floor(t / 1.2)), chosen = new Set<string>()
      for (let l = LEVELS - 1, i = best.index; l >= 0; l--) { chosen.add(`${l} ${i}`); i = levels[l][i].from }
      dots.set(LEVELS * 12, -1.45, 0.75, 0, 0.16, 0.16, 0.16, c.text)
      levels.forEach((all, l) => all.forEach((leaf, i) => {
        const grow = part(t, l * 1.2 + 0.1, l * 1.2 + 0.7), judged = t > l * 1.2 + 0.9, kept = leaf.kept >= 0, win = now === LEVELS && chosen.has(`${l} ${i}`)
        if (!grow) return
        const p = P(l, leaf), s = judged ? (kept ? 0.13 : 0.05) : 0.09, hue = win ? c.green : judged ? (kept ? c.amber : f.dim(c.muted, 0.5)) : c.muted
        dots.set(l * 12 + i, p.x, p.y, p.z, s, s, s, hue)
        rods.line(l ? P(l - 1, levels[l - 1][leaf.from]) : P(-1), p, win ? 0.02 : kept && judged ? 0.01 : 0.004, hue, grow)
      }))
      start('start', c.text, -1.45, 0.75, 0, 0, -20)
      if (now === LEVELS) { const p = P(LEVELS - 1, levels[LEVELS - 1][best.index]); end('the answer', c.green, p.x, p.y, p.z, -20, beam ? -26 : 28) }
      const gap = TREES.beam.best.total - TREES.greedy.best.total
      return {
        rows: [['Words written', `${now} of ${LEVELS}`], ['Open sentences kept', beam ? '4' : '1'], ['Scores at each later step', beam ? (4 * 58101).toLocaleString('en-US') : (58101).toLocaleString('en-US')], ['First word of the answer', now === LEVELS ? ['the best one', 'second best', 'third best'][best.path[0]] : ' ']],
        say: beam && gap > 0 ? 'A weaker start gave the better sentence.' : 'One bad early choice is never repaired.',
      }
    }
  },
})

// ---- Part 7: split_heads and merge_heads only move numbers
export const createSplit = film({
  view: { yaw: -0.5, pitch: 0.38 }, modes: ['one', 'split', 'merge'], length: 3.4, speed: 4,
  build(f) {
    const T = 5, H8 = 8, cells = f.boxes(T * H8, 0.08), tok = f.name(), a = f.name(true), b = f.name(true)
    return (mode, t, c) => {
      const open = mode === 'split' ? t > 0.8 : mode === 'merge' ? t < 0.9 : false
      for (let n = 0; n < T; n++) for (let h = 0; h < H8; h++) {
        const x = open ? (h - 3.5) * 0.2 : (h - 3.5) * 0.36, z = open ? (3.5 - h) * 0.3 : 0, y = (2 - n) * 0.26
        cells.set(n * H8 + h, x, y, z, open ? 0.34 : 0.35, 0.2, 0.08, n === 1 ? (h % 2 ? c.amber : f.dim(c.amber, 0.25)) : h % 2 ? f.dim(c.blue, 0.1) : f.dim(c.blue, 0.38))
      }
      if (!open) tok('one token: 512 numbers', c.amber, 0, 0.66, 0, 0, -14)
      else { a('head 0', c.blue, -0.7, 0.66, 1.05, 0, -16); b('head 7', c.blue, 0.7, -0.66, -1.05, 0, 20) }
      const shape = open ? '(b, 8, n, 64)' : '(b, n, 512)'
      return {
        rows: [['Shape', shape], ['Tables for the attention function', open ? '8 small ones' : '1 wide one'], ['Numbers of one token', open ? '8 × 64 = 512' : '512'], ['Numbers changed', 'none', 'good']],
        say: open ? 'Eight separate problems, solved in one call.' : mode === 'merge' ? 'Back side by side: this is the Concat.' : 'Each row is cut in 8 pieces of 64.',
      }
    }
  },
})

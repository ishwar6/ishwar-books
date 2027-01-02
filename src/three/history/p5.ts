import { fade, lesson, type V3 } from './kit'
import { BATCHES, GROUPS, JUICE, LIGHT, LOOKS, MOVES, PAGES, ROOM, SEARCH, SURPRISE, SWEEPS, TIME, TRIALS, batch, bonus, judge, values } from './maths5'

const said = (x: number, d: number) => x.toFixed(d).replace('-', '\u2212')

/** Five cells in a row. The height of a pillar is the value of its cell; the news walks back from the goal. */
export const createCorridorScene = lesson({
  yaw: -0.38, pitch: 0.3, fit: [1.55, 1.06], first: 'random', tour: ['random', 'best'], speed: 4.5,
  steps: (m) => SWEEPS[m], wait: () => 1.6,
  build(t) {
    const pillars = t.boxes(5, 0.06), tiles = t.boxes(5, 0.06), rods = t.rods(6), X = (s: number) => (s - 2) * 0.6, H = 0.78
    return (mode, step, c) => {
      const v = values(mode, step), old = values(mode, Math.max(0, step - 1))
      for (let s = 0; s < 5; s++) {
        const end = s === 0 || s === 4, h = s === 0 ? -1 : s === 4 ? 1 : v[s], col = s === 0 ? c.pink : s === 4 ? c.green : h < 0 ? c.pink : c.blue
        tiles.box(s, [X(s), 0, 0], [0.52, 0.035, 0.52], end ? col : fade(c.muted, c, 0.35))
        if (Math.abs(h) > 0.001) pillars.box(s, [X(s), (h * H) / 2, 0], [0.34, Math.abs(h) * H, 0.34], fade(col, c, end ? 0.1 : 0))
        t.label(s === 0 ? 'pit \u22121' : s === 4 ? 'goal +1' : said(v[s], 2), [X(s), h * H, 0], col, 0, h < 0 ? 22 : -20)
        if (!end && step && v[s] !== old[s]) { const from = mode === 'best' || s === 3 ? s + 1 : s - 1; rods.rod(s, [X(from), 0.06, 0.34], [X(s), 0.06, 0.34], 0.022, c.amber) }
      }
    }
  },
})

/** Every row is one trial, every bar the surprise at one moment. The ridge moves from the juice back to the light. */
export const createSurpriseScene = lesson({
  yaw: -0.5, pitch: 0.55, fit: [1.45, 1.6], first: 'learn', tour: ['learn', 'none'], speed: 8,
  steps: (m) => (m === 'learn' ? TRIALS - 1 : TRIALS), wait: (m, s) => (m === 'none' ? (s === TRIALS - 1 ? 1.8 : 0.02) : s ? 0.65 : 1.8),
  build(t) {
    const bars = t.boxes(TIME * (TRIALS + 1), 0.06), rods = t.rods(2), X = (k: number) => (k - 3.5) * 0.27, Z = (n: number) => -1 + n * 0.125
    return (_, step, c) => {
      const new_ = step
      for (let n = 0; n <= step; n++) SURPRISE[n].forEach((d, k) => {
        const h = Math.abs(d) < 0.004 ? 0.012 : d * 0.62, col = Math.abs(d) < 0.02 ? fade(c.muted, c, 0.5) : d < 0 ? c.pink : c.amber
        bars.box(n * TIME + k, [X(k), -0.3 + h / 2, Z(n)], [0.23, Math.abs(h), 0.1], n === new_ ? col : fade(col, c, 0.3))
      })
      const z = Z(step)
      rods.rod(0, [X(LIGHT), -0.3, -1.08], [X(LIGHT), -0.3, z + 0.14], 0.008, c.blue)
      rods.rod(1, [X(JUICE), -0.3, -1.08], [X(JUICE), -0.3, z + 0.14], 0.008, c.green)
      t.label('light', [X(LIGHT), -0.3, z + 0.14], c.blue, 0, 24)
      t.label(step === TRIALS ? 'no juice' : 'juice', [X(JUICE), -0.3, z + 0.14], step === TRIALS ? c.pink : c.green, 0, step === TRIALS ? 50 : 24)
      t.label('first trial', [X(0), -0.3, Z(0)], c.muted, -4, -22)
    }
  },
})

/** A diary of 40 pages. A lesson takes eight of them: the next eight, or any eight. */
export const createDiaryScene = lesson({
  yaw: -0.3, pitch: 0.5, fit: [1.8, 0.98], first: 'order', tour: ['order', 'mixed'], speed: 6,
  steps: () => BATCHES - 1, wait: () => 1.7,
  build(t) {
    const pages = t.boxes(PAGES, 0.06), desk = t.boxes(9, 0.06), links = t.rods(8)
    const S = (i: number): V3 => [(i - (PAGES - 1) / 2) * 0.083, 0.38, -0.5], D = (i: number): V3 => [(i - 3.5) * 0.25, -0.42, 0.42]
    return (mode, step, c) => {
      const hue = [c.blue, c.green, c.amber, c.pink, c.violet], now = batch(mode, step)
      for (let i = 0; i < PAGES; i++) pages.box(i, S(i), [0.062, 0.42, 0.3], now.includes(i) ? hue[Math.floor(i / ROOM)] : fade(hue[Math.floor(i / ROOM)], c, 0.55))
      now.forEach((p, i) => {
        desk.box(i, D(i), [0.2, 0.28, 0.05], hue[Math.floor(p / ROOM)])
        const a = S(p); links.rod(i, [a[0], a[1] - 0.21, a[2] + 0.1], [D(i)[0], D(i)[1] + 0.14, D(i)[2]], 0.007, fade(hue[Math.floor(p / ROOM)], c, 0.2))
      })
      desk.box(8, [0, -0.59, 0.42], [2.1, 0.03, 0.3], fade(c.muted, c, 0.4))
      t.label('first page', S(0), c.text, 10, -44)
      t.label('last page', S(PAGES - 1), c.text, -10, -44)
      t.label('one lesson', [0, -0.6, 0.55], c.text, 0, 22)
    }
  },
})

/** Three towers: the value of a move and, on top, its bonus. Each look goes to the tallest and makes its bonus smaller. */
export const createScoresScene = lesson({
  yaw: -0.42, pitch: 0.26, fit: [1.4, 1.1], first: 'run', speed: 7,
  steps: (m) => (m === 'now' ? 0 : LOOKS), wait: (_, s) => (s < 3 ? 1.6 : 0.7),
  build(t) {
    const towers = t.boxes(6, 0.05), beads = t.balls(90, 12), pad = t.boxes(3, 0.06), H = 1.3, L = -0.72, X = (i: number) => (i - 1) * 0.86
    return (_, step, c) => {
      const { n, pick } = SEARCH[step], all = n[0] + n[1] + n[2]
      let k = 0
      MOVES.forEach((m, i) => {
        const b = bonus(m.p, n[i], all), top = L + (m.q + b) * H, x = X(i) - 0.14
        pad.box(i, [X(i), L - 0.03, 0], [0.74, 0.03, 0.5], i === pick ? c.green : fade(c.muted, c, 0.45))
        if (m.q) towers.box(i * 2, [x, L + (m.q * H) / 2, 0], [0.28, m.q * H, 0.28], c.blue)
        towers.box(i * 2 + 1, [x, L + (m.q + b / 2) * H, 0], [0.28, b * H, 0.28], c.amber)
        for (let j = 0; j < n[i]; j++) beads.ball(k++, [X(i) + 0.14 + (j % 2) * 0.09, L + 0.05 + Math.floor(j / 4) * 0.09, ((Math.floor(j / 2) % 2) - 0.5) * 0.09], 0.08, c.violet)
        t.label(`move ${'abc'[i]}: ${(m.q + b).toFixed(2)}`, [x, top, 0], i === pick ? c.green : c.text, 0, -20)
      })
    }
  },
})

/** Eight answers stand on a floor. The sheet lies at their average; what sticks out is the advantage. */
export const createGroupScene = lesson({
  yaw: -0.4, pitch: 0.24, fit: [1.5, 1.14], first: 'some', tour: ['some', 'most', 'all'], speed: 5,
  steps: () => 2, wait: () => 1.3,
  build(t) {
    const posts = t.boxes(8, 0.06), sheet = t.sheet(2, 2, 0.5), arrows = t.rods(8), X = (i: number) => (i - 3.5) * 0.34, H = 0.72, L = -0.42, K = 0.28
    return (mode, step, c) => {
      const r = GROUPS[mode], { mean, adv, std } = judge(r), m = L + mean * H
      r.forEach((v, i) => {
        const h = Math.max(0.03, v * H)
        posts.box(i, [X(i), L + h / 2, -0.1], [0.22, h, 0.22], v ? c.blue : fade(c.muted, c, 0.2))
        if (step > 1 && std) arrows.rod(i, [X(i), m, 0.16], [X(i), m + adv[i] * K, 0.16], 0.028, adv[i] > 0 ? c.green : c.pink)
      })
      if (step) { sheet.shape((u, w) => ({ p: [(u - 0.5) * 2.85, m, (w - 0.5) * 0.9 - 0.05], c: c.amber })); t.label(`average ${mean.toFixed(3)}`, [1.42, m, 0.4], c.amber, -44, std ? -18 : -24) }
      if (step > 1 && std) {
        const good = r.indexOf(1), bad = r.indexOf(0)
        t.label(`+${adv[good].toFixed(3)}`, [X(good), m + adv[good] * K, 0.16], c.green, 0, -20)
        t.label(said(adv[bad], 3), [X(bad), m + adv[bad] * K, 0.16], c.pink, 0, 20)
      }
    }
  },
})

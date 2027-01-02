import { fade, lesson, type V3 } from '../history/kit'
import { AHEAD, CURRENTS, DIR, EAST, FAN, FLAGS, HELPS, HIDDEN, LEADS, LEAD, LOSSES, METHOD, NORTH, PICKS, SCENE_OF, SECONDS, SEEN, SEEDS, SLOTS, STREAM, THINGS, TRIP, TRUTH, VIEWS, WALL, WAY, WHAT_IF, gains, heart, isHidden, top, walk } from './maths8'

const said = (x: number, d = 2) => (x > 0 ? '+' : '') + x.toFixed(d).replace('-', '\u2212')

/** A minute of video as a string of beads, one for each second. Height and depth are its meaning. Captions hang above some beads. */
export const createStreamScene = lesson({
  yaw: -0.34, pitch: 0.3, fit: [2.2, 1.25], first: 'clock', tour: ['clock', 'meaning'], speed: 7,
  steps: () => 6, wait: (_, s) => (s ? 0.9 : 1.6),
  build(t) {
    const beads = t.balls(SECONDS, 14), notes = t.boxes(6, 0.2), rods = t.rods(SECONDS + 6)
    const at = (i: number): V3 => [(i - (SECONDS - 1) / 2) * 0.036, -0.32 + STREAM[i][0] * 0.55, STREAM[i][1] * 0.7]
    return (mode, step, c) => {
      const done = PICKS[mode].slice(0, step), told = new Set(done.map((s) => SCENE_OF[s]))
      for (let i = 0; i < SECONDS; i++) {
        beads.ball(i, at(i), 0.058, step === 6 && !told.has(SCENE_OF[i]) ? c.pink : told.has(SCENE_OF[i]) ? c.green : c.blue)
        if (i) rods.rod(i, at(i - 1), at(i), 0.008, fade(c.muted, c, 0.3))
      }
      done.forEach((s, k) => {
        const p = at(s), q: V3 = [p[0], 0.52, p[2]]
        rods.rod(SECONDS + k, p, [q[0], q[1] - 0.06, q[2]], 0.008, c.amber)
        notes.box(k, q, [0.17, 0.11, 0.03], c.amber)
      })
      t.label('second 1', at(0), c.muted, 0, 26)
      t.label('second 60', at(SECONDS - 1), c.muted, 0, 26)
      if (step === 6 && told.size < 6) for (const k of [1, 3]) { const i = SCENE_OF.indexOf(k); if (!told.has(k)) t.label('missed', at(i + 1), c.pink, 0, -20) }
      if (step) t.label('caption', [at(done[0])[0], 0.58, at(done[0])[2]], c.amber, 0, -16)
    }
  },
})

/** 22 pillars, one for each extra loss. The height is its mean gain after some seeds. */
export const createSeedsScene = lesson({
  yaw: -0.3, pitch: 0.26, fit: [2.15, 1.2], first: 'none', tour: ['none', 'real'], speed: 5,
  steps: () => SEEDS - 1, wait: (_, s) => (s ? 0.9 : 2.2),
  build(t) {
    const pillars = t.boxes(LOSSES, 0.05), floor = t.boxes(1, 0.03), rods = t.rods(2), X = (k: number) => (k - (LOSSES - 1) / 2) * 0.094, H = 0.15
    return (mode, step, c) => {
      const g = gains(mode, step + 1), best = top(g)
      floor.box(0, [0, 0, 0], [2.14, 0.012, 0.3], fade(c.muted, c, 0.3))
      g.forEach((v, k) => pillars.box(k, [X(k), (v * H) / 2, 0], [0.066, Math.max(0.01, Math.abs(v) * H), 0.14], k === best ? c.amber : mode === 'real' && k === HELPS ? c.green : fade(v > 0 ? c.blue : c.muted, c, 0.25)))
      rods.rod(0, [-1.07, 2.5 * H, 0.12], [1.07, 2.5 * H, 0.12], 0.007, c.pink)
      t.label('+2.5 points', [-1.0, 2.5 * H, 0.12], c.pink, 10, -16)
      t.label(`best: ${said(g[best])}`, [X(best), Math.max(0, g[best]) * H, 0], c.amber, 0, -20)
      if (mode === 'real') t.label('this one helps', [X(HELPS), -0.35, 0.1], c.green, 0, 14)
    }
  },
})

/** Eight leads of a heart recording. Hide one patch, or the same moment in all leads. */
export const createLeadsScene = lesson({
  yaw: -0.5, pitch: 0.55, fit: [1.9, 1.25], first: 'one', tour: ['one', 'all'], speed: 6,
  steps: () => 2, wait: () => 2.2,
  build(t) {
    const bars = t.boxes(LEADS * SLOTS, 0.06), rods = t.rods(LEADS * 2), X = (s: number) => (s - (SLOTS - 1) / 2) * 0.15, Z = (l: number) => (l - (LEADS - 1) / 2) * 0.16
    return (mode, step, c) => {
      for (let l = 0; l < LEADS; l++) for (let s = 0; s < SLOTS; s++) {
        const hid = isHidden(mode, l, s), h = heart(l, s) * 0.5
        const src = step === 2 && !hid && (mode === 'one' ? s === HIDDEN : (s === HIDDEN - 4 || s === HIDDEN + 4))
        if (hid && step) bars.box(l * SLOTS + s, [X(s), step === 2 ? h / 2 : 0.012, Z(l)], [0.12, step === 2 ? h : 0.024, 0.11], step === 2 ? c.amber : c.green)
        else bars.box(l * SLOTS + s, [X(s), h / 2, Z(l)], [0.12, h, 0.11], src ? c.blue : fade(c.blue, c, 0.5))
        if (src) {
          const to: V3 = [X(HIDDEN), heart(mode === 'one' ? LEAD : l, HIDDEN) * 0.5 + 0.02, Z(mode === 'one' ? LEAD : l)]
          if (mode === 'one' ? Math.abs(l - LEAD) === 1 : true) rods.rod(mode === 'one' ? l : l * 2 + (s > HIDDEN ? 1 : 0), [X(s), h + 0.02, Z(l)], to, mode === 'one' ? 0.014 : 0.006, c.amber)
        }
      }
      t.label('time', [X(SLOTS - 1) + 0.1, 0, Z(LEADS - 1)], c.muted, 16, 16)
      t.label('8 leads', [X(0) - 0.1, 0, Z(3)], c.muted, -26, 10)
      if (step) t.label(mode === 'one' ? 'one patch hidden' : 'this moment hidden', [X(HIDDEN), 0.1, Z(LEADS - 1)], c.green, 0, 34)
      if (step === 2) t.label(mode === 'one' ? 'copied from next door' : 'worked out from other beats', [X(HIDDEN), 0.5, Z(1)], c.amber, 0, -26)
    }
  },
})

/** Two views of 26 things, joined in pairs. A method keeps one direction, and all points fall onto it. */
export const createNoiseScene = lesson({
  yaw: -0.4, pitch: 0.24, fit: [1.45, 1.5], first: 'rebuild', tour: ['rebuild', 'predict', 'same'], speed: 4.5,
  steps: () => 2, wait: () => 2.4,
  build(t) {
    const dots = t.balls(THINGS * 2, 14), rods = t.rods(THINGS + 1), U = 0.2
    return (mode, step, c) => {
      const a = DIR[mode], cos = Math.cos(a), sin = Math.sin(a)
      VIEWS[METHOD[mode].kind].forEach((pair, i) => {
        const at = pair.map((p, k): V3 => { const d = p[0] * cos + p[1] * sin, z = k ? 0.2 : -0.2; return step === 2 ? [d * cos * U, d * sin * U, z] : [p[0] * U, p[1] * U, z] })
        dots.ball(i * 2, at[0], 0.06, c.blue)
        dots.ball(i * 2 + 1, at[1], 0.06, c.green)
        rods.rod(i, at[0], at[1], 0.005, fade(c.muted, c, 0.2))
      })
      const L = 0.84
      if (step) rods.rod(THINGS, [-cos * L, -sin * L, 0], [cos * L, sin * L, 0], 0.016, c.amber)
      t.label('across: signal', [0.55, -0.8, 0], c.text, 0, 8)
      t.label('up: clutter', [0, 0.86, 0], c.violet, -74, 0)
      if (step) t.label('kept', [Math.abs(cos) * L, Math.abs(cos) > 0.5 ? cos * sin * L : L, 0], c.amber, 30, Math.abs(cos) > 0.5 ? -18 : 4)
    }
  },
})

/** A way round a wall. The planner imagines five steps and goes where the distance to its target is smallest. */
export const createReachScene = lesson({
  yaw: -0.42, pitch: 0.72, fit: [1.25, 1.25], first: 'near', tour: ['near', 'far', 'flags'], speed: 5,
  steps: (m) => FLAGS[m].length, wait: (_, s) => (s ? 1.6 : 2.2),
  build(t) {
    const tiles = t.boxes(WAY.length + 1, 0.06), balls = t.balls(8, 18), rods = t.rods(FAN.length + 8), K = 1.1
    const at = (p: [number, number], y = 0): V3 => [p[0] * K * 1.5, y, p[1] * K - 0.02]
    return (mode, step, c) => {
      const here = TRIP[mode][step], aim = FLAGS[mode][Math.min(step, FLAGS[mode].length - 1)], over = step === FLAGS[mode].length
      WAY.forEach((p, i) => tiles.box(i, at(p, -0.02), [0.12, 0.02, 0.1], fade(i === aim ? c.green : c.muted, c, i === aim ? 0 : 0.5)))
      tiles.box(WAY.length, [WALL.x, 0.12, ((WALL.from + WALL.to) / 2) * K], [0.05, 0.26, (WALL.to - WALL.from) * K], fade(c.text, c, 0.45))
      if (!over) FAN.forEach((a, i) => rods.rod(i, at(here, 0.05), at(walk(here, a), 0.05), 0.007, c.amber))
      for (let k = 1; k <= step; k++) rods.rod(FAN.length + k, at(TRIP[mode][k - 1], 0.03), at(TRIP[mode][k], 0.03), 0.014, c.blue)
      balls.ball(0, at(here, 0.07), 0.13, c.blue)
      balls.ball(1, at(WAY[FLAGS[mode][FLAGS[mode].length - 1]], 0.06), 0.1, c.green)
      if (mode === 'flags') FLAGS.flags.slice(0, -1).forEach((k, i) => balls.ball(2 + i, at(WAY[k], 0.05), 0.07, fade(c.green, c, k === aim ? 0 : 0.45)))
      t.label(mode === 'near' ? 'target, 5 steps' : 'target, 20 steps', at(WAY[FLAGS[mode][FLAGS[mode].length - 1]], 0.1), c.green, mode === 'near' ? -50 : 44, -22)
      t.label('wall', [WALL.x, 0.25, WALL.from * K + 0.2], c.muted, 0, -10)
      if (!over) t.label(`sees ${AHEAD} steps`, at(here, 0.05), c.amber, -46, 30)
      if (over && mode === 'far') t.label('stuck at the wall', at(here, 0.1), c.pink, -40, -26)
    }
  },
})

/** A boat, a hidden current, and the question what the other heading would have done. */
export const createWhatIfScene = lesson({
  yaw: -0.3, pitch: 0.85, fit: [1.55, 1.35], first: 'same', tour: ['same', 'other'], speed: 5,
  steps: () => 3, wait: () => 2.4,
  build(t) {
    const sea = t.boxes(1, 0.02), dots = t.balls(40, 16), rods = t.rods(8), U = 0.46
    const at = (p: [number, number], y = 0.05): V3 => [(p[0] - 1.35) * U, y, (-p[1] + 0.75) * U]
    return (mode, step, c) => {
      sea.box(0, [0, -0.02, 0], [1.75, 0.02, 1.5], fade(c.blue, c, 0.82))
      dots.ball(0, at([0, 0]), 0.1, c.blue)
      rods.rod(0, at([0, 0]), at(NORTH), 0.01, c.amber)
      dots.ball(1, at(NORTH), 0.07, c.amber)
      CURRENTS.forEach((q, i) => dots.ball(10 + i, at([NORTH[0] + q[0], NORTH[1] + q[1]], 0.02), 0.03, fade(c.violet, c, step ? 0.55 : 0)))
      t.label('start', at([0, 0]), c.blue, -8, 24)
      t.label(step ? 'average, north' : 'average of all currents', at(NORTH), c.amber, 0, -20)
      if (step >= 1) { dots.ball(2, at(SEEN), 0.1, c.green); rods.rod(1, at(NORTH), at(SEEN), 0.012, c.violet); t.label('what happened', at(SEEN), c.green, 50, 6) }
      if (step >= 2) {
        rods.rod(2, at([0, 0]), at(EAST), 0.01, c.amber); dots.ball(3, at(EAST), 0.07, c.amber); t.label('average, east', at(EAST), c.amber, 0, -20)
      }
      if (step >= 3) {
        const q = TRUTH(mode)
        rods.rod(3, at(EAST), at(WHAT_IF), 0.012, c.violet)
        dots.ball(4, at(WHAT_IF, 0.07), 0.09, c.amber)
        rods.rod(4, at(SEEN), at(WHAT_IF), 0.006, fade(c.muted, c, 0.2))
        dots.ball(5, at(q, mode === 'same' ? 0.02 : 0.07), mode === 'same' ? 0.14 : 0.1, c.green)
        t.label(mode === 'same' ? 'what if: exact' : 'what if', at(WHAT_IF), c.amber, mode === 'same' ? 0 : -30, 26)
        if (mode === 'other') t.label('truth', at(q), c.green, 24, -20)
      }
    }
  },
})

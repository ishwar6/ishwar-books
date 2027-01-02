import { Color } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Part 5.1: the bill of a training run as a block. Floor = work for one picture, height = epochs
/** patch side, token length D, layers L, epochs, exaFLOPs in Table 6 */
const RUNS: Record<string, [string, number, number, number, number, number]> = { b32: ['ViT-B/32', 32, 768, 12, 7, 55], b16: ['ViT-B/16', 16, 768, 12, 7, 224], l16: ['ViT-L/16', 16, 1024, 24, 7, 783], l16x: ['ViT-L/16', 16, 1024, 24, 14, 1567] }
/** billion FLOPs for one picture, by the formula of the page */
export const perPicture = (P: number, D: number, L: number) => { const N = (224 / P) ** 2 + 1; return (2 * (L * (12 * N * D * D + 2 * N * N * D) + (N - 1) * P * P * 3 * D)) / 1e9 }
export const createBill = film({
  view: { yaw: -0.6, pitch: 0.42 }, modes: ['b32', 'b16', 'l16', 'l16x'], length: 2.4, speed: 6,
  build(f) {
    const slabs = f.boxes(14, 0.03), rods = f.rods(10), floor = f.name(true), high = f.name(true)
    return (mode, t, c) => {
      const [, P, D, L, ep, exa] = RUNS[mode], G = perPicture(P, D, L), side = Math.sqrt(G) * 0.125, H = 0.105, shown = Math.round(part(t, 0.2, 1.9) * ep)
      for (let i = 0; i < shown; i++) slabs.set(i, 0, -0.65 + (i + 0.5) * H, 0, side, H * 0.84, side, i < 7 ? c.blue : c.amber)
      const e = Math.sqrt(perPicture(16, 1024, 24)) * 0.0625, y = -0.66
      for (const [a, b] of [[at(-e, y, -e), at(e, y, -e)], [at(e, y, -e), at(e, y, e)], [at(e, y, e), at(-e, y, e)], [at(-e, y, e), at(-e, y, -e)]]) rods.line(a, b, 0.008, f.dim(c.text, 0.5))
      rods.line(at(-side / 2 - 0.08, -0.65, side / 2), at(-side / 2 - 0.08, -0.65 + ep * H, side / 2), 0.014, c.pink)
      floor('work for one picture', c.blue, 0, -0.66, side / 2, 20, 26)
      high(`${ep} epochs`, c.pink, -side / 2 - 0.08, -0.65 + ep * H, side / 2, 0, -18)
      const rows: Row[] = [['One picture', `${G.toFixed(1)} billion FLOPs`], ['Rounds of study', `${ep} epochs`], ['Our count', t > 1.9 ? `${Math.round(G * 3 * 0.303 * ep).toLocaleString('en-US')} exaFLOPs` : ' '], ['Table 6', t > 1.9 ? `${exa.toLocaleString('en-US')} exaFLOPs` : ' ', 'good']]
      return { rows, say: { b32: 'Large patches: a small floor.', b16: 'Four times the patches: a floor about four times as large.', l16: 'Longer tokens and twice the layers.', l16x: 'The same floor, twice the height.' }[mode] }
    }
  },
})

// ---- Part 5.2: one patch asks all others, its row, or its row and then its column
export const createAxial = film({
  view: { yaw: -0.5, pitch: 0.75 }, modes: ['full', 'row', 'col', 'two'], length: 3, speed: 8,
  build(f) {
    const n = 14, D = 0.15, R = 9, K = 4, tiles = f.boxes(n * n, 0.05), name = f.name(true)
    return (mode, t, c) => {
      let met = 0
      for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) {
        const me = r === R && k === K, far = Math.max(Math.abs(r - R), Math.abs(k - K)) / 10
        const on = mode === 'full' ? t > 0.4 + far * 1.6 : mode === 'row' ? r === R && t > 0.4 + Math.abs(k - K) * 0.12 : mode === 'col' ? k === K && t > 0.4 + Math.abs(r - R) * 0.12 : (r === R && t > 0.3 + Math.abs(k - K) * 0.08) || t > 1.4 + Math.abs(r - R) * 0.12
        if (on) met++
        const first = mode === 'two' && r === R, h = me ? 0.34 : on ? 0.17 : 0.05
        tiles.set(r * n + k, (k - 6.5) * D, h / 2 - 0.1, (r - 6.5) * D, D * 0.88, h, D * 0.88, me ? c.pink : on ? (first ? c.amber : mode === 'two' ? c.green : c.blue) : f.dim(c.text, 0.72))
      }
      name(mode === 'two' ? 'the news starts here' : 'the patch that asks', c.pink, (K - 6.5) * D, 0.26, (R - 6.5) * D, 0, -24)
      const rows: Record<string, Row[]> = {
        full: [['Patches it meets', String(met)], ['All patches together', '196 × 196 = 38,416 pairs', 'bad']],
        row: [['Patches it meets', String(met)], ['All patches together', '196 × 14 = 2,744 pairs', 'good']],
        col: [['Patches it meets', String(met)], ['All patches together', '196 × 14 = 2,744 pairs', 'good']],
        two: [['Patches that know', String(met)], ['Both steps together', '5,488 pairs', 'good']],
      }
      return { rows: rows[mode], say: { full: 'Every patch, in one step.', row: 'Only its own row.', col: 'Only its own column.', two: 'First the row knows, then every column.' }[mode] }
    }
  },
})

// ---- Part 5.3: similarity of one place to all 49 places, measured on the released ViT-L/32 (times 100)
export const LIKE: Record<string, number[]> = {
  corner: [100, 60, 52, 30, 46, 41, 45, 59, 17, 10, -14, 4, -3, 3, 44, 0, -8, -31, -13, -20, -13, 43, -1, -8, -30, -13, -20, -14, 49, 6, -1, -23, -5, -14, -7, 42, 0, -7, -30, -14, -20, -16, 31, -13, -20, -43, -27, -32, -25],
  middle: [-30, -5, 4, 39, 2, -5, -30, -53, -28, -20, 17, -21, -28, -53, -6, 22, 30, 67, 28, 21, -8, 23, 51, 62, 100, 62, 52, 22, -7, 22, 29, 68, 28, 21, -9, -52, -27, -19, 18, -20, -26, -52, -28, -1, 7, 42, 6, -1, -30],
  edge: [-43, -21, -13, 23, -14, -21, -43, -37, -12, -3, 33, -4, -11, -37, -24, 1, 10, 47, 9, 3, -25, -30, -4, 4, 42, 4, -3, -30, -33, -7, -1, 38, -1, -7, -34, -14, 11, 19, 57, 19, 12, -14, 29, 55, 63, 100, 64, 54, 28],
}
const PLACE: Record<string, [number, number]> = { corner: [0, 0], middle: [3, 3], edge: [6, 3] }
export const createLike = film({
  view: { yaw: -0.5, pitch: 0.55 }, modes: ['corner', 'middle', 'edge'], length: 1.8, speed: 6,
  build(f) {
    const n = 7, D = 0.3, balls = f.balls(49), rods = f.rods(100), name = f.name(true), row = f.name(), col = f.name()
    return (mode, t, c) => {
      const v = LIKE[mode], [R, K] = PLACE[mode], grow = part(t, 0.1, 1.3), y = (i: number) => mix(0, v[i] / 100, grow) * 0.85, p = (i: number) => at(((i % n) - 3) * D, y(i), (Math.floor(i / n) - 3) * D), hue = (i: number) => new Color().copy(f.dim(c.blue, 0.35)).lerp(c.amber, Math.max(0, v[i] / 100))
      for (let i = 0; i < 49; i++) {
        const r = Math.floor(i / n), k = i % n, me = r === R && k === K
        balls.set(i, p(i).x, p(i).y, p(i).z, me ? 0.13 : 0.085, me ? 0.13 : 0.085, me ? 0.13 : 0.085, me ? c.pink : hue(i))
        if (k < 6) rods.line(p(i), p(i + 1), r === R ? 0.026 : 0.011, r === R ? c.amber : hue(i))
        if (r < 6) rods.line(p(i), p(i + n), k === K ? 0.026 : 0.011, k === K ? c.green : hue(i))
      }
      name('this place', c.pink, (K - 3) * D, 0.85, (R - 3) * D, 0, -20)
      if (t > 1.3) { row('its row', c.amber, 3 * D, y(R * n + 6), (R - 3) * D, 26, -14); col('its column', c.green, (K - 3) * D, y(mode === 'edge' ? K : 6 * n + K), (mode === 'edge' ? -3 : 3) * D, -10, mode === 'edge' ? -20 : 24) }
      const mean = (pick: (r: number, k: number) => boolean) => { const a = v.filter((_, i) => pick(Math.floor(i / n), i % n)); return (a.reduce((s, x) => s + x, 0) / a.length / 100).toFixed(2).replace('-', '−') }
      return { rows: [['With itself', '1.00'], ['Mean with its row', mean((r, k) => r === R && k !== K), 'good'], ['Mean with its column', mean((r, k) => k === K && r !== R), 'good'], ['Mean with the rest', mean((r, k) => r !== R && k !== K), 'bad']], say: { corner: 'Two ridges meet in the corner.', middle: 'A cross through the middle.', edge: 'The ridges move with the place.' }[mode] }
    }
  },
})

// ---- Part 5.4: rollout of the small example. Tokens: [class], A, B. Rows give shares to columns.
const A1 = [[0.2, 0.6, 0.2], [0, 1, 0], [0, 0, 1]], TOP = [0.2, 0.2, 0.6], half = (row: number[], me: number) => row.map((v, j) => v / 2 + (j === me ? 0.5 : 0))
export const createRoll = film({
  view: { yaw: -0.22, pitch: 0.12 }, modes: ['last', 'two', 'short'], length: 2.4, speed: 7,
  build(f) {
    const balls = f.balls(9), pipes = f.rods(14), names = [0, 1, 2].map(() => f.name(true)), top = f.name(true), layers = [f.name(), f.name()]
    return (mode, t, c) => {
      const hue = [c.pink, c.blue, c.amber], X = [-0.95, 0, 0.95], up = mode === 'short' ? half(TOP, 0) : TOP, low = A1.map((r, i) => (mode === 'short' ? half(r, i) : r)), two = mode !== 'last', sum = [0, 0, 0]
      const a = part(t, 1.1, 2.1), b = part(t, 0.1, 1.1)
      for (let i = 0; i < 3; i++) {
        pipes.line(at(X[i], 0, 0), at(X[0], 0.85, 0), 0.1 * up[i] + 0.004, hue[i], two ? a : b)
        if (two) for (let j = 0; j < 3; j++) { const flow = up[i] * low[i][j]; sum[j] += flow; if (flow) pipes.line(at(X[j], -0.85, 0), at(X[i], 0, 0), 0.1 * flow + 0.004, hue[j], b) }
        else sum[i] = up[i]
        balls.set(i, X[i], 0, 0, 0.17, 0.17, 0.17, two ? f.dim(hue[i], 0.25) : hue[i])
        if (two) balls.set(3 + i, X[i], -0.85, 0, 0.17, 0.17, 0.17, hue[i])
        names[i](['[class]', 'patch A', 'patch B'][i], hue[i], X[i], two ? -0.85 : 0, 0, 0, 26)
      }
      balls.set(6, X[0], 0.85, 0, 0.2, 0.2, 0.2, c.pink)
      top('[class] at the end', c.pink, X[0], 0.85, 0, 20, -24)
      layers[0]('layer 2', c.text, 0.95, 0.5, 0, 0, 0)
      if (two) layers[1]('layer 1', c.text, 1.2, -0.42, 0, 14, 0)
      const on = t > 2.1
      return { rows: [['From [class]', on ? sum[0].toFixed(2) : ' '], ['From patch A', on ? sum[1].toFixed(2) : ' ', mode === 'last' ? 'bad' : 'good'], ['From patch B', on ? sum[2].toFixed(2) : ' ']], say: { last: 'Patch A looks unimportant.', two: 'Layer 1 had already brought news from A.', short: 'The shortcuts keep a part of each token itself.' }[mode] }
    }
  },
})

// ---- Part 5.5: the 512 mean colours as a cube of 8 x 8 x 8 pots
const ASK: Record<string, [number, number, number]> = { pick: [200, 120, 40], same: [210, 125, 50], next: [230, 120, 40] }
export const createPots = film({
  view: { yaw: -0.65, pitch: 0.35 }, modes: ['cube', 'pick', 'same', 'next'], length: 3, speed: 9,
  build(f) {
    const D = 0.19, pots = f.boxes(513, 0.12), rods = f.rods(3), name = f.name(true), ax = [f.name(), f.name(), f.name()]
    return (mode, t, c) => {
      const rgb = ASK[mode] ?? [0, 0, 0], s = rgb.map((v) => Math.floor(v / 32)), p = (k: number) => (k - 3.5) * D, all = mode === 'cube', col = new Color()
      for (let i = 0; i < 512; i++) {
        const r = i >> 6, g = (i >> 3) & 7, b = i & 7, here = !all && r === s[0] && g === s[1] && b === s[2], z = all ? 0.15 * part(t, 0.2 + i / 400, 0.8 + i / 400) : here && t > 2.1 ? 0.19 : 0.035
        pots.set(i, p(r), p(g), p(b), z, z, z, col.setRGB((r + 0.5) / 8, (g + 0.5) / 8, (b + 0.5) / 8, 'srgb'))
      }
      ax[0]('more red', c.pink, p(8), p(0), p(7), 0, 20); ax[1]('more green', c.green, p(0), p(8), p(7), -10, -8); ax[2]('more blue', c.blue, p(0), p(0), p(8), -6, 16)
      if (!all) {
        const o = at(p(0), p(0), p(0)), a = at(p(s[0]), p(0), p(0)), b = at(p(s[0]), p(s[1]), p(0)), e = at(p(s[0]), p(s[1]), p(s[2]))
        rods.line(o, a, 0.016, c.pink, part(t, 0.2, 0.9)); rods.line(a, b, 0.016, c.green, part(t, 0.9, 1.5)); rods.line(b, e, 0.016, c.blue, part(t, 1.5, 2.1))
        if (t > 2.1) name(`pot ${64 * s[0] + 8 * s[1] + s[2]}`, c.text, e.x, e.y, e.z, 0, -30)
      }
      return {
        rows: all ? [['Steps for each colour', '8'], ['Pots', '8 × 8 × 8 = 512', 'good'], [' ', ' ']] : [['Red, green, blue', rgb.join(', ')], ['Steps', s.join(', ')], ['Pot', t > 2.1 ? `64 × ${s[0]} + 8 × ${s[1]} + ${s[2]} = ${64 * s[0] + 8 * s[1] + s[2]}` : ' ', 'good']],
        say: { cube: 'One pot for each class that the model can name.', pick: 'The patch of our example.', same: 'A slightly different colour, the same pot.', next: 'More red: one step further, another pot.' }[mode],
      }
    }
  },
})

// ---- Part 6.1: how far one patch's news travels on a 56 x 56 grid, with windows of 7 x 7
const S = 56, START = 24 * S + 24
/** who knows the news after each of six layers */
export const spread = (shifted: boolean) => {
  const age = new Int8Array(S * S).fill(0)
  let known = new Set([START]); const count: number[] = []
  for (let l = 1; l <= 6; l++) {
    const off = shifted && l % 2 === 0 ? 3 : 0, key = (i: number) => Math.floor((Math.floor(i / S) + 7 - off) / 7) * 99 + Math.floor(((i % S) + 7 - off) / 7), hot = new Set([...known].map(key)), next = new Set(known)
    for (let i = 0; i < S * S; i++) if (hot.has(key(i))) { next.add(i); if (!age[i]) age[i] = l }
    known = next; count.push(known.size)
  }
  return { age, count }
}
export const createWindows = film({
  view: { yaw: -0.45, pitch: 0.85 }, modes: ['fixed', 'shifted'], length: 4.2, speed: 10,
  build(f) {
    const D = 0.042, tiles = f.boxes(S * S, 0.04), walls = f.rods(24), name = f.name(true), run = { fixed: spread(false), shifted: spread(true) }
    return (mode, t, c) => {
      const { age, count } = run[mode as 'fixed'], l = Math.max(1, Math.min(6, Math.ceil(t / 0.65))), off = mode === 'shifted' && l % 2 === 0 ? 3 : 0, x = (k: number) => (k - S / 2) * D, hue = [c.amber, c.violet, c.blue, c.green, c.violet, c.blue]
      for (let i = 0; i < S * S; i++) { const on = age[i] && age[i] <= l, h = i === START ? 0.3 : on ? 0.1 : 0.02; tiles.set(i, x((i % S) + 0.5), h / 2, x(Math.floor(i / S) + 0.5), D * 0.9, h, D * 0.9, i === START ? c.pink : on ? hue[age[i] - 1] : f.dim(c.text, 0.75)) }
      for (let k = off; k <= S; k += 7) { walls.line(at(x(k), 0.12, x(0)), at(x(k), 0.12, x(S)), 0.006, c.text); walls.line(at(x(0), 0.12, x(k)), at(x(S), 0.12, x(k)), 0.006, c.text) }
      name('the patch with the news', c.pink, x(24.5), 0.3, x(24.5), 0, -26)
      return { rows: [['Layer', `${l} of 6`], ['Patches that know', count[l - 1].toLocaleString('en-US'), mode === 'fixed' ? 'bad' : 'good'], ['Windows', off ? 'moved by 3 patches' : 'at the start']], say: mode === 'fixed' ? 'The news never leaves its window.' : 'After six layers, more than half of the picture knows.' }
    }
  },
})

// ---- Part 6.2: three pictures and three captions, the scores of the page
const SCORE = [[4, 1, 0], [2, 3, 1], [0, 1, 2]], E = SCORE.map((r) => r.map(Math.exp))
export const createClip = film({
  view: { yaw: -0.6, pitch: 0.55 }, modes: ['score', 'rows', 'cols'], length: 2, speed: 5,
  build(f) {
    const towers = f.boxes(9, 0.05), rods = f.rods(6), pic = [0, 1, 2].map(() => f.name()), cap = [0, 1, 2].map(() => f.name()), val = Array.from({ length: 9 }, () => f.name(true))
    return (mode, t, c) => {
      const D = 0.62, loss: number[] = []
      for (let i = 0; i < 3; i++) {
        pic[i](`picture ${i + 1}`, c.blue, -1.34, -0.4, (i - 1) * D, -30, 4); cap[i](`caption ${i + 1}`, c.violet, (i - 1) * D, -0.4, 1.1, 0, 16)
        if (mode === 'rows') rods.line(at(-1, -0.39, (i - 1) * D), at(1, -0.39, (i - 1) * D), 0.018, c.blue, part(t, 0.1, 1))
        if (mode === 'cols') rods.line(at((i - 1) * D, -0.39, 1), at((i - 1) * D, -0.39, -1), 0.018, c.violet, part(t, 0.1, 1))
        for (let j = 0; j < 3; j++) {
          const total = mode === 'rows' ? E[i][0] + E[i][1] + E[i][2] : E[0][j] + E[1][j] + E[2][j], v = mode === 'score' ? SCORE[i][j] / 4 : E[i][j] / total, h = 0.03 + 0.85 * v * part(t, 0.3, 1.4)
          if (i === j) loss.push(-Math.log(v))
          towers.set(i * 3 + j, (j - 1) * D, -0.4 + h / 2, (i - 1) * D, 0.34, h, 0.34, i === j ? c.green : f.dim(c.text, 0.55))
          if (t > 1.4) val[i * 3 + j](mode === 'score' ? String(SCORE[i][j]) : v.toFixed(2), i === j ? c.green : c.text, (j - 1) * D, -0.4 + h, (i - 1) * D, 0, -14)
        }
      }
      const mean = (loss[0] + loss[1] + loss[2]) / 3
      return { rows: [['The shares add up to 1', { score: 'not yet', rows: 'along each row', cols: 'down each column' }[mode]!], ['Losses on the diagonal', mode === 'score' ? ' ' : loss.map((v) => v.toFixed(3)).join(', ')], ['Their mean', mode === 'score' ? ' ' : mean.toFixed(3), 'good']], say: { score: 'Green: the right pairs.', rows: 'Each picture chooses its caption.', cols: 'Each caption chooses its picture.' }[mode] }
    }
  },
})

// ---- Part 6.3: the patches stay, the picture shrinks. Accuracy from our test.
const ACC: Record<string, [number, number]> = { p224: [83.2, 77.7], p112: [70.2, 67.5], p56: [22.8, 26.8], p28: [2.3, 7.0] }
export const createSmall = film({
  view: { yaw: -0.4, pitch: 0.55 }, modes: ['p224', 'p112', 'p56', 'p28'], length: 1.8, speed: 5,
  build(f) {
    const n = 14, D = 0.12, tiles = f.boxes(n * n, 0.05), towers = f.boxes(4, 0.06), vit = f.name(true), res = f.name(true)
    return (mode, t, c) => {
      const px = Number(mode.slice(1)), half = px / 32, k = part(t, 0.1, 1.2), [a, b] = ACC[mode]
      for (let i = 0; i < n * n; i++) {
        const over = (q: number) => Math.max(0, Math.min(q + 1, 7 + half) - Math.max(q, 7 - half)), share = over(Math.floor(i / n)) * over(i % n)
        tiles.set(i, ((i % n) - 6.5) * D - 0.45, -0.4 + share * 0.08, (Math.floor(i / n) - 6.5) * D, D * 0.88, 0.03 + share * 0.16, D * 0.88, new Color().copy(f.dim(c.text, 0.72)).lerp(c.green, share))
      }
      ;[[a, c.blue, 0.85], [b, c.amber, 1.3]].forEach(([v, col, x], i) => { const h = 0.012 * (v as number) * k; towers.set(i, x as number, -0.4 + h / 2, 0, 0.26, h, 0.26, col as Color); towers.set(i + 2, x as number, 0.8, 0, 0.26, 0.008, 0.26, f.dim(c.text, 0.6)) })
      vit(`ViT ${a}%`, c.blue, 0.85, -0.4, 0.13, -14, 20); res(`ResNet ${b.toFixed(1)}%`, c.amber, 1.3, -0.4, 0.13, 16, 42)
      const area = (px / 16) ** 2
      return { rows: [['Width of the picture', `${px} pixels`], ['Its area in patches', Number.isInteger(area) ? String(area) : `about ${Math.round(area)}`], ['ViT-B/16', `${a}%`, a > b ? 'good' : 'bad'], ['ResNet-50', `${b.toFixed(1)}%`, b > a ? 'good' : 'bad']], say: { p224: 'The whole grid is at work.', p112: 'A quarter of the patches are left.', p56: 'Now the ResNet is ahead.', p28: 'Hardly anything is left for both.' }[mode] }
    }
  },
})

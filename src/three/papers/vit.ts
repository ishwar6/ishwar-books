import { Color } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Part 1: a fixed grid of patches over a picture that moves. One small square is 4 pixels, one patch is 16.
const COS: Record<string, string> = { s0: '1.000', s4: '0.649', s12: '0.457', s16: '1.000' }
/** a made-up picture: a light round shape on a dark ground */
const shade = (x: number, y: number) => (Math.hypot(x - 9.5, (y - 6) * 1.1) < 3.7 ? (Math.hypot(x - 8.3, y - 5) < 0.9 || Math.hypot(x - 10.8, y - 5) < 0.9 ? 3 : 2) : y > 8.5 ? 1 : 0)
export const createShift = film({
  view: { yaw: -0.25, pitch: 0.75 }, modes: ['s0', 's4', 's12', 's16'], length: 2.6, speed: 5,
  build(f) {
    const W = 20, H = 12, D = 0.15, px = f.boxes(W * H, 0.06), rods = f.rods(30), follow = f.boxes(1, 0.04), name = f.name(true)
    return (mode, t, c) => {
      const k = Number(mode.slice(1)), move = (k / 4) * part(t, 0.3, 1.5), hue = [f.dim(c.blue, 0.45), f.dim(c.violet, 0.35), c.amber, c.text]
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) px.set(y * W + x, (x - (W - 1) / 2 + Math.round(move * 4) / 4) * D, -0.1, (y - (H - 1) / 2) * D, D * 0.92, shade(x, y) > 1 ? 0.1 : 0.05, D * 0.92, hue[shade(x, y)])
      for (let i = 0; i <= 5; i++) rods.line(at((i * 4 - W / 2) * D, 0.06, (-H / 2) * D), at((i * 4 - W / 2) * D, 0.06, (H / 2) * D), 0.011, c.text)
      for (let i = 0; i <= 3; i++) rods.line(at((-W / 2) * D, 0.06, (i * 4 - H / 2) * D), at((W / 2) * D, 0.06, (i * 4 - H / 2) * D), 0.011, c.text)
      const slot = k === 16 && t > 1.5 ? 3 : 2, x = (slot * 4 + 2 - W / 2) * D
      follow.set(0, x, 0.07, 0, 4 * D, 0.02, 0.03, c.pink)
      for (const z of [-2, 2]) rods.line(at(x - 2 * D, 0.08, z * D), at(x + 2 * D, 0.08, z * D), 0.024, c.pink)
      for (const e of [-2, 2]) rods.line(at(x + e * D, 0.08, -2 * D), at(x + e * D, 0.08, 2 * D), 0.024, c.pink)
      follow.hide(0)
      name('the patch we compare', c.pink, x, 0.1, -2 * D, 0, -36)
      return {
        rows: [['The picture moves', `${k} pixels`], ['That is', k % 16 ? `${k / 16} of a patch` : k ? 'exactly one patch' : 'nothing'], ['Likeness to the old patch', t > 1.5 ? COS[mode] : ' ', k % 16 ? 'bad' : 'good']],
        say: { s0: 'The patch before the move.', s4: 'A small move, and each patch has new pixels.', s12: 'Hardly the same patch.', s16: 'The same pixels, one place to the right.' }[mode],
      }
    }
  },
})

// ---- Part 2: 196 patches leave the picture and stand in one row
const G = 14, sky = (r: number, k: number) => { const d = Math.hypot(r - 4.5, k - 9); return d < 2.4 ? 3 : r > 9 + Math.sin(k * 0.8) * 1.1 ? 2 : d < 4.4 ? 1 : 0 }
export const createPatches = film({
  view: { yaw: -0.45, pitch: 0.3 }, modes: ['cut', 'row', 'token'], length: 3.2, speed: 4,
  build(f) {
    const tiles = f.boxes(G * G + 1, 0.05), rods = f.rods(4), a = f.name(true), b = f.name(true)
    return (mode, t, c) => {
      const hue = [f.dim(c.blue, 0.3), f.dim(c.amber, 0.5), c.green, c.amber], gap = mode === 'cut' ? 0.13 + 0.025 * part(t, 0.5, 1.4) : 0, line = mode !== 'cut'
      for (let n = 0; n < G * G; n++) {
        const r = Math.floor(n / G), k = n % G, col = hue[sky(r, k)]
        const gone = mode === 'row' ? t > 0.3 + (n / 196) * 1.8 : line
        if (gone) tiles.set(n, mix(-1.55, 1.6, n / 195), -0.55, 0, 0.01, 0.34, 0.34, col)
        else tiles.set(n, (k - 6.5) * (gap || 0.13), (6.5 - r) * (gap || 0.13) + 0.2, 0, 0.125, 0.125, 0.04, col)
      }
      if (mode === 'cut') { a('patch 0', c.text, -6.5 * gap, 6.5 * gap + 0.2, 0, 0, -22); b('patch 195', c.text, 6.5 * gap, -6.5 * gap + 0.2, 0, 0, 24) }
      else if (mode === 'row' ? t > 2.3 : true) { a('patch 0', c.text, -1.5, -0.38, 0.1, 10, -26); b('patch 195', c.text, 1.55, -0.72, 0, -14, 28) }
      if (mode === 'token') { tiles.set(196, -1.72, -0.55 + 0.9 * (1 - part(t, 0.4, 1.4)), 0, 0.05, 0.44, 0.44, c.pink); a('[class] token', c.pink, -1.7, -0.3, 0, 30, -30) }
      const rows: Record<string, Row[]> = {
        cut: [['Picture', '224 × 224 pixels'], ['One patch', '16 × 16 pixels'], ['Patches', '14 × 14 = 196', 'good']],
        row: [['Order', 'left to right, top to bottom'], ['One card', '16 × 16 × 3 = 768 numbers'], ['Cards in the row', '196', 'good']],
        token: [['Added in front', '1 learned token'], ['The Transformer reads', '196 + 1 = 197 tokens', 'good'], ['Each token has', '768 numbers']],
      }
      return { rows: rows[mode], say: { cut: 'Fourteen patches on each side.', row: 'The same numbers in a new order.', token: 'From here on, it is like a sentence.' }[mode] }
    }
  },
})

// ---- Part 3: the map of positions, stretched as a map or as a list
/** a made-up smooth map, high near row 3, column 10, as the likeness map on the page */
const hill = (r: number, k: number) => 0.06 + 0.94 * Math.exp(-((r - 3) ** 2 + (k - 10) ** 2) / 11)
const OLD = Array.from({ length: 196 }, (_, n) => hill(Math.floor(n / 14), n % 14))
/** the formula of the page, first along the columns and then along the rows */
export const stretch2d = (i: number, j: number) => {
  const y = (i * 13) / 23, x = (j * 13) / 23, r = Math.min(12, Math.floor(y)), k = Math.min(12, Math.floor(x)), dy = y - r, dx = x - k, v = (a: number, b: number) => OLD[a * 14 + b]
  return (1 - dy) * ((1 - dx) * v(r, k) + dx * v(r, k + 1)) + dy * ((1 - dx) * v(r + 1, k) + dx * v(r + 1, k + 1))
}
export const stretch1d = (n: number) => { const x = (n * 195) / 575, k = Math.min(194, Math.floor(x)); return mix(OLD[k], OLD[k + 1], x - k) }
export const createStretch = film({
  view: { yaw: -0.55, pitch: 0.62 }, modes: ['old', 'map', 'list'], length: 2, speed: 5,
  build(f) {
    const pins = f.boxes(576, 0.05), name = f.name(true)
    return (mode, t, c) => {
      const n = mode === 'old' ? 14 : 24, D = 2 / n, col = new Color()
      for (let i = 0; i < n * n; i++) {
        const r = Math.floor(i / n), k = i % n, v = mode === 'old' ? OLD[i] : mode === 'map' ? stretch2d(r, k) : stretch1d(i), h = 0.03 + v * 0.75
        pins.set(i, (k - (n - 1) / 2) * D, -0.5 + h / 2, (r - (n - 1) / 2) * D, D * 0.86, h, D * 0.86, col.copy(f.dim(c.blue, 0.45)).lerp(c.amber, v))
      }
      name(mode === 'old' ? '14 × 14 pins' : '24 × 24 pins', c.text, 0, -0.5, 1, 0, 24)
      return {
        rows: [['Patches', mode === 'old' ? '196' : '576'], ['Stretched as', { old: 'not stretched', map: 'rows and columns', list: 'one long list' }[mode]!], ['Picture size', mode === 'old' ? '224 pixels' : '384 pixels'], ['Accuracy in our test', { old: '83.13%', map: '84.76%', list: '48.38%' }[mode]!, mode === 'list' ? 'bad' : 'good']],
        say: t < 1.9 ? '' : { old: 'One hill: near patches are alike.', map: 'The same hill, with more pins.', list: 'The hill breaks up: neighbours are lost.' }[mode],
      }
    }
  },
})

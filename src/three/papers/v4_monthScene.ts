import { beats, MONTH, sees, tokenAt } from './v4data'
import { stepper, waits } from './v4kit'

const COLS = 8, ROWS = 16, P = 0.072, LOW = -0.28, UP = 0.32, BX = [-0.78, 0, 0.78], KEYS = Object.keys(MONTH)
const at = (i: number) => { const j = i % 128; return [BX[Math.floor(i / 128)] + ((j % COLS) - (COLS - 1) / 2) * P, LOW, (Math.floor(j / COLS) - (ROWS - 1) / 2) * P] as const }
/** Three blocks of 128 tokens. A full block gives one card. The window of 128 tokens moves with the text. */
export const createMonthScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.72, pitchRange: [0.15, 1.45], fit: [1.36, 1.14] },
  cells: [[384, 0.12], [3, 0.06]],
  names: ['is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(KEYS.map((k) => [k, waits(beats(k), 0.14)])),
  first: KEYS[0],
  tour: 2.6,
  place({ c, cells, mode, step, dim, name }) {
    const t = tokenAt(mode, step), s = sees(t)
    for (let i = 0; i < 384; i++) {
      if (i >= t) { cells[0].hide(i); continue }
      const [x, y, z] = at(i), last = i === t - 1, near = i >= t - s.window, open = i >= t - s.open
      cells[0].set(i, x, y + (last ? 0.05 : 0), z, 0.056, last ? 0.15 : near ? 0.056 : 0.012, 0.056, last ? c.pink : open ? c.amber : near ? c.blue : dim(c.muted, 0.5))
    }
    for (let b = 0; b < 3; b++) { if (b < s.cards) cells[1].set(b, BX[b], UP, 0, 0.5, 0.05, 0.34, c.green); else cells[1].hide(b) }
    if (s.cards) name(0, s.cards > 1 ? `${s.cards} cards` : '1 card', c.green, BX[(s.cards - 1) / 2] , UP, 0, 0, -32)
    if (t) { const [x, y, z] = at(t - 1); name(1, `token ${t}`, c.pink, x, y, z, t > 256 ? -52 : 0, 24) }
    if (s.open > 24) name(2, 'no card yet', c.amber, BX[Math.floor(t / 128)], LOW, -0.56, 0, -18)
  },
}))

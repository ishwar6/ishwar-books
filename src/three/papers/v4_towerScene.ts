import { kindOf, MODELS, picksOf } from './v4data'
import { stepper, waits } from './v4kit'

const LOW = -1, RISE = 0.032, R = 0.34, AX = -0.72, COLS = 16, GAP = 0.066, BX = 0.24, TOP = 0.88
const stair = (l: number, r = R) => { const a = l * 0.52; return [AX + Math.cos(a) * r, LOW + l * RISE, Math.sin(a) * r] as const }

/** A token climbs a winding stair, one step for each layer. Beside it: the experts of the layer, and the few that work on the token. */
export const createTowerScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.16, pitch: 0.16, pitchRange: [-0.3, 1.2], fit: [1.36, 1.3] },
  cells: [[61, 0.15], [385, 0.15], [1, 0.5]],
  names: ['is-focus', 'is-focus', ''],
  modes: Object.fromEntries(Object.entries(MODELS).map(([k, m]) => [k, waits(m.layers - 1, 0.28)])),
  first: 'pro',
  speed: 11,
  place({ c, cells, mode, step, dim, name }) {
    const m = MODELS[mode], hue = { window: c.blue, csa: c.amber, hca: c.green }, kind = kindOf(mode, step), table = step < 3
    for (let l = 0; l < 61; l++) {
      if (l >= m.layers) { cells[0].hide(l); continue }
      const k = hue[kindOf(mode, l)]
      cells[0].set(l, ...stair(l), 0.15, 0.026, 0.15, l === step ? k : dim(k, l < step ? 0.35 : 0.68))
    }
    const picks = new Set(picksOf(mode, step)), on = table ? c.violet : c.pink
    for (let e = 0; e < 384; e++) {
      if (e >= m.experts) { cells[1].hide(e); continue }
      const hit = picks.has(e), s = hit ? 0.062 : 0.04
      cells[1].set(e, BX + (e % COLS) * GAP, TOP - Math.floor(e / COLS) * GAP, hit ? 0.1 : 0, s, s, hit ? 0.16 : 0.04, hit ? on : dim(c.muted, 0.55))
    }
    const rows = m.experts / COLS, low = TOP - rows * GAP - 0.06
    cells[1].set(384, BX + 7.5 * GAP, low, 0.05, 0.5, 0.05, 0.1, c.text)
    const p = stair(step, R + 0.13)
    cells[2].set(0, p[0], p[1] + 0.04, p[2], 0.1, 0.1, 0.1, c.text)
    name(0, `layer ${step + 1}`, hue[kind], AX, LOW + m.layers * RISE + 0.1, 0, 0, -10)
    name(1, table ? 'a fixed table picks 6' : 'the scores pick 6', on, BX + 7.5 * GAP, TOP + 0.1, 0, 0, -12)
    name(2, 'the shared expert', c.text, BX + 7.5 * GAP, low, 0.05, -36, 18)
  },
}))

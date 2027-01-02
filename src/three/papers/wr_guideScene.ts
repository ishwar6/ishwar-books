import { Rods } from './rods'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'
import { before, MIRRORS, sent } from './wr_data'

const T = 0.3, MID = 0.25, L = 1.5, MX = [-0.1, 0.5, 1.1], EYE = -0.62, THICK = 0.05, IN = -1.3, PITCH = 0.3
const X = range(Math.round((MX[2] - IN) / PITCH) + 1).map((i) => IN + i * PITCH), Y = (i: number) => MID + (i % 2 ? T / 2 : -T / 2)
/** The ray meets mirror k where it crosses the middle of the plate near it. */
const width = (light: number) => Math.max(0.004, THICK * Math.sqrt(light))

/** A plate of glass with a beam that zigzags inside. Each of three slanted mirrors sends a part of it down to the eye. */
export const createGuideScene = stepper(() => {
  let ray: Rods, out: Rods, edge: Rods
  const cross = MX.map((m) => m - PITCH / 2)
  return {
    camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.16, pitchRange: [-0.3, 1.2], fit: [1.68, 1.05] },
    cells: [[3, 0.02]],
    names: ['is-focus', 'is-focus', 'is-focus', 'is-focus'],
    modes: { same: waits(4, 1.1), full: waits(4, 1.1), clear: waits(4, 1.1) },
    first: 'full',
    speed: 6,
    build(root) { ray = new Rods(root, X.length + 4); out = new Rods(root, 9); edge = new Rods(root, 12 + 3) },
    place({ c, cells, mode, step, dim, name }) {
      const glass = dim(c.blue, 0.35), x0 = -L, x1 = L - 0.05, z = 0.42, ys = [MID - T / 2 - 0.02, MID + T / 2 + 0.02]
      let e = 0
      for (const y of ys) { edge.set(e++, [x0, y, -z], [x1, y, -z], 0.008, glass); edge.set(e++, [x0, y, z], [x1, y, z], 0.008, glass); edge.set(e++, [x0, y, -z], [x0, y, z], 0.008, glass); edge.set(e++, [x1, y, -z], [x1, y, z], 0.008, glass) }
      for (const x of [x0, x1]) for (const d of [-z, z]) edge.set(e++, [x, ys[0], d], [x, ys[1], d], 0.008, glass)
      // the slanted mirrors, seen as frames of two rods and a crossbar
      MX.forEach((_, k) => edge.set(e++, [cross[k] - 0.1, ys[0], -z], [cross[k] + 0.1, ys[1], -z], 0.014, k < step ? c.violet : dim(c.violet, 0.5)))
      let n = 0
      for (let i = 0; i + 1 < X.length; i++) {
        const mx = (X[i] + X[i + 1]) / 2, k = cross.findIndex((m) => Math.abs(m - mx) < 0.01), passed = cross.filter((m) => m < mx - 0.01).length
        const shown = step > passed || (step === passed && k < 0 && passed > 0) || passed === 0 && step > 0
        const a = before(mode, passed), b = k >= 0 ? before(mode, passed + 1) : a, p = [X[i], Y(i), 0], q = [X[i + 1], Y(i + 1), 0], m = [mx, MID, 0]
        if (!shown) { ray.hide(n++); if (k >= 0) ray.hide(n++); continue }
        if (k < 0) ray.set(n++, p, q, width(a), c.amber)
        else { ray.set(n++, p, m, width(a), c.amber); b > 0.001 && step > k ? ray.set(n++, m, q, width(b), c.amber) : ray.hide(n++) }
      }
      const left = before(mode, 3)
      if (step > 2 && left > 0.001) ray.set(n++, [X[X.length - 1], Y(X.length - 1), 0], [X[X.length - 1] + PITCH * 0.8, Y(X.length), 0], width(left), c.pink); else ray.hide(n++)
      cross.forEach((x, k) => {
        const s = sent(mode, k), on = step > k
        for (let j = 0; j < 3; j++) on ? out.set(k * 3 + j, [x, MID, 0], [x + (j - 1) * 0.13, EYE, 0], width(s) * 0.7, c.green) : out.hide(k * 3 + j)
        cells[0].set(k, x, EYE - 0.03, 0, 0.44, 0.02, 0.5, on ? dim(c.green, 1 - Math.min(1, s * 2.6)) : dim(c.muted, 0.8))
        name(k, on ? `${Math.round(s * 100)}%` : '…', on ? c.green : c.muted, x, EYE, 0.25, 0, 24)
      })
      const at = Math.min(2, Math.max(0, step - 1))
      name(3, `reflects ${Math.round(MIRRORS[mode][at] * 100)}%`, c.violet, cross[at], MID + T / 2, -z, 0, -30)
    },
  }
})
